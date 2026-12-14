/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;

use super::rom;

// SOE's register layout in dev_soe_ip.h and dev_falcon_v4.h.
const IRQ_SET: u64 = 0x000;
const IRQ_CLEAR: u64 = 0x004;
const IRQ_STATUS: u64 = 0x008;
const BOOT_MAILBOX: u64 = 0x044;
const FALCON_CONFIG: u64 = 0x12c;
const EMEM_CONFIG: u64 = 0xabc;
const EMEM_CONTROL: u64 = 0xac0;
const EMEM_DATA: u64 = 0xac4;
const COMMAND_HEAD: u64 = 0xc00;
const COMMAND_TAIL: u64 = 0xc04;
const MESSAGE_HEAD: u64 = 0xc80;
const MESSAGE_TAIL: u64 = 0xc84;
const IRQ_MASK: u64 = 0x1528;
const IRQ_DESTINATION: u64 = 0x152c;
const MESSAGE_PENDING: u32 = 1 << 6;
const EMEM_ADDRESS_MASK: u32 = 0xfffc;
const EMEM_INCREMENT_WRITE: u32 = 1 << 24;
const EMEM_INCREMENT_READ: u32 = 1 << 25;

// soeifsoe.h places two 128-byte rings in one EMEM block immediately
// above the Falcon's DMEM virtual address space.
const EMEM_START: u32 = 1 << 24;
const EMEM_SIZE: usize = 256;
const QUEUE_SIZE: u32 = 128;
const HEADER_SIZE: usize = 4;
const MAX_COMMAND_SIZE: usize = QUEUE_SIZE as usize / 2;
const UNIT_REWIND: u8 = 0;
const UNIT_NULL: u8 = 2;
const UNIT_CORE: u8 = 0x0b;
const CORE_READ_BIOS: u8 = 1;
const CORE_DMA_SELF_TEST: u8 = 2;
const CORE_I2C_ACCESS: u8 = 3;
const CORE_INIT_L2_STATE: u8 = 8;
const I2C_BUFFER_SIZE: usize = 512;
const FLCN_ERR_OBJECT_NOT_FOUND: u8 = 0x12;

struct Ring {
    base: u32,
    head: u32,
    tail: u32,
}

impl Ring {
    fn new(base: u32) -> Self {
        Self {
            base,
            head: base,
            tail: base,
        }
    }

    fn contains(&self, position: u32) -> bool {
        (self.base..self.base + QUEUE_SIZE).contains(&position) && position.is_multiple_of(4)
    }

    fn response_position(&self) -> Option<(u32, bool)> {
        let size = HEADER_SIZE as u32;
        if self.head < self.tail {
            (self.head + size < self.tail).then_some((self.head, false))
        } else if self.head + 2 * size <= self.base + QUEUE_SIZE {
            Some((self.head, false))
        } else {
            (self.base + size < self.tail).then_some((self.base, true))
        }
    }
}

pub(super) struct Soe {
    pub(super) position: u8,
    emem: [u8; EMEM_SIZE],
    emem_control: u32,
    commands: Ring,
    messages: Ring,
    irq_status: u32,
    irq_destination: u32,
}

impl Soe {
    pub(super) fn new() -> Self {
        Self {
            position: 0,
            emem: [0; EMEM_SIZE],
            emem_control: 0,
            commands: Ring::new(EMEM_START + QUEUE_SIZE),
            messages: Ring::new(EMEM_START),
            irq_status: 0,
            irq_destination: MESSAGE_PENDING,
        }
    }

    pub(super) fn read(&mut self, offset: u64) -> Option<u32> {
        Some(match offset {
            IRQ_STATUS => self.irq_status,
            BOOT_MAILBOX => 7,                 // SOE_BOOTSTRAP_SUCCESS.
            FALCON_CONFIG => (0x10 << 21) | 6, // DMEM tag width and Falcon 6.0 core.
            EMEM_CONFIG => 1,                  // One 256-byte EMEM block.
            EMEM_CONTROL => self.emem_control,
            EMEM_DATA => {
                let index = self.emem_index();
                let word = self
                    .emem
                    .get(index..index + 4)
                    .map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
                self.increment_emem(EMEM_INCREMENT_READ);
                word
            }
            COMMAND_HEAD => self.commands.head,
            COMMAND_TAIL => self.commands.tail,
            MESSAGE_HEAD => self.messages.head,
            MESSAGE_TAIL => self.messages.tail,
            IRQ_MASK => MESSAGE_PENDING,
            IRQ_DESTINATION => self.irq_destination,
            _ => return None,
        })
    }

    pub(super) fn write(&mut self, offset: u64, value: u32, attached: bool, dma: &DmaMappings) {
        match offset {
            IRQ_SET => self.irq_status |= value & MESSAGE_PENDING,
            IRQ_CLEAR => self.irq_status &= !value,
            IRQ_DESTINATION => self.irq_destination = value & MESSAGE_PENDING,
            EMEM_CONTROL => {
                self.emem_control =
                    value & (EMEM_ADDRESS_MASK | EMEM_INCREMENT_READ | EMEM_INCREMENT_WRITE);
            }
            EMEM_DATA => {
                let index = self.emem_index();
                if let Some(bytes) = self.emem.get_mut(index..index + 4) {
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
                self.increment_emem(EMEM_INCREMENT_WRITE);
            }
            COMMAND_HEAD if attached && self.commands.contains(value) => {
                self.commands.head = value;
                self.process(dma);
            }
            MESSAGE_TAIL if attached && self.messages.contains(value) => {
                self.messages.tail = value;
                self.process(dma);
            }
            _ => {}
        }
    }

    fn emem_index(&self) -> usize {
        (self.emem_control & EMEM_ADDRESS_MASK) as usize
    }

    fn increment_emem(&mut self, flag: u32) {
        if self.emem_control & flag != 0 {
            let next = (self.emem_control + 4) & EMEM_ADDRESS_MASK;
            self.emem_control = (self.emem_control & !EMEM_ADDRESS_MASK) | next;
        }
    }

    fn process(&mut self, dma: &DmaMappings) {
        // Each iteration consumes at least one aligned queue header.
        for _ in 0..QUEUE_SIZE as usize / HEADER_SIZE {
            if self.commands.head == self.commands.tail {
                break;
            }
            if let Err(error) = self.process_one(dma) {
                log::debug!("LS10 SOE command pending: {error}");
                break;
            }
        }
    }

    fn process_one(&mut self, dma: &DmaMappings) -> io::Result<()> {
        let tail = self.commands.tail;
        let head = self.commands.head;
        let index = (tail - EMEM_START) as usize;
        let unit = self.emem[index];
        let size = usize::from(self.emem[index + 1]);
        if unit == UNIT_REWIND && size == HEADER_SIZE && head < tail {
            self.commands.tail = self.commands.base;
            return Ok(());
        }
        let next = tail + size.next_multiple_of(4) as u32;
        if !(HEADER_SIZE..=MAX_COMMAND_SIZE).contains(&size)
            || !self.commands.contains(next)
            || (head > tail && next > head)
            || self.emem[index + 2] != 1
        // RM_FLCN_QUEUE_HDR_FLAGS_STATUS.
        {
            return Err(invalid("Invalid SOE command header or length"));
        }
        let (response, rewind) = self
            .messages
            .response_position()
            .ok_or_else(|| io::Error::other("SOE message ring is full"))?;
        let command = &self.emem[index..index + size];
        match (unit, command.get(HEADER_SIZE).copied(), size) {
            (UNIT_NULL, None, HEADER_SIZE) => {}
            (UNIT_CORE, Some(CORE_READ_BIOS), 24) => read_bios(command, dma, self.position)?,
            (UNIT_CORE, Some(CORE_DMA_SELF_TEST), 20) => dma_self_test(command, dma)?,
            (UNIT_CORE, Some(CORE_I2C_ACCESS), 20) => i2c_access(command, dma)?,
            // Initialization has no per-link work on the standalone switch.
            (UNIT_CORE, Some(CORE_INIT_L2_STATE), 5) => {}
            _ => {
                return Err(io::Error::other(format!(
                    "Unsupported SOE unit {unit:#04x}, command {:?}, size {size}",
                    command.get(HEADER_SIZE)
                )))
            }
        }
        let sequence = command[3];
        if rewind {
            self.store_header(self.messages.head, [UNIT_REWIND, HEADER_SIZE as u8, 0, 0]);
        }
        self.store_header(response, [unit, HEADER_SIZE as u8, 0, sequence]);
        self.messages.head = response + HEADER_SIZE as u32;
        self.commands.tail = next;
        self.irq_status |= MESSAGE_PENDING;
        log::trace!("LS10 SOE completed unit {unit:#04x}, sequence {sequence}, size {size}");
        Ok(())
    }

    fn store_header(&mut self, address: u32, header: [u8; HEADER_SIZE]) {
        let start = (address - EMEM_START) as usize;
        self.emem[start..start + HEADER_SIZE].copy_from_slice(&header);
    }
}

fn read_bios(command: &[u8], dma: &DmaMappings, position: u8) -> io::Result<()> {
    // RM_SOE_CORE_CMD_BIOS includes an aligned DMA address, an image offset,
    // and a byte count of up to 8 KiB in one command.
    let address = u64::from_le_bytes(command[8..16].try_into().unwrap());
    let offset = u32::from_le_bytes(command[16..20].try_into().unwrap()) as usize;
    let length = u32::from_le_bytes(command[20..24].try_into().unwrap()) as usize;
    if !(1..=8192).contains(&length) || offset.checked_add(length).is_none_or(|end| end > rom::SIZE)
    {
        return Err(invalid("Invalid SOE BIOS read range"));
    }
    let mut buffer = [0; 8192];
    rom::read(offset, &mut buffer[..length], position);
    dma.write_all(address, &buffer[..length])
}

fn dma_self_test(command: &[u8], dma: &DmaMappings) -> io::Result<()> {
    // The ABI uses a pair of little-endian words for the DMA address.
    let address = u64::from_le_bytes(command[8..16].try_into().unwrap());
    let pattern = command[16];
    let length = usize::from(u16::from_le_bytes([command[18], command[19]]));
    if !length.is_power_of_two() || !(4..=256).contains(&length) || !address.is_multiple_of(4) {
        return Err(invalid("Invalid SOE DMA self-test range"));
    }
    let mut bytes = [pattern; 256];
    let bytes = &mut bytes[..length];
    match command[5] {
        0 => {
            dma.read_exact(address, bytes)?;
            if bytes.iter().any(|&byte| byte != pattern) {
                return Err(invalid("SOE DMA self-test pattern mismatch"));
            }
        }
        1 => dma.write_all(address, bytes)?,
        _ => return Err(invalid("Unsupported SOE DMA self-test command")),
    }
    Ok(())
}

fn i2c_access(command: &[u8], dma: &DmaMappings) -> io::Result<()> {
    let address = u64::from_le_bytes(command[8..16].try_into().unwrap());
    let length = usize::from(u16::from_le_bytes([command[16], command[17]]));
    if length != I2C_BUFFER_SIZE {
        return Err(invalid("Invalid SOE I2C buffer size"));
    }
    dma.check_read(address, length)?;
    let status = address
        .checked_add((I2C_BUFFER_SIZE - 1) as u64)
        .ok_or_else(|| invalid("SOE I2C status address overflows"))?;
    // The standalone switch has no I2C peripherals. soeifcore.h reserves
    // the final DMA byte for the controller's result.
    dma.write_all(status, &[FLCN_ERR_OBJECT_NOT_FOUND])
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    mod bios;

    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    #[test]
    fn acknowledges_dma_only_after_transferring_the_requested_bytes() {
        let mut soe = Soe::new();
        let mut dma = DmaMappings::default();
        let address = 0x4000u64;
        let command_start = EMEM_START + QUEUE_SIZE;
        let mut command = [0u8; 20];
        command[..6].copy_from_slice(&[UNIT_CORE, 20, 1, 9, CORE_DMA_SELF_TEST, 1]);
        command[8..16].copy_from_slice(&address.to_le_bytes());
        command[16] = 0xcd;
        command[18..20].copy_from_slice(&4u16.to_le_bytes());

        soe.write(EMEM_CONTROL, EMEM_INCREMENT_WRITE | QUEUE_SIZE, true, &dma);
        for word in command.chunks_exact(4) {
            soe.write(
                EMEM_DATA,
                u32::from_le_bytes(word.try_into().unwrap()),
                true,
                &dma,
            );
        }
        soe.write(COMMAND_HEAD, command_start + 20, true, &dma);
        assert_eq!(soe.read(COMMAND_TAIL), Some(command_start));
        assert_eq!(soe.read(MESSAGE_HEAD), Some(EMEM_START));
        assert_eq!(soe.read(IRQ_STATUS), Some(0));

        let file = File::from(memfd_create("nv-switch-test-dma", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            address,
            4096,
            Some(file),
        )
        .unwrap();
        soe.write(COMMAND_HEAD, command_start + 20, true, &dma);
        let mut buffer = [0; 8];
        dma.read_exact(address, &mut buffer).unwrap();
        assert_eq!(buffer, [0xcd, 0xcd, 0xcd, 0xcd, 0, 0, 0, 0]);
        assert_eq!(soe.read(COMMAND_TAIL), Some(command_start + 20));
        assert_eq!(soe.read(MESSAGE_HEAD), Some(EMEM_START + 4));
        assert_eq!(soe.read(IRQ_STATUS), Some(MESSAGE_PENDING));
        soe.write(EMEM_CONTROL, 0, true, &dma);
        assert_eq!(
            soe.read(EMEM_DATA),
            Some(u32::from_le_bytes([UNIT_CORE, 4, 0, 9]))
        );
    }
}
