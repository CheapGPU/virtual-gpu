/* SPDX-License-Identifier: MIT */

use std::collections::HashSet;
use std::io::{self, ErrorKind};

use crate::dma::DmaMappings;

const PAGE: usize = 4096;
const COT_GSP_RM_BOOT: usize = 36;
const COT_RM_TARGET: usize = 40;
const COT_LIBOS_ADDRESS: usize = 48;
const DMA_COHERENT_SYSTEM: u32 = 1;
const DMA_NONCOHERENT_SYSTEM: u32 = 2;
const LIBOS_ENTRY_SIZE: usize = 32;
const RMARGS_ID: u64 = u64::from_be_bytes(*b"\0\0RMARGS");
const RM_INIT_ARGS_SIZE: usize = 44;
const TX_HEADER_SIZE: usize = 32;
const RX_HEADER_OFFSET: usize = 32;
const TX_SWAP_RX: u32 = 1;
const RPC_OFFSET: usize = 48;
const RPC_HEADER_SIZE: usize = 32;
const RPC_HEADER_VERSION: u32 = 0x0300_0000;
const RPC_SIGNATURE: u32 = 0x4350_5256;
const MAX_RPC_PAGES: usize = 16;
const GSP_SET_SYSTEM_INFO: u32 = 72;
const SET_REGISTRY: u32 = 73;
const GSP_INIT_DONE: u32 = 0x1001;

// The GB202 HAL uses the GSP Falcon and RISC-V register windows from the
// published dev_gsp.h, dev_falcon_v4.h and dev_riscv_pri.h.
const FALCON_OS: u64 = 0x110080;
const FALCON_HWCFG2: u64 = 0x1100f4;
const RISCV_ENABLED: u32 = 1 << 10;
const RISCV_CPUCTL: u64 = 0x111388;
const CPUCTL_ACTIVE: u32 = 1 << 7;
const COMMAND_QUEUE_HEAD: u64 = 0x110c00;

fn put_word(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason)
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

fn double_word(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

struct BootQueues {
    pages: Vec<u64>,
    command_page: usize,
    status_page: usize,
}

impl BootQueues {
    fn read(args: &[u8; 88], dma: &DmaMappings) -> io::Result<Self> {
        // gspifpub.h and libos_init_args.h in NVIDIA 580.196.07.
        if args[COT_GSP_RM_BOOT] != 1 {
            return Err(invalid("COT arguments must request GSP-RM boot"));
        }
        if !matches!(
            word(args, COT_RM_TARGET),
            DMA_COHERENT_SYSTEM | DMA_NONCOHERENT_SYSTEM
        ) {
            return Err(invalid("GSP LibOS arguments must be in system memory"));
        }
        let mut libos = [0; PAGE];
        dma.read_exact(double_word(args, COT_LIBOS_ADDRESS), &mut libos)?;
        let rm_args = libos
            .chunks_exact(LIBOS_ENTRY_SIZE)
            .take_while(|entry| entry[24] != 0)
            .find(|entry| double_word(entry, 0) == RMARGS_ID)
            .filter(|entry| {
                entry[24] == 1
                    && entry[25] == 1
                    && double_word(entry, 16) >= RM_INIT_ARGS_SIZE as u64
            })
            .ok_or_else(|| invalid("Missing contiguous system-memory RMARGS entry"))?;

        // MESSAGE_QUEUE_INIT_ARGUMENTS and bInPMTransition from gsp_init_args.h.
        let mut queue_args = [0; RM_INIT_ARGS_SIZE];
        dma.read_exact(double_word(rm_args, 8), &mut queue_args)?;
        if queue_args[40] != 0 {
            return Err(invalid("GSP boot queues require a cold boot"));
        }
        let table = double_word(&queue_args, 0);
        let count = word(&queue_args, 8) as usize;
        let command = double_word(&queue_args, 16);
        let status = double_word(&queue_args, 24);
        if !table.is_multiple_of(PAGE as u64)
            || !command.is_multiple_of(PAGE as u64)
            || !status.is_multiple_of(PAGE as u64)
            || !(8..=PAGE / size_of::<u64>()).contains(&count)
            || command != PAGE as u64
            || status < command + 4 * PAGE as u64
            || status > (count - 3) as u64 * PAGE as u64
        {
            return Err(invalid("Invalid GSP queue page table layout"));
        }

        let mut entries = vec![0; count * size_of::<u64>()];
        dma.read_exact(table, &mut entries)?;
        let pages: Vec<_> = entries
            .chunks_exact(size_of::<u64>())
            .map(|entry| double_word(entry, 0))
            .collect();
        let mut seen = HashSet::with_capacity(count);
        if pages[0] != table
            || pages
                .iter()
                .any(|p| *p == 0 || !p.is_multiple_of(PAGE as u64) || !seen.insert(*p))
        {
            return Err(invalid("Invalid GSP queue page addresses"));
        }
        Ok(Self {
            pages,
            command_page: command as usize / PAGE,
            status_page: status as usize / PAGE,
        })
    }

    fn command_write_index(&self, dma: &DmaMappings) -> io::Result<usize> {
        // msgq_priv.h and message_queue_priv.h define the two headers.
        let mut header = [0; TX_HEADER_SIZE];
        dma.read_exact(self.pages[self.command_page], &mut header)?;
        let entry_count = self.status_page - self.command_page - 1;
        let write_index = word(&header, 16) as usize;
        if word(&header, 0) != 0
            || word(&header, 4) as usize != (entry_count + 1) * PAGE
            || word(&header, 8) as usize != PAGE
            || word(&header, 12) as usize != entry_count
            || word(&header, 20) != TX_SWAP_RX
            || word(&header, 24) as usize != RX_HEADER_OFFSET
            || word(&header, 28) as usize != PAGE
            || write_index >= entry_count
        {
            return Err(invalid("Invalid GSP command queue header"));
        }

        Ok(write_index)
    }

    fn read_boot_commands(&self, dma: &DmaMappings) -> io::Result<usize> {
        let write_index = self.command_write_index(dma)?;
        let entries = &self.pages[self.command_page + 1..self.command_page + 1 + write_index];
        let mut read_index = 0;
        for (sequence, function) in [GSP_SET_SYSTEM_INFO, SET_REGISTRY].into_iter().enumerate() {
            let rpc = read_rpc(dma, &entries[read_index..], sequence)?;
            if rpc.function != function {
                return Err(invalid("Unexpected GSP boot RPC function"));
            }
            read_index += rpc.pages;
        }
        if read_index != write_index {
            return Err(invalid(
                "Unexpected extra RPCs in the GSP boot command queue",
            ));
        }
        Ok(write_index)
    }

    fn publish_init_done(&self, dma: &DmaMappings, commands: usize) -> io::Result<()> {
        let header = self.pages[self.status_page];
        let first_entry = self.pages[self.status_page + 1];
        let size = (self.pages.len() - self.status_page) * PAGE;

        // Check both destinations before writing. The guest links the queue
        // by reading its TX header, so publish that header after the event.
        dma.check_write(first_entry, PAGE)?;
        dma.check_write(header, TX_HEADER_SIZE + size_of::<u32>())?;

        let mut event = [0; PAGE];
        put_word(&mut event, 40, 1); // One page, with queue sequence zero.
        put_word(&mut event, RPC_OFFSET, RPC_HEADER_VERSION);
        put_word(&mut event, RPC_OFFSET + 4, RPC_SIGNATURE);
        put_word(&mut event, RPC_OFFSET + 8, RPC_HEADER_SIZE as u32);
        put_word(&mut event, RPC_OFFSET + 12, GSP_INIT_DONE);
        let check = checksum(&event[..RPC_OFFSET + RPC_HEADER_SIZE]);
        put_word(&mut event, 32, check);
        dma.write_all(first_entry, &event)?;

        // With MSGQ_FLAGS_SWAP_RX, the status queue's RX header holds the
        // device's read index for the host command queue.
        let mut tx = [0; TX_HEADER_SIZE + size_of::<u32>()];
        put_word(&mut tx, 4, size as u32);
        put_word(&mut tx, 8, PAGE as u32);
        put_word(&mut tx, 12, (size / PAGE - 1) as u32);
        put_word(&mut tx, 16, 1);
        put_word(&mut tx, 20, TX_SWAP_RX);
        put_word(&mut tx, 24, RX_HEADER_OFFSET as u32);
        put_word(&mut tx, 28, PAGE as u32);
        put_word(&mut tx, RX_HEADER_OFFSET, commands as u32);
        dma.write_all(header, &tx)
    }
}

pub(super) struct Gsp {
    queues: BootQueues,
    consumed_commands: usize,
    os_version: u32,
    observed_runtime_rpc: bool,
}

impl Gsp {
    pub(super) fn boot(args: &[u8; 88], dma: &DmaMappings) -> io::Result<Self> {
        let queues = BootQueues::read(args, dma)?;
        let consumed_commands = queues.read_boot_commands(dma)?;
        log::debug!(
            "GSP boot RPCs validated: GSP_SET_SYSTEM_INFO, SET_REGISTRY ({consumed_commands} queue pages)"
        );
        queues.publish_init_done(dma, consumed_commands)?;
        log::debug!("GSP status queue initialized with GSP_INIT_DONE");
        Ok(Self {
            queues,
            consumed_commands,
            os_version: 0,
            observed_runtime_rpc: false,
        })
    }

    pub(super) fn read(&self, offset: u64) -> Option<u32> {
        match offset {
            FALCON_OS => Some(self.os_version),
            FALCON_HWCFG2 => Some(RISCV_ENABLED),
            RISCV_CPUCTL => Some(CPUCTL_ACTIVE),
            _ => None,
        }
    }

    pub(super) fn write(&mut self, offset: u64, value: u32, dma: &DmaMappings) {
        match offset {
            FALCON_OS => self.os_version = value,
            COMMAND_QUEUE_HEAD if !self.observed_runtime_rpc => match self.first_runtime_rpc(dma) {
                Ok(Some(function)) => {
                    self.observed_runtime_rpc = true;
                    log::debug!("GSP received first post-init RPC: {function}");
                }
                Ok(None) => {}
                Err(error) => log::debug!("GSP post-init RPC unavailable: {error}"),
            },
            _ => {}
        }
    }

    fn first_runtime_rpc(&self, dma: &DmaMappings) -> io::Result<Option<u32>> {
        let mut acknowledgement = [0; 4];
        dma.read_exact(
            self.queues.pages[self.queues.command_page] + RX_HEADER_OFFSET as u64,
            &mut acknowledgement,
        )?;
        // The host advances its status-queue read pointer after consuming INIT_DONE.
        if word(&acknowledgement, 0) != 1 {
            return Ok(None);
        }
        let write_index = self.queues.command_write_index(dma)?;
        if write_index <= self.consumed_commands {
            return Ok(None);
        }
        let start = self.queues.command_page + 1;
        let entries = &self.queues.pages[start + self.consumed_commands..start + write_index];
        let rpc = read_rpc(dma, entries, 2)?;
        Ok(Some(rpc.function))
    }
}

struct Rpc {
    pages: usize,
    function: u32,
}

fn checksum(data: &[u8]) -> u32 {
    // NVIDIA's queue checksum XORs all 32-bit words up to the next 8-byte boundary.
    data.chunks_exact(4)
        .fold(0, |sum, bytes| sum ^ word(bytes, 0))
}

fn read_rpc(dma: &DmaMappings, entries: &[u64], sequence: usize) -> io::Result<Rpc> {
    let Some(&first) = entries.first() else {
        return Err(invalid("Missing GSP boot RPC"));
    };
    let mut page = [0; PAGE];
    dma.read_exact(first, &mut page)?;
    let length = word(&page, RPC_OFFSET + 8) as usize;
    let pages = word(&page, 40) as usize;
    if word(&page, 36) as usize != sequence
        || !(RPC_HEADER_SIZE..=MAX_RPC_PAGES * PAGE - RPC_OFFSET).contains(&length)
        || !(1..=MAX_RPC_PAGES).contains(&pages)
        || pages != (RPC_OFFSET + length).div_ceil(PAGE)
        || pages > entries.len()
        || word(&page, RPC_OFFSET) != RPC_HEADER_VERSION
        || word(&page, RPC_OFFSET + 4) != RPC_SIGNATURE
    {
        return Err(invalid("Invalid GSP boot RPC header"));
    }

    let function = word(&page, RPC_OFFSET + 12);
    let mut remaining = (RPC_OFFSET + length).next_multiple_of(8);
    let mut sum = 0;
    for (index, &address) in entries[..pages].iter().enumerate() {
        if index != 0 {
            dma.read_exact(address, &mut page)?;
        }
        let bytes = remaining.min(PAGE);
        sum ^= checksum(&page[..bytes]);
        remaining -= bytes;
    }
    if sum != 0 {
        return Err(invalid("Invalid GSP boot RPC checksum"));
    }
    Ok(Rpc { pages, function })
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    const BASE: u64 = 0x1_0020_0000;
    const PAGES: usize = 10;
    const LIBOS: usize = 0;
    const RMARGS: usize = PAGE;
    const TABLE: usize = 2 * PAGE;
    const COMMAND: usize = 3 * PAGE;
    const STATUS: usize = 7 * PAGE;

    fn rpc(function: u32, sequence: u32) -> [u8; PAGE] {
        let mut bytes = [0; PAGE];
        put_word(&mut bytes, 36, sequence);
        put_word(&mut bytes, 40, 1);
        put_word(&mut bytes, 48, RPC_HEADER_VERSION);
        put_word(&mut bytes, 52, RPC_SIGNATURE);
        put_word(&mut bytes, 56, 32);
        put_word(&mut bytes, 60, function);
        let checksum = sequence ^ 1 ^ RPC_HEADER_VERSION ^ RPC_SIGNATURE ^ 32 ^ function;
        put_word(&mut bytes, 32, checksum);
        bytes
    }

    fn boot_memory(status_access: DmaMapFlags) -> ([u8; 88], File, DmaMappings) {
        let file = File::from(memfd_create("gsp-boot-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len((PAGES * PAGE) as u64).unwrap();
        let mut args = [0; 88];
        args[36] = 1;
        args[40..44].copy_from_slice(&2u32.to_le_bytes());
        args[48..56].copy_from_slice(&(BASE + LIBOS as u64).to_le_bytes());
        let mut libos = [0; 32];
        libos[0..8].copy_from_slice(&0x524d_4152_4753u64.to_le_bytes());
        libos[8..16].copy_from_slice(&(BASE + RMARGS as u64).to_le_bytes());
        libos[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
        libos[24..26].copy_from_slice(&[1, 1]);
        file.write_all_at(&libos, LIBOS as u64).unwrap();

        let mut rm_args = [0; 44];
        rm_args[0..8].copy_from_slice(&(BASE + TABLE as u64).to_le_bytes());
        put_word(&mut rm_args, 8, 8);
        rm_args[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
        rm_args[24..32].copy_from_slice(&(5 * PAGE as u64).to_le_bytes());
        file.write_all_at(&rm_args, RMARGS as u64).unwrap();

        // Deliberately put the second RPC before the first RPC in physical memory.
        for (slot, page) in [2usize, 3, 5, 4, 6, 7, 8, 9].into_iter().enumerate() {
            let address = BASE + (page * PAGE) as u64;
            file.write_all_at(&address.to_le_bytes(), (TABLE + slot * 8) as u64)
                .unwrap();
        }
        let mut header = [0; 32];
        for (index, value) in [0, 16384, 4096, 3, 2, 1, 32, 4096].into_iter().enumerate() {
            put_word(&mut header, index * 4, value);
        }
        file.write_all_at(&header, COMMAND as u64).unwrap();
        file.write_all_at(&rpc(72, 0), (5 * PAGE) as u64).unwrap();
        file.write_all_at(&rpc(73, 1), (4 * PAGE) as u64).unwrap();

        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ,
            0,
            BASE,
            STATUS as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        dma.map(
            status_access,
            STATUS as u64,
            BASE + STATUS as u64,
            (3 * PAGE) as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        (args, file, dma)
    }

    #[test]
    fn publishes_the_gsp_status_queue_with_a_valid_init_event() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let gsp = Gsp::boot(&args, &dma).unwrap();
        assert_eq!(gsp.read(0x1100f4), Some(0x400));
        assert_eq!(gsp.read(0x111388), Some(0x80));

        let mut header = [0; 36];
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        let words: Vec<_> = header.chunks_exact(4).map(|bytes| word(bytes, 0)).collect();
        assert_eq!(words, [0, 12288, 4096, 2, 1, 1, 32, 4096, 2]);

        let mut event = [0; 80];
        file.read_exact_at(&mut event, (STATUS + PAGE) as u64)
            .unwrap();
        assert_eq!(word(&event, 60), 0x1001);
        assert_eq!(word(&event, 56), 32);
        assert_eq!(word(&event, 36), 0);
        assert_eq!(word(&event, 40), 1);
        assert_eq!(checksum(&event), 0);
    }

    #[test]
    fn rejects_a_read_only_status_queue_without_publishing_state() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ);
        assert!(
            matches!(Gsp::boot(&args, &dma), Err(e) if e.kind() == ErrorKind::PermissionDenied)
        );
        let mut status = [0xff; 2 * PAGE];
        file.read_exact_at(&mut status, STATUS as u64).unwrap();
        assert_eq!(status, [0; 2 * PAGE]);
    }

    #[test]
    fn rejects_a_damaged_boot_rpc_without_publishing_state() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        file.write_all_at(&1u32.to_le_bytes(), (5 * PAGE + 32) as u64)
            .unwrap();
        assert!(matches!(Gsp::boot(&args, &dma), Err(e) if e.kind() == ErrorKind::InvalidData));
        let mut status = [0xff; 2 * PAGE];
        file.read_exact_at(&mut status, STATUS as u64).unwrap();
        assert_eq!(status, [0; 2 * PAGE]);
    }
}
