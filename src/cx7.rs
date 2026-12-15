/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io;
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use vfio_user::{DmaMapFlags, DmaUnmapFlags};

use crate::dma::DmaMappings;
use crate::fabric::{management::ManagementPort, SwitchEndpoint};
use crate::pci::PciIdentity;

mod command;
mod event;
mod port;
mod rdma;
#[cfg(test)]
mod tests;

pub(crate) const MSI_X_VECTORS: usize = 4;
pub(crate) const MSI_X_TABLE: u64 = 0x8000;
pub(crate) const MSI_X_PBA: u64 = 0x9000;

// Initialization segment in Linux 7.0 include/linux/mlx5/device.h.
const QUEUE_HIGH: u64 = 0x10;
const QUEUE_LOW: u64 = 0x14;
const DOORBELL: u64 = 0x18;
const HEALTH_COUNTER: u64 = 0x1010;
const FW_REVISION: u32 = 28 | (1 << 16);

#[derive(Default)]
pub(crate) struct Cx7 {
    registers: Arc<Mutex<Registers>>,
    peer: Option<Peer>,
}

struct Peer {
    // The peer can close its vfio-user connection while this endpoint remains open.
    registers: Weak<Mutex<Registers>>,
    local_first: bool,
}

struct Registers {
    started: Instant,
    queue_address: u64,
    firmware: command::Firmware,
    interrupts: [Option<File>; MSI_X_VECTORS],
    dma: DmaMappings,
}

impl Default for Registers {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            queue_address: 0,
            firmware: command::Firmware::default(),
            interrupts: Default::default(),
            dma: DmaMappings::default(),
        }
    }
}

impl Cx7 {
    pub(crate) const BAR0_SIZE: u64 = 1024 * 1024;
    pub(crate) const IDENTITY: PciIdentity = PciIdentity {
        vendor: 0x15b3,
        device: 0x1021,
        class: 0x020700, // InfiniBand controller.
    };

    pub(crate) fn pair() -> [Self; 2] {
        let endpoints: [_; 2] = std::array::from_fn(|index| {
            Arc::new(Mutex::new(Registers {
                firmware: command::Firmware::data_port(index as u8),
                ..Registers::default()
            }))
        });
        std::array::from_fn(|index| Self {
            registers: Arc::clone(&endpoints[index]),
            peer: Some(Peer {
                registers: Arc::downgrade(&endpoints[1 - index]),
                local_first: index == 0,
            }),
        })
    }

    pub(crate) fn connect_management(
        &mut self,
        endpoint: SwitchEndpoint,
        management: ManagementPort,
    ) -> io::Result<()> {
        let position = endpoint.position();
        self.registers.lock().unwrap().firmware = command::Firmware::new(endpoint, management);
        let registers = Arc::downgrade(&self.registers);
        thread::Builder::new()
            .name(format!("cx7-gsi-{}", position + 1))
            .spawn(move || {
                while let Some(owner) = registers.upgrade() {
                    let result = owner.lock().unwrap().receive_management();
                    if let Err(error) = result {
                        log::debug!("CX7 GSI delivery: {error}");
                    }
                    drop(owner);
                    // RQ producers are updated in guest memory without an MMIO write.
                    thread::sleep(Duration::from_millis(25));
                }
            })?;
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.registers.lock().unwrap().reset();
    }

    pub(crate) fn read(&self, offset: u64, data: &mut [u8]) {
        self.registers.lock().unwrap().read(offset, data);
    }

    pub(crate) fn write(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        let peer = self
            .peer
            .as_ref()
            .filter(|_| data.len() == 8)
            .and_then(|peer| {
                peer.registers
                    .upgrade()
                    .map(|registers| (peer.local_first, registers))
            });
        let Some((local_first, peer)) = peer else {
            return self.registers.lock().unwrap().write(offset, data, None);
        };
        // Pair doorbells can run simultaneously on the two vfio-user threads.
        // Take both locks in endpoint order before any peer DMA or CQ update.
        if local_first {
            let mut local = self.registers.lock().unwrap();
            let mut remote = peer.lock().unwrap();
            local.write(offset, data, Some(&mut remote))
        } else {
            let mut remote = peer.lock().unwrap();
            let mut local = self.registers.lock().unwrap();
            local.write(offset, data, Some(&mut remote))
        }
    }

    pub(crate) fn dma_map(
        &mut self,
        flags: DmaMapFlags,
        offset: u64,
        address: u64,
        size: u64,
        file: Option<File>,
    ) -> io::Result<()> {
        self.registers
            .lock()
            .unwrap()
            .dma
            .map(flags, offset, address, size, file)
    }

    pub(crate) fn dma_unmap(
        &mut self,
        flags: DmaUnmapFlags,
        address: u64,
        size: u64,
    ) -> io::Result<()> {
        self.registers
            .lock()
            .unwrap()
            .dma
            .unmap(flags, address, size)
    }

    pub(crate) fn set_interrupts(
        &mut self,
        start: u32,
        count: u32,
        files: Vec<File>,
    ) -> io::Result<()> {
        self.registers
            .lock()
            .unwrap()
            .set_interrupts(start, count, files)
    }
}

impl Registers {
    fn receive_management(&mut self) -> io::Result<()> {
        self.firmware
            .receive_management(&self.dma, &self.interrupts)
    }

    fn reset(&mut self) {
        self.started = Instant::now();
        self.queue_address = 0;
        self.firmware.reset();
    }

    fn read(&self, offset: u64, data: &mut [u8]) {
        data.fill(0);
        for (address, value) in [
            (0, FW_REVISION),
            (4, 5 << 16), // Firmware command interface revision 5.
            (QUEUE_HIGH, (self.queue_address >> 32) as u32),
            (QUEUE_LOW, self.queue_address as u32 | command::QUEUE_FORMAT),
            (HEALTH_COUNTER, self.started.elapsed().as_millis() as u32),
        ] {
            for (i, byte) in value.to_be_bytes().into_iter().enumerate() {
                let pos = (address + i as u64).wrapping_sub(offset);
                if let Some(dst) = data.get_mut(pos as usize) {
                    *dst = byte;
                }
            }
        }
    }

    fn write(&mut self, offset: u64, data: &[u8], peer: Option<&mut Self>) -> io::Result<()> {
        if data.len() == 8 {
            return self
                .firmware
                .ring_uar(offset, data, &self.dma, &self.interrupts, peer);
        }
        let Ok(bytes) = data.try_into() else {
            return Ok(());
        };
        let value = u32::from_be_bytes(bytes);
        match offset {
            QUEUE_HIGH => {
                self.queue_address = (u64::from(value) << 32) | (self.queue_address & 0xffff_ffff);
            }
            QUEUE_LOW => {
                self.queue_address =
                    (self.queue_address & !0xffff_ffff) | u64::from(value & !0xfff);
            }
            DOORBELL => {
                // The driver polls for the command that creates its command EQ.
                let existing_queue = self.firmware.events.command_queue();
                let finished = self
                    .firmware
                    .service(self.queue_address, value, &self.dma)?;
                if finished != 0 {
                    self.firmware.events.commands_completed(
                        existing_queue,
                        finished,
                        &self.dma,
                        &self.interrupts,
                    )?;
                }
            }
            _ => self
                .firmware
                .events
                .doorbell(offset, value, &self.interrupts)?,
        }
        Ok(())
    }

    fn set_interrupts(&mut self, start: u32, count: u32, files: Vec<File>) -> io::Result<()> {
        if count == 0 {
            self.interrupts.fill_with(|| None);
            return Ok(());
        }
        let start = start as usize;
        let count = count as usize;
        let Some(range) = self.interrupts.get_mut(start..start.saturating_add(count)) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CX7 MSI-X range",
            ));
        };
        if files.len() > count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Too many eventfds for the CX7 MSI-X range",
            ));
        }
        let mut files = files.into_iter();
        for vector in range {
            *vector = files.next();
        }
        Ok(())
    }
}
