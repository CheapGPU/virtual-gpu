/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io;
use std::time::Instant;

use crate::dma::DmaMappings;
use crate::pci::PciIdentity;

mod command;
mod event;
mod port;
mod rdma;

pub(crate) const MSI_X_VECTORS: usize = 4;
pub(crate) const MSI_X_TABLE: u64 = 0x8000;
pub(crate) const MSI_X_PBA: u64 = 0x9000;

// Initialization segment in Linux 7.0 include/linux/mlx5/device.h.
const QUEUE_HIGH: u64 = 0x10;
const QUEUE_LOW: u64 = 0x14;
const DOORBELL: u64 = 0x18;
const HEALTH_COUNTER: u64 = 0x1010;
const FW_REVISION: u32 = 28 | (1 << 16);

pub(crate) struct Cx7 {
    started: Instant,
    queue_address: u64,
    firmware: command::Firmware,
    interrupts: [Option<File>; MSI_X_VECTORS],
}

impl Default for Cx7 {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            queue_address: 0,
            firmware: command::Firmware::default(),
            interrupts: Default::default(),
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

    pub(crate) fn reset(&mut self) {
        self.started = Instant::now();
        self.queue_address = 0;
        self.firmware = command::Firmware::default();
    }

    pub(crate) fn read(&self, offset: u64, data: &mut [u8]) {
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

    pub(crate) fn write(&mut self, offset: u64, data: &[u8], dma: &DmaMappings) -> io::Result<()> {
        if data.len() == 8 {
            return self.firmware.ring_uar(offset, data, dma, &self.interrupts);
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
                let finished = self.firmware.service(self.queue_address, value, dma)?;
                if finished != 0 {
                    self.firmware.events.commands_completed(
                        existing_queue,
                        finished,
                        dma,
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

    pub(crate) fn set_interrupts(
        &mut self,
        start: u32,
        count: u32,
        files: Vec<File>,
    ) -> io::Result<()> {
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
