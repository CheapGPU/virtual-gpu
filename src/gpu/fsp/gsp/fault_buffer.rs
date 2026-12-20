/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{PageFault, PageFaultKind};

use super::{gpu_time_ns, PAGE};

// GB202 dev_vm.h virtual-function fault buffer registers. The replayable
// buffer is index 1 in ctrlb069.h; index 0 is the non-replayable buffer.
// Physical-function register addresses differ from these GSP-RM mappings.
const GET: u64 = 0x00b8_0000 + 0x3008 + 32;
const PUT: u64 = 0x00b8_0000 + 0x300c + 32;
const PREFETCH_CONTROL: u64 = 0x00b8_0000 + 0x3070;
const ENTRY_BYTES: usize = 32;
const ENTRIES: u32 = (PAGE / ENTRY_BYTES) as u32;
const PTR_MASK: u32 = (1 << 20) - 1;

#[derive(Default)]
pub(super) struct FaultBuffer {
    page: Option<u64>,
    get: u32,
    put: u32,
    prefetch_control: u32,
    interrupt: bool,
}

impl FaultBuffer {
    pub(super) fn sync_page(&mut self, page: Option<u64>) {
        if self.page != page {
            self.page = page;
            self.get = 0;
            self.put = 0;
            self.interrupt = false;
        }
    }

    pub(super) fn read(&self, offset: u64) -> Option<u32> {
        match offset {
            GET => Some(self.get),
            PUT => {
                if self.get != self.put {
                    log::debug!(
                        "Replayable fault ring PUT read {} (GET {})",
                        self.put,
                        self.get
                    );
                }
                Some(self.put)
            }
            PREFETCH_CONTROL => Some(self.prefetch_control),
            _ => None,
        }
    }

    pub(super) fn write(&mut self, offset: u64, value: u32) -> bool {
        match offset {
            GET => {
                self.get = (value & PTR_MASK) % ENTRIES;
                log::debug!("Replayable fault ring GET {} PUT {}", self.get, self.put);
                // Writing GET after clearing the leaf re-evaluates a ring
                // which still contains faults, as UVM's Turing HAL expects.
                self.interrupt |= self.get != self.put;
            }
            PUT => (),
            PREFETCH_CONTROL => self.prefetch_control = value,
            _ => return false,
        }
        true
    }

    pub(super) fn emit(
        &mut self,
        page: u64,
        instance: u64,
        ve_id: u16,
        fault: PageFault,
        dma: &DmaMappings,
    ) -> io::Result<bool> {
        self.sync_page(Some(page));
        let next = (self.put + 1) % ENTRIES;
        if next == self.get {
            return Ok(false);
        }

        // NVC369's 32-byte packet stores 4 KiB page numbers. UVM identifies
        // the VA space by the graphics channel's instance block in vidmem.
        let address = fault.address & !0xfff;
        let mut packet = [0; ENTRY_BYTES];
        packet[0..4].copy_from_slice(&(instance as u32 & !0xfff).to_le_bytes());
        packet[4..8].copy_from_slice(&((instance >> 32) as u32).to_le_bytes());
        packet[8..12].copy_from_slice(&(address as u32 & !0xfff).to_le_bytes());
        packet[12..16].copy_from_slice(&((address >> 32) as u32).to_le_bytes());
        packet[16..24].copy_from_slice(&gpu_time_ns().to_le_bytes());
        // GB100 dev_fault.h: graphics engine 384; GPC T1_0 client 0;
        // virtual read/write access 0/1; PDE/PTE fault 0/2.
        let fault_type = match fault.kind {
            PageFaultKind::Directory => 0,
            PageFaultKind::Page => 2,
        };
        packet[24..28].copy_from_slice(&(384u32 + u32::from(ve_id)).to_le_bytes());
        let details = fault_type
            | (1 << 7) // Replayable fault.
            | (u32::from(fault.write) << 16)
            | (1 << 30) // Replayable fault enabled.
            | (1 << 31); // Packet valid; published with PUT below.
        packet[28..32].copy_from_slice(&details.to_le_bytes());
        dma.write_all(page + u64::from(self.put) * ENTRY_BYTES as u64, &packet)?;
        log::debug!(
            "Replayable GPU page fault queued at ring index {} ({:?}, write={})",
            self.put,
            fault.kind,
            fault.write
        );
        self.put = next;
        self.interrupt = true;
        Ok(true)
    }

    pub(super) fn take_interrupt(&mut self) -> bool {
        std::mem::take(&mut self.interrupt)
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    #[test]
    fn replayable_packet_identifies_channel_and_faulting_page() {
        let file = File::from(memfd_create("replayable-fault-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(PAGE as u64).unwrap();
        let mut dma = DmaMappings::default();
        let page = 0x10_0000;
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            page,
            PAGE as u64,
            Some(file),
        )
        .unwrap();

        let mut ring = FaultBuffer::default();
        assert!(ring
            .emit(
                page,
                0x12_3456_7000,
                1,
                PageFault {
                    address: 0x7a6e_4020_0123,
                    write: false,
                    kind: PageFaultKind::Directory,
                },
                &dma,
            )
            .unwrap());
        assert_eq!(ring.read(PUT), Some(1));
        assert!(ring.take_interrupt());
        let mut packet = [0; ENTRY_BYTES];
        dma.read_exact(page, &mut packet).unwrap();
        assert_eq!(
            u32::from_le_bytes(packet[0..4].try_into().unwrap()),
            0x3456_7000
        );
        assert_eq!(u32::from_le_bytes(packet[4..8].try_into().unwrap()), 0x12);
        assert_eq!(
            u32::from_le_bytes(packet[8..12].try_into().unwrap()),
            0x4020_0000
        );
        assert_eq!(
            u32::from_le_bytes(packet[12..16].try_into().unwrap()),
            0x7a6e
        );
        assert_eq!(u32::from_le_bytes(packet[24..28].try_into().unwrap()), 385);
        assert_eq!(
            u32::from_le_bytes(packet[28..32].try_into().unwrap()),
            0xc000_0080
        );
        assert!(ring.write(GET, 1));
        assert!(!ring.take_interrupt());
    }
}
