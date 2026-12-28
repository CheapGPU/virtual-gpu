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
// queue.h aligns the consumer and producer indices to separate 64-byte lines.
const SHADOW_GET: u64 = 64;
const SHADOW_PUT: u64 = 128;
const SHADOW_MESSAGE_SIZE: u64 = 24;

#[derive(Clone, Copy, Debug)]
pub(super) enum CopyEngine {
    Paired,
    Dedicated,
}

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

        // GB100 dev_fault.h uses graphics engine 384 and GPC T1_0 client 0.
        let packet = packet(
            instance,
            fault,
            384 + u32::from(ve_id),
            (1 << 30) | (1 << 7),
        );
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

pub(super) fn emit_copy_fault(
    (queue, page): (u64, u64),
    instance: u64,
    fault: PageFault,
    engine: CopyEngine,
    dma: &DmaMappings,
) -> io::Result<bool> {
    let read = |offset| -> io::Result<u64> {
        let mut bytes = [0; 8];
        dma.read_exact(queue + offset, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    };
    let capacity = read(0)?;
    let get = read(SHADOW_GET)?;
    let put = read(SHADOW_PUT)?;
    if capacity != u64::from(ENTRIES)
        || get >= capacity
        || put >= capacity
        || read(SHADOW_MESSAGE_SIZE)? != ENTRY_BYTES as u64
    {
        return Err(super::invalid("Invalid non-replayable fault shadow queue"));
    }
    let next = (put + 1) % capacity;
    if next == get {
        return Ok(false);
    }

    // dev_fault.h and the advertised CE mappings identify LCE0/PCE1 and LCE4/PCE0.
    let (engine, client) = match engine {
        CopyEngine::Paired => (65, 2),
        CopyEngine::Dedicated => (69, 1),
    };
    let packet = packet(instance, fault, engine, (1 << 20) | (client << 8));
    dma.write_all(page + put * ENTRY_BYTES as u64, &packet)?;
    // As in circularQueuePushNonManaged, PUT publishes the populated entry.
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    dma.write_all(queue + SHADOW_PUT, &next.to_le_bytes())?;
    Ok(true)
}

fn packet(instance: u64, fault: PageFault, engine: u32, source: u32) -> [u8; ENTRY_BYTES] {
    // NVC369 carries the video-memory instance block and the faulting 4 KiB page.
    let mut packet = [0; ENTRY_BYTES];
    packet[0..8].copy_from_slice(&(instance & !0xfff).to_le_bytes());
    packet[8..16].copy_from_slice(&(fault.address & !0xfff).to_le_bytes());
    packet[16..24].copy_from_slice(&gpu_time_ns().to_le_bytes());
    packet[24..28].copy_from_slice(&engine.to_le_bytes());
    let fault_type = match fault.kind {
        PageFaultKind::Directory => 0,
        PageFaultKind::Page => 2,
    };
    let details = fault_type | source | (u32::from(fault.write) << 16) | (1 << 31);
    packet[28..32].copy_from_slice(&details.to_le_bytes());
    packet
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

    #[test]
    fn copy_fault_waits_for_space_and_publishes_the_wrapped_entry() {
        let file = File::from(memfd_create("copy-fault-shadow-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len((2 * PAGE) as u64).unwrap();
        let mut dma = DmaMappings::default();
        let queue = 0x20_0000;
        let page = queue + PAGE as u64;
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            queue,
            (2 * PAGE) as u64,
            Some(file),
        )
        .unwrap();
        let last = u64::from(ENTRIES - 1);
        dma.write_all(queue, &u64::from(ENTRIES).to_le_bytes())
            .unwrap();
        dma.write_all(
            queue + SHADOW_MESSAGE_SIZE,
            &(ENTRY_BYTES as u64).to_le_bytes(),
        )
        .unwrap();
        dma.write_all(queue + SHADOW_PUT, &last.to_le_bytes())
            .unwrap();
        let fault = PageFault {
            address: 0x7abc_1234_5678,
            write: true,
            kind: PageFaultKind::Page,
        };
        let emit = || {
            emit_copy_fault(
                (queue, page),
                0x12_3456_7000,
                fault,
                CopyEngine::Dedicated,
                &dma,
            )
        };
        assert!(!emit().unwrap());
        let mut entry = [0; ENTRY_BYTES];
        dma.read_exact(page + last * ENTRY_BYTES as u64, &mut entry)
            .unwrap();
        assert_eq!(entry, [0; ENTRY_BYTES]);

        dma.write_all(queue + SHADOW_GET, &1u64.to_le_bytes())
            .unwrap();
        assert!(emit().unwrap());
        let mut put = [0; 8];
        dma.read_exact(queue + SHADOW_PUT, &mut put).unwrap();
        assert_eq!(u64::from_le_bytes(put), 0);
        dma.read_exact(page + last * ENTRY_BYTES as u64, &mut entry)
            .unwrap();
        assert_eq!(
            u64::from_le_bytes(entry[0..8].try_into().unwrap()),
            0x12_3456_7000
        );
        assert_eq!(
            u64::from_le_bytes(entry[8..16].try_into().unwrap()),
            0x7abc_1234_5000
        );
        assert_eq!(u32::from_le_bytes(entry[24..28].try_into().unwrap()), 69);
        assert_eq!(
            u32::from_le_bytes(entry[28..32].try_into().unwrap()),
            0x8011_0102
        );
    }
}
