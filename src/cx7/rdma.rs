/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;

use crate::dma::DmaMappings;

pub(super) use data::DataLink;

use super::command::{
    allocate_number, bits, dword, release_number, set_bits, word, STATUS_BAD_PARAM,
    STATUS_NO_RESOURCES,
};
use super::event::Events;

mod data;
#[cfg(test)]
mod tests;
mod transport;

// Firmware objects shared by the port management and paired data paths.
const PD_COUNT: usize = 16;
const CQ_COUNT: u32 = 16;
const QP_COUNT: u32 = 8;
pub(super) const LOG_MAX_MKEY: u32 = 8;
pub(super) const LOG_MAX_MSG: u32 = 20;
const MKEY_COUNT: u32 = 1 << LOG_MAX_MKEY;
const SRQ_COUNT: u32 = 8;
const PAGE: usize = 4096;
const CREATE_CQ_PAS: usize = 0x110;
const CREATE_MKEY_BASE: usize = 0x110;
const QP_CONTEXT: std::ops::Range<usize> = 24..256;
const CREATE_QP_PAS: usize = 0x110;
const RC_QUEUE: u64 = 0;
const REG_UMR_QUEUE: u64 = 0xc;

#[derive(Default)]
pub(super) struct Rdma {
    data_port: bool,
    domains: [bool; PD_COUNT],
    completion_queues: BTreeMap<u32, CompletionQueue>,
    queue_pairs: BTreeMap<u32, QueuePair>,
    receive_queues: BTreeMap<u32, ReceiveQueue>,
    memory_keys: BTreeMap<u32, MemoryKey>,
}

struct MemoryKey {
    pd: u32,
    key: u8,
    read: bool,
    write: bool,
    translation: Option<data::Translation>,
}

struct CompletionQueue {
    event_queue: u8,
    uar: u32,
    doorbell: u64,
    pages: Vec<u64>,
    entries: u32,
    stride: usize,
    producer: u32,
    armed: Option<u32>,
}

struct ReceiveQueue {
    pd: u32,
    cq: Option<u32>,
    xrc: Option<u32>,
}

struct QueuePair {
    pd: u32,
    uar: u32,
    send_cq: u32,
    recv_cq: u32,
    state: u8,
    context: Vec<u8>,
    doorbell: u64,
    pages: Vec<u64>,
    page_offset: usize,
    send_size: usize,
    recv_size: usize,
    recv_stride: usize,
    send_consumer: u16,
    recv_consumer: u16,
}

impl Rdma {
    pub(super) fn data_port() -> Self {
        Self {
            data_port: true,
            ..Self::default()
        }
    }

    pub(super) fn supports_data(&self) -> bool {
        self.data_port
    }

    pub(super) fn allocate_pd(&mut self, output: &mut [u8]) -> u8 {
        allocate_number(&mut self.domains, output)
    }

    pub(super) fn deallocate_pd(&mut self, input: &[u8]) -> u8 {
        let pd = object_number(input);
        if self.queue_pairs.values().any(|qp| qp.pd == pd)
            || self.memory_keys.values().any(|key| key.pd == pd)
            || self.receive_queues.values().any(|queue| queue.pd == pd)
        {
            return STATUS_BAD_PARAM;
        }
        release_number(&mut self.domains, input)
    }

    pub(super) fn create_mkey(&mut self, input: &[u8], output: &mut [u8], dma: &DmaMappings) -> u8 {
        let Some(context) = input.get(16..80) else {
            return STATUS_BAD_PARAM;
        };
        let pd = bits(context, 0x68, 24) as u32;
        let mode = (bits(context, 0x3, 3) << 2) | bits(context, 0x16, 2);
        let physical = mode == 0 && input.len() == CREATE_MKEY_BASE;
        let inactive_translation = mode == 1 && bits(context, 1, 1) == 1;
        if !self.has_domain(pd) {
            return STATUS_BAD_PARAM;
        }
        let translation = if self.data_port && mode == 1 && !inactive_translation {
            let Some(translation) = data::Translation::from_mkey(input, context, dma) else {
                return STATUS_BAD_PARAM;
            };
            Some(translation)
        } else {
            None
        };
        if !(physical || inactive_translation || translation.is_some()) {
            return STATUS_BAD_PARAM;
        }
        let Some(id) = vacant_id(&self.memory_keys, MKEY_COUNT) else {
            return STATUS_NO_RESOURCES;
        };
        // Linux's local DMA key covers physical memory. Translated keys and
        // restricted windows cannot authorize management DMA in this model.
        let local_dma = physical
            && bits(context, 0x60, 1) == 1
            && bits(context, 0x80, 64) == 0
            && bits(context, 0x20, 24) == 0xff_ffff;
        let accessible = local_dma || translation.is_some();
        self.memory_keys.insert(
            id,
            MemoryKey {
                pd,
                key: context[7],
                read: accessible && bits(context, 0x15, 1) != 0,
                write: accessible && bits(context, 0x14, 1) != 0,
                translation,
            },
        );
        output[8..12].copy_from_slice(&id.to_be_bytes());
        0
    }

    pub(super) fn destroy_mkey(&mut self, input: &[u8]) -> u8 {
        remove(&mut self.memory_keys, object_number(input))
    }

    pub(super) fn create_cq(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        events: &Events,
        dma: &DmaMappings,
    ) -> u8 {
        let Some(pas) = input.get(CREATE_CQ_PAS..) else {
            return STATUS_BAD_PARAM;
        };
        let context = &input[16..];
        let log_size = bits(context, 0x63, 5);
        let cqe_size = bits(context, 0x8, 3);
        let page_shift = bits(context, 0xc3, 5);
        let uar = bits(context, 0x68, 24) as u32;
        let Ok(event_queue) = u8::try_from(bits(context, 0xa0, 32)) else {
            return STATUS_BAD_PARAM;
        };
        let doorbell = bits(context, 0x1c0, 64);
        if log_size > 12
            || cqe_size > 1
            || page_shift != 0
            || !events.has_uar(uar)
            || !events.has_queue(event_queue)
            || dma.check_read(doorbell, 8).is_err()
            || !mapped_ring(pas, (1 << log_size) * (64 << cqe_size), dma)
        {
            return STATUS_BAD_PARAM;
        }
        let Some(id) = vacant_id(&self.completion_queues, CQ_COUNT) else {
            return STATUS_NO_RESOURCES;
        };
        self.completion_queues.insert(
            id,
            CompletionQueue {
                event_queue,
                uar,
                doorbell,
                pages: ring_pages(pas),
                entries: 1 << log_size,
                stride: 64 << cqe_size,
                producer: 0,
                armed: None,
            },
        );
        output[8..12].copy_from_slice(&id.to_be_bytes());
        0
    }

    pub(super) fn destroy_cq(&mut self, input: &[u8]) -> u8 {
        let id = object_number(input);
        if self
            .queue_pairs
            .values()
            .any(|qp| qp.send_cq == id || qp.recv_cq == id)
            || self
                .receive_queues
                .values()
                .any(|queue| queue.cq == Some(id))
        {
            return STATUS_BAD_PARAM;
        }
        remove(&mut self.completion_queues, id)
    }

    pub(super) fn eq_in_use(&self, eq: u8) -> bool {
        self.completion_queues
            .values()
            .any(|cq| cq.event_queue == eq)
    }

    pub(super) fn xrc_in_use(&self, id: u32) -> bool {
        self.receive_queues
            .values()
            .any(|queue| queue.xrc == Some(id))
    }

    pub(super) fn uar_in_use(&self, id: u32) -> bool {
        self.queue_pairs.values().any(|qp| qp.uar == id)
            || self.completion_queues.values().any(|cq| cq.uar == id)
    }

    pub(super) fn create_srq(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        xrc_domains: &[bool],
        dma: &DmaMappings,
    ) -> u8 {
        let Some(pas) = input.get(0x110..) else {
            return STATUS_BAD_PARAM;
        };
        let ctx = &input[16..];
        let pd = bits(ctx, 0xc8, 24) as u32;
        let cq = bits(ctx, 0x48, 24) as u32;
        let xrc = bits(ctx, 0x28, 24) as u32;
        let size = 1usize << (bits(ctx, 4, 4) + bits(ctx, 0x25, 3) + 4);
        if !self.has_domain(pd)
            || !self.completion_queues.contains_key(&cq)
            || !xrc
                .checked_sub(1)
                .and_then(|id| xrc_domains.get(id as usize))
                .copied()
                .unwrap_or(false)
            || bits(ctx, 0x40, 6) != 0
            || bits(ctx, 0x82, 6) != 0
            || dma.check_read(bits(ctx, 0x140, 64), 4).is_err()
            || !mapped_ring(pas, size, dma)
        {
            return STATUS_BAD_PARAM;
        }
        self.insert_receive_queue(
            ReceiveQueue {
                pd,
                cq: Some(cq),
                xrc: Some(xrc),
            },
            output,
        )
    }

    pub(super) fn create_rmp(&mut self, input: &[u8], output: &mut [u8], dma: &DmaMappings) -> u8 {
        let Some(pas) = input.get(0x110..) else {
            return STATUS_BAD_PARAM;
        };
        let wq = &input[80..];
        let pd = bits(wq, 0x48, 24) as u32;
        let log_size = bits(wq, 0x11b, 5) + bits(wq, 0x10c, 4);
        if !self.has_domain(pd)
            || log_size > 20
            || bits(wq, 0x113, 5) != 0
            || dma.check_read(bits(wq, 0x80, 64), 4).is_err()
            || !mapped_ring(pas, 1 << log_size, dma)
        {
            return STATUS_BAD_PARAM;
        }
        self.insert_receive_queue(
            ReceiveQueue {
                pd,
                cq: None,
                xrc: None,
            },
            output,
        )
    }

    fn insert_receive_queue(&mut self, queue: ReceiveQueue, output: &mut [u8]) -> u8 {
        let Some(id) = vacant_id(&self.receive_queues, SRQ_COUNT) else {
            return STATUS_NO_RESOURCES;
        };
        self.receive_queues.insert(id, queue);
        output[8..12].copy_from_slice(&id.to_be_bytes());
        0
    }

    pub(super) fn destroy_receive_queue(&mut self, input: &[u8], xrc: bool) -> u8 {
        let id = object_number(input);
        if !self
            .receive_queues
            .get(&id)
            .is_some_and(|queue| queue.xrc.is_some() == xrc)
        {
            return STATUS_BAD_PARAM;
        }
        remove(&mut self.receive_queues, id)
    }

    pub(super) fn create_qp(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        events: &Events,
        dma: &DmaMappings,
    ) -> u8 {
        let Some(pas) = input.get(CREATE_QP_PAS..) else {
            return STATUS_BAD_PARAM;
        };
        let context = &input[QP_CONTEXT];
        let kind = bits(context, 8, 8);
        let pd = bits(context, 0x28, 24) as u32;
        let uar = bits(context, 0x68, 24) as u32;
        let send_cq = bits(context, 0x3e8, 24) as u32;
        let recv_cq = bits(context, 0x4e8, 24) as u32;
        let doorbell = bits(context, 0x500, 64);
        let log_page_size = bits(context, 0xa3, 5);
        let rq_type = bits(context, 0x565, 3);
        // Management and RC QPs use ordinary receive queues. The kernel's
        // registration QP has no RQ and may reference its send CQ for both.
        let recv_stride = 1 << (bits(context, 0x4d, 3) + 4);
        let recv_size = match (rq_type, kind, recv_cq) {
            (0, _, _) if self.completion_queues.contains_key(&recv_cq) => {
                (1 << bits(context, 0x49, 4)) * recv_stride
            }
            (3, REG_UMR_QUEUE, _) if recv_cq == 0 || (self.data_port && recv_cq == send_cq) => 0,
            _ => return STATUS_BAD_PARAM,
        };
        let send_size = 1 << (bits(context, 0x51, 4) + 6);
        let doorbell_mapped = dma.check_read(doorbell, 8).is_ok();
        let page_offset = (bits(context, 0x494, 6) as usize) * (PAGE / 64);
        let pages_mapped = mapped_ring(pas, page_offset + recv_size + send_size, dma);
        let pd_valid = self.has_domain(pd) || (self.data_port && kind == REG_UMR_QUEUE && pd == 0);
        if !(matches!(kind, 7 | 8 | REG_UMR_QUEUE) || (self.data_port && kind == RC_QUEUE))
            || !pd_valid
            || !events.has_uar(uar)
            || !self.completion_queues.contains_key(&send_cq)
            || bits(context, 0x50, 1) != 0
            || log_page_size != 0
            || !doorbell_mapped
            || !pages_mapped
        {
            log::debug!(
                "CX7 rejected QP type={kind:#x} pd={pd} uar={uar} send_cq={send_cq} recv_cq={recv_cq} log_page_size={log_page_size} doorbell_mapped={doorbell_mapped} pages_mapped={pages_mapped}"
            );
            return STATUS_BAD_PARAM;
        }
        let Some(id) = vacant_id(&self.queue_pairs, QP_COUNT) else {
            return STATUS_NO_RESOURCES;
        };
        self.queue_pairs.insert(
            id,
            QueuePair {
                pd,
                uar,
                send_cq,
                recv_cq,
                state: 0,
                context: context.to_vec(),
                doorbell,
                pages: ring_pages(pas),
                page_offset,
                send_size,
                recv_size,
                recv_stride,
                send_consumer: 0,
                recv_consumer: 0,
            },
        );
        output[8..12].copy_from_slice(&id.to_be_bytes());
        0
    }

    pub(super) fn modify_qp(&mut self, opcode: u16, input: &[u8]) -> u8 {
        let Some(qp) = self.queue_pairs.get_mut(&object_number(input)) else {
            return STATUS_BAD_PARAM;
        };
        let state = match (opcode, qp.state) {
            (0x502, 0) => 1, // RESET -> INIT.
            (0x503, 1) => 2, // INIT -> RTR.
            (0x504, 2) => 3, // RTR -> RTS.
            (0x505, 3) => 3,
            (0x50e, 1) => 1,
            (0x507, _) => 6, // ERR.
            (0x50a, _) => 0,
            _ => return 0x10, // Bad QP state.
        };
        if bits(&qp.context, 8, 8) == RC_QUEUE && matches!(opcode, 0x502..=0x505 | 0x50e) {
            let Some(context) = input.get(QP_CONTEXT) else {
                return STATUS_BAD_PARAM;
            };
            if let Err(status) = qp.configure_rc(opcode, context) {
                return status;
            }
        }
        qp.state = state;
        set_bits(&mut qp.context, 0, 4, u64::from(qp.state));
        if qp.state == 0 {
            qp.send_consumer = 0;
            qp.recv_consumer = 0;
        }
        0
    }

    pub(super) fn query_qp(&self, input: &[u8], output: &mut [u8]) -> u8 {
        let Some(qp) = self.queue_pairs.get(&object_number(input)) else {
            return STATUS_BAD_PARAM;
        };
        output[QP_CONTEXT].copy_from_slice(&qp.context);
        0
    }

    pub(super) fn destroy_qp(&mut self, input: &[u8]) -> u8 {
        remove(&mut self.queue_pairs, object_number(input))
    }

    fn has_domain(&self, pd: u32) -> bool {
        pd.checked_sub(1)
            .and_then(|n| self.domains.get(n as usize))
            .copied()
            .unwrap_or(false)
    }
}

fn object_number(input: &[u8]) -> u32 {
    word(input, 8) & 0xff_ffff
}

fn vacant_id<T>(objects: &BTreeMap<u32, T>, limit: u32) -> Option<u32> {
    let id = objects
        .keys()
        .zip(1..)
        .find_map(|(&used, expected)| (used != expected).then_some(expected))
        .unwrap_or(objects.len() as u32 + 1);
    (id <= limit).then_some(id)
}

fn remove<T>(objects: &mut BTreeMap<u32, T>, id: u32) -> u8 {
    if objects.remove(&id).is_some() {
        0
    } else {
        STATUS_BAD_PARAM
    }
}

fn mapped_ring(pas: &[u8], bytes: usize, dma: &DmaMappings) -> bool {
    pas.len() == bytes.div_ceil(PAGE) * 8
        && pas.chunks_exact(8).all(|entry| {
            let address = dword(entry, 0);
            address.is_multiple_of(PAGE as u64)
                && dma.check_read(address, PAGE).is_ok()
                && dma.check_write(address, PAGE).is_ok()
        })
}

fn ring_pages(pas: &[u8]) -> Vec<u64> {
    pas.chunks_exact(8).map(|entry| dword(entry, 0)).collect()
}
