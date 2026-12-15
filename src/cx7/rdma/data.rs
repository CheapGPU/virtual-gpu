/* SPDX-License-Identifier: MIT */

use std::{collections::BTreeMap, fs::File, io};

use crate::cx7::MSI_X_VECTORS;
use crate::dma::DmaMappings;

use super::transport::{read_word, ring_address, Completion, SEGMENT};
use super::{
    bits, dword, set_bits, word, Events, MemoryKey, QueuePair, Rdma, CREATE_MKEY_BASE, LOG_MAX_MSG,
    RC_QUEUE, STATUS_BAD_PARAM,
};

// QPC and ADS in Linux 7.0 mlx5_ifc.h. This link routes local LIDs and RC QPNs.
const MTU: usize = 0x40;
const REMOTE_QPN: usize = 0xa8;
const PKEY_INDEX: usize = 0xd0;
const GRH: usize = 0xe8;
const REMOTE_LID: usize = 0xf0;
const SEND_PSN: usize = 0x3c8;
const RECEIVE_PSN: usize = 0x4a8;
const PSN_BITS: usize = 24;
const MAX_DATA_BYTES: usize = 1 << LOG_MAX_MSG;

pub(super) const LOCAL_QP_ERROR: u8 = 2;
pub(super) const LOCAL_PROTECTION_ERROR: u8 = 4;
const REMOTE_OPERATION_ERROR: u8 = 0x13;
pub(super) const RETRY_EXCEEDED: u8 = 0x15;
const RNR_RETRY_EXCEEDED: u8 = 0x16;

pub(in crate::cx7) struct DataLink<'a> {
    pub(in crate::cx7) local_lid: u16,
    pub(in crate::cx7) remote_lid: u16,
    pub(in crate::cx7) remote: &'a mut Rdma,
    pub(in crate::cx7) events: &'a mut Events,
    pub(in crate::cx7) dma: &'a DmaMappings,
    pub(in crate::cx7) interrupts: &'a [Option<File>; MSI_X_VECTORS],
}

impl DataLink<'_> {
    pub(super) fn send(
        &mut self,
        source_id: u32,
        source: &mut QueuePair,
        data: &[u8],
    ) -> io::Result<u8> {
        let dest_id = bits(&source.context, REMOTE_QPN, 24) as u32;
        let send_psn = bits(&source.context, SEND_PSN, PSN_BITS);
        let Some(dest) = self.remote.queue_pairs.get_mut(&dest_id).filter(|dest| {
            let context = &dest.context;
            bits(context, 8, 8) == RC_QUEUE
                && matches!(dest.state, 2 | 3)
                && bits(&source.context, REMOTE_LID, 16) == u64::from(self.remote_lid)
                && bits(context, REMOTE_LID, 16) == u64::from(self.local_lid)
                && bits(context, REMOTE_QPN, 24) == u64::from(source_id)
                && bits(context, RECEIVE_PSN, PSN_BITS) == send_psn
        }) else {
            return Ok(RETRY_EXCEEDED);
        };
        let cq = self
            .remote
            .completion_queues
            .get_mut(&dest.recv_cq)
            .unwrap();
        let producer = read_word(self.dma, dest.doorbell)? as u16;
        let pending = usize::from(producer.wrapping_sub(dest.recv_consumer));
        if pending == 0 || cq.available(self.dma)? == 0 {
            return Ok(RNR_RETRY_EXCEEDED);
        }
        if pending > dest.recv_size / dest.recv_stride {
            return Ok(REMOTE_OPERATION_ERROR);
        }
        cq.check_slot(self.dma)?;
        if let Err(error) = dest.write_rc(self.dma, &self.remote.memory_keys, data) {
            log::debug!("CX7 RC receive rejected: {error}");
            return Ok(REMOTE_OPERATION_ERROR);
        }
        let mtu = 128 << bits(&source.context, MTU, 3);
        let next_psn = send_psn + data.len().div_ceil(mtu).max(1) as u64;
        cq.publish(
            self.dma,
            dest_id,
            dest.recv_consumer,
            dest.user_index(),
            Completion::Receive {
                source_lid: self.local_lid,
                source_qpn: source_id,
                bytes: data.len() as u32,
            },
        )?;
        dest.recv_consumer = dest.recv_consumer.wrapping_add(1);
        set_bits(&mut dest.context, RECEIVE_PSN, PSN_BITS, next_psn);
        set_bits(&mut source.context, SEND_PSN, PSN_BITS, next_psn);
        log::debug!(
            "CX7 RC LID {} to {} transferred {} bytes",
            self.local_lid,
            self.remote_lid,
            data.len()
        );
        Ok(0)
    }

    pub(super) fn notify_receive(&mut self, source: &QueuePair) -> io::Result<()> {
        let qpn = bits(&source.context, REMOTE_QPN, 24) as u32;
        let cq = self.remote.queue_pairs[&qpn].recv_cq;
        self.remote.completion_queues.get_mut(&cq).unwrap().notify(
            cq,
            self.dma,
            self.events,
            self.interrupts,
        )
    }
}

impl QueuePair {
    pub(super) fn configure_rc(&mut self, opcode: u16, context: &[u8]) -> Result<(), u8> {
        match opcode {
            0x502 | 0x50e if bits(context, PKEY_INDEX, 16) != 0 => return Err(STATUS_BAD_PARAM),
            0x503 => {
                let mtu = bits(context, MTU, 3);
                let lid = bits(context, REMOTE_LID, 16);
                let qpn = bits(context, REMOTE_QPN, 24);
                if !matches!(mtu, 1..=5) || lid == 0 || qpn == 0 || bits(context, GRH, 1) != 0 {
                    return Err(STATUS_BAD_PARAM);
                }
                set_bits(&mut self.context, MTU, 3, mtu);
                set_bits(&mut self.context, REMOTE_LID, 16, lid);
                set_bits(&mut self.context, REMOTE_QPN, 24, qpn);
                set_bits(
                    &mut self.context,
                    RECEIVE_PSN,
                    PSN_BITS,
                    bits(context, RECEIVE_PSN, PSN_BITS),
                );
            }
            0x504 => set_bits(
                &mut self.context,
                SEND_PSN,
                PSN_BITS,
                bits(context, SEND_PSN, PSN_BITS),
            ),
            _ => {}
        }
        Ok(())
    }

    pub(super) fn read_rc(
        &self,
        dma: &DmaMappings,
        keys: &BTreeMap<u32, MemoryKey>,
        offset: usize,
        segments: usize,
    ) -> io::Result<Vec<u8>> {
        let mut packet = Vec::new();
        for position in (SEGMENT..segments * SEGMENT).step_by(SEGMENT) {
            let sge = self.read_send_segment(dma, offset + position)?;
            let size = word(&sge, 0) as usize;
            if size > MAX_DATA_BYTES - packet.len() {
                return Err(io::Error::other(
                    "CX7 RC send exceeds the maximum message size",
                ));
            }
            if size == 0 {
                continue;
            }
            let spans = self.data_spans(keys, &sge, size, false)?;
            let mut begin = packet.len();
            packet.resize(begin + size, 0);
            for (address, len) in spans {
                dma.read_exact(address, &mut packet[begin..begin + len])?;
                begin += len;
            }
        }
        Ok(packet)
    }

    fn write_rc(
        &self,
        dma: &DmaMappings,
        keys: &BTreeMap<u32, MemoryKey>,
        packet: &[u8],
    ) -> io::Result<()> {
        let mut spans = Vec::new();
        let mut remaining = packet.len();
        let offset = self.page_offset
            + (usize::from(self.recv_consumer) * self.recv_stride) % self.recv_size;
        for position in (0..self.recv_stride).step_by(SEGMENT) {
            if remaining == 0 {
                break;
            }
            let mut sge = [0; SEGMENT];
            dma.read_exact(ring_address(&self.pages, offset + position), &mut sge)?;
            let capacity = word(&sge, 0) as usize;
            if capacity == 0 {
                break; // mlx5 writes a zero-length terminator after the last receive SGE.
            }
            let len = remaining.min(capacity);
            spans.extend(self.data_spans(keys, &sge, len, true)?);
            remaining -= len;
        }
        if remaining != 0 {
            return Err(io::Error::other("CX7 RC receive buffer is too short"));
        }
        // Validate the complete receive before touching payload memory or publishing a CQE.
        for &(address, len) in &spans {
            dma.check_write(address, len)?;
        }
        let mut begin = 0;
        for (address, len) in spans {
            dma.write_all(address, &packet[begin..begin + len])?;
            begin += len;
        }
        Ok(())
    }

    fn data_spans(
        &self,
        keys: &BTreeMap<u32, MemoryKey>,
        sge: &[u8; SEGMENT],
        len: usize,
        write: bool,
    ) -> io::Result<Vec<(u64, usize)>> {
        let lkey = word(sge, 4);
        keys.get(&(lkey >> 8))
            .filter(|key| {
                key.key == lkey as u8
                    && key.pd == self.pd
                    && if write { key.write } else { key.read }
            })
            .and_then(|key| key.translation.as_ref())
            .and_then(|translation| translation.spans(dword(sge, 8), len))
            .ok_or_else(|| io::Error::other("CX7 RC buffer outside its registered memory key"))
    }
}

pub(super) struct Translation {
    start: u64,
    end: u64,
    page_size: u64,
    pages: Vec<u64>,
}

impl Translation {
    pub(super) fn from_mkey(input: &[u8], context: &[u8], dma: &DmaMappings) -> Option<Self> {
        // mlx5_ib uses CREATE_MKEY with a populated MTT when the HCA cannot
        // update page translations via UMR. Each octword holds two entries.
        let page_shift = bits(context, 0x1da, 6) as u32;
        let start = bits(context, 0x80, 64);
        let end = start.checked_add(bits(context, 0xc0, 64))?;
        let pas = input.get(CREATE_MKEY_BASE..)?;
        if bits(input, 0x60, 3) != 0
            || bits(context, 0x20, 24) != 0xff_ffff
            || end == start
            || page_shift < 12
        {
            return None;
        }
        let page_count =
            usize::try_from(((end - 1) >> page_shift) - (start >> page_shift) + 1).ok()?;
        let octwords = page_count.div_ceil(2);
        if pas.len() != octwords.checked_mul(16)?
            || u64::from(word(input, 0x60)) != octwords as u64
            || bits(context, 0x1a0, 32) < octwords as u64
        {
            return None;
        }
        let translation = Self {
            start,
            end,
            page_size: 1 << page_shift,
            pages: pas
                .chunks_exact(8)
                .take(page_count)
                .map(|page| dword(page, 0))
                .collect(),
        };
        if !translation
            .pages
            .iter()
            .all(|page| page.is_multiple_of(translation.page_size))
        {
            return None;
        }
        let length = usize::try_from(end - start).ok()?;
        for (address, len) in translation.spans(start, length)? {
            if bits(context, 0x15, 1) != 0 {
                dma.check_read(address, len).ok()?;
            }
            if bits(context, 0x14, 1) != 0 {
                dma.check_write(address, len).ok()?;
            }
        }
        Some(translation)
    }

    fn spans(&self, address: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        if address < self.start || address.checked_add(len as u64)? > self.end {
            return None;
        }
        let page_mask = self.page_size - 1;
        let first_page = self.start & !page_mask;
        let mut spans = Vec::new();
        let mut address = address;
        let mut remaining = len as u64;
        while remaining != 0 {
            let index = ((address - first_page) / self.page_size) as usize;
            let offset = address & page_mask;
            let count = remaining.min(self.page_size - offset);
            spans.push((self.pages.get(index)?.checked_add(offset)?, count as usize));
            address += count;
            remaining -= count;
        }
        Some(spans)
    }
}
