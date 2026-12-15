/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;
use std::fs::File;
use std::io;

use crate::cx7::MSI_X_VECTORS;
use crate::dma::DmaMappings;
use crate::fabric::management::{ManagementPort, MAD_SIZE};

use super::data::{DataLink, LOCAL_PROTECTION_ERROR, LOCAL_QP_ERROR, RETRY_EXCEEDED};
use super::{
    bits, dword, word, CompletionQueue, Events, MemoryKey, QueuePair, Rdma, PAGE, RC_QUEUE,
};

const CQ_DOORBELL: u64 = 0x20;
const BLUEFLAME: u64 = 0x800;
const SEND: u8 = 0x0a;
const SM_QUEUE: u64 = 7;
const GSI_QUEUE: u64 = 8;
const WQEBB: usize = 64;
pub(super) const SEGMENT: usize = 16;
const UD_DATA_OFFSET: usize = 64;
const GRH_SIZE: usize = 40;
const RECEIVE_SIZE: usize = GRH_SIZE + MAD_SIZE;
const CQ_INDEX_MASK: u32 = 0x00ff_ffff;

impl Rdma {
    pub(in crate::cx7) fn receive_gsi(
        &mut self,
        source_lid: u16,
        packet: &[u8; MAD_SIZE],
        dma: &DmaMappings,
        events: &mut Events,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<bool> {
        let Some((&id, qp)) = self
            .queue_pairs
            .iter_mut()
            .find(|(_, qp)| bits(&qp.context, 8, 8) == GSI_QUEUE && qp.state == 3)
        else {
            return Ok(false);
        };
        let recv_cq = self.completion_queues.get_mut(&qp.recv_cq).unwrap();
        if recv_cq.available(dma)? == 0 || !qp.write_packet(dma, &self.memory_keys, packet)? {
            return Ok(false);
        }
        recv_cq.publish(
            dma,
            id,
            qp.recv_consumer,
            0,
            Completion::Receive {
                source_lid,
                source_qpn: 1,
                bytes: RECEIVE_SIZE as u32,
            },
        )?;
        qp.recv_consumer = qp.recv_consumer.wrapping_add(1);
        recv_cq.notify(qp.recv_cq, dma, events, interrupts)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cx7) fn doorbell(
        &mut self,
        offset: u64,
        data: &[u8],
        dma: &DmaMappings,
        events: &mut Events,
        interrupts: &[Option<File>; MSI_X_VECTORS],
        management: &mut ManagementPort,
        mut link: Option<DataLink<'_>>,
    ) -> io::Result<()> {
        let uar = (offset / PAGE as u64) as u32;
        if !events.has_uar(uar) {
            return Ok(());
        }
        let register = offset % PAGE as u64;
        let value = word(data, 4);
        if register == CQ_DOORBELL {
            if let Some(cq) = self.completion_queues.get_mut(&(value & CQ_INDEX_MASK)) {
                cq.armed = Some(word(data, 0) & CQ_INDEX_MASK);
                cq.notify(value & CQ_INDEX_MASK, dma, events, interrupts)?;
            }
            return Ok(());
        }
        if register < BLUEFLAME || !register.is_multiple_of(8) {
            return Ok(());
        }
        let id = value >> 8;
        let Some(qp) = self.queue_pairs.get_mut(&id) else {
            return Ok(());
        };
        let queue = bits(&qp.context, 8, 8);
        log::debug!("CX7 SQ doorbell QPN {id} type {queue} state {}", qp.state);
        if qp.uar != uar || qp.state != 3 || !matches!(queue, SM_QUEUE | GSI_QUEUE | RC_QUEUE) {
            return Ok(());
        }
        let producer = read_word(dma, qp.doorbell + 4)? as u16;
        let pending = usize::from(producer.wrapping_sub(qp.send_consumer));
        if pending > qp.send_size / WQEBB {
            return Err(io::Error::other("CX7 send producer exceeds queue capacity"));
        }
        while qp.send_consumer != producer {
            let index = qp.send_consumer;
            let sq_offset = usize::from(index) * WQEBB;
            let control = qp.read_send_segment(dma, sq_offset)?;
            let opcode = control[3];
            let count = usize::from(control[7] & 0x3f);
            let blocks = (count * SEGMENT).div_ceil(WQEBB);
            if blocks == 0
                || blocks > usize::from(producer.wrapping_sub(index))
                || (word(&control, 0) >> 8) as u16 != index
                || word(&control, 4) >> 8 != id
            {
                return Err(io::Error::other("Invalid CX7 send work request"));
            }
            let send_cq = self.completion_queues.get(&qp.send_cq).unwrap();
            if send_cq.available(dma)? == 0 {
                return Err(io::Error::other("CX7 send completion queue is full"));
            }
            let syndrome = if queue == RC_QUEUE {
                send_cq.check_slot(dma)?;
                match (opcode, link.as_mut()) {
                    (SEND, Some(link)) => {
                        match qp.read_rc(dma, &self.memory_keys, sq_offset, count) {
                            Ok(packet) => link.send(id, qp, &packet)?,
                            Err(error) => {
                                log::debug!("CX7 RC send rejected: {error}");
                                LOCAL_PROTECTION_ERROR
                            }
                        }
                    }
                    (SEND, None) => RETRY_EXCEEDED,
                    _ => LOCAL_QP_ERROR,
                }
            } else {
                let packet = if opcode == SEND {
                    qp.read_packet(dma, &self.memory_keys, sq_offset, count, queue)
                } else {
                    Err(io::Error::other("Unsupported CX7 management opcode"))
                };
                match packet {
                    Ok((packet, lid)) => {
                        let attribute = u16::from_be_bytes([packet[16], packet[17]]);
                        log::debug!(
                        "CX7 management MAD class {:#04x} method {:#04x} attribute {attribute:#06x} modifier {:#010x} hop {}/{} LID {lid:#06x}",
                        packet[1], packet[3], word(&packet, 20), packet[6], packet[7],
                    );
                        let response = match queue {
                            SM_QUEUE => management.smp(&packet),
                            GSI_QUEUE => management.gsi(lid, &packet),
                            _ => unreachable!(),
                        };
                        if let Some(reply) = response {
                            let recv_cq = self.completion_queues.get_mut(&qp.recv_cq).unwrap();
                            let needed = if qp.send_cq == qp.recv_cq { 2 } else { 1 };
                            if recv_cq.available(dma)? >= needed
                                && qp.write_packet(dma, &self.memory_keys, &reply)?
                            {
                                recv_cq.publish(
                                    dma,
                                    id,
                                    qp.recv_consumer,
                                    0,
                                    Completion::Receive {
                                        source_lid: if queue == GSI_QUEUE { lid } else { 0 },
                                        source_qpn: u32::from(queue == GSI_QUEUE),
                                        bytes: RECEIVE_SIZE as u32,
                                    },
                                )?;
                                qp.recv_consumer = qp.recv_consumer.wrapping_add(1);
                            }
                        }
                        0
                    }
                    Err(error) => {
                        log::debug!("CX7 management send rejected: {error}");
                        LOCAL_PROTECTION_ERROR
                    }
                }
            };
            let send_cq = self.completion_queues.get_mut(&qp.send_cq).unwrap();
            if control[11] & 8 != 0 || syndrome != 0 {
                send_cq.publish(
                    dma,
                    id,
                    index,
                    if queue == RC_QUEUE {
                        qp.user_index()
                    } else {
                        0
                    },
                    Completion::Send { opcode, syndrome },
                )?;
            }
            qp.send_consumer = index.wrapping_add(blocks as u16);
            if queue == RC_QUEUE && syndrome == 0 {
                link.as_mut().unwrap().notify_receive(qp)?;
            }
            send_cq.notify(qp.send_cq, dma, events, interrupts)?;
            if qp.recv_cq != qp.send_cq {
                self.completion_queues
                    .get_mut(&qp.recv_cq)
                    .unwrap()
                    .notify(qp.recv_cq, dma, events, interrupts)?;
            }
        }
        Ok(())
    }
}

impl QueuePair {
    pub(super) fn user_index(&self) -> u32 {
        bits(&self.context, 0x88, 24) as u32
    }

    pub(super) fn read_send_segment(
        &self,
        dma: &DmaMappings,
        offset: usize,
    ) -> io::Result<[u8; SEGMENT]> {
        let mut segment = [0; SEGMENT];
        let address = ring_address(
            &self.pages,
            self.page_offset + self.recv_size + offset % self.send_size,
        );
        dma.read_exact(address, &mut segment)?;
        Ok(segment)
    }

    fn read_packet(
        &self,
        dma: &DmaMappings,
        keys: &BTreeMap<u32, MemoryKey>,
        offset: usize,
        segments: usize,
        queue: u64,
    ) -> io::Result<([u8; MAD_SIZE], u16)> {
        // mlx5_av in Linux qp.h. Management sends use a full address vector.
        let address_vector = self.read_send_segment(dma, offset + SEGMENT)?;
        let destination_qpn = word(&address_vector, 8) & CQ_INDEX_MASK;
        if destination_qpn != u32::from(queue == GSI_QUEUE) {
            return Err(io::Error::other(
                "CX7 management packet has the wrong destination QP",
            ));
        }
        let lid = u16::from_be_bytes(address_vector[14..16].try_into().unwrap());
        let mut packet = [0; MAD_SIZE];
        let mut length = 0;
        for position in (UD_DATA_OFFSET..segments * SEGMENT).step_by(SEGMENT) {
            let descriptor = self.read_send_segment(dma, offset + position)?;
            let bytes = word(&descriptor, 0) as usize;
            let data = packet
                .get_mut(length..length + bytes)
                .filter(|data| !data.is_empty())
                .ok_or_else(|| io::Error::other("Invalid CX7 management message length"))?;
            if !self.can_access(keys, word(&descriptor, 4), false) {
                return Err(io::Error::other("Invalid CX7 management send memory key"));
            }
            dma.read_exact(dword(&descriptor, 8), data)?;
            length += bytes;
        }
        if length != packet.len() {
            return Err(io::Error::other("Incomplete CX7 management datagram"));
        }
        Ok((packet, lid))
    }

    fn write_packet(
        &self,
        dma: &DmaMappings,
        keys: &BTreeMap<u32, MemoryKey>,
        reply: &[u8; MAD_SIZE],
    ) -> io::Result<bool> {
        let producer = read_word(dma, self.doorbell)? as u16;
        let pending = usize::from(producer.wrapping_sub(self.recv_consumer));
        if pending == 0 || pending > self.recv_size / self.recv_stride {
            return Ok(false);
        }
        let offset = (usize::from(self.recv_consumer) * self.recv_stride) % self.recv_size;
        let mut descriptor = [0; SEGMENT];
        dma.read_exact(
            ring_address(&self.pages, self.page_offset + offset),
            &mut descriptor,
        )?;
        if word(&descriptor, 0) < RECEIVE_SIZE as u32
            || !self.can_access(keys, word(&descriptor, 4), true)
        {
            return Ok(false);
        }
        let mut data = [0; RECEIVE_SIZE];
        data[GRH_SIZE..].copy_from_slice(reply);
        dma.write_all(dword(&descriptor, 8), &data)?;
        Ok(true)
    }

    fn can_access(&self, keys: &BTreeMap<u32, MemoryKey>, lkey: u32, write: bool) -> bool {
        keys.get(&(lkey >> 8)).is_some_and(|key| {
            key.key == lkey as u8
                && key.pd == self.pd
                && key.translation.is_none()
                && if write { key.write } else { key.read }
        })
    }
}

pub(super) enum Completion {
    Receive {
        source_lid: u16,
        source_qpn: u32,
        bytes: u32,
    },
    Send {
        opcode: u8,
        syndrome: u8,
    },
}

impl CompletionQueue {
    pub(super) fn available(&self, dma: &DmaMappings) -> io::Result<u32> {
        let consumer = read_word(dma, self.doorbell)? & CQ_INDEX_MASK;
        let used = self.producer.wrapping_sub(consumer) & CQ_INDEX_MASK;
        Ok(self.entries.saturating_sub(used))
    }

    fn entry_address(&self) -> u64 {
        let offset = (self.producer % self.entries) as usize * self.stride + self.stride - 64;
        ring_address(&self.pages, offset)
    }

    pub(super) fn check_slot(&self, dma: &DmaMappings) -> io::Result<()> {
        dma.check_write(self.entry_address(), 64)
    }

    pub(super) fn publish(
        &mut self,
        dma: &DmaMappings,
        qpn: u32,
        wqe_index: u16,
        user_index: u32,
        completion: Completion,
    ) -> io::Result<()> {
        let address = self.entry_address();
        let mut cqe = [0; 64];
        cqe[32..36].copy_from_slice(&user_index.to_be_bytes());
        let (opcode, wqe_opcode) = match completion {
            Completion::Receive {
                source_lid,
                source_qpn,
                bytes,
            } => {
                // mlx5_cqe64: SLID, flags_rqpn and byte count.
                cqe[22..24].copy_from_slice(&source_lid.to_be_bytes());
                cqe[24..28].copy_from_slice(&source_qpn.to_be_bytes());
                cqe[44..48].copy_from_slice(&bytes.to_be_bytes());
                (2, 0)
            }
            Completion::Send {
                opcode,
                syndrome: 0,
            } => (0, opcode),
            Completion::Send { opcode, syndrome } => {
                cqe[55] = syndrome;
                (13, opcode)
            }
        };
        let qpn_and_opcode = (u32::from(wqe_opcode) << 24) | qpn;
        cqe[56..60].copy_from_slice(&qpn_and_opcode.to_be_bytes());
        cqe[60..62].copy_from_slice(&wqe_index.to_be_bytes());
        cqe[63] = opcode << 4 | ((self.producer / self.entries) & 1) as u8;
        dma.write_all(address, &cqe[..63])?;
        dma.write_all(address + 63, &cqe[63..])?;
        self.producer = self.producer.wrapping_add(1);
        Ok(())
    }

    pub(super) fn notify(
        &mut self,
        number: u32,
        dma: &DmaMappings,
        events: &mut Events,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        if self
            .armed
            .is_some_and(|consumer| consumer != self.producer & CQ_INDEX_MASK)
        {
            events.cq_completed(self.event_queue, number, dma, interrupts)?;
            self.armed = None;
        }
        Ok(())
    }
}

pub(super) fn ring_address(pages: &[u64], offset: usize) -> u64 {
    pages[offset / PAGE] + (offset % PAGE) as u64
}

pub(super) fn read_word(dma: &DmaMappings, address: u64) -> io::Result<u32> {
    let mut data = [0; 4];
    dma.read_exact(address, &mut data)?;
    Ok(u32::from_be_bytes(data))
}
