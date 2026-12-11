/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Write};

use crate::dma::DmaMappings;

use super::command::{bits, dword, word, STATUS_BAD_PARAM, STATUS_NO_RESOURCES};
use super::MSI_X_VECTORS;

const PAGE_SIZE: usize = 4096;
const EVENT_SIZE: usize = 64;
const COMMAND_EVENT: u8 = 0x0a;
const EQ_LIMIT: usize = 8;
const UAR_FIRST: u32 = 16;
const UAR_COUNT: usize = 16;
const CI_MASK: u32 = 0x00ff_ffff;

#[derive(Default)]
pub(super) struct Events {
    uars: [bool; UAR_COUNT],
    queues: [Option<EventQueue>; EQ_LIMIT],
}

struct EventQueue {
    pages: Vec<u64>,
    size: u32,
    uar: u32,
    vector: usize,
    command_events: bool,
    armed: bool,
    consumer: u32,
    producer: u32,
}

impl Events {
    pub(super) fn has_uar(&self, id: u32) -> bool {
        id.checked_sub(UAR_FIRST)
            .and_then(|i| self.uars.get(i as usize))
            .copied()
            .unwrap_or(false)
    }

    pub(super) fn has_queue(&self, id: u8) -> bool {
        id.checked_sub(1)
            .and_then(|i| self.queues.get(i as usize))
            .is_some_and(Option::is_some)
    }

    pub(super) fn allocate_uar(&mut self, output: &mut [u8]) -> u8 {
        let Some(index) = self.uars.iter().position(|used| !used) else {
            return STATUS_NO_RESOURCES;
        };
        self.uars[index] = true;
        output[8..12].copy_from_slice(&(UAR_FIRST + index as u32).to_be_bytes());
        0
    }

    pub(super) fn deallocate_uar(&mut self, input: &[u8]) -> u8 {
        let number = word(input, 8) & CI_MASK;
        if self
            .queues
            .iter()
            .flatten()
            .any(|queue| queue.uar == number)
        {
            return STATUS_BAD_PARAM;
        }
        let Some(index) = number.checked_sub(UAR_FIRST) else {
            return STATUS_BAD_PARAM;
        };
        match self.uars.get_mut(index as usize) {
            Some(used) if *used => {
                *used = false;
                0
            }
            _ => STATUS_BAD_PARAM,
        }
    }

    pub(super) fn create(&mut self, input: &[u8], output: &mut [u8], dma: &DmaMappings) -> u8 {
        // create_eq_in and eqc in mlx5_ifc.h. The PAS list follows the fixed
        // command. Each address describes one 4 KiB page of the event ring.
        const PAS: usize = 0x110;
        if input.len() < PAS {
            return STATUS_BAD_PARAM;
        }
        let context = &input[16..];
        let log_size = bits(context, 0x63, 5);
        let uar = bits(context, 0x68, 24) as u32;
        let vector = bits(context, 0xb4, 12) as usize;
        if !(1..=13).contains(&log_size)
            || vector >= MSI_X_VECTORS
            || bits(context, 0x54, 6) != 0
            || bits(context, 0xc3, 5) != 0
            || !self.has_uar(uar)
        {
            return STATUS_BAD_PARAM;
        }
        let size = 1u32 << log_size;
        let page_count = (size as usize * EVENT_SIZE).div_ceil(PAGE_SIZE);
        if input.len() != PAS + page_count * 8 {
            return STATUS_BAD_PARAM;
        }
        let pages = (0..page_count)
            .map(|i| dword(input, PAS + i * 8))
            .collect::<Vec<_>>();
        if pages
            .iter()
            .any(|&p| !p.is_multiple_of(PAGE_SIZE as u64) || dma.check_write(p, PAGE_SIZE).is_err())
        {
            return STATUS_BAD_PARAM;
        }
        let command_events = dword(input, 0x58) & (1 << COMMAND_EVENT) != 0;
        if command_events && self.command_queue().is_some() {
            return STATUS_BAD_PARAM;
        }
        let Some(index) = self.queues.iter().position(Option::is_none) else {
            return STATUS_NO_RESOURCES;
        };
        self.queues[index] = Some(EventQueue {
            pages,
            size,
            uar,
            vector,
            command_events,
            armed: false,
            producer: 0,
            consumer: 0,
        });
        output[11] = index as u8 + 1;
        0
    }

    pub(super) fn destroy(&mut self, input: &[u8]) -> u8 {
        let Some(index) = input[11].checked_sub(1) else {
            return STATUS_BAD_PARAM;
        };
        match self.queues.get_mut(index as usize).and_then(Option::take) {
            Some(_) => 0,
            None => STATUS_BAD_PARAM,
        }
    }

    pub(super) fn doorbell(
        &mut self,
        offset: u64,
        value: u32,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        let uar = (offset / PAGE_SIZE as u64) as u32;
        let register = offset % PAGE_SIZE as u64;
        if !matches!(register, 0x40 | 0x48) {
            return Ok(());
        }
        let number = (value >> 24) as u8;
        let Some(queue) = number
            .checked_sub(1)
            .and_then(|index| self.queues.get_mut(index as usize))
            .and_then(Option::as_mut)
            .filter(|queue| queue.uar == uar)
        else {
            return Ok(());
        };
        let consumed = (value.wrapping_sub(queue.consumer)) & CI_MASK;
        if consumed > queue.producer.wrapping_sub(queue.consumer) {
            return Ok(());
        }
        queue.consumer = queue.consumer.wrapping_add(consumed);
        if register == 0x40 {
            queue.armed = true;
            queue.signal(interrupts)?;
        }
        Ok(())
    }

    pub(super) fn command_queue(&self) -> Option<usize> {
        self.queues
            .iter()
            .position(|queue| queue.as_ref().is_some_and(|queue| queue.command_events))
    }

    pub(super) fn commands_completed(
        &mut self,
        existing_queue: Option<usize>,
        mask: u32,
        dma: &DmaMappings,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        let Some(queue) = existing_queue
            .and_then(|index| self.queues[index].as_mut())
            .filter(|queue| queue.command_events)
        else {
            return Ok(());
        };
        let mut event = [0; EVENT_SIZE];
        event[1] = COMMAND_EVENT;
        event[32..36].copy_from_slice(&mask.to_be_bytes());
        queue.push(event, dma, interrupts)
    }

    pub(super) fn cq_completed(
        &mut self,
        eq: u8,
        cq: u32,
        dma: &DmaMappings,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        let queue = eq
            .checked_sub(1)
            .and_then(|index| self.queues.get_mut(index as usize))
            .and_then(Option::as_mut)
            .ok_or_else(|| io::Error::other("Missing CX7 completion event queue"))?;
        let mut event = [0; EVENT_SIZE];
        event[56..60].copy_from_slice(&cq.to_be_bytes());
        queue.push(event, dma, interrupts)
    }
}

impl EventQueue {
    fn push(
        &mut self,
        mut event: [u8; EVENT_SIZE],
        dma: &DmaMappings,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        if self.producer.wrapping_sub(self.consumer) >= self.size {
            return Err(io::Error::other("CX7 event queue is full"));
        }
        let offset = (self.producer % self.size) as usize * EVENT_SIZE;
        let address = self.pages[offset / PAGE_SIZE] + (offset % PAGE_SIZE) as u64;
        event[63] = ((self.producer / self.size) & 1) as u8;
        dma.write_all(address, &event[..63])?;
        dma.write_all(address + 63, &event[63..])?;
        self.producer = self.producer.wrapping_add(1);
        self.signal(interrupts)
    }

    fn signal(&mut self, interrupts: &[Option<File>; MSI_X_VECTORS]) -> io::Result<()> {
        if self.armed && self.consumer != self.producer {
            if let Some(mut fd) = interrupts[self.vector].as_ref() {
                fd.write_all(&1u64.to_ne_bytes())?;
                self.armed = false;
            }
        }
        Ok(())
    }
}
