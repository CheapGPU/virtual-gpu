/* SPDX-License-Identifier: MIT */

use std::io::Read;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;

use rustix::fs::{memfd_create, MemfdFlags};

use super::*;

mod receive_queues;
mod vport;

const QUEUE_ADDRESS: u64 = 0x0123_4000_0000;
const LAST_SLOT: u64 = 31;
const INPUT_MAILBOX: u64 = 0x1000;
const OUTPUT_MAILBOX: u64 = 0x1400;
const EVENT_RING: u64 = 0x2000;
const GUEST_MEMORY_SIZE: u64 = 0x3000;
const INLINE_BYTES: usize = 16;
const CAPABILITY_BYTES: usize = 256;
const EQ_ENTRY_SIZE: usize = 64;
const EQ_VECTOR: u8 = 2;
const COMMAND_EVENT: u8 = 0x0a;
const QUERY_HCA_CAP: u16 = 0x100;
const INIT_HCA: u16 = 0x102;
const TEARDOWN_HCA: u16 = 0x103;
const ENABLE_HCA: u16 = 0x104;
const DISABLE_HCA: u16 = 0x105;
const QUERY_PAGES: u16 = 0x107;
const SET_HCA_CAP: u16 = 0x109;
const CREATE_EQ: u16 = 0x301;
const ALLOC_UAR: u16 = 0x802;
const BAD_PARAMETER: u8 = 3;
const BAD_STATE: u8 = 4;

struct CommandQueue {
    device: Cx7,
    memory: File,
}

impl CommandQueue {
    fn new() -> Self {
        Self::with_memory_size(GUEST_MEMORY_SIZE)
    }

    fn with_memory_size(memory_size: u64) -> Self {
        let memory = File::from(memfd_create("cx7-command-queue", MemfdFlags::CLOEXEC).unwrap());
        memory.set_len(memory_size).unwrap();
        let mut device = Cx7::default();
        device
            .dma_map(
                DmaMapFlags::READ | DmaMapFlags::WRITE,
                0,
                QUEUE_ADDRESS,
                memory_size,
                Some(memory.try_clone().unwrap()),
            )
            .unwrap();
        let mut queue = Self { device, memory };
        queue.program_queue();
        queue
    }

    fn program_queue(&mut self) {
        self.device
            .write(QUEUE_HIGH, &((QUEUE_ADDRESS >> 32) as u32).to_be_bytes())
            .unwrap();
        self.device
            .write(QUEUE_LOW, &(QUEUE_ADDRESS as u32).to_be_bytes())
            .unwrap();
    }

    fn submit(&mut self, opcode: u16, mode: u16, payload: &[u8], reply_len: u32) -> Vec<u8> {
        self.submit_with_inline(opcode, mode, [0; 8], payload, reply_len)
    }

    fn submit_with_inline(
        &mut self,
        opcode: u16,
        mode: u16,
        inline_args: [u8; 8],
        payload: &[u8],
        reply_len: u32,
    ) -> Vec<u8> {
        // mlx5 command descriptor for a 16-byte inline header and optional mailboxes.
        let mut descriptor = [0; 64];
        descriptor[0] = 7;
        descriptor[4..8].copy_from_slice(&((INLINE_BYTES + payload.len()) as u32).to_be_bytes());
        descriptor[16..18].copy_from_slice(&opcode.to_be_bytes());
        descriptor[22..24].copy_from_slice(&mode.to_be_bytes());
        descriptor[24..32].copy_from_slice(&inline_args);
        descriptor[56..60].copy_from_slice(&reply_len.to_be_bytes());
        descriptor[63] = 1; // Transfer ownership to hardware.
        if !payload.is_empty() {
            descriptor[8..16].copy_from_slice(&(QUEUE_ADDRESS + INPUT_MAILBOX).to_be_bytes());
            let mut mailbox = [0; 576];
            mailbox[..payload.len()].copy_from_slice(payload);
            self.memory.write_all_at(&mailbox, INPUT_MAILBOX).unwrap();
        }
        if reply_len as usize > INLINE_BYTES {
            descriptor[48..56].copy_from_slice(&(QUEUE_ADDRESS + OUTPUT_MAILBOX).to_be_bytes());
            self.memory.write_all_at(&[0; 576], OUTPUT_MAILBOX).unwrap();
        }

        let offset = LAST_SLOT * descriptor.len() as u64;
        self.memory.write_all_at(&descriptor, offset).unwrap();
        self.device
            .write(DOORBELL, &(1u32 << LAST_SLOT).to_be_bytes())
            .unwrap();
        self.memory.read_exact_at(&mut descriptor, offset).unwrap();
        assert_eq!(descriptor[63], 0, "delivery status for command {opcode:#x}");
        assert_eq!(descriptor.iter().copied().reduce(|a, b| a ^ b), Some(0xff));

        let mut reply = descriptor[32..48].to_vec();
        if reply_len as usize > INLINE_BYTES {
            let mut mailbox = [0; 576];
            self.memory
                .read_exact_at(&mut mailbox, OUTPUT_MAILBOX)
                .unwrap();
            assert_eq!(mailbox.iter().copied().reduce(|a, b| a ^ b), Some(0xff));
            reply.extend_from_slice(&mailbox[..reply_len as usize - INLINE_BYTES]);
        }
        reply
    }

    fn command_status(&mut self, opcode: u16) -> u8 {
        self.submit(opcode, 0, &[], INLINE_BYTES as u32)[0]
    }

    fn initialize_with_event_queue(&mut self, event_mask: u64) -> (u32, u8) {
        assert_eq!(self.command_status(ENABLE_HCA), 0);
        assert_eq!(self.command_status(INIT_HCA), 0);
        let allocation = self.submit(ALLOC_UAR, 0, &[], INLINE_BYTES as u32);
        assert_eq!(allocation[0], 0);
        let uar = u32::from_be_bytes(allocation[8..12].try_into().unwrap());

        let empty_ring = [0xff; 2 * EQ_ENTRY_SIZE];
        self.memory.write_all_at(&empty_ring, EVENT_RING).unwrap();
        // mlx5_ifc create_eq_in after the inline header: EQ context, event mask and PAS.
        let mut context = [0; 0x108];
        context[0x0c] = 1; // log2 of the two-entry ring size.
        context[0x0d..0x10].copy_from_slice(&uar.to_be_bytes()[1..]);
        context[0x17] = EQ_VECTOR;
        context[0x48..0x50].copy_from_slice(&event_mask.to_be_bytes());
        context[0x100..].copy_from_slice(&(QUEUE_ADDRESS + EVENT_RING).to_be_bytes());
        let reply = self.submit(CREATE_EQ, 0, &context, INLINE_BYTES as u32);
        assert_eq!(reply[0], 0);
        let eq = reply[11];
        assert_ne!(eq, 0);

        // The driver polls the command that creates its own EQ.
        let mut ring = [0; 2 * EQ_ENTRY_SIZE];
        self.memory.read_exact_at(&mut ring, EVENT_RING).unwrap();
        assert_eq!(ring, empty_ring);
        (uar, eq)
    }

    fn query_startup_pages(&mut self) {
        assert_eq!(self.submit(QUERY_PAGES, 1, &[], INLINE_BYTES as u32)[0], 0);
    }

    fn assert_command_event(&self, index: u64, owner: u8) {
        let mut entry = [0; EQ_ENTRY_SIZE];
        self.memory
            .read_exact_at(&mut entry, EVENT_RING + index * EQ_ENTRY_SIZE as u64)
            .unwrap();
        assert_eq!(entry[1], COMMAND_EVENT);
        assert_eq!(&entry[32..36], &(1u32 << LAST_SLOT).to_be_bytes());
        assert_eq!(entry[63], owner);
    }
}

#[test]
fn hca_commands_enforce_initialization_order_and_reset() {
    let mut queue = CommandQueue::new();
    assert_eq!(queue.command_status(INIT_HCA), BAD_STATE);
    assert_eq!(queue.command_status(ENABLE_HCA), 0);
    assert_eq!(queue.command_status(ENABLE_HCA), BAD_STATE);
    assert_eq!(queue.command_status(INIT_HCA), 0);
    assert_eq!(queue.command_status(DISABLE_HCA), BAD_STATE);
    assert_eq!(queue.command_status(TEARDOWN_HCA), 0);
    assert_eq!(queue.command_status(INIT_HCA), 0);

    queue.device.reset();
    let mut queue_registers = [0; 8];
    queue.device.read(QUEUE_HIGH, &mut queue_registers);
    assert_eq!(queue_registers, [0, 0, 0, 0, 0, 0, 0, 0x56]);
    queue.program_queue();
    assert_eq!(queue.command_status(INIT_HCA), BAD_STATE);
    assert_eq!(queue.command_status(ENABLE_HCA), 0);
    assert_eq!(queue.command_status(DISABLE_HCA), 0);
    assert_eq!(queue.command_status(INIT_HCA), BAD_STATE);
}

#[test]
fn hca_capability_mailboxes_report_maximum_and_keep_the_last_valid_setting() {
    let mut queue = CommandQueue::new();
    assert_eq!(queue.command_status(ENABLE_HCA), 0);

    let reply_len = (INLINE_BYTES + CAPABILITY_BYTES) as u32;
    let mut capabilities = [0; CAPABILITY_BYTES];
    // mlx5_ifc cmd_hca_cap: log_max_qp is the low five bits of byte 0x13.
    capabilities[0x13] = 5;
    assert_eq!(queue.submit(SET_HCA_CAP, 0, &capabilities, 16)[0], 0);
    capabilities[0x13] = 9;
    assert_eq!(
        queue.submit(SET_HCA_CAP, 0, &capabilities, 16)[0],
        BAD_PARAMETER
    );

    for (mode, expected) in [(0, 8), (1, 5)] {
        let reply = queue.submit(QUERY_HCA_CAP, mode, &[], reply_len);
        assert_eq!(reply[0], 0);
        assert_eq!(reply[INLINE_BYTES + 0x13] & 0x1f, expected);
    }
}

#[test]
fn command_completion_waits_for_the_guest_to_arm_msix() {
    let mut queue = CommandQueue::new();
    let (uar, eq) = queue.initialize_with_event_queue(1u64 << COMMAND_EVENT);
    let (output, mut input) = UnixStream::pair().unwrap();
    input.set_nonblocking(true).unwrap();
    queue
        .device
        .set_interrupts(
            u32::from(EQ_VECTOR),
            1,
            vec![File::from(OwnedFd::from(output))],
        )
        .unwrap();
    let arm = (u64::from(uar) << 12) + 0x40;
    let eq_number = u32::from(eq) << 24;
    let mut signal = [0; 8];

    queue.query_startup_pages();
    queue.assert_command_event(0, 0);
    assert_eq!(
        input.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    queue.device.write(arm, &eq_number.to_be_bytes()).unwrap();
    input.read_exact(&mut signal).unwrap();
    assert_eq!(u64::from_ne_bytes(signal), 1);

    queue.query_startup_pages();
    queue.assert_command_event(1, 0);
    assert_eq!(
        input.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    queue
        .device
        .write(arm, &(eq_number | 1).to_be_bytes())
        .unwrap();
    input.read_exact(&mut signal).unwrap();
    assert_eq!(u64::from_ne_bytes(signal), 1);
}

#[test]
fn command_event_owner_changes_when_the_ring_wraps() {
    let mut queue = CommandQueue::new();
    let (uar, eq) = queue.initialize_with_event_queue(1u64 << COMMAND_EVENT);
    let update_consumer = (u64::from(uar) << 12) + 0x48;
    let eq_number = u32::from(eq) << 24;

    for phase in 0..=1 {
        queue.query_startup_pages();
        queue.assert_command_event(0, phase);
        queue.query_startup_pages();
        queue.assert_command_event(1, phase);
        let consumed = (u32::from(phase) + 1) * 2;
        queue
            .device
            .write(update_consumer, &(eq_number | consumed).to_be_bytes())
            .unwrap();
    }
    queue.query_startup_pages();
    queue.assert_command_event(0, 0);
    queue.assert_command_event(1, 1);
}
