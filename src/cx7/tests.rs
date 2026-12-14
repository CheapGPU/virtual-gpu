/* SPDX-License-Identifier: MIT */

use std::os::unix::fs::FileExt;

use rustix::fs::{memfd_create, MemfdFlags};

use super::*;

const QUEUE_ADDRESS: u64 = 0x0123_4000_0000;
const LAST_SLOT: u64 = 31;
const INPUT_MAILBOX: u64 = 0x1000;
const OUTPUT_MAILBOX: u64 = 0x1400;
const INLINE_BYTES: usize = 16;
const CAPABILITY_BYTES: usize = 256;
const QUERY_HCA_CAP: u16 = 0x100;
const INIT_HCA: u16 = 0x102;
const TEARDOWN_HCA: u16 = 0x103;
const ENABLE_HCA: u16 = 0x104;
const DISABLE_HCA: u16 = 0x105;
const SET_HCA_CAP: u16 = 0x109;
const BAD_PARAMETER: u8 = 3;
const BAD_STATE: u8 = 4;

struct CommandQueue {
    device: Cx7,
    memory: File,
}

impl CommandQueue {
    fn new() -> Self {
        let memory = File::from(memfd_create("cx7-command-queue", MemfdFlags::CLOEXEC).unwrap());
        memory.set_len(8192).unwrap();
        let mut device = Cx7::default();
        device
            .dma_map(
                DmaMapFlags::READ | DmaMapFlags::WRITE,
                0,
                QUEUE_ADDRESS,
                8192,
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
        // mlx5 command descriptor for a 16-byte inline header and optional mailboxes.
        let mut descriptor = [0; 64];
        descriptor[0] = 7;
        descriptor[4..8].copy_from_slice(&((INLINE_BYTES + payload.len()) as u32).to_be_bytes());
        descriptor[16..18].copy_from_slice(&opcode.to_be_bytes());
        descriptor[22..24].copy_from_slice(&mode.to_be_bytes());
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
