/* SPDX-License-Identifier: MIT */

use crate::cx7::command::set_bits;

use super::*;

const CREATE_CQ: u16 = 0x400;
const DESTROY_CQ: u16 = 0x401;
const CREATE_XRC_SRQ: u16 = 0x705;
const DESTROY_XRC_SRQ: u16 = 0x706;
const ALLOC_PD: u16 = 0x800;
const DEALLOC_PD: u16 = 0x801;
const ALLOC_XRCD: u16 = 0x80e;
const DEALLOC_XRCD: u16 = 0x80f;
const CREATE_RMP: u16 = 0x90c;
const DESTROY_RMP: u16 = 0x90e;

const CQ_RING: u64 = 0x3000;
const SRQ_RING: u64 = 0x4000;
const RMP_RING: u64 = 0x5000;
const CQ_DOORBELL: u64 = QUEUE_ADDRESS + 0x1800;
const SRQ_DOORBELL: u64 = CQ_DOORBELL + 8;
const RMP_DOORBELL: u64 = SRQ_DOORBELL + 8;

fn ring_payload(ring: u64) -> [u8; 0x108] {
    let mut payload = [0; 0x108];
    // A single page address follows the context in each create command.
    payload[0x100..].copy_from_slice(&(QUEUE_ADDRESS + ring).to_be_bytes());
    payload
}

fn create_object(queue: &mut CommandQueue, opcode: u16, payload: &[u8]) -> u32 {
    let reply = queue.submit(opcode, 0, payload, INLINE_BYTES as u32);
    assert_eq!(reply[0], 0, "create command {opcode:#x}");
    u32::from_be_bytes(reply[8..12].try_into().unwrap())
}

fn release_object(queue: &mut CommandQueue, opcode: u16, id: u32) -> u8 {
    let mut inline_args = [0; 8];
    inline_args[..4].copy_from_slice(&id.to_be_bytes());
    queue.submit_with_inline(opcode, 0, inline_args, &[], INLINE_BYTES as u32)[0]
}

#[test]
fn shared_receive_queues_require_the_matching_destroy_command() {
    let mut queue = CommandQueue::with_memory_size(RMP_RING + 0x1000);
    let (uar, eq) = queue.initialize_with_event_queue(0);
    let pd = create_object(&mut queue, ALLOC_PD, &[]);
    let xrcd = create_object(&mut queue, ALLOC_XRCD, &[]);

    let mut cq_context = ring_payload(CQ_RING);
    set_bits(&mut cq_context, 0x63, 5, 1); // Two CQEs.
    set_bits(&mut cq_context, 0x68, 24, u64::from(uar));
    set_bits(&mut cq_context, 0xa0, 32, u64::from(eq));
    set_bits(&mut cq_context, 0x1c0, 64, CQ_DOORBELL);
    let cq = create_object(&mut queue, CREATE_CQ, &cq_context);

    let mut srq_context = ring_payload(SRQ_RING);
    set_bits(&mut srq_context, 4, 4, 1); // Two receive WQEs.
    set_bits(&mut srq_context, 0x28, 24, u64::from(xrcd));
    set_bits(&mut srq_context, 0x48, 24, u64::from(cq));
    set_bits(&mut srq_context, 0xc8, 24, u64::from(pd));
    set_bits(&mut srq_context, 0x140, 64, SRQ_DOORBELL);
    let srq = create_object(&mut queue, CREATE_XRC_SRQ, &srq_context);

    assert_eq!(release_object(&mut queue, DESTROY_RMP, srq), BAD_PARAMETER);
    assert_eq!(release_object(&mut queue, DESTROY_CQ, cq), BAD_PARAMETER);
    assert_ne!(release_object(&mut queue, DEALLOC_XRCD, xrcd), 0);
    assert_eq!(release_object(&mut queue, DEALLOC_PD, pd), BAD_PARAMETER);

    let mut rmp_context = ring_payload(RMP_RING);
    set_bits(&mut rmp_context, 8, 4, 1); // Ready.
    let work_queue = &mut rmp_context[64..];
    set_bits(work_queue, 0, 4, 1); // Cyclic work queue.
    set_bits(work_queue, 0x48, 24, u64::from(pd));
    set_bits(work_queue, 0x80, 64, RMP_DOORBELL);
    set_bits(work_queue, 0x10c, 4, 4); // 16 bytes per WQE.
    set_bits(work_queue, 0x11b, 5, 1); // Two WQEs.
    let rmp = create_object(&mut queue, CREATE_RMP, &rmp_context);

    assert_eq!(release_object(&mut queue, DESTROY_XRC_SRQ, srq), 0);
    assert_eq!(release_object(&mut queue, DESTROY_CQ, cq), 0);
    assert_eq!(release_object(&mut queue, DEALLOC_XRCD, xrcd), 0);

    // The RMP keeps the shared PD alive after the SRQ, CQ, and XRCD are gone.
    assert_eq!(
        release_object(&mut queue, DESTROY_XRC_SRQ, rmp),
        BAD_PARAMETER
    );
    assert_eq!(release_object(&mut queue, DEALLOC_PD, pd), BAD_PARAMETER);
    assert_eq!(release_object(&mut queue, DESTROY_RMP, rmp), 0);
    assert_eq!(release_object(&mut queue, DEALLOC_PD, pd), 0);
}
