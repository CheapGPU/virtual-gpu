/* SPDX-License-Identifier: MIT */

use std::sync::{Arc, Mutex};

use crate::fabric::{management::Qm3Subnet, Hgx, HgxFabric};

use super::*;

const GPU_LID: u16 = 0x22;
const GPU_PORT: u8 = 3;
const GPU_GUID: u64 = 0x0200_0000_0000_0200;
const QP1: u32 = 1;

fn set_smp(management: &mut ManagementPort, path: &[u8], attribute: u16, data: &[u8; 64]) {
    let mut request = [0; MAD_SIZE];
    request[..4].copy_from_slice(&[1, 0x81, 1, 2]); // Directed-route SMP Set.
    request[6..8].copy_from_slice(&[1, path.len() as u8]);
    request[16..18].copy_from_slice(&attribute.to_be_bytes());
    request[64..128].copy_from_slice(data);
    request[129..129 + path.len()].copy_from_slice(path);
    let reply = management
        .smp(&request)
        .expect("SMP Set should reach its target");
    assert_eq!(reply[5], 0);
}

fn qm3_management() -> ManagementPort {
    let board = Arc::new(HgxFabric::new(Hgx::B200));
    let mut management = ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(board))),
        index: 0,
    };
    // GPU 0 is connected to port 3 on the switch attached to this CX7.
    let mut port_info = [0; 64];
    port_info[16..18].copy_from_slice(&GPU_LID.to_be_bytes());
    port_info[32] = 4; // Active.
    set_smp(&mut management, &[1, GPU_PORT], 0x0015, &port_info);
    let mut lft = [0xff; 64]; // Unassigned LIDs have no route.
    lft[usize::from(GPU_LID)] = GPU_PORT;
    set_smp(&mut management, &[1], 0x0019, &lft);
    management
}

fn class_port_info_query(transaction: u64) -> [u8; MAD_SIZE] {
    let mut request = [0; MAD_SIZE];
    request[..4].copy_from_slice(&[1, 0x0f, 1, 1]); // NVLink ClassPortInfo GET.
    request[8..16].copy_from_slice(&transaction.to_be_bytes());
    request[16..18].copy_from_slice(&1u16.to_be_bytes());
    request
}

fn assert_class_port_info_reply(guest: &ManagementQueue, slot: u64, request: &[u8; MAD_SIZE]) {
    let received = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + slot * BUFFER_STRIDE);
    let reply = &received[GRH_SIZE..];
    assert_eq!(reply[..6], [1, 0x0f, 1, 0x81, 0, 0]);
    assert_eq!(reply[8..18], request[8..18]);
    assert_eq!(reply[24..26], [1, 1]); // Base and class versions.
    assert_eq!(dword(reply, 64), GPU_GUID);
}

#[test]
fn gsi_send_queries_qm3_gpu_and_posts_send_and_receive_completions() {
    let mut management = qm3_management();
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(1);
    let request = class_port_info_query(0x0123_4567_89ab_cdef);
    guest.post_management_send(0, &request, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management).unwrap();

    assert_class_port_info_reply(&guest, 0, &request);
    guest.assert_management_cqes((GPU_LID, QP1), (0, 0), 0);
}

#[test]
fn gsi_send_keeps_the_last_shared_cq_slot_for_send_completion() {
    let mut management = qm3_management();
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(3);
    assert!(guest.deliver(GPU_LID, &class_port_info_query(1)));
    guest.assert_receive_cqe(0, (GPU_LID, QP1), 0, 0);
    let unread_cqe = guest.read::<CQE_SIZE>(CQ_RING);
    let unread_packet = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS);
    let posted_buffer = [0xa5; RECEIVE_SIZE];
    guest
        .memory
        .write_all_at(&posted_buffer, RECEIVE_BUFFERS + BUFFER_STRIDE)
        .unwrap();

    let first = class_port_info_query(2);
    guest.post_management_send(0, &first, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management).unwrap();
    assert_eq!(guest.read::<CQE_SIZE>(CQ_RING), unread_cqe);
    assert_eq!(guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS), unread_packet);
    guest.assert_send_cqe(1, 0, 0);
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + BUFFER_STRIDE),
        posted_buffer
    );

    guest
        .memory
        .write_all_at(&2u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    let next = class_port_info_query(3);
    guest.post_management_send(SEND_WQE_BLOCKS, &next, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management).unwrap();
    assert_class_port_info_reply(&guest, 1, &next);
    guest.assert_management_cqes((GPU_LID, QP1), (1, SEND_WQE_BLOCKS), 1);
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + 2 * BUFFER_STRIDE),
        [0; RECEIVE_SIZE]
    );
}

#[test]
fn gsi_send_retries_the_same_work_request_after_the_guest_drains_a_full_cq() {
    let mut management = qm3_management();
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(RECEIVE_ENTRIES as u32);
    for slot in 0..2 {
        assert!(guest.deliver(GPU_LID, &class_port_info_query(slot + 1)));
        guest.assert_receive_cqe(slot, (GPU_LID, QP1), slot as u16, 0);
    }
    let unread_cqes = guest.read::<{ 2 * CQE_SIZE }>(CQ_RING);
    let next_receive = RECEIVE_BUFFERS + 2 * BUFFER_STRIDE;
    let posted_buffer = [0xa5; RECEIVE_SIZE];
    guest
        .memory
        .write_all_at(&posted_buffer, next_receive)
        .unwrap();

    let request = class_port_info_query(3);
    guest.post_management_send(0, &request, (GPU_LID, QP1));
    assert!(guest.ring_send_doorbell(&mut management).is_err());
    assert_eq!(guest.read::<{ 2 * CQE_SIZE }>(CQ_RING), unread_cqes);
    assert_eq!(guest.read::<RECEIVE_SIZE>(next_receive), posted_buffer);

    guest
        .memory
        .write_all_at(&2u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    // Retry the doorbell alone. The original send WQE is still posted.
    guest.ring_send_doorbell(&mut management).unwrap();
    assert_class_port_info_reply(&guest, 2, &request);
    let completions = guest.assert_management_cqes((GPU_LID, QP1), (2, 0), 1);

    // Reclaim space so an unintended replay could publish another reply.
    guest
        .memory
        .write_all_at(&4u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    guest.ring_send_doorbell(&mut management).unwrap();
    assert_eq!(guest.read::<{ 2 * CQE_SIZE }>(CQ_RING), completions);
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + 3 * BUFFER_STRIDE),
        [0; RECEIVE_SIZE]
    );
}
