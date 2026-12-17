/* SPDX-License-Identifier: MIT */

use std::sync::{Arc, Mutex};

use crate::fabric::{
    management::{Qm3Subnet, DEFAULT_PKEY},
    Hgx, HgxFabric,
};

use super::*;

const MANAGER_LID: u16 = 0x21;
const GPU_LID: u16 = 0x22;
const GPU_PORT: u8 = 3;
const GPU_GUID: u64 = 0x0200_0000_0000_0200;
const CX7_PORT: u8 = 73;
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

fn qm3_management() -> (ManagementPort, Arc<HgxFabric>) {
    let board = Arc::new(HgxFabric::new(Hgx::B200));
    let mut management = ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(Arc::clone(&board)))),
        index: 0,
    };
    management.host(|port| port.lid = MANAGER_LID);
    // GPU 0 is connected to port 3 on the switch attached to this CX7.
    let mut port_info = [0; 64];
    port_info[16..18].copy_from_slice(&GPU_LID.to_be_bytes());
    port_info[32] = 4; // Active.
    set_smp(&mut management, &[1, GPU_PORT], 0x0015, &port_info);
    let mut lft = [0xff; 64]; // Unassigned LIDs have no route.
    lft[usize::from(MANAGER_LID)] = CX7_PORT;
    lft[usize::from(GPU_LID)] = GPU_PORT;
    set_smp(&mut management, &[1], 0x0019, &lft);
    (management, board)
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
    let (mut management, _) = qm3_management();
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(1);
    let request = class_port_info_query(0x0123_4567_89ab_cdef);
    guest.post_management_send(0, &request, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management).unwrap();

    assert_class_port_info_reply(&guest, 0, &request);
    guest.assert_management_cqes((GPU_LID, QP1), (0, 0), 0);
}

#[test]
fn gsi_send_reports_a_wrong_destination_and_completes_the_next_request() {
    let (mut management, _) = qm3_management();
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(1);
    let posted_buffer = [0xa5; RECEIVE_SIZE];
    guest
        .memory
        .write_all_at(&posted_buffer, RECEIVE_BUFFERS)
        .unwrap();

    // QP0 is the subnet management endpoint. A GSI send requires QP1.
    guest.post_management_send(0, &class_port_info_query(1), (GPU_LID, 0));
    guest.ring_send_doorbell(&mut management).unwrap();

    let error = guest.read::<CQE_SIZE>(CQ_RING);
    assert_eq!(error[55], 4); // Local protection error.
    assert_eq!(word(&error, 56), (u32::from(SEND_OPCODE) << 24) | guest.qp);
    assert_eq!(&error[60..62], &0u16.to_be_bytes());
    assert_eq!(error[63], 0xd0); // Send error opcode and initial owner phase.
    assert_eq!(guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS), posted_buffer);

    guest
        .memory
        .write_all_at(&1u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    let request = class_port_info_query(2);
    guest.post_management_send(SEND_WQE_BLOCKS, &request, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management).unwrap();

    assert_class_port_info_reply(&guest, 0, &request);
    guest.assert_receive_cqe(1, (GPU_LID, QP1), 0, 0);
    guest.assert_send_cqe(0, SEND_WQE_BLOCKS, 1);
}

#[test]
fn gsi_send_keeps_the_last_shared_cq_slot_for_send_completion() {
    let (mut management, _) = qm3_management();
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
    let (mut management, _) = qm3_management();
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

#[test]
fn registration_probe_waits_for_a_posted_gsi_receive() {
    let (mut manager, board) = qm3_management();
    let mut fabric_manager_info = [0; 64];
    fabric_manager_info[7] = 1;
    set_smp(&mut manager, &[1], 0xff8e, &fabric_manager_info);

    let mut partition = [0; MAD_SIZE];
    partition[..4].copy_from_slice(&[1, 0x0f, 1, 2]); // NVLink UnicastRemap SET.
    partition[16..18].copy_from_slice(&0x14u16.to_be_bytes());
    partition[0x26..0x28].copy_from_slice(&DEFAULT_PKEY.to_be_bytes());
    let reply = manager.gsi(GPU_LID, &partition).expect("route to GPU 0");
    assert_eq!(reply[4..6], [0, 0]);

    let gpu = board.gpu(0);
    board.switch(0).set_ready(true);
    gpu.enable_links(1 << 2); // GPU 0's link to switch 0 port 3.
    let uuid = [0x6a; 16];
    assert!(gpu.start_probe(0x1234_0000, uuid, 0));
    let pending = gpu.pending_probe().expect("GPU registration is pending");
    let request_id = u64::from_le_bytes(pending[2..10].try_into().unwrap());

    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    let empty_cq = guest.read::<{ 2 * CQE_SIZE }>(CQ_RING);
    let poll = |guest: &mut ManagementQueue| {
        manager
            .deliver_inband(|lid, packet| Ok(guest.deliver(lid, packet)))
            .unwrap();
    };

    poll(&mut guest);
    assert_eq!(gpu.pending_probe().as_deref(), Some(pending.as_slice()));
    assert_eq!(guest.read::<{ 2 * CQE_SIZE }>(CQ_RING), empty_cq);
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS),
        [0; RECEIVE_SIZE]
    );

    // Leave a second WQE and CQ slot available so a duplicate can be observed.
    guest.post_receives(2);
    poll(&mut guest);
    let received = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS);
    let probe = &received[GRH_SIZE..];
    assert_eq!(probe[..4], [1, 0x0f, 1, 2]);
    assert_eq!(probe[8..16], request_id.to_be_bytes());
    assert_eq!(probe[16..18], 0x12u16.to_be_bytes()); // Probe request.
    assert_eq!(probe[24 + 0x28..24 + 0x38], uuid);
    guest.assert_receive_cqe(0, (GPU_LID, QP1), 0, 0);

    poll(&mut guest);
    assert_eq!(
        guest.read::<CQE_SIZE>(CQ_RING + CQE_SIZE as u64),
        empty_cq[CQE_SIZE..]
    );
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + BUFFER_STRIDE),
        [0; RECEIVE_SIZE]
    );
}
