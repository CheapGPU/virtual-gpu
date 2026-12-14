/* SPDX-License-Identifier: MIT */

use std::sync::{Arc, Mutex};

use crate::fabric::{management::Qm3Subnet, Hgx, HgxFabric};

use super::*;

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

#[test]
fn gsi_send_queries_qm3_gpu_and_posts_send_and_receive_completions() {
    const GPU_LID: u16 = 0x22;
    const GPU_PORT: u8 = 3;
    const GPU_GUID: u64 = 0x0200_0000_0000_0200;
    const QP1: u32 = 1;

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

    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(1);
    let mut request = [0; MAD_SIZE];
    request[..4].copy_from_slice(&[1, 0x0f, 1, 1]); // NVLink ClassPortInfo GET.
    request[8..16].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_be_bytes());
    request[16..18].copy_from_slice(&1u16.to_be_bytes());
    guest.post_management_send(&request, (GPU_LID, QP1));
    guest.ring_send_doorbell(&mut management);

    let received = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS);
    let reply = &received[GRH_SIZE..];
    assert_eq!(reply[..6], [1, 0x0f, 1, 0x81, 0, 0]);
    assert_eq!(reply[8..18], request[8..18]);
    assert_eq!(reply[24..26], [1, 1]); // Base and class versions.
    assert_eq!(dword(reply, 64), GPU_GUID);
    guest.assert_management_cqes((GPU_LID, QP1));
}
