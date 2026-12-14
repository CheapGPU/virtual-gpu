/* SPDX-License-Identifier: MIT */

use super::*;

const MANAGER_LID: u16 = 0x21;
const GPU_LID: u16 = 0x22;

fn set_smp(manager: &mut ManagementPort, mut packet: [u8; MAD_SIZE]) {
    packet[3] = 2;
    let reply = manager
        .smp(&packet)
        .expect("SMP Set should reach its target");
    assert_eq!(reply[5], 0);
}

fn set_forwarding(manager: &mut ManagementPort, path: &[u8], manager_port: u8, gpu_port: u8) {
    let mut write = request(path, LINEAR_FORWARDING_TABLE, 0);
    write[64..128].fill(NO_ROUTE);
    write[64 + usize::from(MANAGER_LID)] = manager_port;
    write[64 + usize::from(GPU_LID)] = gpu_port;
    set_smp(manager, write);
}

fn gsi_set(attribute: u16) -> [u8; MAD_SIZE] {
    let mut packet = [0; MAD_SIZE];
    packet[..4].copy_from_slice(&[1, NVLINK_MGMT_CLASS, 1, 2]);
    packet[16..18].copy_from_slice(&attribute.to_be_bytes());
    packet
}

fn configure_probe_route(manager: &mut ManagementPort) {
    manager.host(|port| port.lid = MANAGER_LID);
    let mut activate = request(&[1], FABRIC_MANAGER_INFO, 0);
    activate[64 + 7] = 1;
    set_smp(manager, activate);

    // CX7 is attached to switch 0. GPU 0 reaches switch 1 on link 0, port 2.
    let mut port = request(&[1, SWITCH_LINK, 2], PORT_INFO, 0);
    port[64 + 16..64 + 18].copy_from_slice(&GPU_LID.to_be_bytes());
    port[64 + 18..64 + 20].copy_from_slice(&MANAGER_LID.to_be_bytes());
    port[64 + 32] = 4;
    set_smp(manager, port);
    set_forwarding(manager, &[1], CX7_LINK, SWITCH_LINK);
    set_forwarding(manager, &[1, SWITCH_LINK], SWITCH_LINK, 2);

    let mut partition = gsi_set(GPU_UNICAST_REMAP);
    partition[0x26..0x28].copy_from_slice(&DEFAULT_PKEY.to_be_bytes());
    let reply = manager.gsi(GPU_LID, &partition).expect("route to GPU 0");
    assert_eq!(reply[4..6], [0, 0]);
}

fn retries_registration_probe_and_routes_response(layout: Hgx) {
    let board = Arc::new(HgxFabric::new(layout));
    let mut manager = ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(Arc::clone(&board)))),
        index: 0,
    };
    configure_probe_route(&mut manager);

    let gpu = board.gpu(0);
    board.switch(1).set_ready(true);
    gpu.enable_links(1);
    let uuid = [0x6a; 16];
    assert!(gpu.start_probe(0x1234_0000, uuid, 0));
    let pending = gpu.pending_probe().expect("GPU registration is pending");
    let request_id = u64::from_le_bytes(pending[2..10].try_into().unwrap());

    let mut attempts = Vec::new();
    for cx7_ready in [false, true] {
        manager
            .deliver_probe(|lid, packet| {
                attempts.push((lid, *packet));
                Ok(cx7_ready)
            })
            .unwrap();
        assert_eq!(gpu.pending_probe().as_ref(), Some(&pending));
        assert!(gpu.take_probe_response().is_none());
    }
    let [(first_lid, first), (retry_lid, retry)] = attempts.as_slice() else {
        panic!(
            "expected one delivery attempt per call, got {}",
            attempts.len()
        );
    };
    assert_eq!((*first_lid, *retry_lid), (GPU_LID, GPU_LID));
    assert_eq!(first, retry);
    assert_eq!(retry[..4], [1, NVLINK_MGMT_CLASS, 1, 2]);
    assert_eq!(retry[8..16], request_id.to_be_bytes());
    assert_eq!(retry[16..18], GPU_PROBE_REQUEST.to_be_bytes());
    assert_eq!(retry[24 + 0x28..24 + 0x38], uuid);
    manager
        .deliver_probe(|_, _| panic!("CX7 already accepted this probe"))
        .unwrap();

    let gpu_handle = 0x0123_4567_89ab_cdefu64;
    let mut reply = gsi_set(GPU_PROBE_RESPONSE);
    reply[8..16].copy_from_slice(&request_id.to_be_bytes());
    let payload = &mut reply[24..];
    // The manager echoes the GPU GUID and request ID from the received probe.
    payload[0x10..0x20].copy_from_slice(&retry[24 + 0x10..24 + 0x20]);
    payload[0x20..0x28].copy_from_slice(&gpu_handle.to_be_bytes());
    payload[0x44..0x48].copy_from_slice(&3u32.to_be_bytes()); // GPA in 4 GiB units.
    let ack = manager
        .gsi(GPU_LID, &reply)
        .expect("route across NVSwitches");
    assert_eq!(ack[3..6], [0x81, 0, 0]);

    let response = gpu
        .take_probe_response()
        .expect("response at the source GPU");
    assert_eq!(response[2..10], request_id.to_le_bytes());
    assert_eq!(response[10..16], [0, 0, 0, 0, 1, 0]); // Success and probe response type.
    assert_eq!(response[28..36], gpu_handle.to_le_bytes());
    assert_eq!(response[66..74], (3u64 << 32).to_le_bytes());
    assert!(gpu.pending_probe().is_none());
    assert!(gpu.take_probe_response().is_none());
    assert!(board.gpu(1).take_probe_response().is_none());
    manager
        .deliver_probe(|_, _| panic!("GPU registration already completed"))
        .unwrap();
}

#[test]
fn b200_retries_registration_probe_and_routes_response() {
    retries_registration_probe_and_routes_response(Hgx::B200);
}

#[test]
fn b300_retries_registration_probe_and_routes_response() {
    retries_registration_probe_and_routes_response(Hgx::B300);
}
