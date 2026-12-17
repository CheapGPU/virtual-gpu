/* SPDX-License-Identifier: MIT */

use super::*;

const MANAGER_LID: u16 = 0x21;
const GPU_LID: u16 = 0x22;
const GPU_PATH: [u8; 3] = [1, SWITCH_LINK, 2];

fn set_smp(manager: &mut ManagementPort, mut packet: [u8; MAD_SIZE]) {
    packet[3] = 2;
    let reply = manager
        .smp(&packet)
        .expect("SMP Set should reach its target");
    assert_eq!(reply[5], 0);
}

fn set_forwarding(manager: &mut ManagementPort, path: &[u8], block: u32, entries: &[(u16, u8)]) {
    let mut write = request(path, LINEAR_FORWARDING_TABLE, block);
    let table = &mut write[64..128];
    table.fill(NO_ROUTE);
    for &(lid, port) in entries {
        assert_eq!(usize::from(lid) / ATTRIBUTE_SIZE, block as usize);
        table[usize::from(lid) % ATTRIBUTE_SIZE] = port;
    }
    set_smp(manager, write);
}

fn gsi_set(attribute: u16) -> [u8; MAD_SIZE] {
    let mut packet = [0; MAD_SIZE];
    packet[..4].copy_from_slice(&[1, NVLINK_MGMT_CLASS, 1, 2]);
    packet[16..18].copy_from_slice(&attribute.to_be_bytes());
    packet
}

fn probe_fabric(layout: Hgx) -> (Arc<HgxFabric>, ManagementPort) {
    let board = Arc::new(HgxFabric::new(layout));
    let mut manager = ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(Arc::clone(&board)))),
        index: 0,
    };
    manager.host(|port| port.lid = MANAGER_LID);
    let mut activate = request(&[1], FABRIC_MANAGER_INFO, 0);
    activate[64 + 7] = 1;
    set_smp(&mut manager, activate);

    // CX7 is attached to switch 0. GPU 0 reaches switch 1 on link 0, port 2.
    let mut port = request(&GPU_PATH, PORT_INFO, 0);
    port[64 + 16..64 + 18].copy_from_slice(&GPU_LID.to_be_bytes());
    port[64 + 18..64 + 20].copy_from_slice(&MANAGER_LID.to_be_bytes());
    port[64 + 32] = 4;
    set_smp(&mut manager, port);
    set_forwarding(
        &mut manager,
        &[1],
        0,
        &[(MANAGER_LID, CX7_LINK), (GPU_LID, SWITCH_LINK)],
    );
    set_forwarding(
        &mut manager,
        &[1, SWITCH_LINK],
        0,
        &[(MANAGER_LID, SWITCH_LINK), (GPU_LID, 2)],
    );

    let mut partition = gsi_set(GPU_UNICAST_REMAP);
    partition[0x26..0x28].copy_from_slice(&DEFAULT_PKEY.to_be_bytes());
    let reply = manager.gsi(GPU_LID, &partition).expect("route to GPU 0");
    assert_eq!(reply[4..6], [0, 0]);
    board.switch(1).set_ready(true);
    board.gpu(0).enable_links(1);
    (board, manager)
}

fn probe_reply(probe: &[u8; MAD_SIZE]) -> [u8; MAD_SIZE] {
    let mut reply = gsi_set(GPU_PROBE_RESPONSE);
    reply[8..16].copy_from_slice(&probe[8..16]);
    // The manager echoes the GPU GUID and request ID from the received probe.
    reply[24 + 0x10..24 + 0x20].copy_from_slice(&probe[24 + 0x10..24 + 0x20]);
    reply
}

fn retries_registration_probe_and_routes_response(layout: Hgx) {
    let (board, mut manager) = probe_fabric(layout);
    let gpu = board.gpu(0);
    let uuid = [0x6a; 16];
    assert!(gpu.start_probe(0x1234_0000, uuid, 0));
    let pending = gpu.pending_probe().expect("GPU registration is pending");
    let request_id = u64::from_le_bytes(pending[2..10].try_into().unwrap());

    let mut attempts = Vec::new();
    for cx7_ready in [false, true] {
        manager
            .deliver_inband(|lid, packet| {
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
        .deliver_inband(|_, _| panic!("CX7 already accepted this probe"))
        .unwrap();

    let gpu_handle = 0x0123_4567_89ab_cdefu64;
    let mut reply = probe_reply(retry);
    let payload = &mut reply[24..];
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
        .deliver_inband(|_, _| panic!("GPU registration already completed"))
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

#[test]
fn registration_response_reaches_the_gpu_at_its_assigned_anycast_lid() {
    const ALID: u16 = 0x823;
    const UNASSIGNED_ALID: u16 = 0x824;
    const CLID: u16 = 0x1051;
    const LFT_BLOCK: u32 = ALID as u32 / ATTRIBUTE_SIZE as u32;

    for layout in [Hgx::B200, Hgx::B300] {
        let (board, mut manager) = probe_fabric(layout);
        // Both LFT entries lead to GPU 0. Only the registered ALID is usable there.
        set_forwarding(
            &mut manager,
            &[1],
            LFT_BLOCK,
            &[(ALID, SWITCH_LINK), (UNASSIGNED_ALID, SWITCH_LINK)],
        );
        set_forwarding(
            &mut manager,
            &[1, SWITCH_LINK],
            LFT_BLOCK,
            &[(ALID, 2), (UNASSIGNED_ALID, 2)],
        );
        let mut node = request(&GPU_PATH, EXTENDED_NODE_INFO, 0);
        node[64 + 13] = 1; // One active AnycastLID entry.
        set_smp(&mut manager, node);
        let mut anycast = request(&GPU_PATH, ANYCAST_LID_INFO, 0);
        anycast[64..68].copy_from_slice(&u32::from(ALID).to_be_bytes());
        set_smp(&mut manager, anycast);

        let mut remap = gsi_set(GPU_UNICAST_REMAP);
        remap[0x24] = 1; // One unicast remap entry.
        remap[0x26..0x28].copy_from_slice(&DEFAULT_PKEY.to_be_bytes());
        remap[0x28..0x2a].copy_from_slice(&CLID.to_be_bytes());
        remap[0x2c..0x2e].copy_from_slice(&ALID.to_be_bytes());
        let ack = manager.gsi(GPU_LID, &remap).expect("route to GPU 0");
        assert_eq!(ack[4..6], [0, 0]);

        let gpu = board.gpu(0);
        assert!(gpu.start_probe(0x1234_0000, [0x6a; 16], 0));
        let pending = gpu.pending_probe().expect("GPU registration is pending");
        let mut probe = None;
        manager
            .deliver_inband(|lid, packet| {
                assert_eq!(lid, GPU_LID);
                probe = Some(*packet);
                Ok(true)
            })
            .unwrap();
        let response = probe_reply(&probe.expect("CX7 accepted the GPU probe"));

        assert!(manager.gsi(UNASSIGNED_ALID, &response).is_none());
        assert_eq!(gpu.pending_probe().as_ref(), Some(&pending));
        assert!(gpu.take_probe_response().is_none());
        assert!(gpu.nvle_lids().is_none());

        let ack = manager
            .gsi(ALID, &response)
            .expect("route to the assigned ALID");
        assert_eq!(ack[3..6], [0x81, 0, 0]);
        let inband = gpu.take_probe_response().expect("response at GPU 0");
        assert_eq!(inband[2..10], pending[2..10]);
        assert_eq!(inband[28 + 87..28 + 91], u32::from(CLID).to_le_bytes());
        assert_eq!(gpu.nvle_lids(), Some((u32::from(CLID), ALID)));
        assert!(gpu.pending_probe().is_none());
        assert!(board.gpu(1).nvle_lids().is_none());
    }
}

#[test]
fn managed_multicast_relays_the_fabric_managers_matching_response() {
    const SETUP: u16 = 0x15;
    const RESPONSE: u16 = 0x16;
    const REQUEST_ID: u64 = 0x1234_4321;
    const GPU_HANDLE: u64 = 0x1122_3344;
    const TEAM_HANDLE: u64 = 0x4455_6677;
    const STATUS: u32 = 0x57;

    let (board, mut manager) = probe_fabric(Hgx::Gr100);
    let mut node = request(&GPU_PATH, EXTENDED_NODE_INFO, 0);
    node[64 + 13] = 1;
    set_smp(&mut manager, node);
    let mut anycast = request(&GPU_PATH, ANYCAST_LID_INFO, 0);
    anycast[64..68].copy_from_slice(&u32::from(GPU_LID).to_be_bytes());
    set_smp(&mut manager, anycast);
    let mut remap = gsi_set(GPU_UNICAST_REMAP);
    remap[0x24] = 1;
    remap[0x26..0x28].copy_from_slice(&DEFAULT_PKEY.to_be_bytes());
    remap[0x28..0x2a].copy_from_slice(&0x23u16.to_be_bytes());
    remap[0x2c..0x2e].copy_from_slice(&GPU_LID.to_be_bytes());
    assert_eq!(manager.gsi(GPU_LID, &remap).unwrap()[5], 0);
    let gpu = board.gpu(0);
    let framebuffer =
        rustix::fs::memfd_create("qm3-multicast-test", rustix::fs::MemfdFlags::CLOEXEC)
            .map(std::fs::File::from)
            .unwrap();
    framebuffer.set_len(4096).unwrap();
    gpu.attach_framebuffer(Arc::new(framebuffer));
    assert!(gpu.start_probe(0x100, [0; 16], 0));
    let mut reply = [0; MAD_SIZE];
    manager
        .deliver_inband(|_, probe| {
            reply = probe_reply(probe);
            Ok(true)
        })
        .unwrap();
    reply[0x38..0x40].copy_from_slice(&GPU_HANDLE.to_be_bytes());
    reply[0x64..0x68].copy_from_slice(&1u32.to_be_bytes());
    assert_eq!(manager.gsi(GPU_LID, &reply).unwrap()[5], 0);
    assert!(gpu.take_probe_response().is_some());

    let mut setup = [0; 28 + 40];
    setup[..2].copy_from_slice(&0xadbcu16.to_le_bytes());
    setup[2..10].copy_from_slice(&REQUEST_ID.to_le_bytes());
    setup[14..16].copy_from_slice(&5u16.to_le_bytes());
    setup[16..20].copy_from_slice(&40u32.to_le_bytes());
    setup[28..36].copy_from_slice(&4096u64.to_le_bytes());
    setup[48..50].copy_from_slice(&1u16.to_le_bytes());
    setup[50..52].copy_from_slice(&1u16.to_le_bytes());
    setup[52..60].copy_from_slice(&GPU_HANDLE.to_le_bytes());
    setup[60..68].copy_from_slice(&REQUEST_ID.to_le_bytes());
    gpu.publish_multicast_send(gpu.prepare_multicast_send(&setup).unwrap());

    let mut reply = gsi_set(RESPONSE);
    reply[0x20..0x24].copy_from_slice(&STATUS.to_be_bytes());
    reply[0x24..0x2c].copy_from_slice(&REQUEST_ID.to_be_bytes());
    reply[0x2c..0x34].copy_from_slice(&TEAM_HANDLE.to_be_bytes());
    assert_ne!(manager.gsi(GPU_LID, &reply).unwrap()[5], 0);
    manager
        .deliver_inband(|lid, mad| {
            assert_eq!(lid, GPU_LID);
            assert_eq!(half(mad, 16), SETUP);
            assert_eq!(mad[0x24..0x2c], REQUEST_ID.to_be_bytes());
            assert_eq!(mad[0x3c..0x44], GPU_HANDLE.to_be_bytes());
            assert_eq!(mad[0x44..0x4c], REQUEST_ID.to_be_bytes());
            Ok(true)
        })
        .unwrap();
    assert_eq!(manager.gsi(GPU_LID, &reply).unwrap()[5], 0);
    let response = gpu.take_inband_response().unwrap();
    assert_eq!(response[2..10], REQUEST_ID.to_le_bytes());
    assert_eq!(response[10..14], STATUS.to_le_bytes());
    assert_eq!(response[28..36], TEAM_HANDLE.to_le_bytes());
    assert_ne!(manager.gsi(GPU_LID, &reply).unwrap()[5], 0);
    assert!(gpu.take_inband_response().is_none());
}

#[test]
fn queries_the_reduction_class_port_at_the_switch_management_lid() {
    const SWITCH_LID: u16 = 0x23;
    let (_, mut manager) = probe_fabric(Hgx::Gr100);
    let mut port = request(&[1, SWITCH_LINK], PORT_INFO, 0);
    port[64 + 16..64 + 18].copy_from_slice(&SWITCH_LID.to_be_bytes());
    set_smp(&mut manager, port);
    set_forwarding(
        &mut manager,
        &[1],
        0,
        &[
            (MANAGER_LID, CX7_LINK),
            (GPU_LID, SWITCH_LINK),
            (SWITCH_LID, SWITCH_LINK),
        ],
    );

    let mut query = [0; MAD_SIZE];
    query[..4].copy_from_slice(&[1, NVLINK_REDUCTION_MGMT_CLASS, 1, 1]);
    query[8..16].copy_from_slice(&0x1234u64.to_be_bytes());
    query[16..18].copy_from_slice(&CLASS_PORT_INFO.to_be_bytes());
    let reply = manager.gsi(SWITCH_LID, &query).unwrap();
    assert_eq!(reply[3..6], [0x81, 0, 0]);
    assert_eq!(reply[8..18], query[8..18]);
    assert_eq!(reply[32..36], [1, 1, 4, 0]);
    assert!(manager.gsi(GPU_LID, &query).is_none());
}
