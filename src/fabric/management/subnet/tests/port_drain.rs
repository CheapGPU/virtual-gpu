/* SPDX-License-Identifier: MIT */

use super::*;

const SWITCH_PATH: [u8; 2] = [1, SWITCH_LINK];

fn management_port() -> ManagementPort {
    let board = Arc::new(HgxFabric::new(Hgx::B200));
    ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(board))),
        index: 0,
    }
}

fn drain_state(port: &mut ManagementPort) -> [u8; ATTRIBUTE_SIZE] {
    let reply = port
        .smp(&request(&SWITCH_PATH, CONTAIN_AND_DRAIN_STATE, 0))
        .expect("SMP should reach the second QM3 switch");
    assert_eq!(reply[5], 0);
    reply[64..128].try_into().unwrap()
}

fn set_drain_actions(port: &mut ManagementPort, actions: &[u8; ATTRIBUTE_SIZE]) -> u8 {
    let mut write = request(&SWITCH_PATH, CONTAIN_AND_DRAIN_STATE, 0);
    write[3] = 2;
    write[64..128].copy_from_slice(actions);
    port.smp(&write)
        .expect("SMP should reach the second QM3 switch")[5]
}

#[test]
fn drain_actions_are_independent_by_port_and_direction() {
    let mut port = management_port();
    let mut actions = [0; ATTRIBUTE_SIZE];
    // Byte 1 packs port 2 in its high nibble and port 3 in its low nibble.
    // Each nibble places ingress below egress. Zero leaves a direction unchanged.
    assert_eq!(drain_state(&mut port)[1], 0xaa);
    actions[1] = 0x04; // Drain port 3 egress.
    assert_eq!(set_drain_actions(&mut port, &actions), 0);
    assert_eq!(drain_state(&mut port)[1], 0xa6);

    for (action, expected) in [
        (0x10, 0x96), // Drain port 2 ingress.
        (0x40, 0x56), // Drain port 2 egress.
        (0x20, 0x66), // Restore port 2 ingress.
        (0x80, 0xa6), // Restore port 2 egress.
    ] {
        actions[1] = action;
        assert_eq!(set_drain_actions(&mut port, &actions), 0);
        assert_eq!(drain_state(&mut port)[1], expected, "action {action:#04x}");
    }
}

#[test]
fn invalid_drain_writes_preserve_all_port_directions() {
    let mut port = management_port();
    let mut actions = [0; ATTRIBUTE_SIZE];
    actions[1] = 0x10; // Drain port 2 ingress.
    actions[37] = 0x10; // Drain port 74 ingress, the last valid port.
    assert_eq!(set_drain_actions(&mut port, &actions), 0);
    let installed = drain_state(&mut port);
    assert_eq!(installed[1], 0x9a);
    assert_eq!(installed[37], 0x90);

    actions[1] = 0x2c; // Restore port 2 ingress and send the reserved action to port 3 egress.
    actions[37] = 0;
    assert_eq!(set_drain_actions(&mut port, &actions), INVALID_FIELD);
    assert_eq!(drain_state(&mut port), installed);

    actions[1] = 0x20; // Restore port 2 ingress.
    actions[37] = 0x01; // Request a drain on nonexistent port 75.
    assert_eq!(set_drain_actions(&mut port, &actions), INVALID_FIELD);
    assert_eq!(drain_state(&mut port), installed);
}
