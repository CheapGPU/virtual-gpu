/* SPDX-License-Identifier: MIT */

use super::*;

const SWITCH_PATH: [u8; 2] = [1, SWITCH_LINK];
const ACCESS_PORT: u32 = 2;
const ADMIN_ENABLED: u8 = 1;
const ADMIN_DISABLED: u8 = 2;
const PORT_DOWN: u8 = 1;
const PORT_INIT: u8 = 2;
const PORT_STATE_CHANGE: u8 = 1 << 2;

fn management_port() -> ManagementPort {
    let board = Arc::new(HgxFabric::new(Hgx::B200));
    ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(board))),
        index: 0,
    }
}

fn read(port: &mut ManagementPort, attribute: u16, modifier: u32) -> [u8; MAD_SIZE] {
    let reply = port
        .smp(&request(&SWITCH_PATH, attribute, modifier))
        .expect("SMP Get should reach the second QM3 switch");
    assert_eq!(reply[5], 0);
    reply
}

fn set_admin_state(port: &mut ManagementPort, admin_state: u8) -> u8 {
    let mut write = request(&SWITCH_PATH, MLNX_EXTENDED_PORT_INFO, ACCESS_PORT);
    write[3] = 2;
    write[64 + 3] = 1 << 1; // Update AdminState.
    write[64 + 17] = admin_state << 1;
    port.smp(&write)
        .expect("SMP Set should reach the second QM3 switch")[5]
}

fn assert_port_state(port: &mut ManagementPort, number: u32, admin: u8, state: u8) {
    let extended = read(port, MLNX_EXTENDED_PORT_INFO, number);
    assert_eq!((extended[64 + 17] >> 1) & 7, admin, "port {number}");
    let info = read(port, PORT_INFO, number);
    assert_eq!(info[64 + 32] & 0xf, state, "port {number}");
}

fn state_changed(port: &mut ManagementPort) -> bool {
    read(port, SWITCH_INFO, 0)[64 + 11] & PORT_STATE_CHANGE != 0
}

#[test]
fn administrative_port_changes_are_reported_until_acknowledged() {
    let mut port = management_port();
    assert_port_state(&mut port, ACCESS_PORT, ADMIN_ENABLED, PORT_INIT);
    assert!(!state_changed(&mut port));

    assert_eq!(set_admin_state(&mut port, ADMIN_DISABLED), 0);
    assert_port_state(&mut port, ACCESS_PORT, ADMIN_DISABLED, PORT_DOWN);
    assert_port_state(&mut port, ACCESS_PORT + 1, ADMIN_ENABLED, PORT_INIT);
    assert!(state_changed(&mut port));

    let mut switch_info = request(&SWITCH_PATH, SWITCH_INFO, 0);
    switch_info[3] = 2;
    let reply = port
        .smp(&switch_info)
        .expect("SwitchInfo Set should succeed");
    assert_eq!(reply[5], 0);
    assert!(state_changed(&mut port));

    switch_info[64 + 11] = PORT_STATE_CHANGE; // Acknowledge the notification.
    let reply = port
        .smp(&switch_info)
        .expect("SwitchInfo Set should succeed");
    assert_eq!(reply[5], 0);
    assert!(!state_changed(&mut port));

    assert_eq!(set_admin_state(&mut port, ADMIN_DISABLED), 0);
    assert_port_state(&mut port, ACCESS_PORT, ADMIN_DISABLED, PORT_DOWN);
    assert!(!state_changed(&mut port));
    assert_eq!(set_admin_state(&mut port, ADMIN_ENABLED), 0);
    assert_port_state(&mut port, ACCESS_PORT, ADMIN_ENABLED, PORT_INIT);
    assert!(state_changed(&mut port));
}

#[test]
fn invalid_administrative_state_changes_neither_the_port_nor_the_notification() {
    let mut port = management_port();
    let reserved_admin_state = 4;
    assert_eq!(
        set_admin_state(&mut port, reserved_admin_state),
        INVALID_FIELD
    );
    assert_port_state(&mut port, ACCESS_PORT, ADMIN_ENABLED, PORT_INIT);
    assert!(!state_changed(&mut port));
}
