/* SPDX-License-Identifier: MIT */

use crate::fabric::management::{DEFAULT_PKEY, MAD_SIZE};

use super::*;

const MAD_IFC: u16 = 0x50d;
const QUERY_HCA_VPORT_CONTEXT: u16 = 0x762;
const QUERY_HCA_VPORT_PKEY: u16 = 0x765;
const PORT_INFO: u16 = 0x0015;
const PKEY_TABLE: u16 = 0x0016;
const INVALID_SMP_FIELD: u8 = 0x1c;

fn initialized_hca() -> CommandQueue {
    let mut queue = CommandQueue::new();
    assert_eq!(queue.command_status(ENABLE_HCA), 0);
    assert_eq!(queue.command_status(INIT_HCA), 0);
    queue
}

fn submit_local_mad(queue: &mut CommandQueue, mad: &[u8; MAD_SIZE]) -> Vec<u8> {
    let mut inline_args = [0; 8];
    inline_args[3] = 1; // Local port number at input byte 11.
    queue.submit_with_inline(
        MAD_IFC,
        0,
        inline_args,
        mad,
        (INLINE_BYTES + MAD_SIZE) as u32,
    )
}

fn write_smp(queue: &mut CommandQueue, attribute: u16, modifier: u32, data: &[u8; 64]) -> u8 {
    let mut mad = [0; MAD_SIZE];
    mad[..4].copy_from_slice(&[1, 1, 1, 2]); // LID-routed SMP Set.
    mad[16..18].copy_from_slice(&attribute.to_be_bytes());
    mad[20..24].copy_from_slice(&modifier.to_be_bytes());
    mad[64..128].copy_from_slice(data);
    let reply = submit_local_mad(queue, &mad);
    assert_eq!(reply[0], 0);
    let smp_reply = &reply[INLINE_BYTES..];
    assert_eq!(smp_reply[3], 0x81);
    smp_reply[5]
}

fn query_pkey(queue: &mut CommandQueue, index: u16) -> Vec<u8> {
    let mut inline_args = [0; 8];
    inline_args[6..8].copy_from_slice(&index.to_be_bytes());
    queue.submit_with_inline(
        QUERY_HCA_VPORT_PKEY,
        0,
        inline_args,
        &[],
        (INLINE_BYTES + 4) as u32,
    )
}

#[test]
fn mad_ifc_reports_local_performance_class_port_info() {
    let mut queue = initialized_hca();
    let transaction_id = 0x0123_4567_89ab_cdefu64.to_be_bytes();
    let mut mad = [0; MAD_SIZE];
    mad[..4].copy_from_slice(&[1, 4, 1, 1]); // Performance management GET.
    mad[8..16].copy_from_slice(&transaction_id);
    mad[16..18].copy_from_slice(&1u16.to_be_bytes()); // ClassPortInfo attribute.

    let reply = submit_local_mad(&mut queue, &mad);
    assert_eq!(reply[0], 0);
    let response = &reply[INLINE_BYTES..];
    assert_eq!(response[..6], [1, 4, 1, 0x81, 0, 0]); // Successful GET response.
    assert_eq!(response[8..16], transaction_id);
    assert_eq!(response[16..18], mad[16..18]);

    // The performance MAD carries ClassPortInfo data after 64 bytes.
    let info = &response[64..];
    assert_eq!(info[..2], [1, 1]); // Base and class versions.
    assert_eq!(info[2..4], [0; 2]); // Capability mask.
    let capabilities_and_response_time = u32::from_be_bytes(info[4..8].try_into().unwrap());
    assert_eq!(capabilities_and_response_time >> 5, 0); // Second capability mask.
    assert_eq!(info[8..40], [0; 32]); // Redirect address and keys.
}

#[test]
fn vport_context_reports_the_port_configured_through_mad_ifc() {
    let mut queue = initialized_hca();
    let lid = 0x1234u16;
    let sm_lid = 0x2345u16;
    let active = 4;
    let mut port_info = [0; 64];
    port_info[16..18].copy_from_slice(&lid.to_be_bytes());
    port_info[18..20].copy_from_slice(&sm_lid.to_be_bytes());
    port_info[32] = active;
    assert_eq!(write_smp(&mut queue, PORT_INFO, 1, &port_info), 0);

    let reply = queue.submit(QUERY_HCA_VPORT_CONTEXT, 0, &[], (INLINE_BYTES + 512) as u32);
    assert_eq!(reply[0], 0);
    let context = &reply[INLINE_BYTES..];
    assert_eq!(context[0x23] & 0x0f, active);
    assert_eq!(context[0x60..0x62], lid.to_be_bytes());
    assert_eq!(context[0x64..0x66], sm_lid.to_be_bytes());
}

#[test]
fn invalid_pkey_block_and_index_leave_the_installed_keys_readable() {
    let mut queue = initialized_hca();
    // The 128-entry table holds 32 keys per SMP block.
    let first_key = 0x8123u16;
    let last_key = 0x8a65u16;
    let mut block = [0; 64];
    block[..2].copy_from_slice(&first_key.to_be_bytes());
    block[62..64].copy_from_slice(&last_key.to_be_bytes());
    assert_eq!(write_smp(&mut queue, PKEY_TABLE, 3, &block), 0);

    assert_eq!(
        write_smp(&mut queue, PKEY_TABLE, 4, &[0; 64]),
        INVALID_SMP_FIELD
    );
    assert_eq!(query_pkey(&mut queue, 128)[0], BAD_PARAMETER);
    for (index, expected) in [(0, DEFAULT_PKEY), (96, first_key), (127, last_key)] {
        let reply = query_pkey(&mut queue, index);
        assert_eq!(reply[0], 0, "query P_Key index {index}");
        assert_eq!(reply[18..20], expected.to_be_bytes(), "P_Key index {index}");
    }
}
