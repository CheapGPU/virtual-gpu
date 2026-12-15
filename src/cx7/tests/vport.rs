/* SPDX-License-Identifier: MIT */

use crate::fabric::management::{DEFAULT_PKEY, MAD_SIZE};

use super::*;

const MAD_IFC: u16 = 0x50d;
const ACCESS_REG: u16 = 0x805;
const QUERY_HCA_VPORT_CONTEXT: u16 = 0x762;
const QUERY_HCA_VPORT_PKEY: u16 = 0x765;
const PMTU: u16 = 0x5003;
const PTYS: u16 = 0x5004;
const PVLC: u16 = 0x500f;
const PORT_INFO: u16 = 0x0015;
const PKEY_TABLE: u16 = 0x0016;
const INVALID_SMP_FIELD: u8 = 0x1c;
const MODIFY_HCA_VPORT_CONTEXT: u16 = 0x763;
const QUERY_HCA_VPORT_GID: u16 = 0x764;
const VPORT_CONTEXT_BYTES: usize = 512;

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

    let context = query_vport_context(&mut queue);
    assert_eq!(context[0x23] & 0x0f, active);
    assert_eq!(context[0x60..0x62], lid.to_be_bytes());
    assert_eq!(context[0x64..0x66], sm_lid.to_be_bytes());

    let configured_pkey = 0x8123u16.to_be_bytes();
    let mut block = [0; 64];
    block[..2].copy_from_slice(&configured_pkey);
    assert_eq!(write_smp(&mut queue, PKEY_TABLE, 0, &block), 0);
    let key = query_pkey(&mut queue, 0);
    assert_eq!(key[0], 0);
    assert_eq!(key[18..20], configured_pkey);

    queue.device.reset();
    queue.program_queue();
    assert_eq!(queue.command_status(ENABLE_HCA), 0);
    assert_eq!(queue.command_status(INIT_HCA), 0);

    let context = query_vport_context(&mut queue);
    assert_eq!(context[0x23] & 0x0f, 2, "port state after reset (Init)");
    assert_eq!(context[0x60..0x62], [0; 2], "LID after reset");
    assert_eq!(context[0x64..0x66], [0; 2], "SM LID after reset");
    let key = query_pkey(&mut queue, 0);
    assert_eq!(key[0], 0);
    assert_eq!(key[18..20], DEFAULT_PKEY.to_be_bytes());
}

fn query_vport_context(queue: &mut CommandQueue) -> [u8; VPORT_CONTEXT_BYTES] {
    let reply = queue.submit(
        QUERY_HCA_VPORT_CONTEXT,
        0,
        &[],
        (INLINE_BYTES + VPORT_CONTEXT_BYTES) as u32,
    );
    assert_eq!(reply[0], 0);
    reply[INLINE_BYTES..].try_into().unwrap()
}

fn modify_cap_mask(queue: &mut CommandQueue, caps: u32, selected: u32) -> u8 {
    let mut context = [0; VPORT_CONTEXT_BYTES];
    context[0x40..0x44].copy_from_slice(&caps.to_be_bytes());
    context[0x44..0x48].copy_from_slice(&selected.to_be_bytes());
    queue.submit(MODIFY_HCA_VPORT_CONTEXT, 0, &context, INLINE_BYTES as u32)[0]
}

#[test]
fn vport_sm_capability_changes_only_on_supported_updates() {
    const IS_SM: u32 = 1 << 1;
    const NOTICE_SUPPORT: u32 = 1 << 2;

    let mut queue = initialized_hca();
    let initial = query_vport_context(&mut queue);
    assert_eq!(initial[0x40..0x44], [0; 4]);
    assert_eq!(initial[0x44..0x48], IS_SM.to_be_bytes());

    assert_eq!(modify_cap_mask(&mut queue, IS_SM, IS_SM), 0);
    let enabled = query_vport_context(&mut queue);
    assert_eq!(enabled[0x40..0x44], IS_SM.to_be_bytes());

    // Reject the whole update when it asks to clear SM and change an unsupported bit.
    assert_eq!(
        modify_cap_mask(&mut queue, NOTICE_SUPPORT, IS_SM | NOTICE_SUPPORT),
        BAD_PARAMETER
    );
    let after_rejection = query_vport_context(&mut queue);
    assert_eq!(after_rejection[0x40..0x44], IS_SM.to_be_bytes());

    assert_eq!(modify_cap_mask(&mut queue, 0, IS_SM), 0);
    let cleared = query_vport_context(&mut queue);
    assert_eq!(cleared[0x40..0x44], [0; 4]);
}

#[test]
fn vport_gid_table_exposes_the_link_local_gid_and_checks_indices() {
    let mut queue = initialized_hca();
    let context = query_vport_context(&mut queue);
    let mut query_gid = |index: u16| {
        let mut inline_args = [0; 8];
        inline_args[6..8].copy_from_slice(&index.to_be_bytes());
        queue.submit_with_inline(
            QUERY_HCA_VPORT_GID,
            0,
            inline_args,
            &[],
            (INLINE_BYTES + 16) as u32,
        )
    };

    let gid = query_gid(0);
    assert_eq!(gid[0], 0);
    assert_eq!(gid[16..24], 0xfe80_0000_0000_0000u64.to_be_bytes());
    assert_eq!(gid[24..32], context[0x30..0x38]); // Port GUID.

    let unassigned = query_gid(1);
    assert_eq!(unassigned[0], 0);
    assert_eq!(unassigned[16..32], [0; 16]);
    assert_eq!(query_gid(8)[0], BAD_PARAMETER);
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

fn read_local_port_register<const SIZE: usize>(
    queue: &mut CommandQueue,
    register_id: u16,
    mut request: [u8; SIZE],
) -> [u8; SIZE] {
    let mut inline_args = [0; 8];
    inline_args[2..4].copy_from_slice(&register_id.to_be_bytes());
    request[1] = 1; // Local port.
    let reply = queue.submit_with_inline(
        ACCESS_REG,
        1, // Read.
        inline_args,
        &request,
        (INLINE_BYTES + SIZE) as u32,
    );
    assert_eq!(reply[0], 0, "read register {register_id:#06x}");
    let register = &reply[INLINE_BYTES..];
    assert_eq!(register[1], 1, "local port in register {register_id:#06x}");
    register.try_into().unwrap()
}

#[test]
fn access_reg_reports_local_infiniband_link_parameters() {
    let mut queue = initialized_hca();

    let pmtu = read_local_port_register(&mut queue, PMTU, [0; 16]);
    let mtu = 4096u16.to_be_bytes();
    assert_eq!(pmtu[4..6], mtu, "maximum MTU");
    assert_eq!(pmtu[8..10], mtu, "administrative MTU");
    assert_eq!(pmtu[12..14], mtu, "operational MTU");

    let mut ptys_request = [0; 64];
    ptys_request[3] = 1; // InfiniBand protocol mask.
    let ptys = read_local_port_register(&mut queue, PTYS, ptys_request);
    assert_eq!(ptys[3] & 0x07, 1, "InfiniBand protocol mask");
    assert_eq!(ptys[40..42], 2u16.to_be_bytes(), "operational width (4X)");
    assert_eq!(
        ptys[42..44],
        128u16.to_be_bytes(),
        "operational speed (NDR)"
    );

    let pvlc = read_local_port_register(&mut queue, PVLC, [0; 16]);
    assert_eq!(pvlc[7] & 0x0f, 1, "number of supported data VLs");
    assert_eq!(pvlc[15] & 0x0f, 1, "number of operational data VLs");
}
