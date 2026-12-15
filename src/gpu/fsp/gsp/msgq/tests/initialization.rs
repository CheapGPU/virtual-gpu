/* SPDX-License-Identifier: MIT */

use super::*;
use crate::gpu::fsp::gsp::tests::initialization::{verify_fifo_device_table, verify_register_map};

#[test]
fn gr100_returns_the_expanded_register_map_and_fifo_table() {
    const GET_USER_REGISTER_ACCESS_MAP: u32 = 0x2080_0a41;
    const REGISTER_MAP_BYTES: usize = 20_492;

    let mut guest = RubinGuest::boot();
    let mut control = |command, params: &[u8], expected_status| {
        let mut request = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut request, 0, INTERNAL_CLIENT);
        put_word(&mut request, 4, INTERNAL_SUBDEVICE);
        put_word(&mut request, 8, command);
        put_word(&mut request, 16, params.len() as u32);
        request[rm_control::HEADER_SIZE..].copy_from_slice(params);

        let reply = guest.submit_rpc(GSP_RM_CONTROL, &request, &[]);
        assert_eq!(word(&reply.payload, 16), NV_OK);
        assert_eq!(reply.length, RPC_HEADER_SIZE + request.len());
        let header = &reply.payload[RPC_HEADER_SIZE..];
        assert_eq!(word(header, 12), expected_status);
        assert_eq!(word(header, 16) as usize, params.len());
        reply.payload[RPC_HEADER_SIZE + rm_control::HEADER_SIZE..reply.length].to_vec()
    };

    let map = control(
        GET_USER_REGISTER_ACCESS_MAP,
        &[0; REGISTER_MAP_BYTES],
        NV_OK,
    );
    verify_register_map(&map, REGISTER_MAP_BYTES);
    verify_fifo_device_table(108, control);
}
