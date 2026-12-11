/* SPDX-License-Identifier: MIT */

use super::{
    put_word, word, Rpc, INTERNAL_CLIENT, INTERNAL_DEVICE, INTERNAL_SUBDEVICE, NV_ERR_INVALID_DATA,
    NV_OK, RPC_SEQUENCE,
};

// NVIDIA 580.196.07's rpc_gsp_rm_alloc_v03_00 and cl0000.h.
const HEADER_SIZE: usize = 32;
const CLIENT: usize = 0;
const PARENT: usize = 4;
const OBJECT: usize = 8;
const CLASS: usize = 12;
const STATUS: usize = 16;
const PARAMS_SIZE: usize = 20;
const FLAGS: usize = 24;
const NV01_ROOT: u32 = 0;
const ROOT_PARAMS_SIZE: usize = 120;
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const NV_ERR_INVALID_CLIENT: u32 = 0x23;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const NV_ERR_INVALID_OBJECT_PARENT: u32 = 0x36;

pub(super) fn reply(
    rpc: &Rpc,
    root_client: Option<u32>,
    status_sequence: u32,
) -> Option<(Vec<u8>, u32, Option<u32>)> {
    let Some((header, parameters)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
            None,
        ));
    };
    let class = word(header, CLASS);
    if class != NV01_ROOT {
        let sequence = word(&rpc.data, RPC_SEQUENCE);
        log::debug!(
            "GSP awaiting handler for RM allocation class {class:#06x}, sequence {sequence}"
        );
        return None;
    }

    let client = word(header, CLIENT);
    // The driver declares the full root parameter structure but sends a fixed
    // header. The requested client handle is part of that header.
    let status = if !parameters.is_empty()
        || word(header, PARAMS_SIZE) as usize != ROOT_PARAMS_SIZE
        || word(header, FLAGS) != 0
    {
        NV_ERR_INVALID_DATA
    } else if matches!(
        client,
        0 | INTERNAL_CLIENT | INTERNAL_DEVICE | INTERNAL_SUBDEVICE
    ) {
        NV_ERR_INVALID_CLIENT
    } else if word(header, PARENT) != 0 {
        NV_ERR_INVALID_OBJECT_PARENT
    } else if word(header, OBJECT) != 0 {
        NV_ERR_INVALID_OBJECT_NEW
    } else {
        match root_client {
            Some(root) if root == client => NV_ERR_IN_USE,
            Some(_) => NV_ERR_INSUFFICIENT_RESOURCES,
            None => NV_OK,
        }
    };

    let mut body = [0; HEADER_SIZE + ROOT_PARAMS_SIZE];
    body[..STATUS].copy_from_slice(&header[..STATUS]);
    put_word(&mut body, STATUS, status);
    if status == NV_OK {
        put_word(&mut body, PARAMS_SIZE, ROOT_PARAMS_SIZE as u32);
        put_word(&mut body, HEADER_SIZE, client);
        Some((
            rpc.reply(&body, status, status_sequence),
            status,
            Some(client),
        ))
    } else {
        Some((
            rpc.reply(&body[..HEADER_SIZE], status, status_sequence),
            status,
            None,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsp::gsp::PAGE;

    #[test]
    fn rejects_invalid_root_allocations_without_allocating_a_client() {
        let client = 0xc123_0001;
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 100, 120);

        for (offset, value, current, expected) in [
            (80, 0, None, 0x23),
            (80, INTERNAL_CLIENT, None, 0x23),
            (84, 1, None, 0x36),
            (88, 1, None, 0x34),
            (100, 119, None, 0x25),
            (104, 2, None, 0x25),
            (80, client, Some(client), 0x17),
            (80, client, Some(client + 1), 0x1a),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, new_root) = reply(&request, current, 21).unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected);
            assert_eq!(word(&response, 96), expected);
            assert_eq!(word(&response, 100), 0);
            assert_eq!(new_root, None);
            put_word(&mut request.data, offset, previous);
        }

        put_word(&mut request.data, 92, 0x80);
        assert!(reply(&request, None, 21).is_none());
    }
}
