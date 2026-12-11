/* SPDX-License-Identifier: MIT */

use super::{
    put_word, word, Rpc, INTERNAL_CLIENT, INTERNAL_DEVICE, INTERNAL_SUBDEVICE, NV_ERR_INVALID_DATA,
    NV_OK, RPC_SEQUENCE,
};

// NVIDIA 580.196.07's rpc_gsp_rm_alloc_v03_00, cl0000.h, and cl0080.h.
const HEADER_SIZE: usize = 32;
const CLIENT: usize = 0;
const PARENT: usize = 4;
const OBJECT: usize = 8;
const CLASS: usize = 12;
const STATUS: usize = 16;
const PARAMS_SIZE: usize = 20;
const FLAGS: usize = 24;
const NV01_ROOT: u32 = 0;
const NV01_DEVICE_0: u32 = 0x80;
const ROOT_PARAMS_SIZE: usize = 120;
const DEVICE_PARAMS_SIZE: usize = 56;
const DEVICE_SHARE_CLIENT: usize = 4;
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const NV_ERR_INVALID_CLIENT: u32 = 0x23;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const NV_ERR_INVALID_OBJECT_PARENT: u32 = 0x36;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RootClient {
    pub(super) handle: u32,
    pub(super) device: Option<u32>,
}

pub(super) fn reply(
    rpc: &Rpc,
    root_client: Option<RootClient>,
    status_sequence: u32,
) -> Option<(Vec<u8>, u32, Option<RootClient>)> {
    let Some((header, parameters)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
            None,
        ));
    };
    let class = word(header, CLASS);
    let parameter_size = match class {
        NV01_ROOT => ROOT_PARAMS_SIZE,
        NV01_DEVICE_0 => DEVICE_PARAMS_SIZE,
        _ => {
            let sequence = word(&rpc.data, RPC_SEQUENCE);
            log::debug!(
                "GSP awaiting handler for RM allocation class {class:#06x}, sequence {sequence}"
            );
            return None;
        }
    };

    // The driver declares the full parameter structure and sends the fixed
    // header with the requested handles.
    let allocation = if !parameters.is_empty()
        || word(header, PARAMS_SIZE) as usize != parameter_size
        || word(header, FLAGS) != 0
    {
        Err(NV_ERR_INVALID_DATA)
    } else if class == NV01_ROOT {
        allocate_root(header, root_client)
    } else {
        allocate_device(header, root_client)
    };

    let mut body = [0; HEADER_SIZE + ROOT_PARAMS_SIZE];
    body[..STATUS].copy_from_slice(&header[..STATUS]);
    match allocation {
        Ok(client) => {
            put_word(&mut body, PARAMS_SIZE, parameter_size as u32);
            let params = &mut body[HEADER_SIZE..HEADER_SIZE + parameter_size];
            if class == NV01_ROOT {
                put_word(params, 0, client.handle);
            } else {
                // The fixture exposes one device at index zero with default VA options.
                put_word(params, DEVICE_SHARE_CLIENT, client.handle);
            }
            Some((
                rpc.reply(
                    &body[..HEADER_SIZE + parameter_size],
                    NV_OK,
                    status_sequence,
                ),
                NV_OK,
                Some(client),
            ))
        }
        Err(status) => {
            put_word(&mut body, STATUS, status);
            Some((
                rpc.reply(&body[..HEADER_SIZE], status, status_sequence),
                status,
                None,
            ))
        }
    }
}

fn allocate_root(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let handle = word(header, CLIENT);
    if matches!(
        handle,
        0 | INTERNAL_CLIENT | INTERNAL_DEVICE | INTERNAL_SUBDEVICE
    ) {
        return Err(NV_ERR_INVALID_CLIENT);
    }
    if word(header, PARENT) != 0 {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    if word(header, OBJECT) != 0 {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match root_client {
        Some(root) if root.handle == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => Ok(RootClient {
            handle,
            device: None,
        }),
    }
}

fn allocate_device(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    if word(header, PARENT) != client.handle {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    let handle = word(header, OBJECT);
    if handle == 0 || handle == client.handle {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match client.device {
        Some(device) if device == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            client.device = Some(handle);
            Ok(client)
        }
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
            let current = current.map(|handle| RootClient {
                handle,
                device: None,
            });
            let (response, status, new_root) = reply(&request, current, 21).unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected);
            assert_eq!(word(&response, 96), expected);
            assert_eq!(word(&response, 100), 0);
            assert_eq!(new_root, None);
            put_word(&mut request.data, offset, previous);
        }

        put_word(&mut request.data, 92, 0x2080);
        assert!(reply(&request, None, 21).is_none());
    }

    #[test]
    fn allocates_the_device_under_the_live_root_client() {
        let client = 0xc123_0001;
        let device = 0xc123_0002;
        let root = Some(RootClient {
            handle: client,
            device: None,
        });
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 84, client);
        put_word(&mut request.data, 88, device);
        put_word(&mut request.data, 92, 0x80);
        put_word(&mut request.data, 100, 56);

        let (response, status, updated) = reply(&request, root, 22).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 120);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 88), device);
        assert_eq!(word(&response, 96), 0);
        assert_eq!(word(&response, 100), 56);
        assert_eq!(word(&response, 112), 0);
        assert_eq!(word(&response, 116), client);
        assert!(response[120..168].iter().all(|&byte| byte == 0));
        assert_eq!(
            updated,
            Some(RootClient {
                handle: client,
                device: Some(device)
            })
        );

        for (offset, value, current, expected_status) in [
            (80, client, None, 0x23),
            (80, client + 7, root, 0x23),
            (84, 0, root, 0x36),
            (88, 0, root, 0x34),
            (88, client, root, 0x34),
            (88, device, updated, 0x17),
            (88, device + 1, updated, 0x1a),
            (100, 55, root, 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) = reply(&request, current, 22).unwrap();
            assert_eq!(status, expected_status);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected_status);
            assert_eq!(word(&response, 96), expected_status);
            assert_eq!(updated, None);
            put_word(&mut request.data, offset, previous);
        }
    }
}
