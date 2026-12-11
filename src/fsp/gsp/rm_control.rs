/* SPDX-License-Identifier: MIT */

use crate::pci::{PciIdentity, GB202_BAR0_SIZE, PCI_REVISION_ID};

use super::{
    put_word, word, Rpc, INTERNAL_CLIENT, INTERNAL_SUBDEVICE, NV_ERR_INVALID_DATA,
    NV_ERR_NOT_SUPPORTED, NV_OK, RPC_SEQUENCE,
};

const GET_CHIP_INFO: u32 = 0x2080_0a36;
const GET_USER_REGISTER_ACCESS_MAP: u32 = 0x2080_0a41;
const GET_CONSTRUCTED_FALCON_INFO: u32 = 0x2080_01b0;
const NVLINK_GET_DEVICE_INFO: u32 = 0x2080_0a87;
const GET_DEVICE_INFO_TABLE: u32 = 0x2080_0a40;
const NV_ERR_INVALID_CLIENT: u32 = 0x23;
const NV_ERR_INVALID_OBJECT_HANDLE: u32 = 0x33;

// NVIDIA 580.196.07's rpc_gsp_rm_control_v03_00 and flat
// NV2080_CTRL_INTERNAL_GPU_GET_CHIP_INFO_PARAMS layout.
const HEADER_SIZE: usize = 40;
const COMMAND: usize = 8;
const CONTROL_STATUS: usize = 12;
const PARAMS_SIZE: usize = 16;
const RPC_FLAGS: usize = 20;
const RPC_FLAGS_SERIALIZED: u32 = 1 << 1;
const CHIP_INFO_SIZE: usize = 88;
const PCI_DEVICE: usize = 12;
const PCI_SUBSYSTEM: usize = 16;
const PCI_REVISION: usize = 20;
const REGISTER_BASES: usize = 24;
// The flat access map parameters contain two 4096-byte arrays and three u32s.
const REGISTER_MAP_PARAMS_SIZE: usize = 8204;
// ctrl2080gpu.h defines a 32-bit count followed by 64 five-word records.
const FALCON_INFO_SIZE: usize = 1284;
// ctrl2080internal.h defines a 32-byte prefix followed by 64 16-byte records.
const NVLINK_DEVICE_INFO_SIZE: usize = 1056;
// ctrl2080internal.h defines a 32-bit count followed by 512 48-byte records.
const DEVICE_INFO_TABLE_SIZE: usize = 24580;
const BITMAP_SIZE: u32 = (GB202_BAR0_SIZE / 32) as u32;
// One bit per 32-bit register, all cleared. Regenerate with
// `head -c 524288 /dev/zero | gzip -n > gb202-register-access-map.gz`.
const COMPRESSED_REGISTER_MAP: &[u8] = include_bytes!("gb202-register-access-map.gz");

pub(super) fn reply(rpc: &Rpc, pci: PciIdentity, status_sequence: u32) -> Option<(Vec<u8>, u32)> {
    let Some((header, params)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        ));
    };
    let command = word(header, COMMAND);
    let params_size = match command {
        GET_CHIP_INFO => CHIP_INFO_SIZE,
        GET_USER_REGISTER_ACCESS_MAP => REGISTER_MAP_PARAMS_SIZE,
        GET_CONSTRUCTED_FALCON_INFO => FALCON_INFO_SIZE,
        NVLINK_GET_DEVICE_INFO => NVLINK_DEVICE_INFO_SIZE,
        GET_DEVICE_INFO_TABLE => DEVICE_INFO_TABLE_SIZE,
        _ => {
            let sequence = word(&rpc.data, RPC_SEQUENCE);
            log::debug!("GSP awaiting handler for RM control {command:#010x}, sequence {sequence}");
            return None;
        }
    };
    if params.len() != params_size
        || word(header, PARAMS_SIZE) as usize != params_size
        || word(header, RPC_FLAGS) & RPC_FLAGS_SERIALIZED != 0
    {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        ));
    }

    let status = if word(header, 0) != INTERNAL_CLIENT {
        NV_ERR_INVALID_CLIENT
    } else if word(header, 4) != INTERNAL_SUBDEVICE {
        NV_ERR_INVALID_OBJECT_HANDLE
    } else if command == NVLINK_GET_DEVICE_INFO {
        // The model has no NVLink hardware. The driver interprets this control
        // status as absence in knvlinkIsPresent_IMPL.
        NV_ERR_NOT_SUPPORTED
    } else {
        NV_OK
    };
    let mut body = vec![0; HEADER_SIZE + params_size];
    // Preserve the request's fields and leave the reserved word clear.
    body[..32].copy_from_slice(&header[..32]);
    put_word(&mut body, CONTROL_STATUS, status);
    if status == NV_OK {
        let params = &mut body[HEADER_SIZE..];
        match command {
            GET_CHIP_INFO => encode_chip_info(params, pci),
            GET_USER_REGISTER_ACCESS_MAP => encode_register_map(params),
            GET_CONSTRUCTED_FALCON_INFO | GET_DEVICE_INFO_TABLE => {
                // The model exposes neither constructed Falcon engines nor
                // PTOP device entries. The zeroed count describes each table.
            }
            _ => unreachable!(),
        }
    }
    Some((rpc.reply(&body, NV_OK, status_sequence), status))
}

fn encode_chip_info(params: &mut [u8], pci: PciIdentity) {
    let pci_id = pci.device_vendor_id();
    put_word(params, PCI_DEVICE, pci_id);
    // The fixture mirrors its device and vendor in the subsystem IDs.
    put_word(params, PCI_SUBSYSTEM, pci_id);
    put_word(params, PCI_REVISION, u32::from(PCI_REVISION_ID));
    // Physical RM uses all ones to mark each unavailable register group.
    params[REGISTER_BASES..].fill(0xff);
}

fn encode_register_map(params: &mut [u8]) {
    // The model exposes no registers through the user-mode RM interface.
    put_word(params, 0, BITMAP_SIZE);
    put_word(params, 4, COMPRESSED_REGISTER_MAP.len() as u32);
    params[8..8 + COMPRESSED_REGISTER_MAP.len()].copy_from_slice(COMPRESSED_REGISTER_MAP);
}

#[cfg(test)]
mod tests {
    use super::super::PAGE;
    use super::*;

    #[test]
    fn rejects_malformed_chip_info_and_preserves_unknown_controls() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 160,
        };
        put_word(&mut request.data, 88, 0x2080_0a35);
        assert!(reply(&request, PciIdentity::GB202, 0).is_none());

        put_word(&mut request.data, 88, 0x2080_0a36);
        put_word(&mut request.data, 96, 87);
        let (response, _) = reply(&request, PciIdentity::GB202, 0).unwrap();
        assert_eq!(word(&response, 64), 0x25);
        assert_eq!(word(&response, 56), 32);

        put_word(&mut request.data, 96, 88);
        let (response, _) = reply(&request, PciIdentity::GB202, 0).unwrap();
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0x23);
        assert_eq!(&response[120..208], &[0; 88]);

        put_word(&mut request.data, 80, 0xc1e0_0000);
        let (response, _) = reply(&request, PciIdentity::GB202, 0).unwrap();
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0x33);
    }

    #[test]
    fn returns_empty_discovery_tables_with_the_full_parameter_area() {
        for (command, size, pages) in [(0x2080_01b0, 1284, 1), (0x2080_0a40, 24580, 7)] {
            let mut request = Rpc {
                data: vec![0; pages * PAGE],
                length: 72 + size,
            };
            put_word(&mut request.data, 60, 76);
            put_word(&mut request.data, 72, 5);
            put_word(&mut request.data, 80, 0xc1e0_0000);
            put_word(&mut request.data, 84, 0xabcd_2080);
            put_word(&mut request.data, 88, command);
            put_word(&mut request.data, 96, size as u32);
            request.data[120..120 + size].fill(0xff);

            let (response, status) = reply(&request, PciIdentity::GB202, 6).unwrap();
            assert_eq!(status, 0);
            assert_eq!(word(&response, 40), pages as u32);
            assert_eq!(word(&response, 56), (72 + size) as u32);
            assert_eq!(word(&response, 60), 76);
            assert_eq!(word(&response, 72), 5);
            assert_eq!(word(&response, 88), command);
            assert_eq!(word(&response, 92), 0);
            assert_eq!(word(&response, 96), size as u32);
            assert!(response[120..120 + size].iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn reports_nvlink_unavailable_in_the_control_status() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 1128,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 7);
        put_word(&mut request.data, 80, 0xc1e0_0000);
        put_word(&mut request.data, 84, 0xabcd_2080);
        put_word(&mut request.data, 88, 0x2080_0a87);
        put_word(&mut request.data, 96, 1056);
        request.data[120..1176].fill(0xff);

        let (response, status) = reply(&request, PciIdentity::GB202, 8).unwrap();
        assert_eq!(status, 0x56);
        assert_eq!(word(&response, 56), 1128);
        assert_eq!(word(&response, 60), 76);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 72), 7);
        assert_eq!(word(&response, 88), 0x2080_0a87);
        assert_eq!(word(&response, 92), 0x56);
        assert_eq!(word(&response, 96), 1056);
        assert_eq!(&response[120..1176], &[0; 1056]);
    }
}
