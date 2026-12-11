/* SPDX-License-Identifier: MIT */

use crate::pci::{PciIdentity, PCI_REVISION_ID};

use super::{
    put_word, word, Rpc, INTERNAL_CLIENT, INTERNAL_SUBDEVICE, NV_ERR_INVALID_DATA, NV_OK, PAGE,
    RPC_SEQUENCE,
};

const GET_CHIP_INFO: u32 = 0x2080_0a36;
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

pub(super) fn reply(
    rpc: &Rpc,
    pci: PciIdentity,
    status_sequence: u32,
) -> Option<([u8; PAGE], u32)> {
    let Some((header, params)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        ));
    };
    let command = word(header, COMMAND);
    if command != GET_CHIP_INFO {
        let sequence = word(&rpc.data, RPC_SEQUENCE);
        log::debug!("GSP awaiting handler for RM control {command:#010x}, sequence {sequence}");
        return None;
    }
    if params.len() != CHIP_INFO_SIZE
        || word(header, PARAMS_SIZE) as usize != CHIP_INFO_SIZE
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
    } else {
        NV_OK
    };
    let mut body = [0; HEADER_SIZE + CHIP_INFO_SIZE];
    // Preserve the request's fields and leave the reserved word clear.
    body[..32].copy_from_slice(&header[..32]);
    put_word(&mut body, CONTROL_STATUS, status);
    if status == NV_OK {
        let chip_info = &mut body[HEADER_SIZE..];
        let pci_id = pci.device_vendor_id();
        put_word(chip_info, PCI_DEVICE, pci_id);
        // The fixture mirrors its device and vendor in the subsystem IDs.
        put_word(chip_info, PCI_SUBSYSTEM, pci_id);
        put_word(chip_info, PCI_REVISION, u32::from(PCI_REVISION_ID));
        // Physical RM uses all ones to mark each unavailable register group.
        chip_info[REGISTER_BASES..].fill(0xff);
    }
    Some((rpc.reply(&body, NV_OK, status_sequence), status))
}

#[cfg(test)]
mod tests {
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
}
