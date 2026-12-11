/* SPDX-License-Identifier: MIT */

// InfiniBand Subnet Management Packet layout. The management network has
// one host channel adapter port and one switch with an attached ingress port.
pub(crate) const MAD_SIZE: usize = 256;
const SUBNET_DIRECTED_ROUTE: u8 = 0x81;
const NODE_DESCRIPTION: u16 = 0x0010;
const NODE_INFO: u16 = 0x0011;
const SWITCH_INFO: u16 = 0x0012;
const PORT_INFO: u16 = 0x0015;
const PKEY_TABLE: u16 = 0x0016;
const PKEY_ENTRIES: u16 = 128;
const SWITCH_GUID: u64 = 0x0200_0000_0000_0100;
const HOST_GUID: u64 = 0x0200_0000_0000_0001;
pub(crate) const HOST_PORT_GUID: u64 = 0x0200_0000_0000_0002;
const PREFIX: u64 = 0xfe80_0000_0000_0000;

pub(crate) fn local_smp(request: &[u8; MAD_SIZE], cap_flags: u32) -> Option<[u8; MAD_SIZE]> {
    if request[7] != 0 {
        return None;
    }
    reply(request, false, cap_flags)
}

pub(crate) fn switch_smp(request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
    if request[1] != SUBNET_DIRECTED_ROUTE || request[6..8] != [1, 1] || request[129] != 1 {
        return None;
    }
    let mut response = reply(request, true, 0)?;
    response[193] = 1; // Return path starts on the switch ingress port.
    Some(response)
}

fn reply(request: &[u8; MAD_SIZE], switch: bool, cap_flags: u32) -> Option<[u8; MAD_SIZE]> {
    if request[0] != 1
        || !matches!(request[1], 1 | SUBNET_DIRECTED_ROUTE)
        || request[2] != 1
        || !matches!(request[3], 1 | 2)
    {
        return None;
    }
    let mut response = *request;
    response[3] = 0x81; // GetResponse.
    response[4..6].copy_from_slice(&0u16.to_be_bytes());
    if request[1] == SUBNET_DIRECTED_ROUTE {
        response[4] = 0x80; // Return direction.
    }
    let attribute = u16::from_be_bytes([request[16], request[17]]);
    let modifier = u32::from_be_bytes(request[20..24].try_into().unwrap());
    let data = &mut response[64..128];
    data.fill(0);
    if request[3] == 2 {
        response[5] = 0x0c; // The discovery endpoint has no configurable tables.
        return Some(response);
    }
    match attribute {
        NODE_DESCRIPTION if modifier == 0 => {
            let name: &[u8] = if switch {
                b"Virtual NVLink 5 NVSwitch"
            } else {
                b"Virtual CX7 Bridge"
            };
            data[..name.len()].copy_from_slice(name);
        }
        NODE_INFO if modifier == 0 => {
            let (kind, node, port, id, oui) = if switch {
                (2, SWITCH_GUID, SWITCH_GUID, 0u16, [0, 0, 0])
            } else {
                (1, HOST_GUID, HOST_PORT_GUID, 0x1021u16, [0, 2, 0xc9])
            };
            data[..4].copy_from_slice(&[1, 1, kind, 1]);
            data[4..12].copy_from_slice(&node.to_be_bytes());
            data[12..20].copy_from_slice(&node.to_be_bytes());
            data[20..28].copy_from_slice(&port.to_be_bytes());
            data[28..30].copy_from_slice(&PKEY_ENTRIES.to_be_bytes());
            data[30..32].copy_from_slice(&id.to_be_bytes());
            data[36] = 1;
            data[37..40].copy_from_slice(&oui);
        }
        PORT_INFO if modifier <= 1 => {
            data[8..16].copy_from_slice(&PREFIX.to_be_bytes());
            data[20..24].copy_from_slice(&cap_flags.to_be_bytes());
            data[28..32].copy_from_slice(&[if switch { modifier as u8 } else { 1 }, 2, 2, 2]);
            data[32] = 0x42; // QDR compatibility speed, logical Init.
            data[33] = 0x52; // Physical LinkUp, Polling default.
            data[35] = 0x44;
            data[36] = 0x50; // Neighbor MTU 4096.
            data[37] = 0x10; // One data VL.
            data[41] = 5; // Maximum MTU 4096.
            data[43] = 0x10; // One operational VL.
        }
        SWITCH_INFO if switch && modifier == 0 => {
            data[0..2].copy_from_slice(&256u16.to_be_bytes()); // Linear FDB capacity.
        }
        PKEY_TABLE
            if modifier >> 16 <= u32::from(switch)
                && (modifier & 0xffff) < u32::from(PKEY_ENTRIES / 32) =>
        {
            if modifier & 0xffff == 0 {
                data[..2].copy_from_slice(&0xffffu16.to_be_bytes());
            }
        }
        _ => response[5] = 0x0c, // Unsupported attribute.
    }
    Some(response)
}
