/* SPDX-License-Identifier: MIT */

use super::command::{bits, half, set_bits, word, STATUS_BAD_OP, STATUS_BAD_PARAM};
use crate::fabric::management::{Port, HOST_GUID, HOST_PORT_GUID, PREFIX};

// A single local management port, waiting for the subnet manager to assign LIDs.
const LOCAL_MTU: u64 = 4096;
const SM_PORT_CAP: u32 = 1 << 1;

pub(super) fn mad(input: &[u8], output: &mut [u8], port: &mut Port) -> u8 {
    if input.len() != 272 || output.len() != 272 || input[11] != 1 {
        return STATUS_BAD_PARAM;
    }
    let request = &input[16..];
    if let Some(reply) = port.smp(request.try_into().unwrap()) {
        output[16..].copy_from_slice(&reply);
        return 0;
    }
    if request[..4] != [1, 4, 1, 1] || half(request, 16) != 1 || word(request, 20) != 0 {
        return STATUS_BAD_OP;
    }
    // The local performance-management ClassPortInfo advertises version 1
    // and no optional counters or redirection.
    let response = &mut output[16..];
    response[..24].copy_from_slice(&request[..24]);
    response[3] = 0x81; // GET response.
    response[4..6].fill(0);
    response[64..66].copy_from_slice(&[1, 1]); // ClassPortInfo base and class versions.
    0
}

pub(super) fn query(opcode: u16, input: &[u8], output: &mut [u8], port: &Port) -> u8 {
    if input.len() < 16 || bits(input, 0x40, 1) != 0 || bits(input, 0x4c, 4) > 1 {
        return STATUS_BAD_PARAM;
    }
    let value = &mut output[16..];
    match opcode {
        0x762 if value.len() == 512 => {
            set_bits(value, 0x101, 1, 1); // Subnet management interface.
            set_bits(value, 0x110, 4, 5); // Physical state LinkUp.
            set_bits(value, 0x11c, 4, u64::from(port.state));
            set_bits(value, 0x140, 64, HOST_GUID); // System image GUID.
            set_bits(value, 0x180, 64, HOST_PORT_GUID);
            set_bits(value, 0x1c0, 64, HOST_GUID);
            set_bits(value, 0x200, 32, u64::from(port.cap_flags));
            set_bits(value, 0x220, 32, u64::from(SM_PORT_CAP));
            set_bits(value, 0x300, 16, u64::from(port.lid));
            set_bits(value, 0x318, 3, u64::from(port.lmc));
            set_bits(value, 0x31b, 5, u64::from(port.subnet_timeout));
            set_bits(value, 0x320, 16, u64::from(port.sm_lid));
            set_bits(value, 0x330, 4, u64::from(port.sm_sl));
        }
        0x764 if value.len() >= 16 && half(input, 14) != 0xffff => {
            let index = half(input, 14);
            if index >= 8 {
                return STATUS_BAD_PARAM;
            }
            if index == 0 {
                value[..8].copy_from_slice(&PREFIX.to_be_bytes());
                value[8..16].copy_from_slice(&HOST_PORT_GUID.to_be_bytes());
            }
        }
        0x765 if value.len() >= 4 => {
            let Some(key) = port.pkey(half(input, 14) as usize) else {
                return STATUS_BAD_PARAM;
            };
            value[2..4].copy_from_slice(&key.to_be_bytes());
        }
        _ => return STATUS_BAD_PARAM,
    }
    0
}

pub(super) fn modify_caps(input: &[u8], cap_flags: &mut u32) -> u8 {
    let select = word(input, 84);
    if bits(input, 0x40, 1) != 0 || bits(input, 0x4c, 4) > 1 || select & !SM_PORT_CAP != 0 {
        return STATUS_BAD_PARAM;
    }
    *cap_flags = (*cap_flags & !select) | (word(input, 80) & select);
    0
}

pub(super) fn register(id: u16, input: &[u8], output: &mut [u8]) -> u8 {
    if id == 0x6001 && input.len() == 64 && output.len() == 64 {
        let name = b"Virtual ConnectX-7 NVLink management port";
        output[..name.len()].copy_from_slice(name);
        return 0;
    }
    if input.get(1) != Some(&1) || input.len() != output.len() {
        return STATUS_BAD_PARAM;
    }
    output[1] = 1; // Local port.
    match id {
        0x5003 if output.len() >= 16 => {
            // PMTU: maximum, administrative and active MTU.
            for offset in [0x20, 0x40, 0x60] {
                set_bits(output, offset, 16, LOCAL_MTU);
            }
        }
        0x5004 if output.len() >= 64 => {
            // PTYS: InfiniBand, four lanes, NDR protocol.
            set_bits(output, 0x1d, 3, 1);
            set_bits(output, 0x140, 16, 2);
            set_bits(output, 0x150, 16, 128);
        }
        0x500f if output.len() >= 16 => {
            // PVLC: supported and operational data VL 0.
            set_bits(output, 0x3c, 4, 1);
            set_bits(output, 0x7c, 4, 1);
        }
        _ => return STATUS_BAD_OP,
    }
    0
}
