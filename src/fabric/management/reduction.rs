/* SPDX-License-Identifier: MIT */

use std::collections::{BTreeMap, BTreeSet};

use super::{half, INVALID_FIELD, MAD_SIZE, UNSUPPORTED};

pub(super) const CLASS: u8 = 0x09;
const CLASS_PORT_INFO: u16 = 0x0001;
const REDUCTION_INFO: u16 = 0x0010;
const REDUCTION_FORWARDING_TABLE: u16 = 0x0011;
const PENALTY_BOX_CONFIG: u16 = 0x0012;
const REDUCTION_PORT_INFO: u16 = 0x0013;
const REDUCTION_PROFILES_CONFIG: u16 = 0x0014;
const REDUCTION_ROUNDING_MODE: u16 = 0x0017;
const ROUNDING_MODE_FIELDS: u32 = 0xf0f0_0000;
const PENALTY_BOX_CAP: u16 = 1 << 10;
const MULTICAST_TIMEOUT_CAP: u32 = 1 << 1;
const PORT_PROFILE_CAPS: u32 = 3;
const PORT_PROFILE: u32 = 1 << 31;
const PENALTY_ENTRIES_PER_BLOCK: usize = 896;
const FIRST_REDUCTION_LID: u16 = 0xc000;
// The modeled QM3 has no separate multicast FDB, and reserves the high LIDs for reduction.
const REDUCTION_CAPACITY: u16 = 0x4000;
const HBF_GROUP_CAPACITY: u16 = 74;
const PORTS: usize = 75;
const VENDOR_HEADER: usize = 32;
const CLASS_PORT_INFO_SIZE: usize = 72;
const FORWARDING_ROW: usize = 224;

#[derive(Default)]
pub(super) struct Reduction {
    class_port_info: Option<[u8; CLASS_PORT_INFO_SIZE]>,
    top: u16,
    port_flags: BTreeMap<u16, u8>,
    profile_flags: BTreeMap<u16, u8>,
    rounding_modes: BTreeMap<u32, u32>,
    profiles: BTreeMap<u16, [u8; FORWARDING_ROW]>,
    forwarding: BTreeMap<u16, [u8; FORWARDING_ROW]>,
    penalized: BTreeSet<u16>,
    timeout: Option<u8>,
    trap_disabled: bool,
}

impl Reduction {
    pub(super) fn mad(&mut self, packet: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        let method = packet[3];
        if packet[0] != 1 || !matches!(method, 1 | 2) {
            return None;
        }
        let mut reply = *packet;
        reply[3] = 0x81;
        reply[4..6].fill(0);
        let attribute = half(packet, 16);

        let modifier = u32::from_be_bytes(packet[20..24].try_into().unwrap());
        let request = &packet[VENDOR_HEADER..];
        let response = &mut reply[VENDOR_HEADER..];
        response.fill(0);
        let set = method == 2;
        let result = match attribute {
            CLASS_PORT_INFO if modifier == 0 => {
                self.class_port_info(packet[2], set, request, response);
                Ok(())
            }
            REDUCTION_INFO if modifier == 0 => self.info(set, request, response),
            REDUCTION_FORWARDING_TABLE => self.forwarding_table(modifier, set, request, response),
            PENALTY_BOX_CONFIG => self.penalty_box(modifier, set, request, response),
            REDUCTION_PORT_INFO => self.port_info(modifier, set, request, response),
            REDUCTION_PROFILES_CONFIG => self.profiles(modifier, set, request, response),
            REDUCTION_ROUNDING_MODE => self.rounding_mode(modifier, set, request, response),
            _ => Err(UNSUPPORTED),
        };
        if let Err(status) = result {
            reply[5] = status;
            log::debug!("RDM MAD {attribute:#06x} modifier {modifier:#010x} status {status:#04x}");
        }
        Some(reply)
    }

    fn class_port_info(&mut self, version: u8, set: bool, request: &[u8], response: &mut [u8]) {
        if set {
            self.class_port_info = Some(request[..CLASS_PORT_INFO_SIZE].try_into().unwrap());
        }
        if let Some(info) = self.class_port_info {
            response[8..CLASS_PORT_INFO_SIZE].copy_from_slice(&info[8..]);
        }
        response[..2].copy_from_slice(&[1, version]);
        response[2..4].copy_from_slice(&PENALTY_BOX_CAP.to_be_bytes());
    }

    fn info(&mut self, set: bool, request: &[u8], response: &mut [u8]) -> Result<(), u8> {
        // NVLReductionInfo fields are network-order DWORDs. Capabilities are read-only.
        if set {
            let top = half(request, 10);
            if top != 0 && top < FIRST_REDUCTION_LID - 1 {
                return Err(INVALID_FIELD);
            }
            if top != 0 {
                self.top = top;
            }
            self.timeout = Some(request[19] & 0x1f);
            self.trap_disabled = request[18] & 1 != 0;
        }
        response[..4].copy_from_slice(&MULTICAST_TIMEOUT_CAP.to_be_bytes());
        response[18] = u8::from(self.trap_disabled);
        response[19] = self.timeout.unwrap_or(20);
        response[4..6].copy_from_slice(&REDUCTION_CAPACITY.to_be_bytes());
        response[6..8].copy_from_slice(&HBF_GROUP_CAPACITY.to_be_bytes());
        response[10..12].copy_from_slice(&self.top.to_be_bytes());
        Ok(())
    }

    fn port_info(
        &mut self,
        modifier: u32,
        set: bool,
        request: &[u8],
        response: &mut [u8],
    ) -> Result<(), u8> {
        let selector = modifier as u16;
        let flags = match modifier & !0xffff {
            PORT_PROFILE if selector < 16 => &mut self.profile_flags,
            0 if usize::from(selector) < PORTS => &mut self.port_flags,
            _ => return Err(INVALID_FIELD),
        };
        if set {
            flags.insert(selector, request[7] & 3);
        }
        response[..4].copy_from_slice(&PORT_PROFILE_CAPS.to_be_bytes());
        response[7] = *flags.get(&selector).unwrap_or(&0);
        Ok(())
    }

    fn profiles(
        &mut self,
        modifier: u32,
        set: bool,
        request: &[u8],
        response: &mut [u8],
    ) -> Result<(), u8> {
        let index = u16::try_from(modifier).map_err(|_| INVALID_FIELD)?;
        if set {
            self.profiles.insert(index, request.try_into().unwrap());
        }
        if let Some(profiles) = self.profiles.get(&index) {
            response.copy_from_slice(profiles);
        }
        Ok(())
    }

    fn rounding_mode(
        &mut self,
        modifier: u32,
        set: bool,
        request: &[u8],
        response: &mut [u8],
    ) -> Result<(), u8> {
        let index = modifier & !PORT_PROFILE;
        let limit = if modifier & PORT_PROFILE != 0 {
            16
        } else {
            PORTS as u32
        };
        if index >= limit {
            return Err(INVALID_FIELD);
        }
        if set {
            let mode = u32::from_be_bytes(request[..4].try_into().unwrap());
            if mode & !ROUNDING_MODE_FIELDS != 0 || mode >> 28 > 4 {
                return Err(INVALID_FIELD);
            }
            self.rounding_modes.insert(modifier, mode);
        }
        let mode = self.rounding_modes.get(&modifier).copied().unwrap_or(0);
        response[..4].copy_from_slice(&mode.to_be_bytes());
        Ok(())
    }

    fn penalty_box(
        &mut self,
        modifier: u32,
        set: bool,
        request: &[u8],
        response: &mut [u8],
    ) -> Result<(), u8> {
        let block = modifier as usize;
        if block >= usize::from(REDUCTION_CAPACITY).div_ceil(PENALTY_ENTRIES_PER_BLOCK) {
            return Err(INVALID_FIELD);
        }
        let base = block * PENALTY_ENTRIES_PER_BLOCK;
        for (index, word) in request.chunks_exact(4).enumerate() {
            let word = u32::from_be_bytes(word.try_into().unwrap());
            if set
                && (0..16).any(|entry| {
                    let flags = (word >> (2 * entry)) & 3;
                    flags == 3
                        || (flags != 0
                            && base + index * 16 + entry >= usize::from(REDUCTION_CAPACITY))
                })
            {
                return Err(INVALID_FIELD);
            }
        }
        for (index, (input, output)) in request
            .chunks_exact(4)
            .zip(response.chunks_exact_mut(4))
            .enumerate()
        {
            let input = u32::from_be_bytes(input.try_into().unwrap());
            let mut result = 0u32;
            for entry in 0..16 {
                let offset = base + 16 * index + entry;
                if offset >= usize::from(REDUCTION_CAPACITY) {
                    break;
                }
                let lid = FIRST_REDUCTION_LID + offset as u16;
                let shift = 2 * entry;
                if set {
                    match (input >> shift) & 3 {
                        1 => {
                            self.penalized.insert(lid);
                        }
                        2 => {
                            self.penalized.remove(&lid);
                        }
                        _ => {}
                    }
                }
                result |= u32::from(self.penalized.contains(&lid)) << shift;
            }
            output.copy_from_slice(&result.to_be_bytes());
        }
        Ok(())
    }

    fn forwarding_table(
        &mut self,
        modifier: u32,
        set: bool,
        request: &[u8],
        response: &mut [u8],
    ) -> Result<(), u8> {
        // The high half of the modifier is an entry index relative to the first reduction LID.
        let index = (modifier >> 16) as u16;
        if modifier as u16 != 0 || index >= REDUCTION_CAPACITY {
            return Err(INVALID_FIELD);
        }
        let lid = FIRST_REDUCTION_LID + index;
        if set {
            if request
                .chunks_exact(2)
                .any(|group| half(group, 0) > HBF_GROUP_CAPACITY)
            {
                return Err(INVALID_FIELD);
            }
            if request.iter().all(|&byte| byte == 0) {
                self.forwarding.remove(&lid);
            } else {
                self.forwarding.insert(lid, request.try_into().unwrap());
            }
        }
        if let Some(row) = self.forwarding.get(&lid) {
            response.copy_from_slice(row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(method: u8, attribute: u16, modifier: u32) -> [u8; MAD_SIZE] {
        let mut packet = [0; MAD_SIZE];
        packet[..4].copy_from_slice(&[1, CLASS, 1, method]);
        packet[16..18].copy_from_slice(&attribute.to_be_bytes());
        packet[20..24].copy_from_slice(&modifier.to_be_bytes());
        packet
    }

    #[test]
    fn penalty_box_changes_only_the_selected_lids() {
        let mut switch = Reduction::default();
        let mut config = request(2, 0x0012, 0);
        config[35] = 0b0101;
        assert_eq!(switch.mad(&config).unwrap()[5], 0);
        config[35] = 0b0010;
        assert_eq!(switch.mad(&config).unwrap()[5], 0);
        config[35] = 0;
        config[39] = 3;
        assert_eq!(switch.mad(&config).unwrap()[5], INVALID_FIELD);
        let reply = switch.mad(&request(1, 0x0012, 0)).unwrap();
        assert_eq!(reply[35], 0b0100);
        assert_eq!(reply[39], 0);
    }

    #[test]
    fn exposes_reduction_limits_and_lid_forwarding_updates() {
        let mut switch = Reduction::default();
        let info = request(1, 0x0010, 0);
        let reply = switch.mad(&info).unwrap();
        assert_eq!(reply[3..6], [0x81, 0, 0]);
        assert_eq!(half(&reply, 36), 0x4000);
        assert_eq!(half(&reply, 38), 74);
        assert_eq!(half(&reply, 42), 0);

        let mut enable = request(2, 0x0010, 0);
        enable[42..44].copy_from_slice(&0xc001u16.to_be_bytes());
        assert_eq!(half(&switch.mad(&enable).unwrap(), 42), 0xc001);
        assert_eq!(half(&switch.mad(&info).unwrap(), 42), 0xc001);

        let row = request(1, 0x0011, 0x0001_0000);
        let adjacent = request(1, 0x0011, 0x0002_0000);
        let mut program = request(2, 0x0011, 0x0001_0000);
        program[32..34].copy_from_slice(&7u16.to_be_bytes());
        assert_eq!(switch.mad(&program).unwrap()[3..6], [0x81, 0, 0]);
        assert_eq!(half(&switch.mad(&row).unwrap(), 32), 7);
        assert_eq!(half(&switch.mad(&adjacent).unwrap(), 32), 0);

        program[32..34].copy_from_slice(&128u16.to_be_bytes());
        assert_eq!(switch.mad(&program).unwrap()[5], INVALID_FIELD);
        assert_eq!(half(&switch.mad(&row).unwrap(), 32), 7);
        program[32..34].fill(0);
        assert_eq!(switch.mad(&program).unwrap()[5], 0);
        assert_eq!(half(&switch.mad(&row).unwrap(), 32), 0);
    }
}
