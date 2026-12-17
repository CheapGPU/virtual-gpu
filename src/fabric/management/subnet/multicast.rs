/* SPDX-License-Identifier: MIT */

use super::{GpuEndpoint, GpuNode, MAD_SIZE, NVLINK_MGMT_CLASS};
use crate::fabric::inband::{INBAND_HEADER_SIZE, MULTICAST_RELEASE_REQUEST};
use crate::fabric::MulticastSend;

// The NVIDIA Fabric Manager NVLink management MAD uses network byte order.
const MC_TEAM_SETUP_REQUEST: u16 = 0x15;
pub(super) const MC_TEAM_SETUP_RESPONSE: u16 = 0x16;
const MC_TEAM_RELEASE_REQUEST: u16 = 0x17;
const PAYLOAD: usize = 24;
const REQUEST_ID: usize = 0x24;

impl GpuNode {
    pub(super) fn multicast_mad(&self, send: &MulticastSend) -> [u8; MAD_SIZE] {
        let mut packet = [0; MAD_SIZE];
        packet[..4].copy_from_slice(&[1, NVLINK_MGMT_CLASS, 1, 2]);
        packet[8..16].copy_from_slice(&send.id.to_be_bytes());
        packet[PAYLOAD + 4] = self.module;
        packet[REQUEST_ID..REQUEST_ID + 8].copy_from_slice(&send.id.to_be_bytes());
        let body = &send.packet[INBAND_HEADER_SIZE..];
        let kind = u16::from_le_bytes(send.packet[14..16].try_into().unwrap());
        if kind == MULTICAST_RELEASE_REQUEST {
            packet[16..18].copy_from_slice(&MC_TEAM_RELEASE_REQUEST.to_be_bytes());
            packet[0x2c..0x34].copy_from_slice(&self.probe_handle.to_be_bytes());
            put_wide_from_inband(&mut packet, 0x34, &body[..8]);
        } else {
            packet[16..18].copy_from_slice(&MC_TEAM_SETUP_REQUEST.to_be_bytes());
            put_wide_from_inband(&mut packet, 0x2c, &body[..8]);
            let flags = u32::from_le_bytes(body[8..12].try_into().unwrap());
            packet[0x34..0x38].copy_from_slice(&flags.to_be_bytes());
            for (word, offset) in body[20..24].chunks_exact(2).zip([0x38, 0x3a]) {
                let value = u16::from_le_bytes(word.try_into().unwrap());
                packet[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
            }
            for (from, to) in body[24..]
                .chunks_exact(8)
                .zip(packet[0x3c..].chunks_exact_mut(8))
            {
                to.copy_from_slice(&u64::from_le_bytes(from.try_into().unwrap()).to_be_bytes());
            }
        }
        packet
    }

    pub(super) fn multicast_response(&self, packet: &[u8; MAD_SIZE], gpu: &GpuEndpoint) -> bool {
        if packet[PAYLOAD + 4] != self.module {
            return false;
        }
        let wide = |offset| u64::from_be_bytes(packet[offset..offset + 8].try_into().unwrap());
        let request_id = wide(REQUEST_ID);
        let status = u32::from_be_bytes(packet[0x20..0x24].try_into().unwrap());
        let mut body = [0; 36];
        body[..8].copy_from_slice(&wide(0x2c).to_le_bytes());
        body[12..14].copy_from_slice(&packet[0x4c..0x4e]);
        body[20..28].copy_from_slice(&wide(0x3c).to_le_bytes());
        body[28..36].copy_from_slice(&wide(0x44).to_le_bytes());
        let accepted = gpu.receive_managed_multicast_response(request_id, status, &body);
        log::debug!(
            "QM3 GPU {} multicast reply {request_id:#x}: status {status:#x}, accepted {accepted}",
            self.module + 1
        );
        accepted
    }
}

fn put_wide_from_inband(packet: &mut [u8; MAD_SIZE], offset: usize, data: &[u8]) {
    let wide = u64::from_le_bytes(data.try_into().unwrap());
    packet[offset..offset + 8].copy_from_slice(&wide.to_be_bytes());
}
