/* SPDX-License-Identifier: MIT */

use crate::fabric::{GpuEndpoint, GPU_LINKS, GPU_LINK_MASK};

use super::{double_word, put_word, word, NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED, NV_OK};

// NVIDIA 580.196.07 ctrl2080pmgr.h and ctrl2080internal.h.
pub(super) const GET_MODULE_INFO: u32 = 0x2080_2609;
pub(super) const GET_PORT_EVENTS: u32 = 0x2080_3044;
pub(super) const ENABLE_NVLINK_PEER: u32 = 0x2080_0a21;
pub(super) const PRE_SETUP_NVLINK_PEER: u32 = 0x2080_0a4e;
pub(super) const POST_SETUP_NVLINK_PEER: u32 = 0x2080_0a50;
pub(super) const UPDATE_LINK_CONNECTION: u32 = 0x2080_0a82;
pub(super) const POST_TOPOLOGY_LINKS: u32 = 0x2080_0a83;
pub(super) const CORE_CALLBACK: u32 = 0x2080_0a24;
pub(super) const REMOTE_LOCAL_SID: u32 = 0x2080_0a25;
pub(super) const ALI_ENABLED: u32 = 0x2080_0a29;
pub(super) const GET_DEVICE_INFO: u32 = 0x2080_0a87;
pub(super) const ACTIVE_LINKS_PER_IOCTRL: u32 = 0x2080_0ac7;
pub(super) const TOTAL_LINKS_PER_IOCTRL: u32 = 0x2080_0ac8;
pub(super) const PROGRAM_BUFFER_READY: u32 = 0x2080_0a64;
pub(super) const UPDATE_CONFIG: u32 = 0x2080_0a78;
const GET_MAX_HSHUBS_PER_SHIM: u32 = 0x2080_0a79;
pub(super) const UPDATE_PEER_LINK_MASK: u32 = 0x2080_0a7d;
pub(super) const PROGRAM_LINK_SPEED: u32 = 0x2080_0a8f;
pub(super) const ARE_LINKS_TRAINED: u32 = 0x2080_0a90;
pub(super) const GET_IOCTRL_INFO: u32 = 0x2080_0a8e;
pub(super) const SYNC_LINK_MASKS: u32 = 0x2080_3039;
pub(super) const PROCESS_DISABLED_LINKS: u32 = 0x2080_303b;
pub(super) const ENABLE_LINKS: u32 = 0x2080_303a;
pub(super) const REMOVE_MAPPINGS: u32 = 0x2080_0a5f;
pub(super) const GET_RX_LINK_MASK: u32 = 0x2080_0a85;
const GET_HSHUB_IDS_FOR_LINKS: u32 = 0x2080_0a8a;
pub(super) const GET_LINK_AND_CLOCK_INFO: u32 = 0x2080_0a93;

const GET_POWER_STATE: u32 = 0x2080_300e;
const GET_NVLE_LIDS: u32 = 0x2080_308d;
const REPLAY_SUPPRESSED_ERRORS: u32 = 0x2080_0b01;
// R620 ctrl2080internal.h, NV2080_CTRL_INTERNAL_BIF_NVLINK_STATE.
const SET_TRAFFIC_LINKS: u32 = 0x2080_0b23;
const GET_TRAFFIC_LINKS: u32 = 0x2080_0b24;
const TRAFFIC_LINKS_SIZE: usize = 32;

const LINKS_PER_IOCTRL: usize = 6;
const IOCTRL_COUNT: usize = GPU_LINKS / LINKS_PER_IOCTRL;
const CONNECTION_LINK: usize = 16;
const CONNECTION_ACTIVE: usize = 39;
const CLOCK_INFO_HEADER_SIZE: usize = 32;
const CLOCK_INFO_LINK_SIZE: usize = 56;
const R620_CLOCK_INFO_HEADER_SIZE: usize = 48;
const R620_CLOCK_INFO_LINK_SIZE: usize = 60;
const R620_PORT_EVENTS_SIZE: usize = 2080;
const R620_LINK_MASK_SIZE: usize = 24;
const R620_LINK_MASK_WORDS: u8 = 2;
const R620_DEVICE_INFO_SIZE: usize = 2136;
const R620_PRE_SETUP_PEER_SIZE: usize = 40;
const R620_POST_TOPOLOGY_SIZE: usize = 32;
// CPU-RM copies the GSP link state to ctrl2080nvlink.h's public status.
const LINK_STATE_INIT: u32 = 0;
const LINK_STATE_ACTIVE: u32 = 3;
const ABI_MAX_LINKS: usize = 64;
const R620_ABI_MAX_LINKS: usize = 128;
const ABI_MAX_GPU_INSTANCES: usize = 32;
const PEER_ID_MASK: u32 = 0xff;
const NV_WARN_NOTHING_TO_DO: u32 = 0x0001_0006;

#[derive(Clone, Default)]
pub(super) struct LinkState {
    disabled: u32,
    connection_reports: u32,
    peer_link_masks: [u32; ABI_MAX_GPU_INSTANCES],
    peer_ids: u32,
    prepared_peer_ids: u32,
    active_peer_ids: u32,
    buffer_ready: u32,
    saved_buffer_ready: u32,
}

impl LinkState {
    pub(super) fn active_peer_ids(&self) -> u32 {
        self.active_peer_ids
    }
}

pub(super) fn size(command: u32, r620: bool) -> Option<usize> {
    match command {
        GET_TRAFFIC_LINKS | SET_TRAFFIC_LINKS if r620 => Some(TRAFFIC_LINKS_SIZE),
        GET_MODULE_INFO | GET_POWER_STATE | ENABLE_NVLINK_PEER => Some(8),
        ALI_ENABLED => Some(1),
        GET_PORT_EVENTS if r620 => Some(R620_PORT_EVENTS_SIZE),
        GET_PORT_EVENTS => Some(24 + 64 * 24),
        PRE_SETUP_NVLINK_PEER if r620 => Some(R620_PRE_SETUP_PEER_SIZE),
        PRE_SETUP_NVLINK_PEER => Some(24),
        CORE_CALLBACK => Some(64),
        UPDATE_LINK_CONNECTION => Some(40),
        POST_TOPOLOGY_LINKS if r620 => Some(R620_POST_TOPOLOGY_SIZE),
        POST_TOPOLOGY_LINKS => Some(8),
        REMOTE_LOCAL_SID => Some(32),
        ACTIVE_LINKS_PER_IOCTRL
        | TOTAL_LINKS_PER_IOCTRL
        | POST_SETUP_NVLINK_PEER
        | GET_MAX_HSHUBS_PER_SHIM => Some(4),
        ARE_LINKS_TRAINED if r620 => Some(160),
        ARE_LINKS_TRAINED => Some(72),
        PROGRAM_LINK_SPEED => Some(12),
        PROGRAM_BUFFER_READY | UPDATE_PEER_LINK_MASK => Some(16),
        UPDATE_CONFIG => Some(1),
        GET_DEVICE_INFO if r620 => Some(R620_DEVICE_INFO_SIZE),
        GET_DEVICE_INFO => Some(1056),
        GET_IOCTRL_INFO => Some(32),
        GET_RX_LINK_MASK if r620 => Some(536),
        GET_RX_LINK_MASK => Some(264),
        GET_HSHUB_IDS_FOR_LINKS => Some(36),
        GET_LINK_AND_CLOCK_INFO if r620 => {
            Some(R620_CLOCK_INFO_HEADER_SIZE + R620_ABI_MAX_LINKS * R620_CLOCK_INFO_LINK_SIZE)
        }
        GET_LINK_AND_CLOCK_INFO => {
            Some(CLOCK_INFO_HEADER_SIZE + ABI_MAX_LINKS * CLOCK_INFO_LINK_SIZE)
        }
        REMOVE_MAPPINGS | GET_NVLE_LIDS => Some(12),
        SYNC_LINK_MASKS if r620 => Some(224),
        SYNC_LINK_MASKS => Some(176),
        ENABLE_LINKS | REPLAY_SUPPRESSED_ERRORS => Some(0),
        PROCESS_DISABLED_LINKS => Some(32),
        _ => None,
    }
}

pub(super) fn status(
    command: u32,
    request: &[u8],
    gpu: Option<&GpuEndpoint>,
    state: &LinkState,
) -> u32 {
    let Some(gpu) = gpu else {
        return NV_ERR_NOT_SUPPORTED;
    };
    match command {
        SET_TRAFFIC_LINKS
            if request[0] > 1
                || request[8] > R620_LINK_MASK_WORDS
                || double_word(request, 16) & !u64::from(GPU_LINK_MASK) != 0
                || double_word(request, 24) != 0 =>
        {
            NV_ERR_INVALID_ARGUMENT
        }
        GET_NVLE_LIDS if gpu.nvle_lids().is_none() => super::NV_ERR_INVALID_STATE,
        GET_HSHUB_IDS_FOR_LINKS if word(request, 0) == 0 => NV_WARN_NOTHING_TO_DO,
        GET_HSHUB_IDS_FOR_LINKS if word(request, 0) & !GPU_LINK_MASK != 0 => {
            NV_ERR_INVALID_ARGUMENT
        }
        ENABLE_NVLINK_PEER if word(request, 0) & !PEER_ID_MASK != 0 || request[4] > 1 => {
            NV_ERR_INVALID_ARGUMENT
        }
        POST_SETUP_NVLINK_PEER if word(request, 0) & !PEER_ID_MASK != 0 => NV_ERR_INVALID_ARGUMENT,
        PRE_SETUP_NVLINK_PEER => {
            let peer_index = word(request, 0);
            let (links, flags) = if request.len() == R620_PRE_SETUP_PEER_SIZE {
                if !(1..=R620_LINK_MASK_WORDS).contains(&request[8])
                    || double_word(request, 24) != 0
                {
                    return NV_ERR_INVALID_ARGUMENT;
                }
                (double_word(request, 16), &request[32..34])
            } else {
                (double_word(request, 8), &request[16..18])
            };
            if peer_index >= 8 || flags.iter().any(|&flag| flag > 1) {
                return NV_ERR_INVALID_ARGUMENT;
            }
            if flags != [0, 1] {
                return NV_ERR_NOT_SUPPORTED;
            }
            let peer_id = 1 << peer_index;
            if state.peer_ids & peer_id != 0
                && links != 0
                && links & !u64::from(gpu.trained_links()) == 0
                && state
                    .peer_link_masks
                    .iter()
                    .any(|&mask| links & !u64::from(mask) == 0)
            {
                NV_OK
            } else {
                super::NV_ERR_INVALID_STATE
            }
        }
        REMOVE_MAPPINGS if !matches!(word(request, 0), 1..=3) || request[8] > 1 => {
            NV_ERR_INVALID_ARGUMENT
        }
        GET_POWER_STATE if word(request, 0) as usize >= GPU_LINKS => NV_ERR_INVALID_ARGUMENT,
        GET_POWER_STATE if gpu.trained_links() & (1 << word(request, 0)) == 0 => {
            super::NV_ERR_INVALID_STATE
        }
        GET_IOCTRL_INFO if word(request, 0) as usize >= IOCTRL_COUNT => NV_ERR_INVALID_ARGUMENT,
        CORE_CALLBACK | REMOTE_LOCAL_SID if word(request, 0) as usize >= GPU_LINKS => {
            NV_ERR_INVALID_ARGUMENT
        }
        UPDATE_LINK_CONNECTION
            if word(request, CONNECTION_LINK) as usize >= GPU_LINKS
                || request[CONNECTION_ACTIVE] > 1 =>
        {
            NV_ERR_INVALID_ARGUMENT
        }
        GET_LINK_AND_CLOCK_INFO => {
            let r620 = request.len() == size(command, true).unwrap();
            let mask_words = if r620 { R620_LINK_MASK_WORDS } else { 1 };
            let instant = if r620 { 44 } else { 28 };
            if request[8] > mask_words || request[instant] > 1 {
                NV_ERR_INVALID_ARGUMENT
            } else {
                NV_OK
            }
        }
        UPDATE_PEER_LINK_MASK
            if word(request, 0) as usize >= ABI_MAX_GPU_INSTANCES
                || double_word(request, 8) & !u64::from(GPU_LINK_MASK) != 0 =>
        {
            NV_ERR_INVALID_ARGUMENT
        }
        CORE_CALLBACK if !matches!(request[8], 0 | 2 | 4 | 6 | 8 | 12 | 13) => {
            log::debug!("Unsupported NVLink core callback {:#04x}", request[8]);
            NV_ERR_NOT_SUPPORTED
        }
        PROGRAM_BUFFER_READY
            if word(request, 0) > 2
                || request[4] > 1
                || double_word(request, 8) & !u64::from(GPU_LINK_MASK) != 0 =>
        {
            NV_ERR_INVALID_ARGUMENT
        }
        PROGRAM_LINK_SPEED if request[0] != 0 && word(request, 4) != 0 => NV_ERR_NOT_SUPPORTED,
        _ => NV_OK,
    }
}

pub(super) fn encode(
    command: u32,
    request: &[u8],
    response: &mut [u8],
    gpu: &GpuEndpoint,
    state: &mut LinkState,
) {
    match command {
        GET_TRAFFIC_LINKS => {
            response[8] = R620_LINK_MASK_WORDS;
            if let Some(links) = gpu.traffic_links() {
                response[0] = 1;
                put_word(response, 16, links);
            }
        }
        SET_TRAFFIC_LINKS => {
            gpu.set_traffic_links((request[0] != 0).then(|| word(request, 16)));
            response.copy_from_slice(request);
        }
        GET_NVLE_LIDS => {
            let (clid, alid) = gpu.nvle_lids().unwrap();
            put_word(response, 0, word(request, 0));
            put_word(response, 4, clid);
            put_word(response, 8, u32::from(alid));
        }
        GET_MODULE_INFO => {
            put_word(response, 0, u32::from(gpu.module()));
            response[4] = 1; // NVSWITCH_SUPPORTED.
        }
        ENABLE_NVLINK_PEER => {
            let peers = word(request, 0);
            if request[4] != 0 {
                state.peer_ids |= peers;
            } else {
                state.peer_ids &= !peers;
                state.prepared_peer_ids &= !peers;
                state.active_peer_ids &= !peers;
            }
            response.copy_from_slice(request);
        }
        PRE_SETUP_NVLINK_PEER => {
            state.prepared_peer_ids |= 1 << word(request, 0);
            response.copy_from_slice(request);
        }
        POST_SETUP_NVLINK_PEER => {
            state.active_peer_ids |= word(request, 0) & state.prepared_peer_ids;
            response.copy_from_slice(request);
        }
        REMOVE_MAPPINGS => {
            if word(request, 0) & 2 != 0 {
                let peers = word(request, 4);
                state.peer_ids &= !peers;
                state.prepared_peer_ids &= !peers;
                state.active_peer_ids &= !peers;
            }
            response.copy_from_slice(request);
        }
        ALI_ENABLED => response[0] = 1,
        CORE_CALLBACK => {
            response[..16].copy_from_slice(&request[..16]);
            let trained = gpu.trained_links() & (1 << word(request, 0)) != 0;
            match request[8] {
                0 | 2 => put_word(response, 16, u32::from(trained)), // OFF or HS.
                4 | 6 => put_word(response, 16, if trained { 0 } else { 7 }), // HS or OFF.
                8 => put_word(response, 16, if trained { 0xf } else { 0 }),
                12 => {} // The ALI engine tracks training through the shared link.
                13 => response[16] = u8::from(!trained),
                _ => unreachable!(),
            }
        }
        UPDATE_LINK_CONNECTION => {
            response.copy_from_slice(request);
            let mask = 1 << word(request, CONNECTION_LINK);
            if request[CONNECTION_ACTIVE] != 0 {
                state.connection_reports |= mask;
            } else {
                state.connection_reports &= !mask;
            }
        }
        UPDATE_PEER_LINK_MASK => {
            state.peer_link_masks[word(request, 0) as usize] = word(request, 8);
            response.copy_from_slice(request);
        }
        POST_TOPOLOGY_LINKS => {
            let enabled = word(request, 0);
            put_word(response, 0, enabled);
            let initialized_mask = if response.len() == R620_POST_TOPOLOGY_SIZE {
                response[8] = R620_LINK_MASK_WORDS;
                16
            } else {
                4
            };
            put_word(
                response,
                initialized_mask,
                enabled & gpu.trained_links() & state.connection_reports,
            );
        }
        REMOTE_LOCAL_SID => {
            let link = word(request, 0);
            put_word(response, 0, link);
            response[24..32].copy_from_slice(&gpu.sid().to_le_bytes());
            if let Some((sid, remote_link)) = gpu.remote_switch(link as usize) {
                response[8..16].copy_from_slice(&sid.to_le_bytes());
                put_word(response, 16, 3); // NVLINK_DEVICE_TYPE_NVSWITCH.
                put_word(response, 20, u32::from(remote_link));
            }
        }
        GET_PORT_EVENTS => {
            // The fixture does not emit port fault or hotplug events.
            response[..8].copy_from_slice(&request[..8]);
            response[8..16].copy_from_slice(&request[..8]);
            if response.len() == R620_PORT_EVENTS_SIZE {
                response[2076..2080].copy_from_slice(&request[2076..2080]);
            }
        }
        ACTIVE_LINKS_PER_IOCTRL | TOTAL_LINKS_PER_IOCTRL => {
            put_word(response, 0, LINKS_PER_IOCTRL as u32);
        }
        UPDATE_CONFIG => {
            // The HGX links connect GPUs to NVSwitch, with no system memory link.
            response[0] = 0;
        }
        PROGRAM_BUFFER_READY => {
            response.copy_from_slice(request);
            if request[4] == 0 {
                let mask = word(request, 8);
                match word(request, 0) {
                    0 => state.buffer_ready |= mask,
                    1 => {
                        state.saved_buffer_ready =
                            (state.saved_buffer_ready & !mask) | (state.buffer_ready & mask);
                    }
                    2 => {
                        state.buffer_ready =
                            (state.buffer_ready & !mask) | (state.saved_buffer_ready & mask);
                    }
                    _ => unreachable!(),
                }
            }
        }
        PROGRAM_LINK_SPEED => {
            response[..8].copy_from_slice(&request[..8]);
            // The HGX fixture uses the platform's default line rate.
            put_word(response, 8, 0);
        }
        ARE_LINKS_TRAINED => {
            let (active_offset, mask) = if response.len() == 160 {
                (R620_LINK_MASK_SIZE + 1, word(request, 8))
            } else {
                (5, word(request, 0))
            };
            response[..active_offset].copy_from_slice(&request[..active_offset]);
            let links = gpu.trained_links() & mask;
            for (link, is_active) in response[active_offset..active_offset + GPU_LINKS]
                .iter_mut()
                .enumerate()
            {
                *is_active = u8::from(links & (1 << link) != 0);
            }
        }
        GET_DEVICE_INFO => {
            put_word(response, 0, (1 << IOCTRL_COUNT) - 1);
            response[4] = IOCTRL_COUNT as u8;
            put_word(response, 8, IOCTRL_COUNT as u32);
            let link_info = if response.len() == R620_DEVICE_INFO_SIZE {
                response[16] = R620_LINK_MASK_WORDS;
                put_word(response, 24, GPU_LINK_MASK);
                put_word(response, 40, gpu.nvlink_version());
                put_word(response, 44, GPU_LINKS as u32);
                put_word(response, 48, LINKS_PER_IOCTRL as u32);
                response[56] = R620_LINK_MASK_WORDS;
                88
            } else {
                put_word(response, 16, GPU_LINK_MASK);
                put_word(response, 24, gpu.nvlink_version());
                put_word(response, 28, GPU_LINKS as u32);
                32
            };
            for (link, record) in response[link_info..]
                .chunks_exact_mut(16)
                .take(GPU_LINKS)
                .enumerate()
            {
                record[0] = 1;
                record[1] = link as u8;
                put_word(record, 4, (link / LINKS_PER_IOCTRL) as u32);
                record[8] = (link & !1) as u8; // PLL master.
                record[9] = (link | 1) as u8; // PLL slave.
                put_word(record, 12, gpu.nvlink_version());
            }
        }
        GET_IOCTRL_INFO => {
            let ioctrl = word(request, 0);
            put_word(response, 0, ioctrl);
            put_word(response, 4, ioctrl);
            put_word(response, 8, (1 << LINKS_PER_IOCTRL) - 1);
            put_word(response, 12, ioctrl * LINKS_PER_IOCTRL as u32);
            put_word(response, 24, gpu.nvlink_version());
        }
        SYNC_LINK_MASKS if response.len() == 224 => {
            // R620 carries two u64 words per mask and places the legacy initialized
            // link mask after the new initializedLinks field.
            response[..128].copy_from_slice(&request[..128]);
            let links = gpu.trained_links();
            put_word(response, 128, state.disabled);
            put_word(response, 144, state.disabled);
            put_word(response, 200, links);
            put_word(response, 216, links);
            for offset in [136, 168, 192] {
                response[offset] = 2;
            }
            response[220] = 1;
        }
        SYNC_LINK_MASKS => {
            // Preserve the input fields through bridgedLinkMasks.
            response[..96].copy_from_slice(&request[..96]);
            let links = gpu.trained_links();
            for offset in [104, 128, 152] {
                response[offset] = 1; // One 64-bit word per link mask.
            }
            put_word(response, 96, state.disabled);
            put_word(response, 112, state.disabled);
            put_word(response, 144, links);
            put_word(response, 160, links);
            response[168] = 1; // Enable training at load.
        }
        PROCESS_DISABLED_LINKS => {
            state.disabled = (word(request, 0) | word(request, 16)) & GPU_LINK_MASK;
            put_word(response, 0, state.disabled);
            response[8] = 1;
            put_word(response, 16, state.disabled);
            response[24] = request[24];
        }
        ENABLE_LINKS => gpu.enable_links(GPU_LINK_MASK & !state.disabled),
        GET_POWER_STATE => {
            response[..4].copy_from_slice(&request[..4]);
            put_word(response, 4, 0); // Trained links are in the active L0 state.
        }
        // The modeled links have no boot-time errors to replay.
        REPLAY_SUPPRESSED_ERRORS => {}
        GET_RX_LINK_MASK => {
            let links = gpu.trained_links();
            let lane_offset = if response.len() == 536 {
                response[0] = R620_LINK_MASK_WORDS;
                put_word(response, 8, links);
                R620_LINK_MASK_SIZE
            } else {
                put_word(response, 0, links);
                8
            };
            for (link, lane_status) in response[lane_offset..]
                .chunks_exact_mut(4)
                .take(GPU_LINKS)
                .enumerate()
            {
                if links & (1 << link) != 0 {
                    put_word(lane_status, 0, 0xf);
                }
            }
        }
        GET_HSHUB_IDS_FOR_LINKS => {
            // The model groups its NVLink ports behind one high-speed hub (ID 0).
            put_word(response, 0, word(request, 0));
        }
        GET_MAX_HSHUBS_PER_SHIM => put_word(response, 0, 1),
        GET_LINK_AND_CLOCK_INFO => {
            let (header, record_size, enabled) = if response.len() == size(command, true).unwrap() {
                (R620_CLOCK_INFO_HEADER_SIZE, R620_CLOCK_INFO_LINK_SIZE, 32)
            } else {
                (CLOCK_INFO_HEADER_SIZE, CLOCK_INFO_LINK_SIZE, 24)
            };
            response[..enabled].copy_from_slice(&request[..enabled]);
            response[header - 4] = request[header - 4];
            let links = word(request, if request[8] != 0 { 16 } else { 0 });
            let trained = gpu.trained_links();
            for (link, record) in response[header..]
                .chunks_exact_mut(record_size)
                .take(GPU_LINKS)
                .enumerate()
            {
                let bit = 1 << link;
                if links & bit == 0 {
                    continue;
                }
                let active = trained & bit != 0;
                record[1] = u8::from(active && state.connection_reports & bit != 0);
                record[2] = u8::from(!active);
                record[3] = if active { 4 } else { 0 };
                put_word(
                    record,
                    4,
                    if active {
                        LINK_STATE_ACTIVE
                    } else {
                        LINK_STATE_INIT
                    },
                );
                put_word(record, 8, if active { 0 } else { 7 }); // TX HS or OFF.
                put_word(record, 12, if active { 0 } else { 7 }); // RX HS or OFF.
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::fabric::{Hgx, HgxFabric};

    use super::*;

    #[test]
    fn returns_public_nvlink_state_as_the_link_trains_and_drops() {
        let fabric = Arc::new(HgxFabric::new(Hgx::B200));
        let gpu = fabric.gpu(0);
        // GPU 0's link 0 connects to switch 1 on the B200 board.
        let switch = fabric.switch(1);
        gpu.enable_links(1);

        let size = size(GET_LINK_AND_CLOCK_INFO, false).unwrap();
        let mut request = vec![0; size];
        put_word(&mut request, 0, 1);
        request[28] = 1;
        let mut state = LinkState::default();

        for (ready, expected_api_state) in [(false, 0), (true, 3), (false, 0)] {
            switch.set_ready(ready);
            let mut response = vec![0; size];
            assert_eq!(
                status(GET_LINK_AND_CLOCK_INFO, &request, Some(&gpu), &state),
                NV_OK
            );
            encode(
                GET_LINK_AND_CLOCK_INFO,
                &request,
                &mut response,
                &gpu,
                &mut state,
            );
            assert_eq!(
                word(&response, CLOCK_INFO_HEADER_SIZE + 4),
                expected_api_state
            );
        }
    }
}
