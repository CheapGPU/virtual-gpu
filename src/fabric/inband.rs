/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Write};

use super::{GpuEndpoint, SwitchEndpoint};

const PACKET_BYTES: usize = 256; // nvlink_inband_drv_header.h transfer size.
const PROBE_REQ_SIZE: usize = 105;
const PROBE_HEADER_SIZE: usize = 28;
pub(super) const PROBE_RESPONSE_SIZE: usize = 102;
const MAGIC: u16 = 0xadbc;
const PROBE_RESPONSE: u16 = 1;

#[derive(Default)]
pub(super) struct GpuInband {
    generation: u64,
    outstanding: Option<(u64, u8, u8)>,
    response: Option<Vec<u8>>,
    nvle_lids: Option<(u32, u16)>,
}

#[derive(Default)]
pub(super) struct SwitchInband {
    requests: std::collections::BTreeMap<u8, Vec<u8>>,
    pending: u128,
    armed_groups: u16,
    delivered: bool,
    msi: Option<File>,
}

impl SwitchInband {
    fn interrupt(&mut self) -> io::Result<()> {
        let pending = pending_groups(self.pending as u64) & self.armed_groups != 0;
        if !pending {
            self.delivered = false;
        } else if !self.delivered {
            if let Some(fd) = self.msi.as_mut() {
                fd.write_all(&1u64.to_ne_bytes())?;
                self.delivered = true;
                log::debug!("Raised switch in-band interrupt for {:#018x}", self.pending);
            }
        }
        Ok(())
    }
}

fn pending_groups(ports: u64) -> u16 {
    (0..16)
        .filter(|&group| ports & (0xf << (group * 4)) != 0)
        .fold(0, |groups, group| groups | (1 << group))
}

impl GpuEndpoint {
    pub(crate) fn start_probe(&self, pci: u64, uuid: [u8; 16], bw_mode: u8) -> bool {
        let link_mask = self.trained_links();
        let Some(&(switch, port)) = self.board.layout.ports()[usize::from(self.module)]
            .get(link_mask.trailing_zeros() as usize)
        else {
            log::debug!("GPU {} fabric probe has no trained link", self.module + 1);
            return false;
        };
        let mut probe = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        let request_id = self.sid() | (probe.generation << 16);
        probe.generation = probe.generation.wrapping_add(1);
        probe.outstanding = Some((request_id, switch, port));
        probe.response = None;
        probe.nvle_lids = None;
        let mut wire = vec![0u8; PROBE_REQ_SIZE];
        // nvlink_inband_msg.h defines a packed header followed by the GPU probe.
        wire[..2].copy_from_slice(&MAGIC.to_le_bytes());
        wire[2..10].copy_from_slice(&request_id.to_le_bytes());
        wire[16..20].copy_from_slice(&((PROBE_REQ_SIZE - PROBE_HEADER_SIZE) as u32).to_le_bytes());
        let body = &mut wire[PROBE_HEADER_SIZE..];
        body[..8].copy_from_slice(&pci.to_le_bytes());
        body[8] = self.module();
        body[9..25].copy_from_slice(&uuid);
        body[25..33].copy_from_slice(&u64::from(super::GPU_LINK_MASK).to_le_bytes());
        body[33..41].copy_from_slice(&u64::from(link_mask).to_le_bytes());
        body[45] = bw_mode;

        let mut state = self.board.inband_switches[usize::from(switch)]
            .lock()
            .unwrap();
        state.requests.insert(port, wire);
        state.pending |= 1 << port;
        if let Err(error) = state.interrupt() {
            log::warn!("Could not signal switch {}: {error}", switch + 1);
        }
        log::debug!(
            "GPU {} sent fabric probe to switch {} port {port}",
            self.module + 1,
            switch + 1
        );
        true
    }

    pub(crate) fn stop_probe(&self) {
        let mut probe = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        probe.response = None;
        probe.nvle_lids = None;
        if let Some((_, switch, port)) = probe.outstanding.take() {
            let mut state = self.board.inband_switches[usize::from(switch)]
                .lock()
                .unwrap();
            state.requests.remove(&port);
            state.pending &= !(1 << port);
            if state.pending == 0 {
                state.delivered = false;
            }
        }
    }

    pub(crate) fn pending_probe(&self) -> Option<Vec<u8>> {
        let probe = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        let (_, switch, port) = probe.outstanding?;
        self.board.inband_switches[usize::from(switch)]
            .lock()
            .unwrap()
            .requests
            .get(&port)
            .cloned()
    }

    pub(crate) fn take_probe_response(&self) -> Option<Vec<u8>> {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .response
            .take()
    }

    pub(crate) fn nvle_lids(&self) -> Option<(u32, u16)> {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .nvle_lids
    }

    pub(super) fn receive_managed_probe(
        &self,
        request_id: u64,
        status: u32,
        body: &[u8; PROBE_RESPONSE_SIZE],
        lids: Option<(u32, u16)>,
    ) -> bool {
        let mut probe = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        let Some((id, switch, port)) = probe.outstanding else {
            return false;
        };
        if id != request_id {
            return false;
        }
        let mut packet = vec![0; PROBE_HEADER_SIZE + body.len()];
        packet[..2].copy_from_slice(&MAGIC.to_le_bytes());
        packet[2..10].copy_from_slice(&request_id.to_le_bytes());
        packet[10..14].copy_from_slice(&status.to_le_bytes());
        packet[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
        packet[16..20].copy_from_slice(&(body.len() as u32).to_le_bytes());
        packet[PROBE_HEADER_SIZE..].copy_from_slice(body);
        let mut state = self.board.inband_switches[usize::from(switch)]
            .lock()
            .unwrap();
        state.requests.remove(&port);
        state.pending &= !(1 << port);
        probe.outstanding = None;
        probe.nvle_lids = lids;
        probe.response = Some(packet);
        true
    }
}

impl SwitchEndpoint {
    pub(crate) fn reset_inband(&self) {
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.requests.clear();
        state.pending = 0;
        state.armed_groups = 0;
        state.delivered = false;
    }

    pub(crate) fn set_inband_msi(&self, file: Option<File>) -> io::Result<()> {
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.msi = file;
        state.delivered = false;
        state.interrupt()
    }

    pub(crate) fn configure_inband_interrupts(&self, groups: u16) -> io::Result<()> {
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.armed_groups = groups;
        state.interrupt()
    }

    pub(crate) fn pending_inband_groups(&self) -> u16 {
        pending_groups(self.pending_inband_ports())
    }

    pub(crate) fn pending_inband_ports(&self) -> u64 {
        self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap()
            .pending as u64
    }

    pub(crate) fn acknowledge_inband(&self, port: u8) {
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.pending &= !(1 << port);
        if state.pending == 0 {
            state.delivered = false;
        }
    }

    pub(crate) fn receive_probe(&self, port: u8) -> Option<Vec<u8>> {
        let request = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap()
            .requests
            .remove(&port);
        if request.is_some() {
            log::debug!(
                "Switch {} received a fabric probe on port {port}",
                self.position + 1
            );
        }
        request
    }

    pub(crate) fn reply_to_probe(&self, port: u8, wire: Vec<u8>) -> bool {
        let Some((module, _)) = self
            .board
            .layout
            .ports()
            .iter()
            .enumerate()
            .find(|(_, links)| links.contains(&(self.position, port)))
        else {
            return false;
        };
        if !(PROBE_HEADER_SIZE..=PACKET_BYTES).contains(&wire.len())
            || wire[..2] != MAGIC.to_le_bytes()
            || wire[14..16] != PROBE_RESPONSE.to_le_bytes()
            || wire[16..20] != ((wire.len() - PROBE_HEADER_SIZE) as u32).to_le_bytes()
        {
            log::debug!(
                "Switch {} port {port} rejected a {}-byte fabric response",
                self.position + 1,
                wire.len()
            );
            return false;
        }
        let request_id = u64::from_le_bytes(wire[2..10].try_into().unwrap());
        let mut probe = self.board.inband_gpus[module].lock().unwrap();
        if probe.outstanding != Some((request_id, self.position, port)) {
            return false;
        }
        log::debug!(
            "Switch {} sent GPU {} a fabric response with status {:#x}",
            self.position + 1,
            module + 1,
            u32::from_le_bytes(wire[10..14].try_into().unwrap())
        );
        probe.outstanding = None;
        probe.response = Some(wire);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric::{HgxFabric, GPU_LINK_MASK};
    use std::sync::Arc;

    #[test]
    fn routes_a_reply_only_to_the_current_gpu_probe() {
        let board = Arc::new(HgxFabric::default());
        let gpu = board.gpu(0);
        let switch = board.switch(1);
        assert!(!gpu.start_probe(0x100, [1; 16], 0));
        gpu.enable_links(GPU_LINK_MASK);
        switch.set_ready(true);
        assert!(gpu.start_probe(0x100, [1; 16], 0));
        let mut response = switch.receive_probe(36).unwrap()[..PROBE_HEADER_SIZE].to_vec();
        response[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
        response[16..20].fill(0);
        switch.acknowledge_inband(36);
        assert!(!switch.reply_to_probe(37, response.clone()));
        assert!(switch.reply_to_probe(36, response.clone()));
        assert!(!switch.reply_to_probe(36, response.clone()));
        assert_eq!(gpu.take_probe_response(), Some(response.clone()));
        assert!(gpu.start_probe(0x100, [1; 16], 0));
        assert!(!switch.reply_to_probe(36, response));
        gpu.stop_probe();
        assert_eq!(switch.pending_inband_ports(), 0);
        assert!(switch.receive_probe(36).is_none());
    }
}
