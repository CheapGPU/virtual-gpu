/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{GpuEndpoint, SwitchEndpoint};

const PACKET_BYTES: usize = 256; // nvlink_inband_drv_header.h transfer size.
const PROBE_REQ_SIZE: usize = 105;
const PROBE_HEADER_SIZE: usize = 28;
pub(super) const PROBE_RESPONSE_SIZE: usize = 102;
const MAGIC: u16 = 0xadbc;
const PROBE_RESPONSE: u16 = 1;
// NVIDIA's GPU_FABRIC_PROBE_DEFAULT_DELAY in gpu_fabric_probe.h.
pub(super) const PROBE_RETRY_DELAY: Duration = Duration::from_secs(5);

struct OutstandingProbe {
    id: u64,
    switch: u8,
    port: u8,
    packet: Vec<u8>,
    retry_at: Instant,
}

#[derive(Default)]
pub(super) struct GpuInband {
    generation: u64,
    outstanding: Option<OutstandingProbe>,
    response: Option<Vec<u8>>,
    nvle_lids: Option<(u32, u16)>,
    framebuffer: Option<Arc<File>>,
    active_peer_ids: u32,
    traffic_links: Option<u32>,
    peer_window: Option<PeerWindow>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FabricPartition {
    cluster: [u8; 16],
    partition: u16,
    clique: u32,
}

struct PeerWindow {
    group: FabricPartition,
    base: u64,
    size: u64,
}

impl PeerWindow {
    fn from_probe_response(body: &[u8], framebuffer_size: u64) -> Option<Self> {
        let body: &[u8; PROBE_RESPONSE_SIZE] = body.try_into().ok()?;
        // nvlink_inband_gpu_probe_rsp_t contains the fabric partition and GPA range.
        let base = u64::from_le_bytes(body[38..46].try_into().unwrap());
        let size = u64::from_le_bytes(body[46..54].try_into().unwrap()).min(framebuffer_size);
        if size == 0 || base.checked_add(size).is_none() {
            return None;
        }
        Some(Self {
            group: FabricPartition {
                cluster: body[20..36].try_into().unwrap(),
                partition: u16::from_le_bytes(body[36..38].try_into().unwrap()),
                clique: u32::from_le_bytes(body[74..78].try_into().unwrap()),
            },
            base,
            size,
        })
    }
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
    pub(crate) fn attach_framebuffer(&self, framebuffer: Arc<File>) {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .framebuffer = Some(framebuffer);
    }

    pub(crate) fn set_active_peer_ids(&self, mask: u32) {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .active_peer_ids = mask;
    }

    pub(crate) fn traffic_links(&self) -> Option<u32> {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .traffic_links
    }

    pub(crate) fn set_traffic_links(&self, links: Option<u32>) {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .traffic_links = links;
    }

    pub(crate) fn with_peer_framebuffer<T>(
        &self,
        peer_id: u8,
        address: u64,
        length: usize,
        access: impl FnOnce(u8, &File, u64) -> io::Result<T>,
    ) -> io::Result<T> {
        let error = || {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "No active NVLink peer window",
            )
        };
        let group = {
            let source = self.board.inband_gpus[usize::from(self.module)]
                .lock()
                .unwrap();
            if source.active_peer_ids & (1 << peer_id) == 0 || self.trained_links() == 0 {
                return Err(error());
            }
            source.peer_window.as_ref().ok_or_else(error)?.group
        };
        for module in 0..self.board.layout.gpu_count() {
            if module == usize::from(self.module) {
                continue;
            }
            let target = self.board.gpu(module);
            if !self.shares_trained_switch(&target) {
                continue;
            }
            let target = self.board.inband_gpus[module].lock().unwrap();
            let (Some(window), Some(framebuffer)) = (&target.peer_window, &target.framebuffer)
            else {
                continue;
            };
            if let Some(offset) = address.checked_sub(window.base).filter(|offset| {
                window.group == group
                    && offset
                        .checked_add(length as u64)
                        .is_some_and(|end| end <= window.size)
            }) {
                return access(module as u8, framebuffer, offset);
            }
        }
        Err(error())
    }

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
        probe.response = None;
        probe.nvle_lids = None;
        probe.peer_window = None;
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
        state.requests.insert(port, wire.clone());
        state.pending |= 1 << port;
        probe.outstanding = Some(OutstandingProbe {
            id: request_id,
            switch,
            port,
            packet: wire,
            retry_at: Instant::now() + PROBE_RETRY_DELAY,
        });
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
        probe.peer_window = None;
        probe.active_peer_ids = 0;
        if let Some(OutstandingProbe { switch, port, .. }) = probe.outstanding.take() {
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
        let OutstandingProbe { switch, port, .. } = probe.outstanding.as_ref()?;
        self.board.inband_switches[usize::from(*switch)]
            .lock()
            .unwrap()
            .requests
            .get(port)
            .cloned()
    }

    pub(crate) fn take_probe_response(&self) -> Option<Vec<u8>> {
        let mut gpu = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        // QM3 retransmits through its management queue. LS10 receives the probe
        // via an NVLink MINION interrupt, even if the first delivery was early.
        if self.board.layout.uses_ls10() {
            if let Some(probe) = gpu.outstanding.as_mut() {
                let now = Instant::now();
                if now >= probe.retry_at {
                    let mut state = self.board.inband_switches[usize::from(probe.switch)]
                        .lock()
                        .unwrap();
                    let port_mask = 1 << probe.port;
                    if state.pending & port_mask == 0 {
                        state.requests.insert(probe.port, probe.packet.clone());
                        state.pending |= port_mask;
                        probe.retry_at = now + PROBE_RETRY_DELAY;
                    }
                    if let Err(error) = state.interrupt() {
                        log::warn!("Could not signal switch {}: {error}", probe.switch + 1);
                    }
                }
            }
        }
        gpu.response.take()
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
        let Some(&OutstandingProbe {
            id, switch, port, ..
        }) = probe.outstanding.as_ref()
        else {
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
        if status == 0 && lids.is_some() && probe.framebuffer.is_some() {
            probe.peer_window = PeerWindow::from_probe_response(
                body,
                self.board.layout.gpu_model().usable_framebuffer_bytes(),
            );
        }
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
        if !probe.outstanding.as_ref().is_some_and(|pending| {
            (pending.id, pending.switch, pending.port) == (request_id, self.position, port)
        }) {
            return false;
        }
        let status = u32::from_le_bytes(wire[10..14].try_into().unwrap());
        log::debug!(
            "Switch {} sent GPU {} a fabric response with status {:#x}",
            self.position + 1,
            module + 1,
            status
        );
        probe.outstanding = None;
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.requests.remove(&port);
        state.pending &= !(1 << port);
        if state.pending == 0 {
            state.delivered = false;
        }
        if status == 0 && probe.framebuffer.is_some() {
            probe.peer_window = PeerWindow::from_probe_response(
                &wire[PROBE_HEADER_SIZE..],
                self.board.layout.gpu_model().usable_framebuffer_bytes(),
            );
        }
        probe.response = Some(wire);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric::{Hgx, HgxFabric, GPU_LINK_MASK};
    use rustix::fs::{memfd_create, MemfdFlags};
    use std::os::unix::fs::FileExt;

    mod qm3_registration;

    #[test]
    fn routes_a_reply_only_to_the_current_gpu_probe() {
        for layout in [Hgx::H100, Hgx::H200] {
            check_ls10_probe_response(layout);
        }
    }

    fn check_ls10_probe_response(layout: Hgx) {
        let board = Arc::new(HgxFabric::new(layout));
        let gpu = board.gpu(0);
        let switch = board.switch(1);
        assert!(!gpu.start_probe(0x100, [1; 16], 0));
        gpu.enable_links(GPU_LINK_MASK);
        switch.set_ready(true);
        assert!(gpu.start_probe(0x100, [1; 16], 0));
        let request = switch.receive_probe(36).unwrap();
        let mut response = request[..PROBE_HEADER_SIZE].to_vec();
        response[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
        response[16..20].fill(0);
        switch.acknowledge_inband(36);
        assert!(gpu.take_probe_response().is_none());
        assert!(switch.receive_probe(36).is_none());
        board.inband_gpus[0]
            .lock()
            .unwrap()
            .outstanding
            .as_mut()
            .unwrap()
            .retry_at = Instant::now();
        assert!(gpu.take_probe_response().is_none());
        assert_eq!(switch.receive_probe(36), Some(request));
        assert!(!switch.reply_to_probe(37, response.clone()));
        assert!(switch.reply_to_probe(36, response.clone()));
        assert!(!switch.reply_to_probe(36, response.clone()));
        assert_eq!(gpu.take_probe_response(), Some(response.clone()));
        assert_eq!(switch.pending_inband_ports(), 0);
        assert!(gpu.start_probe(0x100, [1; 16], 0));
        assert!(!switch.reply_to_probe(36, response));
        gpu.stop_probe();
        assert_eq!(switch.pending_inband_ports(), 0);
        assert!(switch.receive_probe(36).is_none());
    }

    #[test]
    fn peer_reads_follow_the_registered_vram_window() {
        for layout in [Hgx::H100, Hgx::H200, Hgx::B200, Hgx::B300] {
            check_peer_window(layout);
        }
    }

    fn check_peer_window(layout: Hgx) {
        let board = Arc::new(HgxFabric::new(layout));
        let framebuffer_size = layout.gpu_model().usable_framebuffer_bytes();
        board.switch(0).set_ready(true);
        let source = board.gpu(0);
        let target = board.gpu(1);
        let outside_partition = board.gpu(2);
        for (index, (gpu, clique)) in [(&source, 1u32), (&target, 1), (&outside_partition, 2)]
            .into_iter()
            .enumerate()
        {
            let framebuffer =
                File::from(memfd_create("hgx-peer-test", MemfdFlags::CLOEXEC).unwrap());
            framebuffer.set_len(framebuffer_size).unwrap();
            framebuffer.write_all_at(&[index as u8], 0).unwrap();
            gpu.attach_framebuffer(Arc::new(framebuffer));
            gpu.enable_links(GPU_LINK_MASK);
            assert!(gpu.start_probe(0x100 * (index + 1) as u64, [1; 16], 0));
            let mut response = [0; PROBE_RESPONSE_SIZE];
            let base = (index as u64) << 39;
            response[38..46].copy_from_slice(&base.to_le_bytes());
            response[46..54].copy_from_slice(&(1u64 << 39).to_le_bytes());
            response[74..78].copy_from_slice(&clique.to_le_bytes());
            if layout.uses_ls10() {
                let switch = board.switch(0);
                let &(_, port) = layout.ports()[index]
                    .iter()
                    .find(|&&(switch, _)| switch == 0)
                    .unwrap();
                let mut wire = switch.receive_probe(port).unwrap()[..PROBE_HEADER_SIZE].to_vec();
                wire[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
                wire[16..20].copy_from_slice(&(PROBE_RESPONSE_SIZE as u32).to_le_bytes());
                wire.extend_from_slice(&response);
                assert!(switch.reply_to_probe(port, wire));
            } else {
                assert!(gpu.receive_managed_probe(
                    gpu.sid(),
                    0,
                    &response,
                    Some((index as u32, 1025 + index as u16))
                ));
            }
        }

        let read = |peer, address| {
            source.with_peer_framebuffer(peer, address, 1, |module, framebuffer, offset| {
                let mut buffer = [0];
                framebuffer.read_exact_at(&mut buffer, offset)?;
                Ok((module, buffer[0]))
            })
        };
        let target_base = 1 << 39;
        assert!(read(0, target_base).is_err());
        source.set_active_peer_ids(1);
        assert_eq!(read(0, target_base).unwrap(), (1, 1));
        assert!(read(1, target_base).is_err());
        assert!(read(0, target_base + framebuffer_size).is_err());
        assert!(read(0, 2 << 39).is_err());
        target.stop_probe();
        assert!(read(0, target_base).is_err());
    }
}
