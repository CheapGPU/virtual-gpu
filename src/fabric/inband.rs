/* SPDX-License-Identifier: MIT */

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, Write};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{GpuEndpoint, SwitchEndpoint};

const PACKET_BYTES: usize = 256; // nvlink_inband_drv_header.h transfer size.
const PROBE_REQ_SIZE: usize = 105;
pub(super) const INBAND_HEADER_SIZE: usize = 28;
pub(super) const PROBE_RESPONSE_SIZE: usize = 102;
const MAGIC: u16 = 0xadbc;
const PROBE_RESPONSE: u16 = 1;
// nvlink_inband_msg.h defines the common header and Fabric Manager message types.
const PROBE_REQUEST: u16 = 0;
const MULTICAST_SETUP_RESPONSE: u16 = 3;
pub(super) const MULTICAST_RELEASE_REQUEST: u16 = 4;
const MULTICAST_SETUP_V2_REQUEST: u16 = 5;
const MULTICAST_SETUP_RESPONSE_SIZE: usize = 36;
// NVIDIA's GPU_FABRIC_PROBE_DEFAULT_DELAY in gpu_fabric_probe.h.
pub(super) const PROBE_RETRY_DELAY: Duration = Duration::from_secs(5);

struct OutstandingProbe {
    id: u64,
    switch: u8,
    port: u8,
    packet: Vec<u8>,
    retry_at: Instant,
}

#[derive(Clone)]
pub(crate) struct MulticastSend {
    pub(super) id: u64,
    switch: u8,
    port: u8,
    pub(super) packet: Vec<u8>,
    expects_response: bool,
}

#[derive(Debug)]
pub(crate) enum InbandSendError {
    InvalidPacket,
    Unsupported,
    Busy,
}

fn inband_header(packet: &[u8]) -> Option<(u64, u16)> {
    if !(INBAND_HEADER_SIZE..=PACKET_BYTES).contains(&packet.len())
        || packet[..2] != MAGIC.to_le_bytes()
        || packet[16..20] != ((packet.len() - INBAND_HEADER_SIZE) as u32).to_le_bytes()
    {
        return None;
    }
    Some((
        u64::from_le_bytes(packet[2..10].try_into().unwrap()),
        u16::from_le_bytes(packet[14..16].try_into().unwrap()),
    ))
}

#[derive(Default)]
pub(super) struct GpuInband {
    generation: u64,
    outstanding: Option<OutstandingProbe>,
    response: Option<Vec<u8>>,
    multicast_requests: BTreeMap<u64, (u8, u8)>,
    multicast_responses: VecDeque<Vec<u8>>,
    managed_multicast_send: Option<MulticastSend>,
    managed_multicast_response_id: Option<u64>,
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
    requests: BTreeMap<u8, Vec<u8>>,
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
    pub(crate) fn prepare_multicast_send(
        &self,
        packet: &[u8],
    ) -> Result<MulticastSend, InbandSendError> {
        let (id, kind) = inband_header(packet).ok_or(InbandSendError::InvalidPacket)?;
        let payload = &packet[INBAND_HEADER_SIZE..];
        let expects_response = match kind {
            MULTICAST_SETUP_V2_REQUEST => {
                // The fixed fields are followed by GPU handles and then response keys.
                let fixed = payload.get(..24).ok_or(InbandSendError::InvalidPacket)?;
                let handles = usize::from(u16::from_le_bytes([fixed[20], fixed[21]]));
                let keys = usize::from(u16::from_le_bytes([fixed[22], fixed[23]]));
                if handles == 0 || keys == 0 || payload.len() != 24 + 8 * (handles + keys) {
                    return Err(InbandSendError::InvalidPacket);
                }
                true
            }
            MULTICAST_RELEASE_REQUEST if payload.len() == 20 => false,
            MULTICAST_RELEASE_REQUEST => return Err(InbandSendError::InvalidPacket),
            _ => return Err(InbandSendError::Unsupported),
        };
        let Some(&(switch, port)) = self.board.layout.ports()[usize::from(self.module)]
            .get(self.trained_links().trailing_zeros() as usize)
        else {
            return Err(InbandSendError::Unsupported);
        };
        let gpu = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        if !self.uses_ls10() {
            // The selected fixture carries a single 256-byte MAD per request.
            if (expects_response && payload.len() > 24 + 24 * 8) || gpu.peer_window.is_none() {
                return Err(InbandSendError::Unsupported);
            }
            if gpu.managed_multicast_send.is_some()
                || (expects_response && gpu.managed_multicast_response_id.is_some())
            {
                return Err(InbandSendError::Busy);
            }
        } else {
            let link = self.board.inband_switches[usize::from(switch)]
                .lock()
                .unwrap();
            if link.requests.contains_key(&port)
                || link.pending & (1 << port) != 0
                || gpu
                    .outstanding
                    .as_ref()
                    .is_some_and(|probe| (probe.switch, probe.port) == (switch, port))
                || gpu.multicast_requests.contains_key(&id)
            {
                return Err(InbandSendError::Busy);
            }
        }
        Ok(MulticastSend {
            id,
            switch,
            port,
            packet: packet.to_vec(),
            expects_response,
        })
    }

    pub(crate) fn publish_multicast_send(&self, send: MulticastSend) {
        let mut gpu = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        if !self.uses_ls10() {
            gpu.managed_multicast_send = Some(send);
            return;
        }
        let mut link = self.board.inband_switches[usize::from(send.switch)]
            .lock()
            .unwrap();
        if send.expects_response {
            gpu.multicast_requests
                .insert(send.id, (send.switch, send.port));
        }
        link.requests.insert(send.port, send.packet);
        link.pending |= 1 << send.port;
        if let Err(error) = link.interrupt() {
            log::warn!("Could not signal switch {}: {error}", send.switch + 1);
        }
        log::debug!(
            "GPU {} sent multicast request {:#x} to switch {} port {}",
            self.module + 1,
            send.id,
            send.switch + 1,
            send.port,
        );
    }

    pub(super) fn pending_managed_multicast_send(&self) -> Option<MulticastSend> {
        self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap()
            .managed_multicast_send
            .clone()
    }

    pub(super) fn delivered_managed_multicast_send(&self, id: u64) {
        let mut gpu = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        if let Some(send) = gpu.managed_multicast_send.take_if(|send| send.id == id) {
            if send.expects_response {
                gpu.managed_multicast_response_id = Some(id);
            }
        }
    }

    pub(super) fn receive_managed_multicast_response(
        &self,
        request_id: u64,
        status: u32,
        body: &[u8; MULTICAST_SETUP_RESPONSE_SIZE],
    ) -> bool {
        let mut gpu = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        if gpu.managed_multicast_response_id != Some(request_id) {
            return false;
        }
        let mut packet = vec![0; INBAND_HEADER_SIZE];
        packet[..2].copy_from_slice(&MAGIC.to_le_bytes());
        packet[2..10].copy_from_slice(&request_id.to_le_bytes());
        packet[10..14].copy_from_slice(&status.to_le_bytes());
        packet[14..16].copy_from_slice(&MULTICAST_SETUP_RESPONSE.to_le_bytes());
        packet[16..20].copy_from_slice(&(MULTICAST_SETUP_RESPONSE_SIZE as u32).to_le_bytes());
        packet.extend_from_slice(body);
        gpu.managed_multicast_response_id = None;
        gpu.multicast_responses.push_back(packet);
        true
    }

    pub(crate) fn take_inband_response(&self) -> Option<Vec<u8>> {
        self.take_probe_response().or_else(|| {
            self.board.inband_gpus[usize::from(self.module)]
                .lock()
                .unwrap()
                .multicast_responses
                .pop_front()
        })
    }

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
            if source.active_peer_ids & (1 << peer_id) == 0 {
                return Err(error());
            }
            source.peer_window.as_ref().ok_or_else(error)?.group
        };
        let mut lost_route = false;
        for module in 0..self.board.layout.gpu_count() {
            if module == usize::from(self.module) {
                continue;
            }
            let target = self.board.gpu(module);
            let reachable = self.shares_trained_switch(&target);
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
                if reachable {
                    return access(module as u8, framebuffer, offset);
                }
                lost_route = true;
            }
        }
        if lost_route && !self.uses_ls10() {
            self.board.pending_nvlink_errors[usize::from(self.module)]
                .store(true, Ordering::Release);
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
        let mut state = self.board.inband_switches[usize::from(switch)]
            .lock()
            .unwrap();
        if state
            .requests
            .get(&port)
            .and_then(|packet| inband_header(packet))
            .is_some_and(|(_, kind)| kind != PROBE_REQUEST)
        {
            return false;
        }
        let request_id = self.sid() | (probe.generation << 16);
        probe.generation = probe.generation.wrapping_add(1);
        probe.response = None;
        probe.nvle_lids = None;
        probe.peer_window = None;
        let mut wire = vec![0u8; PROBE_REQ_SIZE];
        // nvlink_inband_msg.h defines a packed header followed by the GPU probe.
        wire[..2].copy_from_slice(&MAGIC.to_le_bytes());
        wire[2..10].copy_from_slice(&request_id.to_le_bytes());
        wire[16..20].copy_from_slice(&((PROBE_REQ_SIZE - INBAND_HEADER_SIZE) as u32).to_le_bytes());
        let body = &mut wire[INBAND_HEADER_SIZE..];
        body[..8].copy_from_slice(&pci.to_le_bytes());
        body[8] = self.module();
        body[9..25].copy_from_slice(&uuid);
        body[25..33].copy_from_slice(&u64::from(super::GPU_LINK_MASK).to_le_bytes());
        body[33..41].copy_from_slice(&u64::from(link_mask).to_le_bytes());
        body[45] = bw_mode;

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
        self.clear_nvlink_error();
        let mut probe = self.board.inband_gpus[usize::from(self.module)]
            .lock()
            .unwrap();
        probe.response = None;
        probe.nvle_lids = None;
        probe.peer_window = None;
        probe.active_peer_ids = 0;
        probe.outstanding = None;
        probe.multicast_requests.clear();
        probe.multicast_responses.clear();
        probe.managed_multicast_send = None;
        probe.managed_multicast_response_id = None;
        for &(switch, port) in &self.board.layout.ports()[usize::from(self.module)] {
            let mut link = self.board.inband_switches[usize::from(switch)]
                .lock()
                .unwrap();
            link.requests.remove(&port);
            link.pending &= !(1 << port);
            if link.pending == 0 {
                link.delivered = false;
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
                    if state.pending & port_mask == 0
                        && state
                            .requests
                            .get(&probe.port)
                            .and_then(|packet| inband_header(packet))
                            .is_none_or(|(_, kind)| kind == PROBE_REQUEST)
                    {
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
        let mut packet = vec![0; INBAND_HEADER_SIZE + body.len()];
        packet[..2].copy_from_slice(&MAGIC.to_le_bytes());
        packet[2..10].copy_from_slice(&request_id.to_le_bytes());
        packet[10..14].copy_from_slice(&status.to_le_bytes());
        packet[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
        packet[16..20].copy_from_slice(&(body.len() as u32).to_le_bytes());
        packet[INBAND_HEADER_SIZE..].copy_from_slice(body);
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

    pub(crate) fn receive_inband(&self, port: u8) -> Option<Vec<u8>> {
        let request = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap()
            .requests
            .remove(&port);
        if request.is_some() {
            log::debug!(
                "Switch {} received an in-band message on port {port}",
                self.position + 1
            );
        }
        request
    }

    pub(crate) fn reply_inband(&self, port: u8, wire: Vec<u8>) -> bool {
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
        let Some((request_id, kind)) = inband_header(&wire) else {
            log::debug!(
                "Switch {} port {port} rejected a {}-byte fabric response",
                self.position + 1,
                wire.len()
            );
            return false;
        };
        let mut gpu = self.board.inband_gpus[module].lock().unwrap();
        let status = u32::from_le_bytes(wire[10..14].try_into().unwrap());
        if kind == MULTICAST_SETUP_RESPONSE {
            if (status == 0 && wire.len() != INBAND_HEADER_SIZE + MULTICAST_SETUP_RESPONSE_SIZE)
                || gpu.multicast_requests.get(&request_id) != Some(&(self.position, port))
            {
                return false;
            }
            gpu.multicast_requests.remove(&request_id);
            log::debug!(
                "Switch {} sent GPU {} multicast reply {request_id:#x} with status {status:#x}",
                self.position + 1,
                module + 1
            );
            gpu.multicast_responses.push_back(wire);
            return true;
        }
        if kind != PROBE_RESPONSE
            || !gpu.outstanding.as_ref().is_some_and(|pending| {
                (pending.id, pending.switch, pending.port) == (request_id, self.position, port)
            })
        {
            return false;
        }
        log::debug!(
            "Switch {} sent GPU {} a fabric response with status {:#x}",
            self.position + 1,
            module + 1,
            status
        );
        gpu.outstanding = None;
        let mut state = self.board.inband_switches[usize::from(self.position)]
            .lock()
            .unwrap();
        state.requests.remove(&port);
        state.pending &= !(1 << port);
        if state.pending == 0 {
            state.delivered = false;
        }
        if status == 0 && gpu.framebuffer.is_some() {
            gpu.peer_window = PeerWindow::from_probe_response(
                &wire[INBAND_HEADER_SIZE..],
                self.board.layout.gpu_model().usable_framebuffer_bytes(),
            );
        }
        gpu.response = Some(wire);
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
    fn multicast_response_requires_a_matching_request_on_its_source_port() {
        let board = Arc::new(HgxFabric::new(Hgx::H100));
        let gpu = board.gpu(0);
        let switch = board.switch(1);
        gpu.enable_links(1);
        switch.set_ready(true);

        let id = 0x1234u64;
        let mut request = vec![0; INBAND_HEADER_SIZE + 48];
        request[..2].copy_from_slice(&MAGIC.to_le_bytes());
        request[2..10].copy_from_slice(&id.to_le_bytes());
        request[14..16].copy_from_slice(&MULTICAST_SETUP_V2_REQUEST.to_le_bytes());
        request[16..20].copy_from_slice(&48u32.to_le_bytes());
        let payload = &mut request[INBAND_HEADER_SIZE..];
        payload[20..22].copy_from_slice(&2u16.to_le_bytes());
        payload[22..24].copy_from_slice(&1u16.to_le_bytes());
        payload[40..48].copy_from_slice(&id.to_le_bytes());

        assert!(gpu.start_probe(0x100, [1; 16], 0));
        assert!(switch.receive_inband(36).is_some());
        switch.acknowledge_inband(36);
        assert!(matches!(
            gpu.prepare_multicast_send(&request),
            Err(InbandSendError::Busy)
        ));
        gpu.stop_probe();

        gpu.publish_multicast_send(gpu.prepare_multicast_send(&request).unwrap());
        assert!(matches!(
            gpu.prepare_multicast_send(&request),
            Err(InbandSendError::Busy)
        ));
        assert_eq!(switch.receive_inband(36), Some(request.clone()));
        switch.acknowledge_inband(36);

        let mut response = request[..INBAND_HEADER_SIZE].to_vec();
        response.resize(INBAND_HEADER_SIZE + MULTICAST_SETUP_RESPONSE_SIZE, 0);
        response[14..16].copy_from_slice(&MULTICAST_SETUP_RESPONSE.to_le_bytes());
        response[16..20].copy_from_slice(&36u32.to_le_bytes());
        response[2] ^= 1;
        assert!(!switch.reply_inband(36, response.clone()));
        response[2] ^= 1;
        assert!(!switch.reply_inband(37, response.clone()));
        assert!(gpu.take_inband_response().is_none());
        assert!(switch.reply_inband(36, response.clone()));
        assert!(!switch.reply_inband(36, response.clone()));
        assert_eq!(gpu.take_inband_response(), Some(response.clone()));
        assert!(gpu.take_inband_response().is_none());
        gpu.publish_multicast_send(gpu.prepare_multicast_send(&request).unwrap());
        gpu.stop_probe();
        assert!(switch.receive_inband(36).is_none());
        assert!(!switch.reply_inband(36, response));
    }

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
        let request = switch.receive_inband(36).unwrap();
        let mut response = request[..INBAND_HEADER_SIZE].to_vec();
        response[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
        response[16..20].fill(0);
        switch.acknowledge_inband(36);
        assert!(gpu.take_probe_response().is_none());
        assert!(switch.receive_inband(36).is_none());
        board.inband_gpus[0]
            .lock()
            .unwrap()
            .outstanding
            .as_mut()
            .unwrap()
            .retry_at = Instant::now();
        assert!(gpu.take_probe_response().is_none());
        assert_eq!(switch.receive_inband(36), Some(request));
        assert!(!switch.reply_inband(37, response.clone()));
        assert!(switch.reply_inband(36, response.clone()));
        assert!(!switch.reply_inband(36, response.clone()));
        assert_eq!(gpu.take_probe_response(), Some(response.clone()));
        assert_eq!(switch.pending_inband_ports(), 0);
        assert!(gpu.start_probe(0x100, [1; 16], 0));
        assert!(!switch.reply_inband(36, response));
        gpu.stop_probe();
        assert_eq!(switch.pending_inband_ports(), 0);
        assert!(switch.receive_inband(36).is_none());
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
                let mut wire = switch.receive_inband(port).unwrap()[..INBAND_HEADER_SIZE].to_vec();
                wire[14..16].copy_from_slice(&PROBE_RESPONSE.to_le_bytes());
                wire[16..20].copy_from_slice(&(PROBE_RESPONSE_SIZE as u32).to_le_bytes());
                wire.extend_from_slice(&response);
                assert!(switch.reply_inband(port, wire));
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
        assert!(!source.nvlink_error_pending());
        board.switch(0).set_ready(false);
        assert!(read(0, target_base).is_err());
        assert_eq!(source.nvlink_error_pending(), !layout.uses_ls10());
        source.clear_nvlink_error();
        assert!(!source.nvlink_error_pending());
        board.switch(0).set_ready(true);
        assert_eq!(read(0, target_base).unwrap(), (1, 1));
        target.stop_probe();
        assert!(read(0, target_base).is_err());
    }
}
