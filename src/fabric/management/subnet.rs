/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::*;
use crate::fabric::inband::{PROBE_RESPONSE_SIZE, PROBE_RETRY_DELAY};
use crate::fabric::{GpuEndpoint, Hgx, HgxFabric, GPU_LINKS};
use crate::gpu::Model;

mod multicast;
use multicast::MC_TEAM_SETUP_RESPONSE;

const SWITCHES: usize = 2;
pub(super) const CX7_LINK: u8 = 73;
pub(super) const SWITCH_LINK: u8 = 74;
const ANYCAST_LID_INFO: u16 = 0xff89;
const ANYCAST_LID_ENTRIES: usize = 2;
const EXTENDED_NODE_INFO_CAP: u32 = 1 << 13;
const NVLINK_REDUCTION_MGMT_CLASS: u8 = reduction::CLASS;
const NVLINK_MGMT_CLASS: u8 = 0x0f;
const CLASS_PORT_INFO: u16 = 1;
const GPU_PROBE_REQUEST: u16 = 0x12;
const GPU_PROBE_RESPONSE: u16 = 0x13;
const GPU_UNICAST_REMAP: u16 = 0x14;
const GPU_MULTICAST_REMAP: u16 = 0x26;
const GPU_GENERAL_INFO: u16 = 0x18;
const GPU_PORT_ENTRIES: u16 = 0x19;
// NVIDIA 620.70.06 ctrl2080mc.h architecture identifiers.
const GB100_ARCH: u32 = 0x1a0;
const GR100_ARCH: u32 = 0x1c0;
const ALID_MASK: u32 = 0x000f_ffff;
const GPU_GUID_BASE: u64 = 0x0200_0000_0000_0200;

#[derive(Default)]
pub(crate) struct Standalone {
    host: Port,
    switch: ManagementSwitch,
}

pub(crate) enum ManagementPort {
    Standalone(Box<Standalone>),
    Data(Box<Port>),
    Qm3 {
        subnet: Arc<Mutex<Qm3Subnet>>,
        index: usize,
    },
}

impl Default for ManagementPort {
    fn default() -> Self {
        Self::Standalone(Box::default())
    }
}

impl ManagementPort {
    pub(crate) fn data(index: u8) -> Self {
        let mut port = Port::management_host(index);
        // The two endpoints form a statically configured, isolated IB link.
        port.lid = u16::from(index) + 1;
        port.state = 4; // Active.
        Self::Data(Box::new(port))
    }

    pub(crate) fn host<T>(&mut self, access: impl FnOnce(&mut Port) -> T) -> T {
        match self {
            Self::Standalone(device) => access(&mut device.host),
            Self::Data(port) => access(port),
            Self::Qm3 { subnet, index } => access(&mut subnet.lock().unwrap().hosts[*index]),
        }
    }

    pub(crate) fn smp(&mut self, request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        match self {
            Self::Standalone(device) => device.switch.smp(request),
            Self::Data(_) => None,
            Self::Qm3 { subnet, index } => subnet.lock().unwrap().smp(*index, request),
        }
    }

    pub(crate) fn gsi(&mut self, lid: u16, packet: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        let Self::Qm3 { subnet, index } = self else {
            return None;
        };
        subnet.lock().unwrap().gsi(*index, lid, packet)
    }

    pub(crate) fn deliver_inband(
        &self,
        receive: impl FnMut(u16, &[u8; MAD_SIZE]) -> io::Result<bool>,
    ) -> io::Result<()> {
        if let Self::Qm3 { subnet, index } = self {
            subnet.lock().unwrap().deliver_inband(*index, receive)?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Standalone(device) => **device = Standalone::default(),
            Self::Data(port) => port.cap_flags = 0,
            Self::Qm3 { subnet, index } => {
                let mut subnet = subnet.lock().unwrap();
                subnet.hosts[*index] = Port::management_host(*index as u8);
                let position = *index as u8;
                subnet.switches[*index] =
                    ManagementSwitch::qm3(position, subnet.board.layout.switch_port_mask(position));
            }
        }
    }
}

pub(crate) struct Qm3Subnet {
    hosts: [Port; SWITCHES],
    switches: [ManagementSwitch; SWITCHES],
    gpus: Vec<GpuNode>,
    board: Arc<HgxFabric>,
    manager: Option<usize>,
}

impl Qm3Subnet {
    pub(crate) fn new(board: Arc<HgxFabric>) -> Self {
        let layout = board.layout;
        Self {
            gpus: (0..board.layout.gpu_count())
                .map(|index| GpuNode::new(index, board.layout.gpu_model()))
                .collect(),
            board,
            manager: None,
            hosts: std::array::from_fn(|index| Port::management_host(index as u8)),
            switches: std::array::from_fn(|index| {
                let position = index as u8;
                ManagementSwitch::qm3(position, layout.switch_port_mask(position))
            }),
        }
    }
}

#[derive(Clone, Copy)]
enum Target {
    Cx7(usize),
    Switch(usize),
    Gpu(usize),
}

impl Target {
    fn peer(self, port: u8, layout: Hgx) -> Option<(Self, u8)> {
        match (self, port) {
            (Self::Cx7(index), 1) => Some((Self::Switch(index), CX7_LINK)),
            (Self::Switch(index), CX7_LINK) => Some((Self::Cx7(index), 1)),
            (Self::Switch(index), SWITCH_LINK) => Some((Self::Switch(1 - index), SWITCH_LINK)),
            (Self::Switch(index), port @ 1..=72) => {
                layout
                    .ports()
                    .iter()
                    .enumerate()
                    .find_map(|(module, ports)| {
                        ports
                            .iter()
                            .position(|&link| link == (index as u8, port))
                            .map(|link| (Self::Gpu(module), link as u8 + 1))
                    })
            }
            _ => None,
        }
    }
}

impl Qm3Subnet {
    fn deliver_inband(
        &mut self,
        root: usize,
        mut receive: impl FnMut(u16, &[u8; MAD_SIZE]) -> io::Result<bool>,
    ) -> io::Result<()> {
        if self.manager != Some(root) || self.hosts[root].lid == 0 {
            return Ok(());
        }
        for index in 0..self.gpus.len() {
            let endpoint = self.board.gpu(index);
            let Some((lid, pkey)) = self.probe_source(root, index, endpoint.trained_links()) else {
                continue;
            };
            let gpu = &mut self.gpus[index];
            if let Some(send) = endpoint.pending_managed_multicast_send() {
                let packet = gpu.multicast_mad(&send);
                if !receive(lid, &packet)? {
                    break;
                }
                endpoint.delivered_managed_multicast_send(send.id);
                log::debug!(
                    "CX7 delivered multicast MAD attribute {:#06x} for GPU {} with request {:#x}",
                    half(&packet, 16),
                    index + 1,
                    send.id
                );
            }
            let Some(inband) = endpoint.pending_probe() else {
                continue;
            };
            let request_id = u64::from_le_bytes(inband[2..10].try_into().unwrap());
            let now = Instant::now();
            if gpu
                .sent_probe
                .is_some_and(|(sent_id, retry_at)| sent_id == request_id && now < retry_at)
            {
                continue;
            }
            let packet = gpu.probe_mad(request_id, &inband[28..], pkey);
            if !receive(lid, &packet)? {
                break;
            }
            log::debug!("CX7 delivered NVLink fabric probe from PLID {lid:#06x}");
            gpu.sent_probe = Some((request_id, now + PROBE_RETRY_DELAY));
        }
        Ok(())
    }

    fn probe_source(&self, root: usize, gpu: usize, trained: u32) -> Option<(u16, u16)> {
        let manager_lid = usize::from(self.hosts[root].lid);
        self.gpus[gpu]
            .ports
            .iter()
            .zip(self.board.layout.ports()[gpu])
            .enumerate()
            .find_map(|(index, (port, (switch, _)))| {
                let switch = usize::from(switch);
                let exit = if switch == root {
                    CX7_LINK
                } else {
                    SWITCH_LINK
                };
                let reachable = trained & (1 << index) != 0
                    && port.state == 4
                    && port.lid != 0
                    && self.switches[switch].lft.get(manager_lid) == Some(&exit);
                if !reachable {
                    return None;
                }
                self.gpus[gpu]
                    .partition
                    .filter(|pkey| port.pkeys.contains(pkey))
                    .map(|pkey| (port.lid, pkey))
            })
    }

    fn gsi(&mut self, root: usize, lid: u16, packet: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        let (target, ingress) = self.route(root, lid)?;
        match target {
            Target::Gpu(module) => {
                if matches!(
                    half(packet, 16),
                    MC_TEAM_SETUP_RESPONSE | GPU_MULTICAST_REMAP
                ) && self.manager != Some(root)
                {
                    return None;
                }
                let gpu = &mut self.gpus[module];
                let port = &gpu.ports[usize::from(ingress - 1)];
                if port.lid != lid
                    && !gpu
                        .anycast_lids
                        .iter()
                        .any(|&entry| entry & ALID_MASK == u32::from(lid))
                {
                    return None;
                }
                gpu.gsi(packet, &self.board.gpu(module))
            }
            Target::Switch(index) if packet[1] == NVLINK_REDUCTION_MGMT_CLASS => {
                self.switches[index].reduction.as_mut()?.mad(packet)
            }
            _ => None,
        }
    }

    fn route(&self, mut index: usize, lid: u16) -> Option<(Target, u8)> {
        if lid == 0 {
            return None;
        }
        // A packet can cross the inter-switch link once before reaching its target.
        for _ in 0..SWITCHES {
            let switch = &self.switches[index];
            if switch.ports[0].lid == lid {
                return Some((Target::Switch(index), 0));
            }
            let port = *switch.lft.get(usize::from(lid))?;
            match Target::Switch(index).peer(port, self.board.layout)? {
                (Target::Switch(next), _) => index = next,
                (target, ingress) => return Some((target, ingress)),
            }
        }
        None
    }

    fn smp(&mut self, root: usize, packet: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        let message = Request::parse(packet)?;
        let hops = usize::from(packet[7]);
        if packet[1] != SUBNET_DIRECTED_ROUTE || packet[6] != 1 || !(1..64).contains(&hops) {
            return None;
        }
        let mut target = Target::Cx7(root);
        let mut ingress = 0;
        let mut return_path = [0; 64];
        for hop in 1..=hops {
            // A channel adapter (including a GPU) can terminate an SMP.
            // Only a switch can forward it to another hop.
            if hop != 1 && !matches!(target, Target::Switch(_)) {
                return None;
            }
            (target, ingress) = target.peer(packet[128 + hop], self.board.layout)?;
            return_path[hop] = ingress;
        }
        let result = match target {
            Target::Switch(_) | Target::Gpu(_)
                if (message.attribute, message.modifier, message.set)
                    == (CHASSIS_INFO, 0, false) =>
            {
                let serial = match self.board.layout {
                    Hgx::H100 | Hgx::H200 => unreachable!("Hopper HGX has no QM3 subnet"),
                    Hgx::B200 => b"VIRTUALGPU-B200",
                    Hgx::B300 => b"VIRTUALGPU-B300",
                    Hgx::Gr100 => b"VIRTUALGPU-R100",
                };
                Ok(chassis_info(serial))
            }
            Target::Cx7(index) => self.hosts[index].host_attribute(message),
            Target::Switch(index) => self.switches[index].attribute(message, ingress),
            Target::Gpu(index) => self.gpus[index].attribute(message, ingress),
        };
        if result.is_ok() && message.attribute == FABRIC_MANAGER_INFO && message.set {
            self.manager = (packet[64 + 7] != 0).then_some(root);
        }
        let mut response = message.reply(result);
        response[193..193 + hops].copy_from_slice(&return_path[1..=hops]);
        Some(response)
    }
}

struct GpuNode {
    model: Model,
    module: u8,
    guid: u64,
    ports: [Port; GPU_LINKS],
    anycast_lids: [u32; ANYCAST_LID_ENTRIES],
    anycast_lid_top: u8,
    sent_probe: Option<(u64, Instant)>,
    probe_handle: u64,
    partition: Option<u16>,
    remap: BTreeMap<(u8, u16), [u8; 10]>,
    multicast_remap: BTreeMap<(u8, u16), [u8; 10]>,
}

impl GpuNode {
    fn new(index: usize, model: Model) -> Self {
        let guid = GPU_GUID_BASE + (index as u64) * 0x20;
        Self {
            model,
            module: index as u8,
            guid,
            anycast_lids: [0; ANYCAST_LID_ENTRIES],
            anycast_lid_top: 0,
            sent_probe: None,
            probe_handle: 0,
            partition: None,
            remap: BTreeMap::new(),
            multicast_remap: BTreeMap::new(),
            ports: std::array::from_fn(|link| Port {
                node_guid: guid,
                cap_flags: HIERARCHY_INFO_CAP,
                port_guid: guid + link as u64 + 1,
                ..Port::default()
            }),
        }
    }

    fn anycast_lid(&self) -> Option<u16> {
        self.anycast_lids.iter().find_map(|&entry| {
            let lid = u16::try_from(entry & ALID_MASK).ok()?;
            (lid != 0).then_some(lid)
        })
    }

    fn architecture(&self) -> u32 {
        match self.model {
            Model::Gr100 => GR100_ARCH,
            _ => GB100_ARCH,
        }
    }

    fn probe_mad(&self, request_id: u64, inband: &[u8], pkey: u16) -> [u8; MAD_SIZE] {
        // The NVLink management class carries the probe in a MAD.
        // The integer fields in the MAD are in network byte order.
        let mut packet = [0; MAD_SIZE];
        packet[..4].copy_from_slice(&[1, NVLINK_MGMT_CLASS, 1, 2]);
        packet[8..16].copy_from_slice(&request_id.to_be_bytes());
        packet[16..18].copy_from_slice(&GPU_PROBE_REQUEST.to_be_bytes());
        let payload = &mut packet[24..];
        payload[4] = self.module;
        payload[6..8].copy_from_slice(&2u16.to_be_bytes());
        payload[0x10..0x18].copy_from_slice(&self.guid.to_be_bytes());
        payload[0x18..0x20].copy_from_slice(&request_id.to_be_bytes());
        payload[0x20..0x28]
            .copy_from_slice(&u64::from_le_bytes(inband[..8].try_into().unwrap()).to_be_bytes());
        payload[0x28..0x38].copy_from_slice(&inband[9..25]);
        payload[0x38] = self.module;
        payload[0x3c..0x40].copy_from_slice(&self.architecture().to_be_bytes());
        payload[0x40..0x44]
            .copy_from_slice(&u32::from_le_bytes(inband[41..45].try_into().unwrap()).to_be_bytes());
        for (new, old) in [(0x44, 25), (0x4c, 33)] {
            payload[new..new + 8].copy_from_slice(
                &u64::from_le_bytes(inband[old..old + 8].try_into().unwrap()).to_be_bytes(),
            );
        }
        payload[0x58..0x5b].copy_from_slice(&inband[45..48]);
        payload[0x5b..0x5d].copy_from_slice(&pkey.to_be_bytes());
        packet
    }

    fn gsi(&mut self, packet: &[u8; MAD_SIZE], endpoint: &GpuEndpoint) -> Option<[u8; MAD_SIZE]> {
        let attribute = half(packet, 16);
        if packet[..3] != [1, NVLINK_MGMT_CLASS, 1] || packet[3] & 0x80 != 0 {
            return None;
        }
        let mut response = *packet;
        response[3] = 0x81;
        response[4..6].fill(0);
        response[24..].fill(0);
        match (attribute, packet[3]) {
            (CLASS_PORT_INFO, 1) => {
                response[24..26].copy_from_slice(&[1, 1]);
                response[64..72].copy_from_slice(&self.guid.to_be_bytes());
            }
            (GPU_GENERAL_INFO, 1) => self.general_info(&mut response),
            (GPU_PORT_ENTRIES, 1) => self.port_entries(&mut response),
            (GPU_UNICAST_REMAP | GPU_MULTICAST_REMAP, 1 | 2) => {
                self.program_remap(packet, &mut response, attribute == GPU_MULTICAST_REMAP);
            }
            (MC_TEAM_SETUP_RESPONSE, 1 | 2) => {
                if self.multicast_response(packet, endpoint) {
                    response[24..0x4e].copy_from_slice(&packet[24..0x4e]);
                } else {
                    response[5] = INVALID_FIELD;
                }
            }
            (GPU_PROBE_RESPONSE, 2) => {
                if !self.probe_response(&packet[24..], endpoint) {
                    response[5] = INVALID_FIELD;
                }
            }
            _ => response[5] = UNSUPPORTED,
        }
        Some(response)
    }

    fn probe_response(&mut self, payload: &[u8], endpoint: &GpuEndpoint) -> bool {
        let word = |offset| u32::from_be_bytes(payload[offset..offset + 4].try_into().unwrap());
        let wide = |offset| u64::from_be_bytes(payload[offset..offset + 8].try_into().unwrap());
        let request_id = wide(0x18);
        let status = word(8);
        if self.sent_probe.map(|(id, _)| id) != Some(request_id) || wide(0x10) != self.guid {
            return false;
        }
        let lids = self.anycast_lid().and_then(|alid| {
            self.remap
                .values()
                .find(|entry| half(*entry, 4) == alid)
                .map(|entry| (u32::from(half(entry, 0)), alid))
        });
        // Translate the management datagram to the packed GSP in-band response
        // from nvlink_inband_msg.h. The MAD expresses addresses in 4 GiB units.
        let mut body = [0; PROBE_RESPONSE_SIZE];
        body[..8].copy_from_slice(&wide(0x20).to_le_bytes()); // GPU handle.
        body[8..12].copy_from_slice(&word(0x3c).to_le_bytes()); // GFID.
        body[12..20].copy_from_slice(&wide(0x28).to_le_bytes()); // FM capabilities.
        body[20..36].copy_from_slice(&payload[0x64..0x74]); // Cluster UUID.
        body[36..38].copy_from_slice(&half(payload, 0x38).to_le_bytes());
        for (to, from) in [(38, 0x44), (46, 0x4c), (54, 0x50), (62, 0x54)] {
            body[to..to + 8].copy_from_slice(&(u64::from(word(from)) << 32).to_le_bytes());
        }
        body[70..74].copy_from_slice(&(wide(0x30) as u32).to_le_bytes()); // Reduced links.
        body[74..78].copy_from_slice(&word(0x40).to_le_bytes()); // Clique.
        body[78..82].copy_from_slice(&word(0x78).to_le_bytes()); // Fabric health.
        body[82..86].copy_from_slice(&word(0x48).to_le_bytes()); // EGM high address.
        body[86] = payload[0x7c]; // Maximum reduced bandwidth links.
        if let Some((clid, _)) = lids {
            body[87..91].copy_from_slice(&clid.to_le_bytes());
        }
        let accepted = endpoint.receive_managed_probe(request_id, status, &body, lids);
        if accepted && status == 0 {
            self.probe_handle = wide(0x20);
        }
        log::debug!(
            "GPU module {} probe response {request_id:#x}: status {status:#x}, LIDs {lids:?}, accepted {accepted}",
            self.module,
        );
        accepted
    }

    fn general_info(&self, response: &mut [u8; MAD_SIZE]) {
        response[0x18..0x1c].copy_from_slice(&1u32.to_be_bytes()); // Protocol version 1.12.
        response[0x1c..0x20].copy_from_slice(&12u32.to_be_bytes());
        response[0x24..0x2c].copy_from_slice(&self.guid.to_be_bytes());
        response[0x34..0x38].copy_from_slice(&self.architecture().to_be_bytes());
        response[0x38..0x3c].copy_from_slice(&0x1f0u32.to_be_bytes()); // Architecture mask.
        let mask = |state| {
            self.ports
                .iter()
                .enumerate()
                .filter(|(_, port)| port.state >= state)
                .fold(0u64, |mask, (index, _)| mask | (1 << index))
                .to_be_bytes()
        };
        response[0x44..0x4c].copy_from_slice(&mask(2)); // Discovered links.
        response[0x4c..0x54].copy_from_slice(&mask(4)); // Active links.
        response[0x77] = 1; // Chassis slot.
        response[0x79] = 1; // GPU baseboard.
        response[0x7a] = 1; // Compute slot.
        response[0x7b] = 1; // Compute node.
        response[0x7c] = self.module;
    }

    fn port_entries(&self, response: &mut [u8; MAD_SIZE]) {
        response[0x1c] = self.module;
        response[0x24..0x28].copy_from_slice(&(GPU_LINKS as u32).to_be_bytes());
        for (index, port) in self.ports.iter().enumerate() {
            let offset = 0x28 + index * 4;
            response[offset..offset + 2].copy_from_slice(&((index + 1) as u16).to_be_bytes());
            response[offset + 2..offset + 4].copy_from_slice(&port.lid.to_be_bytes());
        }
    }

    fn program_remap(
        &mut self,
        request: &[u8; MAD_SIZE],
        response: &mut [u8; MAD_SIZE],
        multicast: bool,
    ) {
        const ENTRIES: usize = 20;
        const ENTRY_SIZE: usize = 10;
        const ENTRY_START: usize = 0x28;
        let count = usize::from(request[0x24]);
        if count > ENTRIES {
            response[5] = INVALID_FIELD;
            return;
        }
        response[0x1c] = self.module;
        response[0x24..0x28].copy_from_slice(&request[0x24..0x28]);
        let set = request[3] == 2;
        if set && !multicast {
            let partition = half(request, 0x26);
            self.partition = (partition != 0).then_some(partition);
        }
        let table = if multicast {
            response[0xf0..].copy_from_slice(&request[0xf0..]);
            &mut self.multicast_remap
        } else {
            &mut self.remap
        };
        for index in 0..count {
            let offset = ENTRY_START + index * ENTRY_SIZE;
            let key = (request[offset + 8], half(request, offset));
            if set {
                let entry = request[offset..offset + ENTRY_SIZE].try_into().unwrap();
                table.insert(key, entry);
            }
            if let Some(entry) = table.get(&key) {
                response[offset..offset + ENTRY_SIZE].copy_from_slice(entry);
            }
        }
        if count != 0 {
            log::debug!(
                "Blackwell module {} {} remap: modifier {:#010x}, flags {:02x?}, entries {:02x?}",
                self.module,
                if multicast { "multicast" } else { "unicast" },
                u32::from_be_bytes(request[20..24].try_into().unwrap()),
                &request[0x24..0x28],
                &request[ENTRY_START..ENTRY_START + count * ENTRY_SIZE],
            );
        }
    }

    fn attribute(&mut self, message: Request<'_>, ingress: u8) -> AttributeResult {
        match (message.attribute, message.modifier, message.set) {
            (NODE_INFO | NODE_DESCRIPTION, 0, false) => Ok(node_data(
                message.attribute,
                Node::Gpu {
                    model: self.model,
                    guid: self.guid,
                    port_guid: self.ports[usize::from(ingress - 1)].port_guid,
                    local: ingress,
                },
            )),
            (GENERAL_INFO, CAPABILITY_MASK, false) => {
                Ok(capabilities(EXTENDED_NODE_INFO_CAP, 0, CHASSIS_INFO_CAP))
            }
            (HIERARCHY_INFO, port, false) if (port as usize) <= GPU_LINKS => {
                let port = if port == 0 { ingress } else { port as u8 };
                Ok(hierarchy_info(
                    self.module,
                    1,
                    Some((HierarchyPort::Gpu, port - 1)),
                ))
            }
            (EXTENDED_NODE_INFO, 0, _) => self.extended_node_info(message),
            (ANYCAST_LID_INFO, 0, _) => self.anycast_lid_info(message),
            (PORT_INFO, port, _) if port as usize <= GPU_LINKS => {
                let port = if port == 0 { ingress } else { port as u8 };
                self.ports[usize::from(port - 1)].port_info(message, ingress)
            }
            (PKEY_TABLE, block, _) => {
                self.ports[usize::from(ingress - 1)].pkey_table(message, block)
            }
            _ => Err(UNSUPPORTED),
        }
    }

    fn extended_node_info(&mut self, message: Request<'_>) -> AttributeResult {
        // ib_extended_node_info defines the AnycastLID capacity and active size.
        if message.set {
            let top = message.packet[64 + 13];
            if usize::from(top) > ANYCAST_LID_ENTRIES {
                return Err(INVALID_FIELD);
            }
            self.anycast_lid_top = top;
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        data[13] = self.anycast_lid_top;
        data[14] = ANYCAST_LID_ENTRIES as u8;
        data[15] = 1; // Extended node type GPU.
        Ok(data)
    }

    fn anycast_lid_info(&mut self, message: Request<'_>) -> AttributeResult {
        // Each SMP_AnycastLIDInfo entry contains a 20-bit LID and 8-bit properties.
        const RESERVED: u32 = 0x00f0_0000;
        if message.set {
            let entries = std::array::from_fn(|index| {
                let offset = 64 + index * 4;
                u32::from_be_bytes(message.packet[offset..offset + 4].try_into().unwrap())
            });
            if entries.iter().any(|entry| entry & RESERVED != 0) {
                return Err(INVALID_FIELD);
            }
            self.anycast_lids = entries;
            log::debug!(
                "GPU node {:#018x} assigned AnycastLID entries {entries:#x?}",
                self.guid
            );
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        for (slot, entry) in data.chunks_exact_mut(4).zip(self.anycast_lids) {
            slot.copy_from_slice(&entry.to_be_bytes());
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod port_drain;
    mod registration_probe;
    mod switch_port_state;

    fn request(path: &[u8], attribute: u16, modifier: u32) -> [u8; MAD_SIZE] {
        let mut packet = [0; MAD_SIZE];
        packet[..4].copy_from_slice(&[1, SUBNET_DIRECTED_ROUTE, 1, 1]);
        packet[6..8].copy_from_slice(&[1, path.len() as u8]);
        packet[16..18].copy_from_slice(&attribute.to_be_bytes());
        packet[20..24].copy_from_slice(&modifier.to_be_bytes());
        packet[129..129 + path.len()].copy_from_slice(path);
        packet
    }

    #[test]
    fn discovers_the_same_gpu_from_both_switches() {
        let board = Arc::new(HgxFabric::new(crate::fabric::Hgx::B200));
        let mut subnet = Qm3Subnet::new(board);
        let port = subnet.smp(0, &request(&[1], PORT_INFO, 3)).unwrap();
        assert_eq!(port[64 + 28], CX7_LINK);
        let first = subnet.smp(0, &request(&[1, 3], NODE_INFO, 0)).unwrap();
        let second = subnet
            .smp(0, &request(&[1, SWITCH_LINK, 2], NODE_INFO, 0))
            .unwrap();
        assert_eq!(first[76..84], second[76..84]);
        assert_ne!(first[84..92], second[84..92]);
        assert_eq!(first[193..195], [CX7_LINK, 3]);
        assert_eq!(second[193..196], [CX7_LINK, SWITCH_LINK, 1]);
    }

    #[test]
    fn rubin_subnet_exposes_only_cabled_gpu_ports() {
        let board = Arc::new(HgxFabric::new(Hgx::Gr100));
        let mut subnet = Qm3Subnet::new(board);
        for (port, expected) in [(3, 0x42), (9, 0x42), (70, 0x41)] {
            let reply = subnet.smp(0, &request(&[1], PORT_INFO, port)).unwrap();
            assert_eq!(reply[64 + 32], expected);
        }
        let gpu0 = subnet.smp(0, &request(&[1, 3], NODE_INFO, 0)).unwrap();
        let gpu1 = subnet.smp(0, &request(&[1, 9], NODE_INFO, 0)).unwrap();
        assert_ne!(&gpu0[76..84], &gpu1[76..84]);
        assert_eq!(half(&gpu0, 64 + 30), 0x3041);
        assert_eq!(half(&gpu1, 64 + 30), 0x3041);
        assert!(subnet.smp(0, &request(&[1, 70], NODE_INFO, 0)).is_none());
    }

    #[test]
    fn rail_filter_write_applies_only_to_selected_ingress_ports() {
        let board = Arc::new(HgxFabric::new(crate::fabric::Hgx::B200));
        let mut subnet = Qm3Subnet::new(board);
        let mut write = request(&[1], RAIL_FILTER_CONFIG, 0);
        write[3] = 2;
        write[65..68].copy_from_slice(&[2, 0, 4]); // Enable unicast on VL 2.
        write[83] = 1 << 3; // Ingress port 3.
        write[115] = 1 << 7; // Egress port 7.
        assert_eq!(subnet.smp(0, &write).unwrap()[5], 0);

        let port = subnet
            .smp(0, &request(&[1], RAIL_FILTER_CONFIG, 3))
            .unwrap();
        assert_eq!(&port[65..68], &[2, 0, 4]);
        assert_eq!(port[115], 1 << 7);
        let adjacent = subnet
            .smp(0, &request(&[1], RAIL_FILTER_CONFIG, 4))
            .unwrap();
        let other = subnet
            .smp(1, &request(&[1], RAIL_FILTER_CONFIG, 3))
            .unwrap();
        assert_eq!(adjacent[65], 0);
        assert_eq!(other[65], 0);
    }
}
