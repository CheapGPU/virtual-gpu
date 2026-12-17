/* SPDX-License-Identifier: MIT */

// SMP attribute layouts follow ib_smi.h and rdma-core's libibmad fields.
mod reduction;
mod subnet;

pub(crate) use subnet::{ManagementPort, Qm3Subnet};
pub(crate) const MAD_SIZE: usize = 256;
const ATTRIBUTE_SIZE: usize = 64;
const SUBNET_DIRECTED_ROUTE: u8 = 0x81;
const NODE_DESCRIPTION: u16 = 0x0010;
const NODE_INFO: u16 = 0x0011;
const SWITCH_INFO: u16 = 0x0012;
const PORT_INFO: u16 = 0x0015;
const PKEY_TABLE: u16 = 0x0016;
const LINEAR_FORWARDING_TABLE: u16 = 0x0019;
const GENERAL_INFO: u16 = 0xff17;
const HIERARCHY_INFO: u16 = 0x001e;
const HIERARCHY_INFO_CAP: u32 = 1 << 31; // PortInfo capability mask.
const MLNX_EXTENDED_PORT_INFO: u16 = 0xff90;
const MLNX_EXTENDED_PORT_INFO_CAP: u32 = 1 << 9;
const CHASSIS_INFO: u16 = 0xff18;
const CHASSIS_INFO_CAP: u32 = 1 << 8; // Third GeneralInfo capability word.
const LINEAR_FORWARDING_TABLE_SPLIT: u16 = 0xff26;
const EXTENDED_NODE_INFO: u16 = 0xff91;
const CONTAIN_AND_DRAIN_INFO: u16 = 0xff87;
const CONTAIN_AND_DRAIN_STATE: u16 = 0xff88;
const RAIL_FILTER_CONFIG: u16 = 0xff8a;
const FABRIC_MANAGER_INFO: u16 = 0xff8e;
const CAPABILITY_MASK: u32 = 4;
// The third GeneralInfo capability word advertises FabricManagerInfo.
const FABRIC_MANAGER_INFO_CAP: u32 = 1 << 4;
const LFT_SPLIT_CAP: u32 = 1 << 17; // Second capability word.
const REDUCTION_MANAGEMENT_CAP: u32 = 1 << 23; // Second capability word.
const CONTAIN_AND_DRAIN_CAP: u32 = 1 << 27; // Second capability word.
const RAIL_FILTER_CAP: u32 = 1 << 24; // Second capability word.
const UNSUPPORTED: u8 = 0x0c;
const INVALID_FIELD: u8 = 0x1c;
const PKEY_ENTRIES: u16 = 128;
const STANDALONE_LFT_ENTRIES: usize = 256;
const UNICAST_LFT_ENTRIES: usize = 0xc000;
const NO_ROUTE: u8 = 0xff;
const HOST_GUID: u64 = 0x0200_0000_0000_0001;
const HOST_PORT_GUID: u64 = 0x0200_0000_0000_0002;
const SWITCH_GUID: u64 = 0x0200_0000_0000_0100;
pub(crate) const PREFIX: u64 = 0xfe80_0000_0000_0000;
pub(crate) const DEFAULT_PKEY: u16 = 0xffff;

pub(crate) struct Port {
    pub(crate) node_guid: u64,
    pub(crate) port_guid: u64,
    pub(crate) cap_flags: u32,
    pub(crate) lid: u16,
    pub(crate) sm_lid: u16,
    pub(crate) state: u8,
    link_present: bool,
    pub(crate) lmc: u8,
    pub(crate) sm_sl: u8,
    pub(crate) subnet_timeout: u8,
    partition_enforcement: u8,
    admin_state: u8,
    rail_filter: RailFilter,
    pkeys: [u16; PKEY_ENTRIES as usize],
}

impl Default for Port {
    fn default() -> Self {
        let mut pkeys = [0; PKEY_ENTRIES as usize];
        pkeys[0] = DEFAULT_PKEY;
        Self {
            node_guid: HOST_GUID,
            port_guid: HOST_PORT_GUID,
            cap_flags: 0,
            lid: 0,
            sm_lid: 0,
            state: 2, // Init.
            link_present: true,
            lmc: 0,
            sm_sl: 0,
            subnet_timeout: 0,
            partition_enforcement: 0,
            admin_state: 1,
            rail_filter: RailFilter::default(),
            pkeys,
        }
    }
}

impl Port {
    pub(crate) fn management_host(index: u8) -> Self {
        let offset = u64::from(index) * 2;
        Self {
            node_guid: HOST_GUID + offset,
            port_guid: HOST_PORT_GUID + offset,
            ..Self::default()
        }
    }

    pub(crate) fn pkey(&self, index: usize) -> Option<u16> {
        self.pkeys.get(index).copied()
    }

    pub(crate) fn smp(&mut self, request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        if request[7] != 0 {
            return None;
        }
        let message = Request::parse(request)?;
        let result = self.host_attribute(message);
        Some(message.reply(result))
    }

    fn host_attribute(&mut self, message: Request<'_>) -> AttributeResult {
        match (message.attribute, message.modifier, message.set) {
            (PORT_INFO, 0 | 1, _) => self.port_info(message, 1),
            (PKEY_TABLE, block, _) => self.pkey_table(message, block),
            (NODE_INFO | NODE_DESCRIPTION, 0, false) => {
                Ok(node_data(message.attribute, Node::Host(self)))
            }
            (GENERAL_INFO, CAPABILITY_MASK, false) => Ok(capabilities(0, 0, 0)),
            _ => Err(UNSUPPORTED),
        }
    }

    fn port_info(&mut self, message: Request<'_>, port: u8) -> AttributeResult {
        if message.set {
            let data = &message.packet[64..128];
            let lid = half(data, 16);
            let sm_lid = half(data, 18);
            let state = data[32] & 0xf;
            if lid >= 0xc000 || sm_lid >= 0xc000 || state > 4 {
                return Err(INVALID_FIELD);
            }
            self.lid = lid;
            self.sm_lid = sm_lid;
            if self.link_present && state != 0 {
                self.state = state;
            }
            self.lmc = data[34] & 7;
            self.sm_sl = data[36] & 0xf;
            self.subnet_timeout = data[51] & 0x1f;
            self.partition_enforcement = data[43] & 0x0f;
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        data[8..16].copy_from_slice(&PREFIX.to_be_bytes());
        data[16..18].copy_from_slice(&self.lid.to_be_bytes());
        data[18..20].copy_from_slice(&self.sm_lid.to_be_bytes());
        data[20..24].copy_from_slice(&self.cap_flags.to_be_bytes());
        data[28..32].copy_from_slice(&[port, 2, 2, 2]);
        data[32] = 0x40 | self.state; // QDR compatibility speed.
                                      // A cabled port is physically LinkUp. An unused port is Polling.
        data[33] = if self.link_present { 0x52 } else { 0x22 };
        data[34] = self.lmc;
        data[35] = 0x44;
        data[36] = 0x50 | self.sm_sl; // Neighbor MTU 4096.
        data[37] = 0x10; // One data VL.
        data[41] = 5; // Maximum MTU 4096.
        data[43] = 0x10 | self.partition_enforcement; // One operational VL.
        data[51] = self.subnet_timeout;
        Ok(data)
    }

    fn pkey_table(&mut self, message: Request<'_>, block: u32) -> AttributeResult {
        const PER_BLOCK: usize = ATTRIBUTE_SIZE / 2;
        if block >= u32::from(PKEY_ENTRIES) / PER_BLOCK as u32 {
            return Err(INVALID_FIELD);
        }
        let first = block as usize * PER_BLOCK;
        let keys = &mut self.pkeys[first..first + PER_BLOCK];
        let mut data = [0; ATTRIBUTE_SIZE];
        for (i, key) in keys.iter_mut().enumerate() {
            if message.set {
                *key = half(message.packet, 64 + i * 2);
            }
            data[i * 2..i * 2 + 2].copy_from_slice(&key.to_be_bytes());
        }
        Ok(data)
    }
}

pub(crate) struct ManagementSwitch {
    ports: Vec<Port>,
    guid: u64,
    ingress: u8,
    fabric_manager: Option<FabricManagerInfo>,
    position: u8,
    lft: Vec<u8>,
    lft_ranges: Option<LidRanges>,
    lft_top: u16,
    containment: Option<Containment>,
    reduction: Option<reduction::Reduction>,
    lifetime: u8,
    port_state_change: bool,
}

impl Default for ManagementSwitch {
    fn default() -> Self {
        Self {
            ports: (0..2).map(|_| Port::default()).collect(),
            guid: SWITCH_GUID,
            ingress: 1,
            fabric_manager: None,
            position: 0,
            lft: vec![NO_ROUTE; STANDALONE_LFT_ENTRIES],
            lft_ranges: None,
            lft_top: 0,
            containment: None,
            reduction: None,
            lifetime: 0,
            port_state_change: false,
        }
    }
}

impl ManagementSwitch {
    pub(crate) fn qm3(index: u8, gpu_ports: u128) -> Self {
        // Port 0 is the switch management endpoint. Port 73 attaches the CX7.
        let present_ports = gpu_ports | 1 | (1 << subnet::CX7_LINK) | (1 << subnet::SWITCH_LINK);
        Self {
            ports: (0..=subnet::SWITCH_LINK)
                .map(|port| {
                    let link_present = present_ports & (1 << port) != 0;
                    Port {
                        cap_flags: HIERARCHY_INFO_CAP,
                        state: if link_present { 2 } else { 1 },
                        link_present,
                        ..Port::default()
                    }
                })
                .collect(),
            position: index,
            guid: SWITCH_GUID + u64::from(index),
            ingress: subnet::CX7_LINK,
            fabric_manager: Some(FabricManagerInfo::default()),
            lft: vec![NO_ROUTE; UNICAST_LFT_ENTRIES],
            lft_ranges: Some(LidRanges::default()),
            containment: Some(Containment::default()),
            reduction: Some(reduction::Reduction::default()),
            ..Self::default()
        }
    }

    pub(crate) fn smp(&mut self, request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        if request[1] != SUBNET_DIRECTED_ROUTE || request[6..8] != [1, 1] || request[129] != 1 {
            return None;
        }
        let message = Request::parse(request)?;
        let result = self.attribute(message, self.ingress);
        let mut response = message.reply(result);
        response[193] = self.ingress; // Return path starts on the switch ingress port.
        Some(response)
    }

    fn attribute(&mut self, message: Request<'_>, ingress: u8) -> AttributeResult {
        match (message.attribute, message.modifier, message.set) {
            (NODE_INFO | NODE_DESCRIPTION, 0, false) => {
                Ok(node_data(message.attribute, Node::Switch(self, ingress)))
            }
            (SWITCH_INFO, 0, _) => self.switch_info(message),
            (GENERAL_INFO, CAPABILITY_MASK, false) => Ok(capabilities(
                if self.fabric_manager.is_some() {
                    MLNX_EXTENDED_PORT_INFO_CAP
                } else {
                    0
                },
                if self.lft_ranges.is_some() {
                    LFT_SPLIT_CAP | CONTAIN_AND_DRAIN_CAP | RAIL_FILTER_CAP
                } else {
                    0
                } | if self.reduction.is_some() {
                    REDUCTION_MANAGEMENT_CAP
                } else {
                    0
                },
                if self.fabric_manager.is_some() {
                    FABRIC_MANAGER_INFO_CAP | CHASSIS_INFO_CAP
                } else {
                    0
                },
            )),
            (HIERARCHY_INFO, port, false)
                if self.fabric_manager.is_some() && (port as usize) < self.ports.len() =>
            {
                let port = port as u8;
                let link = match port {
                    0 => None,
                    subnet::CX7_LINK => Some((HierarchyPort::ExternalFnm, port)),
                    subnet::SWITCH_LINK => Some((HierarchyPort::InternalFnm, port)),
                    _ => Some((HierarchyPort::Access, port)),
                };
                Ok(hierarchy_info(self.position, 2, link))
            }
            (MLNX_EXTENDED_PORT_INFO, port, _)
                if self.fabric_manager.is_some() && (port as usize) < self.ports.len() =>
            {
                let mut data = [0; ATTRIBUTE_SIZE];
                // The two service links carry fabric management traffic.
                if matches!(port as u8, subnet::CX7_LINK | subnet::SWITCH_LINK) {
                    data[0x2c] = 0x80; // IsFNMPort.
                }
                let port_state = &mut self.ports[port as usize];
                if message.set && message.packet[64 + 3] & 2 != 0 {
                    let state = (message.packet[64 + 17] >> 1) & 7;
                    if !(1..=3).contains(&state) {
                        return Err(INVALID_FIELD);
                    }
                    if state != port_state.admin_state {
                        port_state.admin_state = state;
                        port_state.state = if port_state.link_present && state == 1 {
                            2
                        } else {
                            1
                        };
                        self.port_state_change = true;
                    }
                }
                data[17] = port_state.admin_state << 1;
                Ok(data)
            }
            (CONTAIN_AND_DRAIN_INFO | CONTAIN_AND_DRAIN_STATE, 0, _) => {
                let containment = self.containment.as_mut().ok_or(UNSUPPORTED)?;
                containment.access(message, self.ports.len())
            }
            (RAIL_FILTER_CONFIG, port, _)
                if self.containment.is_some() && (port as usize) < self.ports.len() =>
            {
                self.rail_filter(message)
            }
            (LINEAR_FORWARDING_TABLE_SPLIT, 0, _) => {
                self.lft_ranges.as_mut().ok_or(UNSUPPORTED)?.access(message)
            }
            (FABRIC_MANAGER_INFO, 0, _) => self
                .fabric_manager
                .as_mut()
                .map_or(Err(UNSUPPORTED), |info| Ok(info.access(message))),
            (PORT_INFO, port, _) if (port as usize) < self.ports.len() => {
                let port_state = &mut self.ports[port as usize];
                let previous = port_state.state;
                // PortInfo.LocalPortNum is the ingress port used by the SMP.
                // Discovery skips that port while following the other links.
                let result = port_state.port_info(message, ingress);
                self.port_state_change |= previous != port_state.state;
                result
            }
            (PKEY_TABLE, modifier, _) if ((modifier >> 16) as usize) < self.ports.len() => {
                self.ports[(modifier >> 16) as usize].pkey_table(message, modifier & 0xffff)
            }
            (LINEAR_FORWARDING_TABLE, block, _) => self.linear_forwarding_table(message, block),
            _ => Err(UNSUPPORTED),
        }
    }

    fn rail_filter(&mut self, message: Request<'_>) -> AttributeResult {
        // All QM3 ports fit in the first ingress and egress mask blocks.
        let mut data = [0; ATTRIBUTE_SIZE];
        let port = message.modifier as usize;
        let ingress = if message.set {
            let payload = &message.packet[64..128];
            if payload[1] & !3 != 0 || payload[2] & 0x80 != 0 {
                return Err(INVALID_FIELD);
            }
            let ingress = u128::from_be_bytes(payload[4..20].try_into().unwrap());
            let filter = RailFilter {
                flags: payload[1],
                lanes: half(payload, 2),
                egress: payload[20..52].try_into().unwrap(),
            };
            for (index, port) in self.ports.iter_mut().enumerate().skip(1) {
                if ingress & (1 << index) != 0 {
                    port.rail_filter = filter;
                }
            }
            (ingress, filter)
        } else {
            let filter = self.ports[port].rail_filter;
            let ingress = self
                .ports
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, port)| port.rail_filter == filter)
                .fold(0u128, |mask, (index, _)| mask | (1 << index));
            (ingress, filter)
        };
        let (mask, filter) = ingress;
        data[1] = filter.flags;
        data[2..4].copy_from_slice(&filter.lanes.to_be_bytes());
        data[4..20].copy_from_slice(&mask.to_be_bytes());
        data[20..52].copy_from_slice(&filter.egress);
        Ok(data)
    }

    fn switch_info(&mut self, message: Request<'_>) -> AttributeResult {
        if message.set {
            let data = &message.packet[64..128];
            let lft_top = half(data, 6);
            if usize::from(lft_top) >= self.lft.len() {
                return Err(INVALID_FIELD);
            }
            self.lft_top = lft_top;
            self.lifetime = data[11] >> 3;
            if data[11] & 4 != 0 {
                self.port_state_change = false;
            }
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        data[..2].copy_from_slice(&(self.lft.len() as u16).to_be_bytes());
        data[6..8].copy_from_slice(&self.lft_top.to_be_bytes());
        data[11] = (self.lifetime << 3) | (u8::from(self.port_state_change) << 2);
        if self.containment.is_some() {
            data[14..16].copy_from_slice(&PKEY_ENTRIES.to_be_bytes());
        }
        Ok(data)
    }

    fn linear_forwarding_table(&mut self, message: Request<'_>, block: u32) -> AttributeResult {
        if block as usize >= self.lft.len() / ATTRIBUTE_SIZE {
            return Err(INVALID_FIELD);
        }
        let first = block as usize * ATTRIBUTE_SIZE;
        let entries = &mut self.lft[first..first + ATTRIBUTE_SIZE];
        if message.set {
            let data = &message.packet[64..128];
            if !data
                .iter()
                .all(|&port| port == NO_ROUTE || usize::from(port) < self.ports.len())
            {
                return Err(INVALID_FIELD);
            }
            entries.copy_from_slice(data);
        }
        Ok(entries.try_into().unwrap())
    }
}

#[derive(Clone, Copy)]
struct LidRange {
    start: u32,
    capacity: u32,
    top: u32,
}

struct LidRanges([LidRange; 3]);

impl Default for LidRanges {
    fn default() -> Self {
        // Give the subnet manager room for ordinary LIDs and GPU anycast LIDs.
        // The split can be reconfigured through LinearForwardingTableSplit.
        Self([
            LidRange {
                start: 1,
                capacity: 0x7ff,
                top: 0,
            },
            LidRange {
                start: 0x800,
                capacity: 0x800,
                top: 0x7ff,
            },
            LidRange {
                start: 0x1000,
                capacity: 0xb000,
                top: 0xfff,
            },
        ])
    }
}

impl LidRanges {
    fn access(&mut self, message: Request<'_>) -> AttributeResult {
        const LID_BITS: u32 = 0x000f_ffff;
        if message.set {
            let ranges: [LidRange; 3] = std::array::from_fn(|index| {
                let first = 64 + index * 12;
                let field = |offset| {
                    u32::from_be_bytes(
                        message.packet[first + offset..first + offset + 4]
                            .try_into()
                            .unwrap(),
                    )
                };
                LidRange {
                    start: field(0),
                    capacity: field(4),
                    top: field(8),
                }
            });
            for (index, range) in ranges.iter().enumerate() {
                let end = range
                    .start
                    .checked_add(range.capacity)
                    .ok_or(INVALID_FIELD)?;
                let empty_top = range.start.wrapping_sub(1) & LID_BITS;
                if end > UNICAST_LFT_ENTRIES as u32
                    || (range.top != empty_top && !(range.start..end).contains(&range.top))
                {
                    return Err(INVALID_FIELD);
                }
                if range.capacity > 0
                    && ranges[..index].iter().any(|other| {
                        other.capacity > 0
                            && range.start < other.start + other.capacity
                            && other.start < end
                    })
                {
                    return Err(INVALID_FIELD);
                }
            }
            self.0 = ranges;
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        for (wire, range) in data.chunks_exact_mut(12).zip(self.0) {
            wire[..4].copy_from_slice(&range.start.to_be_bytes());
            wire[4..8].copy_from_slice(&range.capacity.to_be_bytes());
            wire[8..12].copy_from_slice(&range.top.to_be_bytes());
        }
        Ok(data)
    }
}

#[derive(Default)]
struct FabricManagerInfo {
    state: u8,
    last_restart_secs: u64,
    since_restart_secs: u64,
}

impl FabricManagerInfo {
    fn access(&mut self, message: Request<'_>) -> [u8; ATTRIBUTE_SIZE] {
        let mut data = [0; ATTRIBUTE_SIZE];
        // SMP layout used by the NVLSM 2025.12 Fabric Manager IPC plugin.
        let input = &message.packet[64..128];
        if message.set {
            self.state = input[7];
            log::debug!("NVSwitch FabricManagerInfo state {:#04x}", self.state);
            self.last_restart_secs = u64::from_be_bytes(input[8..16].try_into().unwrap());
            self.since_restart_secs = u64::from_be_bytes(input[16..24].try_into().unwrap());
        }
        data[7] = self.state;
        data[8..16].copy_from_slice(&self.last_restart_secs.to_be_bytes());
        data[16..24].copy_from_slice(&self.since_restart_secs.to_be_bytes());
        data
    }
}

fn chassis_info(serial: &[u8; 15]) -> [u8; ATTRIBUTE_SIZE] {
    let mut data = [0; ATTRIBUTE_SIZE];
    data[4..4 + serial.len()].copy_from_slice(serial);
    data
}

#[derive(Clone, Copy)]
enum HierarchyPort {
    ExternalFnm = 1,
    InternalFnm = 2,
    Access = 5,
    Gpu = 6,
}

fn hierarchy_info(
    device: u8,
    board_type: u8,
    link: Option<(HierarchyPort, u8)>,
) -> [u8; ATTRIBUTE_SIZE] {
    let mut data = [0; ATTRIBUTE_SIZE];
    // Template 5 describes the physical port and the node's location.
    // Template 6 contains only the location records for switch port 0.
    let (template, first_record, offset) = if let Some((role, hardware_port)) = link {
        data[12..16].copy_from_slice(&[0, 0, role as u8, 0]);
        data[16..20].copy_from_slice(&[2, 0, 0, hardware_port]);
        (5u64, 13, 20)
    } else {
        (6, 0, 12)
    };
    data[..8].copy_from_slice(&template.to_be_bytes());
    data[10] = (((offset - 12) / 4 + 3) as u8) << 4;
    data[offset..offset + 4].copy_from_slice(&[first_record, 0, 0, device]);
    data[offset + 4..offset + 8].copy_from_slice(&[first_record + 1, 1, 1, board_type]);
    data[offset + 8..offset + 12].copy_from_slice(&[first_record + 2, 0, 0, 0]);
    data
}

fn capabilities(first: u32, second: u32, third: u32) -> [u8; ATTRIBUTE_SIZE] {
    let mut data = [0; ATTRIBUTE_SIZE];
    data[..4].copy_from_slice(&first.to_be_bytes());
    data[4..8].copy_from_slice(&second.to_be_bytes());
    data[8..12].copy_from_slice(&third.to_be_bytes());
    data
}

type AttributeResult = Result<[u8; ATTRIBUTE_SIZE], u8>;

#[derive(Clone, Copy)]
struct Request<'a> {
    packet: &'a [u8; MAD_SIZE],
    attribute: u16,
    modifier: u32,
    set: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RailFilter {
    flags: u8,
    lanes: u16,
    egress: [u8; 32],
}

struct Containment {
    policy: [u8; ATTRIBUTE_SIZE],
    drained: [bool; ATTRIBUTE_SIZE * 4],
}

impl Default for Containment {
    fn default() -> Self {
        Self {
            policy: [0; ATTRIBUTE_SIZE],
            drained: [false; ATTRIBUTE_SIZE * 4],
        }
    }
}

impl Containment {
    fn access(&mut self, message: Request<'_>, ports: usize) -> AttributeResult {
        // Each byte holds the ingress and egress actions for two ports.
        let fields = |index: usize| {
            let shift = ((index / 2 + 1) % 2) * 4 + (index % 2) * 2;
            (index / 4, shift)
        };
        let field_count = ports * 2;
        if message.set {
            let payload = &message.packet[64..128];
            let actions = (0..ATTRIBUTE_SIZE * 4).map(|index| {
                let (byte, shift) = fields(index);
                (index, (payload[byte] >> shift) & 3)
            });
            if actions
                .clone()
                .any(|(index, value)| value == 3 || (index >= field_count && value != 0))
            {
                log::debug!(
                    "Switch rejected containment attribute {:#06x} payload {payload:02x?}",
                    message.attribute
                );
                return Err(INVALID_FIELD);
            }
            if message.attribute == CONTAIN_AND_DRAIN_INFO {
                self.policy.copy_from_slice(payload);
            } else {
                for (index, value) in actions.take(field_count) {
                    if value != 0 {
                        self.drained[index] = value == 1;
                    }
                }
            }
        }
        if message.attribute == CONTAIN_AND_DRAIN_INFO {
            return Ok(self.policy);
        }
        let mut result = [0; ATTRIBUTE_SIZE];
        for (index, &drained) in self.drained[..field_count].iter().enumerate() {
            let (byte, shift) = fields(index);
            result[byte] |= (if drained { 1 } else { 2 }) << shift;
        }
        Ok(result)
    }
}

impl<'a> Request<'a> {
    fn parse(packet: &'a [u8; MAD_SIZE]) -> Option<Self> {
        if packet[0] != 1
            || !matches!(packet[1], 1 | SUBNET_DIRECTED_ROUTE)
            || packet[2] != 1
            || !matches!(packet[3], 1 | 2)
        {
            return None;
        }
        Some(Self {
            packet,
            attribute: half(packet, 16),
            modifier: u32::from_be_bytes(packet[20..24].try_into().unwrap()),
            set: packet[3] == 2,
        })
    }

    fn reply(self, result: AttributeResult) -> [u8; MAD_SIZE] {
        let mut response = *self.packet;
        response[3] = 0x81; // GetResponse.
        response[4] = if self.packet[1] == SUBNET_DIRECTED_ROUTE {
            0x80
        } else {
            0
        };
        response[5] = result.as_ref().err().copied().unwrap_or(0);
        response[64..128].copy_from_slice(&result.unwrap_or([0; ATTRIBUTE_SIZE]));
        response
    }
}

enum Node<'a> {
    Host(&'a Port),
    Switch(&'a ManagementSwitch, u8),
    Gpu {
        model: crate::gpu::Model,
        guid: u64,
        port_guid: u64,
        local: u8,
    },
}

fn node_data(attribute: u16, node: Node<'_>) -> [u8; ATTRIBUTE_SIZE] {
    let mut data = [0; ATTRIBUTE_SIZE];
    if attribute == NODE_DESCRIPTION {
        let name = match node {
            Node::Host(_) => "CX7 Bridge",
            Node::Switch(..) => "NVLink 5 NVSwitch",
            Node::Gpu { model, .. } => model.names().0,
        };
        let prefix = b"Virtual ";
        data[..prefix.len()].copy_from_slice(prefix);
        data[prefix.len()..prefix.len() + name.len()].copy_from_slice(name.as_bytes());
    } else {
        let (kind, node, port, ports, local, id, oui) = match node {
            Node::Host(host) => (
                1,
                host.node_guid,
                host.port_guid,
                1,
                1,
                0x1021u16,
                [0, 2, 0xc9],
            ),
            Node::Switch(switch, ingress) => (
                2,
                switch.guid,
                switch.guid,
                (switch.ports.len() - 1) as u8,
                ingress,
                0u16,
                [0, 0, 0],
            ),
            Node::Gpu {
                model,
                guid,
                port_guid,
                local,
            } => (
                1,
                guid,
                port_guid,
                super::GPU_LINKS as u8,
                local,
                model.identity().device,
                [0, 4, 0x4b],
            ),
        };
        data[..4].copy_from_slice(&[1, 1, kind, ports]);
        data[4..12].copy_from_slice(&node.to_be_bytes());
        data[12..20].copy_from_slice(&node.to_be_bytes());
        data[20..28].copy_from_slice(&port.to_be_bytes());
        data[28..30].copy_from_slice(&PKEY_ENTRIES.to_be_bytes());
        data[30..32].copy_from_slice(&id.to_be_bytes());
        data[36] = local;
        data[37..40].copy_from_slice(&oui);
    }
    data
}

fn half(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes(data[offset..offset + 2].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod lid_ranges;

    #[test]
    fn invalid_lft_write_preserves_the_installed_routes() {
        let mut switch = ManagementSwitch::default();
        let mut request = [0; MAD_SIZE];
        request[..4].copy_from_slice(&[1, SUBNET_DIRECTED_ROUTE, 1, 2]);
        request[6..8].copy_from_slice(&[1, 1]);
        request[16..18].copy_from_slice(&LINEAR_FORWARDING_TABLE.to_be_bytes());
        request[129] = 1;
        request[64..128].fill(NO_ROUTE);
        request[65] = 1;
        assert_eq!(switch.smp(&request).unwrap()[5], 0);

        request[65..67].copy_from_slice(&[0, 2]); // Port 2 does not exist.
        assert_eq!(switch.smp(&request).unwrap()[5], INVALID_FIELD);
        request[3] = 1;
        let readback = switch.smp(&request).unwrap();
        assert_eq!(readback[64..67], [NO_ROUTE, 1, NO_ROUTE]);
    }
}
