/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;

use crate::fabric::SwitchEndpoint;

use super::minion::Minion;
use super::routing::Routing;
use super::{discovery_address, discovery_enum, word_index, PTOP, PTOP_TABLE};

const GROUPS: u8 = 16;
const LINKS_PER_GROUP: u8 = 4;
const GROUP_DISCOVERY: u64 = 0x410000;
const PANEL_DISCOVERY: u64 = 0x420000;
const DISCOVERY_STRIDE: u64 = 0x100;
const MINION_BASE: u64 = 0x440000;
const NVLW_BASE: u64 = 0x480000;
const NVLIPT_BASE: u64 = 0x4c0000;
const GROUP_STRIDE: u64 = 0x4000;
const NVLDL_BASE: u64 = 0x500000;
const NVLIPT_LINK_BASE: u64 = 0x580000;
const NVLTLC_BASE: u64 = 0x600000;
const LINK_STRIDE: u64 = 0x2000;
const NPORT_BASE: u64 = 0x900000;
const NPORT_STRIDE: u64 = 0x8000;

// dev_minion_ip.h, dev_nvldl_ip.h and dev_nvlipt_lnk_ip.h.
const MINION_STATUS: u64 = 0x2830;
const NVLDL_LINK_STATE: u64 = 0;
const NVLIPT_LINK_STATE: u64 = 0x484;
const NVLIPT_LINK_REQUEST: u64 = 0x480;
const NVLIPT_LINK_CHANNEL_CONTROL: u64 = 0x624;
const NVLIPT_LINK_CAPABILITIES: u64 = 0x680;
const NPORT_INITIALIZATION: u64 = 0x4c;

pub(super) struct Links {
    endpoint: SwitchEndpoint,
    port_mask: u64,
    discovery: BTreeMap<u64, Vec<u32>>,
    nport_init: [u32; 64],
    routing: [Routing; 64],
    minions: [Minion; GROUPS as usize],
}

impl Links {
    pub(super) fn new(endpoint: SwitchEndpoint) -> Self {
        let port_mask = u64::try_from(endpoint.port_mask()).expect("LS10 has 64 ports");
        let mut discovery = BTreeMap::new();
        let mut ptop: Vec<_> = PTOP_TABLE
            .chunks_exact(2)
            .filter(|entry| entry[0] != discovery_enum(0x13, 1))
            .flatten()
            .copied()
            .collect();

        for group in 0..GROUPS {
            let ports = (0..LINKS_PER_GROUP)
                .map(|link| group * LINKS_PER_GROUP + link)
                .filter(|&port| port_mask & (1 << port) != 0)
                .collect::<Vec<_>>();
            if ports.is_empty() {
                continue;
            }
            let nvlink_discovery = GROUP_DISCOVERY + u64::from(group) * DISCOVERY_STRIDE;
            let npg_discovery = PANEL_DISCOVERY + u64::from(group) * DISCOVERY_STRIDE;
            ptop.extend([
                top_indexed_enum(0x13, group), // NVLW.
                discovery_address(nvlink_discovery, 4),
                top_indexed_enum(4, group), // NPG.
                discovery_address(npg_discovery, 4),
            ]);

            let mut nvlink = vec![
                indexed_enum(0x14, 7, group), // NVLW.
                0,
                discovery_address(group_address(NVLW_BASE, group), 5),
                indexed_enum(4, 7, group), // MINION.
                discovery_address(group_address(MINION_BASE, group), 5),
                indexed_enum(5, 7, group), // NVLIPT.
                discovery_address(group_address(NVLIPT_BASE, group), 5),
            ];
            let mut npg = vec![indexed_enum(1, 3, group), 0];
            for port in ports {
                nvlink.extend([
                    indexed_enum(0x16, 7, port), // NVLDL.
                    discovery_address(link_address(NVLDL_BASE, port), 5),
                    indexed_enum(0x1a, 7, port), // NVLIPT_LNK.
                    discovery_address(link_address(NVLIPT_LINK_BASE, port), 5),
                    indexed_enum(6, 7, port), // NVLTLC.
                    discovery_address(link_address(NVLTLC_BASE, port), 5),
                ]);
                npg.extend([
                    indexed_enum(2, 3, port), // NPORT.
                    discovery_address(NPORT_BASE + u64::from(port) * NPORT_STRIDE, 5),
                ]);
            }
            // NVLW's header also has a unicast address, so its DATA1 chains.
            nvlink[1] = (1 << 31) | ((nvlink.len() as u32) << 12) | 2;
            npg[1] = ((npg.len() as u32) << 12) | 2;
            discovery.insert(nvlink_discovery, nvlink);
            discovery.insert(npg_discovery, npg);
        }
        ptop[1] = ((ptop.len() as u32) << 2) | 2;
        discovery.insert(PTOP, ptop);
        Self {
            endpoint,
            port_mask,
            discovery,
            nport_init: [0; 64],
            routing: std::array::from_fn(|_| Routing::default()),
            minions: std::array::from_fn(|_| Minion::default()),
        }
    }

    pub(super) fn read(&self, offset: u64) -> Option<u32> {
        if let Some((&base, table)) = self.discovery.range(..=offset).next_back() {
            if let Some(index) = word_index(offset, base, table.len()) {
                return Some(table[index]);
            }
        }
        if let Some((group, register)) = self.minion(offset) {
            if register == MINION_STATUS {
                self.endpoint.set_ready(true);
                return Some(1); // MINION_STATUS_BOOT.
            }
            return self.minions[group].read(group, register, &self.endpoint);
        }
        if let Some(port) = self.register_port(offset, NVLDL_BASE, LINK_STRIDE, NVLDL_LINK_STATE) {
            return Some(if self.trained(port) { 3 } else { 0 });
        }
        if let Some(port) =
            self.register_port(offset, NVLIPT_LINK_BASE, LINK_STRIDE, NVLIPT_LINK_STATE)
        {
            return Some(if self.trained(port) { 1 } else { 9 }); // ACTIVE or RESET.
        }
        // NVLink 4.0 discovers neighbors through chip SIDs and link IDs.
        if let Some(group) = offset
            .checked_sub(NVLIPT_BASE)
            .filter(|&offset| offset < u64::from(GROUPS) * GROUP_STRIDE)
        {
            match group % GROUP_STRIDE {
                0x108 => return Some(self.endpoint.sid() as u32),
                0x10c => return Some((self.endpoint.sid() >> 32) as u32),
                _ => {}
            }
        }
        for register in [0x104, 0x108, 0x10c, 0x110] {
            if let Some(port) = self.register_port(offset, NVLIPT_LINK_BASE, LINK_STRIDE, register)
            {
                if let Some((sid, link)) = self.endpoint.remote_gpu(port as u8) {
                    return Some(match register {
                        0x104 => 7, // TOPOLOGY_REMOTE_CHIP_TYPE_NV4P0HOP.
                        0x108 => sid as u32,
                        0x10c => (sid >> 32) as u32,
                        0x110 => u32::from(link),
                        _ => unreachable!(),
                    });
                }
            }
        }
        if self
            .register_port(offset, NVLIPT_LINK_BASE, LINK_STRIDE, NVLIPT_LINK_REQUEST)
            .is_some()
        {
            return Some(1 << 31); // READY for a link-state request.
        }
        if self
            .register_port(
                offset,
                NVLIPT_LINK_BASE,
                LINK_STRIDE,
                NVLIPT_LINK_CHANNEL_CONTROL,
            )
            .is_some()
        {
            return Some(1 << 1); // ALI enabled by platform firmware.
        }
        if self
            .register_port(
                offset,
                NVLIPT_LINK_BASE,
                LINK_STRIDE,
                NVLIPT_LINK_CAPABILITIES,
            )
            .is_some()
        {
            return Some(1 << 28); // ALI supported.
        }
        let (port, register) = self.nport(offset)?;
        if register == NPORT_INITIALIZATION {
            Some(self.nport_init[port])
        } else {
            self.routing[port].read(register)
        }
    }

    pub(super) fn write(&mut self, offset: u64, value: u32) -> bool {
        if let Some((group, register)) = self.minion(offset) {
            return self.minions[group].write(group, register, value, &self.endpoint);
        }
        if offset == super::NPORT_BCAST + NPORT_INITIALIZATION {
            for (port, init) in self.nport_init.iter_mut().enumerate() {
                if self.port_mask & (1 << port) != 0 {
                    *init = value;
                    self.routing[port].initialize(value);
                }
            }
            return true;
        }
        let Some((port, register)) = self.nport(offset) else {
            return false;
        };
        if register == NPORT_INITIALIZATION {
            self.nport_init[port] = value;
            self.routing[port].initialize(value);
            true
        } else {
            self.routing[port].write(register, value)
        }
    }

    fn minion(&self, address: u64) -> Option<(usize, u64)> {
        let address = address.checked_sub(MINION_BASE)?;
        let group = address / GROUP_STRIDE;
        (group < u64::from(GROUPS)).then_some((group as usize, address % GROUP_STRIDE))
    }

    fn nport(&self, address: u64) -> Option<(usize, u64)> {
        let address = address.checked_sub(NPORT_BASE)?;
        let port = (address / NPORT_STRIDE) as usize;
        (port < 64 && self.port_mask & (1 << port) != 0).then_some((port, address % NPORT_STRIDE))
    }

    fn register_port(&self, address: u64, base: u64, stride: u64, register: u64) -> Option<usize> {
        let relative = address.checked_sub(base + register)?;
        let port = (relative / stride) as usize;
        (port < 64 && relative.is_multiple_of(stride) && self.port_mask & (1 << port) != 0)
            .then_some(port)
    }

    fn trained(&self, port: usize) -> bool {
        self.endpoint.trained_ports() & (1 << port) != 0
    }
}

// PTOP uses bits 17:10 for the instance, whereas NVLW and NPG use 15:8.
fn top_indexed_enum(engine: u32, index: u8) -> u32 {
    discovery_enum(engine, 1) | (u32::from(index) << 10)
}

fn indexed_enum(engine: u32, version: u32, index: u8) -> u32 {
    discovery_enum(engine, version) | (u32::from(index) << 8)
}

fn link_address(base: u64, port: u8) -> u64 {
    base + u64::from(port) * LINK_STRIDE
}

fn group_address(base: u64, group: u8) -> u64 {
    base + u64::from(group) * GROUP_STRIDE
}
