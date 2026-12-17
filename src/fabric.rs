/* SPDX-License-Identifier: MIT */

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

mod inband;
pub(crate) mod management;

pub(crate) use inband::{InbandSendError, MulticastSend};

const GPU_COUNT: usize = 8;
pub(crate) const SWITCH_COUNT: usize = 4;
pub(crate) const GPU_LINKS: usize = 18;
pub(crate) const GPU_LINK_MASK: u32 = (1 << GPU_LINKS) - 1;
// The virtual device owns this bit and reports it through the Subdevice Master control.
pub(crate) const NVLINK_UNCONTAINED_ERROR_MASK: u32 = 1;

// GPU modules and switches are numbered from zero. Each row maps GPU links to switch ports.
// NVIDIA Fabric Manager User Guide, shared HGX H100 and H200 NVLink topology.
// https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#the-nvidia-hgx-h100-gpu-baseboard
const HOPPER_PORTS: [[(u8, u8); GPU_LINKS]; GPU_COUNT] = [
    [
        (1, 36),
        (1, 37),
        (0, 40),
        (0, 41),
        (3, 58),
        (3, 59),
        (2, 62),
        (2, 63),
        (3, 63),
        (3, 62),
        (2, 45),
        (1, 40),
        (0, 44),
        (0, 45),
        (2, 43),
        (2, 42),
        (1, 46),
        (1, 47),
    ],
    [
        (2, 46),
        (2, 47),
        (1, 2),
        (1, 3),
        (2, 41),
        (2, 40),
        (1, 5),
        (1, 4),
        (0, 46),
        (0, 47),
        (2, 34),
        (1, 32),
        (3, 34),
        (3, 35),
        (0, 43),
        (0, 42),
        (3, 38),
        (3, 39),
    ],
    [
        (3, 61),
        (3, 60),
        (1, 39),
        (1, 38),
        (3, 57),
        (3, 56),
        (0, 53),
        (0, 52),
        (2, 50),
        (2, 51),
        (1, 33),
        (2, 52),
        (0, 49),
        (0, 48),
        (2, 16),
        (2, 17),
        (1, 1),
        (1, 0),
    ],
    [
        (3, 47),
        (3, 46),
        (1, 50),
        (1, 51),
        (3, 43),
        (3, 42),
        (2, 3),
        (2, 2),
        (0, 33),
        (0, 32),
        (1, 53),
        (2, 35),
        (0, 37),
        (0, 36),
        (1, 62),
        (1, 63),
        (2, 38),
        (2, 39),
    ],
    [
        (1, 57),
        (1, 56),
        (2, 60),
        (2, 61),
        (3, 48),
        (3, 49),
        (0, 59),
        (0, 58),
        (3, 53),
        (3, 52),
        (2, 44),
        (1, 52),
        (0, 62),
        (0, 63),
        (2, 37),
        (2, 36),
        (1, 49),
        (1, 48),
    ],
    [
        (2, 33),
        (2, 32),
        (3, 37),
        (3, 36),
        (2, 0),
        (2, 1),
        (0, 34),
        (0, 35),
        (1, 6),
        (1, 7),
        (2, 19),
        (1, 42),
        (3, 33),
        (3, 32),
        (0, 39),
        (0, 38),
        (1, 35),
        (1, 34),
    ],
    [
        (1, 54),
        (1, 55),
        (3, 45),
        (3, 44),
        (1, 58),
        (1, 59),
        (3, 41),
        (3, 40),
        (2, 56),
        (2, 57),
        (1, 43),
        (2, 53),
        (0, 55),
        (0, 54),
        (2, 49),
        (2, 48),
        (0, 51),
        (0, 50),
    ],
    [
        (1, 60),
        (1, 61),
        (3, 50),
        (3, 51),
        (1, 45),
        (1, 44),
        (2, 59),
        (2, 58),
        (3, 54),
        (3, 55),
        (1, 41),
        (2, 18),
        (0, 56),
        (0, 57),
        (2, 54),
        (2, 55),
        (0, 61),
        (0, 60),
    ],
];

// HGX B200/B300 GPU baseboard NVLink topology. NVSwitch ports start at 1.
// https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#the-nvidia-hgx-b200-b300-gpu-baseboard-1
const QM3_PORTS: [[(u8, u8); GPU_LINKS]; GPU_COUNT] = [
    [
        (1, 2),
        (1, 10),
        (0, 3),
        (1, 12),
        (1, 6),
        (0, 2),
        (1, 4),
        (0, 4),
        (0, 1),
        (1, 14),
        (0, 7),
        (1, 16),
        (0, 5),
        (0, 6),
        (1, 8),
        (0, 8),
        (1, 1),
        (0, 10),
    ],
    [
        (1, 3),
        (1, 20),
        (0, 9),
        (1, 18),
        (1, 7),
        (0, 12),
        (1, 5),
        (0, 14),
        (0, 11),
        (1, 24),
        (0, 13),
        (1, 22),
        (0, 15),
        (0, 16),
        (1, 9),
        (0, 18),
        (1, 11),
        (0, 20),
    ],
    [
        (1, 13),
        (1, 26),
        (0, 19),
        (1, 28),
        (1, 17),
        (0, 22),
        (1, 15),
        (0, 24),
        (0, 17),
        (1, 30),
        (0, 23),
        (1, 32),
        (0, 21),
        (0, 26),
        (1, 19),
        (0, 28),
        (1, 21),
        (0, 30),
    ],
    [
        (1, 23),
        (1, 36),
        (0, 25),
        (1, 34),
        (1, 27),
        (0, 32),
        (1, 25),
        (0, 34),
        (0, 27),
        (1, 40),
        (0, 29),
        (1, 38),
        (0, 31),
        (0, 36),
        (1, 29),
        (0, 38),
        (1, 31),
        (0, 40),
    ],
    [
        (1, 33),
        (1, 42),
        (0, 35),
        (1, 44),
        (1, 37),
        (0, 42),
        (1, 35),
        (0, 44),
        (0, 33),
        (1, 46),
        (0, 39),
        (1, 48),
        (0, 37),
        (0, 46),
        (1, 39),
        (0, 48),
        (1, 41),
        (0, 50),
    ],
    [
        (1, 43),
        (1, 52),
        (0, 41),
        (1, 50),
        (1, 47),
        (0, 52),
        (1, 45),
        (0, 54),
        (0, 43),
        (1, 56),
        (0, 45),
        (1, 54),
        (0, 47),
        (0, 56),
        (1, 49),
        (0, 58),
        (1, 51),
        (0, 60),
    ],
    [
        (1, 53),
        (1, 58),
        (0, 51),
        (1, 60),
        (1, 57),
        (0, 62),
        (1, 55),
        (0, 64),
        (0, 49),
        (1, 62),
        (0, 55),
        (1, 64),
        (0, 53),
        (0, 66),
        (1, 59),
        (0, 68),
        (1, 61),
        (0, 70),
    ],
    [
        (1, 63),
        (1, 68),
        (0, 57),
        (1, 66),
        (1, 67),
        (0, 72),
        (1, 65),
        (0, 65),
        (0, 59),
        (1, 72),
        (0, 61),
        (1, 70),
        (0, 63),
        (0, 67),
        (1, 69),
        (0, 69),
        (1, 71),
        (0, 71),
    ],
];

#[derive(Clone, Copy, Default)]
pub(crate) enum Hgx {
    #[default]
    H100,
    H200,
    B200,
    B300,
    Gr100,
}

impl Hgx {
    pub(crate) fn uses_ls10(self) -> bool {
        matches!(self, Self::H100 | Self::H200)
    }

    pub(crate) fn gpu_model(self) -> crate::gpu::Model {
        use crate::gpu::Model;
        match self {
            Self::H100 => Model::H100_SXM,
            Self::H200 => Model::H200_SXM,
            Self::B200 => Model::Gb100,
            Self::B300 => Model::Gb110,
            Self::Gr100 => Model::Gr100,
        }
    }

    fn ports(self) -> &'static [[(u8, u8); GPU_LINKS]] {
        match self {
            Self::H100 | Self::H200 => &HOPPER_PORTS,
            Self::B200 | Self::B300 => &QM3_PORTS,
            // The two-GPU test uses the first two port groups of the modeled
            // management subnet. This is a synthetic NVLink 6 topology.
            Self::Gr100 => &QM3_PORTS[..2],
        }
    }

    pub(crate) fn gpu_count(self) -> usize {
        self.ports().len()
    }

    pub(crate) fn switch_count(self) -> usize {
        match self {
            Self::H100 | Self::H200 => SWITCH_COUNT,
            Self::B200 | Self::B300 | Self::Gr100 => 2,
        }
    }

    fn switch_port_mask(self, position: u8) -> u128 {
        self.ports()
            .iter()
            .flatten()
            .filter(|&&(switch, _)| switch == position)
            .fold(0, |mask, &(_, port)| mask | (1 << port))
    }

    fn nvlink_version(self) -> u32 {
        // NV2080_CTRL_NVLINK_CAPS_NVLINK_VERSION in ctrl2080nvlink.h.
        match self {
            Self::H100 | Self::H200 => 7,
            Self::B200 | Self::B300 => 8,
            Self::Gr100 => 9,
        }
    }
}

#[derive(Default)]
pub(crate) struct HgxFabric {
    layout: Hgx,
    enabled_gpu_links: [AtomicU32; GPU_COUNT],
    switches_ready: AtomicU8,
    pending_nvlink_errors: [AtomicBool; GPU_COUNT],
    inband_switches: [Mutex<inband::SwitchInband>; SWITCH_COUNT],
    inband_gpus: [Mutex<inband::GpuInband>; GPU_COUNT],
}

#[derive(Clone)]
pub(crate) struct GpuEndpoint {
    board: Arc<HgxFabric>,
    module: u8,
}

#[derive(Clone)]
pub(crate) struct SwitchEndpoint {
    board: Arc<HgxFabric>,
    position: u8,
}

impl HgxFabric {
    pub(crate) fn new(layout: Hgx) -> Self {
        Self {
            layout,
            ..Self::default()
        }
    }

    pub(crate) fn gpu(self: &Arc<Self>, module: usize) -> GpuEndpoint {
        assert!(module < self.layout.gpu_count());
        GpuEndpoint {
            board: Arc::clone(self),
            module: module as u8,
        }
    }

    pub(crate) fn switch(self: &Arc<Self>, position: usize) -> SwitchEndpoint {
        assert!(position < self.layout.switch_count());
        SwitchEndpoint {
            board: Arc::clone(self),
            position: position as u8,
        }
    }
}

impl GpuEndpoint {
    pub(crate) fn uses_ls10(&self) -> bool {
        self.board.layout.uses_ls10()
    }

    pub(crate) fn nvlink_error_pending(&self) -> bool {
        self.board.pending_nvlink_errors[usize::from(self.module)].load(Ordering::Acquire)
    }

    pub(crate) fn clear_nvlink_error(&self) {
        self.board.pending_nvlink_errors[usize::from(self.module)].store(false, Ordering::Release);
    }

    pub(crate) fn enable_links(&self, mask: u32) {
        self.board.enabled_gpu_links[usize::from(self.module)]
            .store(mask & GPU_LINK_MASK, Ordering::Release);
    }

    pub(crate) fn module(&self) -> u8 {
        self.module
    }

    pub(crate) fn nvlink_version(&self) -> u32 {
        self.board.layout.nvlink_version()
    }

    pub(crate) fn sid(&self) -> u64 {
        gpu_sid(self.module)
    }

    pub(crate) fn remote_switch(&self, link: usize) -> Option<(u64, u8)> {
        let &(switch, port) = self.board.layout.ports()[usize::from(self.module)].get(link)?;
        (self.trained_links() & (1 << link) != 0).then_some((switch_sid(switch), port))
    }

    pub(crate) fn trained_links(&self) -> u32 {
        let enabled =
            self.board.enabled_gpu_links[usize::from(self.module)].load(Ordering::Acquire);
        let ready = self.board.switches_ready.load(Ordering::Acquire);
        self.board.layout.ports()[usize::from(self.module)]
            .iter()
            .enumerate()
            .filter(|&(link, &(switch, _))| {
                enabled & (1 << link) != 0 && ready & (1 << switch) != 0
            })
            .fold(0, |mask, (link, _)| mask | (1 << link))
    }

    fn shares_trained_switch(&self, peer: &Self) -> bool {
        let trained_switches = |gpu: &Self| {
            let mut trained = gpu.trained_links();
            // Rubin programs BIF traffic permissions separately from training.
            if matches!(self.board.layout, Hgx::Gr100) {
                trained &= gpu.traffic_links().unwrap_or_default();
            }
            self.board.layout.ports()[usize::from(gpu.module)]
                .iter()
                .enumerate()
                .filter(|(link, _)| trained & (1 << link) != 0)
                .fold(0, |mask, (_, (switch, _))| mask | (1 << switch))
        };
        trained_switches(self) & trained_switches(peer) != 0
    }
}

impl SwitchEndpoint {
    pub(crate) fn set_ready(&self, ready: bool) {
        set_ready(&self.board.switches_ready, self.position, ready);
    }

    pub(crate) fn position(&self) -> u8 {
        self.position
    }

    pub(crate) fn sid(&self) -> u64 {
        switch_sid(self.position)
    }

    pub(crate) fn remote_gpu(&self, link: u8) -> Option<(u64, u8)> {
        self.board
            .layout
            .ports()
            .iter()
            .enumerate()
            .find_map(|(module, ports)| {
                ports
                    .iter()
                    .position(|&port| port == (self.position, link))
                    .map(|gpu_link| (gpu_sid(module as u8), gpu_link as u8))
            })
    }

    pub(crate) fn port_mask(&self) -> u128 {
        self.board.layout.switch_port_mask(self.position)
    }

    pub(crate) fn trained_ports(&self) -> u128 {
        if !is_ready(&self.board.switches_ready, self.position) {
            return 0;
        }
        self.board
            .layout
            .ports()
            .iter()
            .enumerate()
            .flat_map(|(module, links)| {
                let enabled = self.board.enabled_gpu_links[module].load(Ordering::Acquire);
                links
                    .iter()
                    .enumerate()
                    .filter_map(move |(link, endpoint)| {
                        (enabled & (1 << link) != 0).then_some(endpoint)
                    })
            })
            .filter(|&&(switch, _)| switch == self.position)
            .fold(0, |mask, &(_, port)| mask | (1 << port))
    }
}

// Chip SIDs are shared topology identifiers and independent of PCI BDFs.
fn gpu_sid(module: u8) -> u64 {
    0x100 + u64::from(module)
}

fn switch_sid(position: u8) -> u64 {
    0x200 + u64::from(position)
}

fn is_ready(mask: &AtomicU8, index: u8) -> bool {
    mask.load(Ordering::Acquire) & (1 << index) != 0
}

fn set_ready(mask: &AtomicU8, index: u8, ready: bool) {
    let bit = 1 << index;
    if ready {
        mask.fetch_or(bit, Ordering::Release);
    } else {
        mask.fetch_and(!bit, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rubin_peer_traffic_requires_a_bif_enabled_path() {
        let board = Arc::new(HgxFabric::new(Hgx::Gr100));
        let source = board.gpu(0);
        let destination = board.gpu(1);
        let switch = board.switch(0);
        source.enable_links(1 << 2);
        destination.enable_links(1 << 2);
        switch.set_ready(true);
        assert_eq!(source.trained_links(), 1 << 2);
        assert_eq!(destination.trained_links(), 1 << 2);
        source.set_traffic_links(Some(1 << 2));
        assert!(!source.shares_trained_switch(&destination));
        destination.set_traffic_links(Some(1 << 2));
        assert!(source.shares_trained_switch(&destination));
        switch.set_ready(false);
        assert!(!source.shares_trained_switch(&destination));
    }

    #[test]
    fn each_link_trains_only_when_both_ends_are_ready() {
        let board = Arc::new(HgxFabric::default());
        let gpu = board.gpu(0);
        let switch = board.switch(0);
        gpu.enable_links(GPU_LINK_MASK);
        assert_eq!(gpu.trained_links(), 0);
        assert_eq!(switch.trained_ports(), 0);

        switch.set_ready(true);
        assert_eq!(
            gpu.trained_links(),
            (1 << 2) | (1 << 3) | (1 << 12) | (1 << 13)
        );
        assert_eq!(
            switch.trained_ports(),
            (1 << 40) | (1 << 41) | (1 << 44) | (1 << 45)
        );
        assert_eq!(switch.port_mask().count_ones(), 32);
        assert_eq!(board.switch(1).port_mask().count_ones(), 40);

        gpu.enable_links(0);
        assert_eq!(gpu.trained_links(), 0);
        assert_eq!(switch.trained_ports(), 0);
    }
}
