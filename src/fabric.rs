/* SPDX-License-Identifier: MIT */

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

mod inband;
pub(crate) mod management;

pub(crate) const GPU_COUNT: usize = 8;
pub(crate) const SWITCH_COUNT: usize = 4;
pub(crate) const GPU_LINKS: usize = 18;
pub(crate) const GPU_LINK_MASK: u32 = (1 << GPU_LINKS) - 1;

// GPU modules and switches are numbered from zero. Each row maps GPU links to switch ports.
// NVIDIA Fabric Manager User Guide, HGX H100 GPU baseboard NVLink topology.
// https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#the-nvidia-hgx-h100-gpu-baseboard
const PORTS: [[(u8, u8); GPU_LINKS]; GPU_COUNT] = [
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

#[derive(Default)]
pub(crate) struct HgxH100 {
    enabled_gpu_links: [AtomicU32; GPU_COUNT],
    switches_ready: AtomicU8,
    inband_switches: [Mutex<inband::SwitchInband>; SWITCH_COUNT],
    inband_gpus: [Mutex<inband::GpuInband>; GPU_COUNT],
}

#[derive(Clone)]
pub(crate) struct GpuEndpoint {
    board: Arc<HgxH100>,
    module: u8,
}

#[derive(Clone)]
pub(crate) struct SwitchEndpoint {
    board: Arc<HgxH100>,
    position: u8,
}

impl HgxH100 {
    pub(crate) fn gpu(self: &Arc<Self>, module: usize) -> GpuEndpoint {
        assert!(module < GPU_COUNT);
        GpuEndpoint {
            board: Arc::clone(self),
            module: module as u8,
        }
    }

    pub(crate) fn switch(self: &Arc<Self>, position: usize) -> SwitchEndpoint {
        assert!(position < SWITCH_COUNT);
        SwitchEndpoint {
            board: Arc::clone(self),
            position: position as u8,
        }
    }
}

impl GpuEndpoint {
    pub(crate) fn enable_links(&self, mask: u32) {
        self.board.enabled_gpu_links[usize::from(self.module)]
            .store(mask & GPU_LINK_MASK, Ordering::Release);
    }

    pub(crate) fn module(&self) -> u8 {
        self.module
    }

    pub(crate) fn sid(&self) -> u64 {
        gpu_sid(self.module)
    }

    pub(crate) fn remote_switch(&self, link: usize) -> Option<(u64, u8)> {
        let &(switch, port) = PORTS[usize::from(self.module)].get(link)?;
        (self.trained_links() & (1 << link) != 0).then_some((switch_sid(switch), port))
    }

    pub(crate) fn trained_links(&self) -> u32 {
        let enabled =
            self.board.enabled_gpu_links[usize::from(self.module)].load(Ordering::Acquire);
        let ready = self.board.switches_ready.load(Ordering::Acquire);
        PORTS[usize::from(self.module)]
            .iter()
            .enumerate()
            .filter(|&(link, &(switch, _))| {
                enabled & (1 << link) != 0 && ready & (1 << switch) != 0
            })
            .fold(0, |mask, (link, _)| mask | (1 << link))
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
        PORTS.iter().enumerate().find_map(|(module, ports)| {
            ports
                .iter()
                .position(|&port| port == (self.position, link))
                .map(|gpu_link| (gpu_sid(module as u8), gpu_link as u8))
        })
    }

    pub(crate) fn port_mask(&self) -> u64 {
        PORTS
            .iter()
            .flatten()
            .filter(|&&(switch, _)| switch == self.position)
            .fold(0, |mask, &(_, port)| mask | (1 << port))
    }

    pub(crate) fn trained_ports(&self) -> u64 {
        if !is_ready(&self.board.switches_ready, self.position) {
            return 0;
        }
        PORTS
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
    fn each_link_trains_only_when_both_ends_are_ready() {
        let board = Arc::new(HgxH100::default());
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
