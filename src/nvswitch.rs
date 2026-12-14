/* SPDX-License-Identifier: MIT */

use sha2::{Digest, Sha384};
use std::fs::File;
use std::io;

use crate::dma::DmaMappings;
use crate::fabric::SwitchEndpoint;
use crate::pci::PciIdentity;

mod links;
mod minion;
mod rom;
mod routing;
mod soe;
#[cfg(test)]
mod tests;

// The LS10 driver's IO check reads BAR0 offset zero before discovering any
// engines. The switch's chip ID also appears in dev_boot.h's PMC_BOOT_42.
const GPIO_INPUT: u64 = 0xd740;
const CHIP_ID: u32 = 7 << 20;
const FSP_BOOT_PROGRESS: u64 = 0x660bc;
const PTOP: u64 = 0x2c000;
const SAW: u64 = 0x28000;
const SCRATCH_BASE: u64 = SAW + 0x4e0;
const SECURE_UUID: u64 = SAW + 0xc30;
const SOE: u64 = 0x840000;
const SYSTEM_PRI_HUB: u64 = 0x300000;
const SYSTEM_CLOCKS: u64 = 0x310000;
const NVLINK_DISCOVERY: u64 = 0x320000;
const GIN: u64 = 0x340000;
const PRI_MASTER: u64 = 0x360000;
const PTIMER: u64 = 0x361000;
const SYSB_PRI_HUB: u64 = 0x362000;
const SYSB_PRI_RS_CTRL: u64 = 0x363000;
const SYS_PRI_RS_CTRL: u64 = 0x364000;
const XPL: u64 = 0x368000;
const XTL: u64 = 0x36c000;
const NVLW_BCAST_DISCOVERY: u64 = 0x370000;
const NPG_BCAST_DISCOVERY: u64 = 0x371000;
const NXBAR_BCAST_DISCOVERY: u64 = 0x372000;
const CPR_BCAST: u64 = 0x380000;
const NVLIPT_BCAST: u64 = 0x381000;
const NVLIPT_LINK_BCAST: u64 = 0x382000;
const NPORT_BCAST: u64 = 0x390000;
const TILE_BCAST: u64 = 0x3a0000;
const TILEOUT_BCAST: u64 = 0x3b0000;
// dev_ctrl_ip.h assigns separate set and clear addresses to each enable mask.
const CPU_INTR_TOP_PENDING: u64 = GIN + 0x13400;
const CPU_INTR_NVLW_FATAL: u64 = GIN + 0x14000;
const CPU_INTR_TOP_ENABLE_SET: u64 = GIN + 0x13800;
const CPU_INTR_TOP_ENABLE_CLEAR: u64 = GIN + 0x13c00;
const CPU_INTR_LEAF_ENABLE_SET: u64 = GIN + 0x18000;
const CPU_INTR_LEAF_ENABLE_CLEAR: u64 = GIN + 0x1c000;
const MINION: u64 = 0x400000;
const MINION_STATUS: u64 = MINION + 0x2830;
const PRI_RING_INIT: u64 = SYSTEM_PRI_HUB + 0x174;
const SWITCH_PLL_CONFIG: u64 = SYSTEM_CLOCKS + 0x100;
const SWITCH_PLL_CONTROL: u64 = SYSTEM_CLOCKS + 0x108;
const SWITCH_CLOCK_DIVIDER: u64 = SYSTEM_CLOCKS + 0x80;
const SYSTEM_CLOCK_DIVIDER: u64 = SYSTEM_CLOCKS + 0x88;

// dev_nvs_top.h defines the table header and the unicast device records.
const PTOP_TABLE: [u32; 34] = table_with_length(
    2,
    [
        discovery_enum(1, 1),
        0,
        discovery_enum(0x0c, 1), // SAW.
        discovery_address(SAW, 5),
        discovery_enum(0x1d, 1), // SOE.
        discovery_address(SOE, 5),
        discovery_enum(0x3b, 1), // SYS_PRI_HUB.
        discovery_address(SYSTEM_PRI_HUB, 5),
        discovery_enum(0x31, 1), // CLKS_SYS.
        discovery_address(SYSTEM_CLOCKS, 5),
        discovery_enum(0x26, 1), // GIN.
        discovery_address(GIN, 5),
        discovery_enum(0x3f, 1), // PRI_MASTER_RS.
        discovery_address(PRI_MASTER, 5),
        discovery_enum(0x1b, 1), // PTIMER.
        discovery_address(PTIMER, 5),
        discovery_enum(0x3d, 1), // SYSB_PRI_HUB.
        discovery_address(SYSB_PRI_HUB, 5),
        discovery_enum(0x3e, 1), // SYSB_PRI_RS_CTRL.
        discovery_address(SYSB_PRI_RS_CTRL, 5),
        discovery_enum(0x3c, 1), // SYS_PRI_RS_CTRL.
        discovery_address(SYS_PRI_RS_CTRL, 5),
        discovery_enum(0x24, 1), // XPL.
        discovery_address(XPL, 5),
        discovery_enum(0x25, 1), // XTL.
        discovery_address(XTL, 5),
        discovery_enum(0x13, 1), // NVLW.
        discovery_address(NVLINK_DISCOVERY, 4),
        discovery_enum(0x14, 1), // NVLW_BCAST.
        discovery_address(NVLW_BCAST_DISCOVERY, 4),
        discovery_enum(0x05, 1), // NPG_BCAST.
        discovery_address(NPG_BCAST_DISCOVERY, 4),
        discovery_enum(0x16, 1), // NXBAR_BCAST.
        discovery_address(NXBAR_BCAST_DISCOVERY, 4),
    ],
);

// The wrapper tables describe the MINION and shared control registers.
// They expose no unicast port engines because this switch has no links.
const NVLINK_TABLE: [u32; 4] = table_with_length(
    12,
    [
        discovery_enum(0x14, 7), // NVLW.
        0,
        discovery_enum(4, 7), // MINION.
        discovery_address(MINION, 5),
    ],
);
const NVLW_BCAST_TABLE: [u32; 8] = table_with_length(
    12,
    [
        discovery_enum(0x14, 7), // NVLW.
        0,
        discovery_enum(0x1d, 7), // CPR.
        discovery_address(CPR_BCAST, 6),
        discovery_enum(5, 7), // NVLIPT.
        discovery_address(NVLIPT_BCAST, 6),
        discovery_enum(0x1b, 7), // NVLIPT_LNK_MULTICAST.
        discovery_address(NVLIPT_LINK_BCAST, 6),
    ],
);
const NPG_BCAST_TABLE: [u32; 4] = table_with_length(
    12,
    [
        discovery_enum(1, 3), // NPG.
        0,
        discovery_enum(3, 3), // NPORT_MULTICAST.
        discovery_address(NPORT_BCAST, 6),
    ],
);
const NXBAR_BCAST_TABLE: [u32; 6] = table_with_length(
    12,
    [
        discovery_enum(1, 3), // NXBAR.
        0,
        discovery_enum(3, 3), // TILE_MULTICAST.
        discovery_address(TILE_BCAST, 6),
        discovery_enum(8, 3), // TILEOUT_MULTICAST.
        discovery_address(TILEOUT_BCAST, 6),
    ],
);

const DISCOVERY_TABLES: [(u64, &[u32]); 5] = [
    (PTOP, &PTOP_TABLE),
    (NVLINK_DISCOVERY, &NVLINK_TABLE),
    (NVLW_BCAST_DISCOVERY, &NVLW_BCAST_TABLE),
    (NPG_BCAST_DISCOVERY, &NPG_BCAST_TABLE),
    (NXBAR_BCAST_DISCOVERY, &NXBAR_BCAST_TABLE),
];

// Writable controls used during initialization. Link and port broadcasts
// address an empty set of ports in this topology.
const PLATFORM_CONTROLS: [u64; 25] = [
    GIN + 0x6a00,            // PRI_CTRL_CG1.
    PRI_MASTER + 0xa8,       // CG1.
    PTIMER + 0x600,          // PRI_TMR_CG1.
    SYSB_PRI_HUB + 0x150,    // CG1.
    SYSB_PRI_RS_CTRL + 0x48, // CG1.
    SYSTEM_PRI_HUB + 0x150,  // CG1.
    SYS_PRI_RS_CTRL + 0x48,  // CG1.
    XPL + 0x2700,            // PL_PAD_CTL_PRI_XPL_XCLK_CG.
    XPL + 0x2704,
    XPL + 0x2710, // PL_PAD_CTL_PRI_XPL_TXCLK_CG.
    XPL + 0x2714,
    XPL + 0x2720, // PL_PAD_CTL_PRI_XPL_RXCLK_CG.
    XPL + 0x2724,
    XPL + 0x3a00, // XTLQ_PRI_XTL_Q_CG.
    XPL + 0x3a04,
    XTL + 0xf00, // EP_PRI_XTL_EP_CG.
    XTL + 0xf04,
    CPR_BCAST + 0x110,    // NVLW_CG1.
    CPR_BCAST + 0x204,    // ERR_LOG_EN_0.
    TILE_BCAST + 0x48,    // PRI_NXBAR_TILE_CG.
    TILE_BCAST + 0x4c,    // PRI_NXBAR_TILE_CG1.
    TILEOUT_BCAST + 0x48, // PRI_NXBAR_TILEOUT_CG.
    TILEOUT_BCAST + 0x4c, // PRI_NXBAR_TILEOUT_CG1.
    NVLIPT_BCAST + 0x300, // INTR_CONTROL_COMMON.
    SAW + 0x40,           // GLBLLATENCYTIMERCTRL.
];

const fn table_with_length<const N: usize>(length_shift: u32, mut table: [u32; N]) -> [u32; N] {
    table[1] = ((N as u32) << length_shift) | 2;
    table
}

const fn discovery_enum(engine: u32, version: u32) -> u32 {
    (1 << 31) | (version << 20) | (engine << 2) | 1
}

const fn discovery_address(address: u64, kind: u32) -> u32 {
    (kind << 26) | address as u32 | 3
}

pub(crate) struct Ls10 {
    scratch: [u32; 16],
    platform_controls: [u32; PLATFORM_CONTROLS.len()],
    top_interrupt_enable: [u32; 64],
    leaf_interrupt_enable: [u32; 1024],
    soe: soe::Soe,
    gpio_input: u32,
    uuid: [u32; 4],
    fabric_endpoint: Option<SwitchEndpoint>,
    links: Option<links::Links>,
}

impl Ls10 {
    pub(crate) const BAR0_SIZE: u64 = 16 * 1024 * 1024;
    pub(crate) const IDENTITY: PciIdentity = PciIdentity {
        vendor: 0x10de,
        device: 0x22a3,
        class: 0x068000,
    };

    pub(crate) fn new() -> Self {
        let mut scratch = [0; 16];
        // In the initial firmware state, SOE is attached to its queues.
        scratch[3] = 1;
        Self {
            scratch,
            platform_controls: [0; PLATFORM_CONTROLS.len()],
            top_interrupt_enable: [0; 64],
            leaf_interrupt_enable: [0; 1024],
            soe: soe::Soe::new(),
            gpio_input: 0,
            uuid: [0; 4],
            fabric_endpoint: None,
            links: None,
        }
    }

    pub(crate) fn connect_fabric(&mut self, endpoint: SwitchEndpoint) {
        self.soe.position = endpoint.position();
        let digest =
            Sha384::digest([b"virtual-gpu:ls10:".as_slice(), &[endpoint.position()]].concat());
        let mut uuid: [u8; 16] = digest[..16].try_into().unwrap();
        uuid[6] = (uuid[6] & 0xf) | 0x80; // Fixture-local UUID v8.
        uuid[8] = (uuid[8] & 0x3f) | 0x80;
        for (word, bytes) in self.uuid.iter_mut().zip(uuid.chunks_exact(4)) {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        self.links = Some(links::Links::new(endpoint.clone()));
        self.fabric_endpoint = Some(endpoint);
    }

    pub(crate) fn set_msi(&self, fd: Option<File>) -> io::Result<()> {
        if let Some(endpoint) = &self.fabric_endpoint {
            endpoint.set_inband_msi(fd)?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        let endpoint = self.fabric_endpoint.take();
        *self = Self::new();
        if let Some(endpoint) = endpoint {
            endpoint.set_ready(false);
            endpoint.reset_inband();
            self.connect_fabric(endpoint);
        }
    }

    fn gpio_input(&self) -> u32 {
        let pin = self.gpio_input & 0xff;
        let position = self.soe.position;
        let strap = pin < 3 && position & (1 << pin) != 0;
        self.gpio_input | (u32::from(strap ^ (self.gpio_input & (1 << 8) != 0)) << 9)
    }

    pub(crate) fn read(&mut self, offset: u64, bytes: &mut [u8]) {
        if bytes.len() != 4 || !offset.is_multiple_of(4) {
            bytes.fill(0);
            return;
        }
        let value = match offset {
            0 | 0xa00 => CHIP_ID,
            FSP_BOOT_PROGRESS => 0xff,
            PRI_RING_INIT => 4, // The modeled register fabric is already alive.
            // dev_trim.h reports the lock and divider status of the clocks.
            SWITCH_PLL_CONFIG => 1 << 17,
            SWITCH_PLL_CONTROL => 1 << 28,
            SWITCH_CLOCK_DIVIDER | SYSTEM_CLOCK_DIVIDER => 1 << 22,
            MINION_STATUS => {
                if let Some(endpoint) = &self.fabric_endpoint {
                    endpoint.set_ready(true);
                }
                1 // MINION_STATUS_BOOT.
            }
            GPIO_INPUT => self.gpio_input(),
            CPU_INTR_TOP_PENDING => {
                let groups = self
                    .fabric_endpoint
                    .as_ref()
                    .map_or(0, SwitchEndpoint::pending_inband_groups);
                u32::from(groups != 0)
            }
            CPU_INTR_NVLW_FATAL => self
                .fabric_endpoint
                .as_ref()
                .map_or(0, |endpoint| u32::from(endpoint.pending_inband_groups())),
            _ => self
                .links
                .as_ref()
                .and_then(|links| links.read(offset))
                .or_else(|| {
                    DISCOVERY_TABLES
                        .iter()
                        .find_map(|&(base, table)| table_word(offset, base, table))
                })
                .or_else(|| table_word(offset, SECURE_UUID, &self.uuid))
                .or_else(|| self.platform_control(offset).map(|word| *word))
                .or_else(|| self.scratch_index(offset).map(|index| self.scratch[index]))
                .or_else(|| self.interrupt_mask(offset).map(|(mask, _)| *mask))
                .or_else(|| {
                    offset
                        .checked_sub(SOE)
                        .and_then(|offset| self.soe.read(offset))
                })
                .unwrap_or_default(),
        };
        log::trace!(
            "LS10 BAR0 read {offset:#09x} ({} bytes) -> {value:#010x}",
            bytes.len()
        );
        bytes.copy_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write(&mut self, offset: u64, bytes: &[u8], dma: &DmaMappings) {
        if !offset.is_multiple_of(4) {
            return;
        }
        if let Ok(word) = bytes.try_into() {
            let value = u32::from_le_bytes(word);
            log::trace!("LS10 BAR0 write {offset:#09x} <- {value:#010x}");
            if self
                .links
                .as_mut()
                .is_some_and(|links| links.write(offset, value))
            {
                return;
            }
            if offset == GPIO_INPUT {
                self.gpio_input = value & 0x1ff;
            } else if let Some(index) = self.scratch_index(offset) {
                self.scratch[index] = value;
            } else if let Some(control) = self.platform_control(offset) {
                *control = value;
            } else if let Some((mask, enable)) = self.interrupt_mask(offset) {
                if enable {
                    *mask |= value;
                } else {
                    *mask &= !value;
                }
                if let Some(endpoint) = &self.fabric_endpoint {
                    let groups = if self.top_interrupt_enable[0] & 1 != 0 {
                        self.leaf_interrupt_enable[0] as u16
                    } else {
                        0
                    };
                    if let Err(error) = endpoint.configure_inband_interrupts(groups) {
                        log::debug!("Failed to signal the LS10 in-band interrupt: {error}");
                    }
                }
            } else if let Some(offset) = offset.checked_sub(SOE) {
                self.soe
                    .write(offset, value, self.scratch[13] & 1 != 0, dma);
            }
        }
    }

    fn interrupt_mask(&mut self, offset: u64) -> Option<(&mut u32, bool)> {
        for (set, clear, masks) in [
            (
                CPU_INTR_TOP_ENABLE_SET,
                CPU_INTR_TOP_ENABLE_CLEAR,
                &mut self.top_interrupt_enable[..],
            ),
            (
                CPU_INTR_LEAF_ENABLE_SET,
                CPU_INTR_LEAF_ENABLE_CLEAR,
                &mut self.leaf_interrupt_enable[..],
            ),
        ] {
            if let Some(index) = word_index(offset, set, masks.len()) {
                return Some((&mut masks[index], true));
            }
            if let Some(index) = word_index(offset, clear, masks.len()) {
                return Some((&mut masks[index], false));
            }
        }
        None
    }

    fn platform_control(&mut self, offset: u64) -> Option<&mut u32> {
        PLATFORM_CONTROLS
            .iter()
            .position(|&address| address == offset)
            .map(|index| &mut self.platform_controls[index])
    }

    fn scratch_index(&self, offset: u64) -> Option<usize> {
        word_index(offset, SCRATCH_BASE, self.scratch.len())
    }
}

fn table_word(offset: u64, base: u64, table: &[u32]) -> Option<u32> {
    word_index(offset, base, table.len()).map(|index| table[index])
}

fn word_index(offset: u64, base: u64, words: usize) -> Option<usize> {
    let relative = offset.checked_sub(base)?;
    (relative.is_multiple_of(4) && relative / 4 < words as u64).then_some((relative / 4) as usize)
}
