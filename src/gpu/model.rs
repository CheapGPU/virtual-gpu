/* SPDX-License-Identifier: MIT */

use crate::pci::{PciIdentity, NVIDIA_FRAMEBUFFER_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Gb202,
    Gb100,
    Gb110,
    Gh100,
}

impl Model {
    pub(crate) const fn framebuffer_bytes(self) -> u64 {
        match self {
            // Four-rank stock NCCL exhausted the 1 GiB BAR while allocating
            // its 256 MiB shared transport buffer. Use the next PCI BAR size.
            Self::Gb100 | Self::Gb110 => 2 * 1024 * 1024 * 1024,
            // Two-rank H100 exhausted the 256 MiB BAR while allocating NCCL peer buffers.
            Self::Gh100 => 1024 * 1024 * 1024,
            _ => NVIDIA_FRAMEBUFFER_SIZE,
        }
    }

    pub(crate) const fn usable_framebuffer_bytes(self) -> u64 {
        self.framebuffer_bytes() - super::bar2::RESERVED_SIZE
    }

    pub(crate) fn has_compute_channels(self) -> bool {
        self.compute_capability().is_some()
    }

    pub(super) fn compute_capability(self) -> Option<(u8, u8)> {
        match self {
            Self::Gb100 => Some((10, 0)),
            Self::Gb110 => Some((10, 3)),
            Self::Gh100 => Some((9, 0)),
            Self::Gb202 => Some((12, 0)),
        }
    }

    pub(super) fn compute_object_class(self) -> Option<u32> {
        match self {
            Self::Gb100 | Self::Gb110 => Some(0xcdc0),
            Self::Gh100 => Some(0xcbc0),
            Self::Gb202 => Some(0xcec0),
        }
    }

    pub fn identity(self) -> PciIdentity {
        match self {
            Self::Gb202 => PciIdentity::GB202,
            Self::Gb100 => PciIdentity {
                vendor: 0x10de,
                device: 0x2901,
                class: 0x030200,
            },
            Self::Gb110 => PciIdentity {
                vendor: 0x10de,
                device: 0x3182,
                class: 0x030200,
            },
            Self::Gh100 => PciIdentity {
                vendor: 0x10de,
                device: 0x2330,
                class: 0x030200,
            },
        }
    }

    pub(crate) fn subsystem_id(self, identity: PciIdentity) -> u16 {
        match self {
            Self::Gb202 => identity.device,
            Self::Gb100 => 0x1999,
            Self::Gb110 => 0x20e6,
            Self::Gh100 => 0x16c0,
        }
    }

    pub(crate) fn boot_registers(self) -> [(u64, u32); 2] {
        // PMC_BOOT_0 and PMC_BOOT_42 in NVIDIA's published nv_ref.h.
        let (boot_0, boot_42) = match self {
            Self::Gb202 => (0x1b20_00a1, 0x1b2a_1000),
            Self::Gb100 => (0x1a00_00a1, 0x1a0a_1000),
            // B300 uses GB110, implementation 3 in NVIDIA's g_hal_archimpl.h.
            Self::Gb110 => (0x1a30_00a1, 0x1a3a_1000),
            Self::Gh100 => (0x1800_00a1, 0x180a_1000),
        };
        [(0, boot_0), (0xa00, boot_42)]
    }

    pub(super) fn fsp_boot_status_register(self) -> u64 {
        // NV_THERM_I2CS_SCRATCH in each architecture's dev_therm.h.
        match self {
            Self::Gb202 => 0xad00bc,
            Self::Gb100 | Self::Gb110 | Self::Gh100 => 0x0200bc,
        }
    }

    pub(crate) fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::Gb202 => ("NVIDIA GeForce RTX 5090", "GeForce RTX 5090"),
            Self::Gb100 => ("NVIDIA B200", "B200"),
            Self::Gb110 => ("NVIDIA B300 SXM6 AC", "B300 SXM6 AC"),
            Self::Gh100 => ("NVIDIA H100 80GB HBM3", "H100 80GB HBM3"),
        }
    }

    pub(super) fn copy_engine_fault_id(self, instance: u32) -> u32 {
        // NV_PFAULT_MMU_ENG_ID_CE0 in each chip's dev_fault.h.
        let first = match self {
            Self::Gb100 | Self::Gb110 | Self::Gb202 => 65,
            Self::Gh100 => 43,
        };
        first + instance
    }

    pub(super) fn copy_channel_class(self) -> u32 {
        match self {
            Self::Gb202 => 0xca6f,
            Self::Gb100 | Self::Gb110 => 0xc96f,
            Self::Gh100 => 0xc86f,
        }
    }

    pub(super) fn compute_channel_class(self) -> u32 {
        // GB202's stock CUDA client uses Blackwell GPFIFO A. Kernel scrub
        // channels on that model use the separate Blackwell GPFIFO B class.
        match self {
            Self::Gb202 => 0xc96f,
            _ => self.copy_channel_class(),
        }
    }

    pub(super) fn copy_object_class(self) -> u32 {
        match self {
            Self::Gb202 => 0xcab5,
            Self::Gb100 | Self::Gb110 => 0xc9b5,
            Self::Gh100 => 0xc8b5,
        }
    }
}
