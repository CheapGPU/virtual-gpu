/* SPDX-License-Identifier: MIT */

use crate::pci::PciIdentity;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Gb202(Gb202Board),
    Gb100,
    Gb110,
    Gh100(Gh100Board),
    Gr100,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gb202Board {
    Rtx5090,
    RtxPro6000Server,
    RtxPro6000Workstation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gh100Board {
    H100Sxm,
    H100Pcie,
    H200Sxm,
}

impl Gh100Board {
    fn pci_ids(self) -> (u16, u16) {
        // Device and subsystem IDs from NVIDIA's R580 supported products table.
        match self {
            Self::H100Sxm => (0x2330, 0x16c0),
            Self::H100Pcie => (0x2331, 0x1626),
            Self::H200Sxm => (0x2335, 0x18be),
        }
    }
}

impl Model {
    pub(crate) const RTX_5090: Self = Self::Gb202(Gb202Board::Rtx5090);
    pub(crate) const RTX_PRO_6000_SERVER: Self = Self::Gb202(Gb202Board::RtxPro6000Server);
    pub(crate) const RTX_PRO_6000_WORKSTATION: Self =
        Self::Gb202(Gb202Board::RtxPro6000Workstation);
    pub(crate) const H100_SXM: Self = Self::Gh100(Gh100Board::H100Sxm);
    pub(crate) const H100_PCIE: Self = Self::Gh100(Gh100Board::H100Pcie);
    pub(crate) const H200_SXM: Self = Self::Gh100(Gh100Board::H200Sxm);

    pub(crate) fn is_gb202(self) -> bool {
        matches!(self, Self::Gb202(_))
    }

    pub(crate) fn is_gh100(self) -> bool {
        matches!(self, Self::Gh100(_))
    }

    pub(crate) const fn framebuffer_bytes(self) -> u64 {
        match self {
            // The released CCCL LLM copy case keeps two 1,441,398,784-byte
            // decode-logit buffers live at once. The former 256 MiB fixture
            // cannot satisfy that allocation; 4 GiB also leaves driver space.
            Self::Gb202(_) => 4 * 1024 * 1024 * 1024,
            // Four-rank stock NCCL on Hopper and Blackwell exhausted the
            // 1 GiB BAR while allocating a 256 MiB transport buffer.
            Self::Gb100 | Self::Gb110 | Self::Gh100(_) | Self::Gr100 => 2 * 1024 * 1024 * 1024,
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
            Self::Gh100(_) => Some((9, 0)),
            Self::Gb202(_) => Some((12, 0)),
            Self::Gr100 => Some((10, 7)),
        }
    }

    pub(super) fn compute_object_class(self) -> Option<u32> {
        match self {
            Self::Gb100 | Self::Gb110 | Self::Gr100 => Some(0xcdc0),
            Self::Gh100(_) => Some(0xcbc0),
            Self::Gb202(_) => Some(0xcec0),
        }
    }

    pub fn identity(self) -> PciIdentity {
        match self {
            Self::Gb202(Gb202Board::Rtx5090) => PciIdentity::GB202,
            Self::Gb202(Gb202Board::RtxPro6000Server) => PciIdentity {
                vendor: 0x10de,
                device: 0x2bb5,
                // The Server Edition ships in display-off mode.
                class: 0x030200,
            },
            Self::Gb202(Gb202Board::RtxPro6000Workstation) => PciIdentity {
                vendor: 0x10de,
                device: 0x2bb1,
                class: 0x030000,
            },
            Self::Gr100 => PciIdentity {
                vendor: 0x10de,
                device: 0x3041,
                class: 0x030200,
            },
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
            Self::Gh100(board) => PciIdentity {
                vendor: 0x10de,
                device: board.pci_ids().0,
                class: 0x030200,
            },
        }
    }

    pub(crate) fn subsystem_id(self, identity: PciIdentity) -> u16 {
        match self {
            Self::Gb202(Gb202Board::Rtx5090) => identity.device,
            Self::Gb202(Gb202Board::RtxPro6000Server) => 0x204e,
            Self::Gb202(Gb202Board::RtxPro6000Workstation) => 0x204b,
            Self::Gb100 => 0x1999,
            Self::Gb110 => 0x20e6,
            Self::Gh100(board) => board.pci_ids().1,
            Self::Gr100 => 0x221a,
        }
    }

    pub(crate) fn boot_registers(self) -> [(u64, u32); 2] {
        // PMC_BOOT_0 and PMC_BOOT_42 in NVIDIA's published nv_ref.h.
        let (boot_0, boot_42) = match self {
            Self::Gb202(_) => (0x1b20_00a1, 0x1b2a_1000),
            Self::Gb100 => (0x1a00_00a1, 0x1a0a_1000),
            // B300 uses GB110, implementation 3 in NVIDIA's g_hal_archimpl.h.
            Self::Gb110 => (0x1a30_00a1, 0x1a3a_1000),
            Self::Gh100(_) => (0x1800_00a1, 0x180a_1000),
            Self::Gr100 => (0x1c00_00a1, 0x1c0a_1000),
        };
        [(0, boot_0), (0xa00, boot_42)]
    }

    pub(super) fn fsp_boot_status_register(self) -> u64 {
        // NV_THERM_I2CS_SCRATCH in each architecture's dev_therm.h.
        match self {
            Self::Gb202(_) | Self::Gr100 => 0xad00bc,
            Self::Gb100 | Self::Gb110 | Self::Gh100(_) => 0x0200bc,
        }
    }

    pub(crate) fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::Gb202(Gb202Board::Rtx5090) => ("NVIDIA GeForce RTX 5090", "GeForce RTX 5090"),
            Self::Gb202(Gb202Board::RtxPro6000Server) => (
                "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "RTX PRO 6000 Blackwell Server Edition",
            ),
            Self::Gb202(Gb202Board::RtxPro6000Workstation) => (
                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                "RTX PRO 6000 Blackwell Workstation Edition",
            ),
            Self::Gr100 => ("NVIDIA VR NVL72", "VR NVL72"),
            Self::Gb100 => ("NVIDIA B200", "B200"),
            Self::Gb110 => ("NVIDIA B300 SXM6 AC", "B300 SXM6 AC"),
            Self::Gh100(Gh100Board::H100Sxm) => ("NVIDIA H100 80GB HBM3", "H100 80GB HBM3"),
            Self::Gh100(Gh100Board::H100Pcie) => ("NVIDIA H100 PCIe", "H100 PCIe"),
            Self::Gh100(Gh100Board::H200Sxm) => ("NVIDIA H200", "H200"),
        }
    }

    pub(super) fn copy_engine_fault_id(self, instance: u32) -> u32 {
        // NV_PFAULT_MMU_ENG_ID_CE0 in each chip's dev_fault.h.
        let first = match self {
            Self::Gb100 | Self::Gb110 | Self::Gb202(_) | Self::Gr100 => 65,
            Self::Gh100(_) => 43,
        };
        first + instance
    }

    pub(super) fn copy_channel_class(self) -> u32 {
        match self {
            Self::Gb202(_) => 0xca6f,
            Self::Gb100 | Self::Gb110 | Self::Gr100 => 0xc96f,
            Self::Gh100(_) => 0xc86f,
        }
    }

    pub(super) fn compute_channel_class(self) -> u32 {
        // GB202's stock CUDA client uses Blackwell GPFIFO A. Kernel scrub
        // channels on that model use the separate Blackwell GPFIFO B class.
        match self {
            Self::Gb202(_) => 0xc96f,
            _ => self.copy_channel_class(),
        }
    }

    pub(super) fn copy_object_class(self) -> u32 {
        match self {
            Self::Gb202(_) => 0xcab5,
            Self::Gb100 | Self::Gb110 | Self::Gr100 => 0xc9b5,
            Self::Gh100(_) => 0xc8b5,
        }
    }
}
