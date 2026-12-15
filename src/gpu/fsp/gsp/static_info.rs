/* SPDX-License-Identifier: MIT */

use sha2::{Digest, Sha384};

use crate::gpu::bar2::{bar1_directory_base, RESERVED_SIZE};
use crate::gpu::{Gb202Board, Gh100Board, Model};

use super::{double_word, invalid, put_word, INTERNAL_CLIENT, INTERNAL_DEVICE, INTERNAL_SUBDEVICE};

pub(super) const SIZE: usize = 1792;

// x86-64 GspSystemInfo and GspStaticConfigInfo layouts from NVIDIA 580.196.07's
// gsp_static_config.h and the SDK headers defining its nested structures.
const SYSTEM_INFO_SIZE: usize = 936;
const SYSTEM_BAR_OFFSETS: [usize; 3] = [0, 8, 16];
const SYSTEM_PCI_ADDRESS: usize = 32;
const GID_FLAGS: usize = 28;
const GID_LENGTH: usize = 32;
const GID_DATA: usize = 36;
const FB_REGION_COUNT: usize = 344;
const FIRST_FB_REGION_LIMIT: usize = 360;
const FIRST_FB_REGION_SUPPORT_ISO: usize = 381;
const RESERVED_FB_REGION_BASE: usize = 408;
const RESERVED_FB_REGION_LIMIT: usize = 416;
const RESERVED_FB_REGION_SIZE: usize = 424;
const FB_LENGTH: usize = 1352;
const GPU_NAME: usize = 1388;
const GPU_SHORT_NAME: usize = 1452;
const GPU_NAME_UTF16: usize = 1516;
const MIG_SUPPORTED: usize = 1657;
const BAR1_PDE_BASE: usize = 1664;
const BAR2_DIRECTORY_BASE: usize = 1672;
const INTERNAL_CLIENT_OFFSET: usize = 1728;
const INTERNAL_DEVICE_OFFSET: usize = 1732;
const INTERNAL_SUBDEVICE_OFFSET: usize = 1736;

pub(super) struct StaticInfo {
    pub(super) pci_address: u64,
    pub(super) bar_offsets: [u64; 3],
}

impl StaticInfo {
    pub(super) fn from_system_info(payload: &[u8]) -> std::io::Result<Self> {
        if payload.len() != SYSTEM_INFO_SIZE {
            return Err(invalid("Invalid GSP system info size"));
        }
        Ok(Self {
            pci_address: double_word(payload, SYSTEM_PCI_ADDRESS),
            bar_offsets: SYSTEM_BAR_OFFSETS.map(|offset| double_word(payload, offset)),
        })
    }

    pub(super) fn gid(&self, model: Model) -> [u8; 16] {
        // Give each PCI function in the guest a deterministic, fixture-local GID.
        let mut gid = Sha384::new();
        // Preserve the GB202 UUID across repository and executable renames.
        let gid_prefix: &[u8] = match model {
            Model::Gb202(Gb202Board::Rtx5090) => b"vfio-gpu:gb202:",
            Model::Gb202(Gb202Board::RtxPro6000Server) => b"virtual-gpu:rtx-pro-6000-server:",
            Model::Gb202(Gb202Board::RtxPro6000Workstation) => {
                b"virtual-gpu:rtx-pro-6000-workstation:"
            }
            Model::Gb100 => b"virtual-gpu:gb100:",
            Model::Gb110 => b"virtual-gpu:gb102:",
            Model::Gh100(Gh100Board::H100Sxm) => b"virtual-gpu:gh100:",
            Model::Gh100(Gh100Board::H100Pcie) => b"virtual-gpu:h100-pcie:",
            Model::Gh100(Gh100Board::H200Sxm) => b"virtual-gpu:h200-sxm:",
            Model::Gr100 => b"virtual-gpu:gr100:",
        };
        gid.update(gid_prefix);
        gid.update(self.pci_address.to_le_bytes());
        gid.finalize()[..16].try_into().unwrap()
    }

    pub(super) fn encode(&self, model: Model, mig_supported: bool) -> [u8; SIZE] {
        let mut data = [0; SIZE];
        let directory_base = model.usable_framebuffer_bytes();
        let framebuffer = model.framebuffer_bytes();

        // Describe the whole framebuffer, including GSP's reserved region.
        put_word(&mut data, FB_REGION_COUNT, 2);
        data[FIRST_FB_REGION_LIMIT..FIRST_FB_REGION_LIMIT + 8]
            .copy_from_slice(&(directory_base - 1).to_le_bytes());
        // CPU-RM allocates isochronous surfaces from the usable region even
        // when the display engine is disabled.
        data[FIRST_FB_REGION_SUPPORT_ISO] = 1;
        data[RESERVED_FB_REGION_BASE..RESERVED_FB_REGION_BASE + 8]
            .copy_from_slice(&directory_base.to_le_bytes());
        data[RESERVED_FB_REGION_LIMIT..RESERVED_FB_REGION_LIMIT + 8]
            .copy_from_slice(&(framebuffer - 1).to_le_bytes());
        data[RESERVED_FB_REGION_SIZE..RESERVED_FB_REGION_SIZE + 8]
            .copy_from_slice(&RESERVED_SIZE.to_le_bytes());
        data[FB_LENGTH..FB_LENGTH + 8].copy_from_slice(&framebuffer.to_le_bytes());
        if model.has_compute_channels() {
            data[BAR1_PDE_BASE..BAR1_PDE_BASE + 8]
                .copy_from_slice(&bar1_directory_base(model).to_le_bytes());
        }
        data[BAR2_DIRECTORY_BASE..BAR2_DIRECTORY_BASE + 8]
            .copy_from_slice(&directory_base.to_le_bytes());

        let (name, short_name) = model.names();
        data[GPU_NAME..GPU_NAME + name.len()].copy_from_slice(name.as_bytes());
        data[GPU_SHORT_NAME..GPU_SHORT_NAME + short_name.len()]
            .copy_from_slice(short_name.as_bytes());
        for (i, unit) in name.encode_utf16().enumerate() {
            let offset = GPU_NAME_UTF16 + i * 2;
            data[offset..offset + 2].copy_from_slice(&unit.to_le_bytes());
        }

        data[MIG_SUPPORTED] = u8::from(mig_supported);
        put_word(&mut data, GID_FLAGS, 2); // Binary GID, as used by CPU RM.
        put_word(&mut data, GID_LENGTH, 16);
        data[GID_DATA..GID_DATA + 16].copy_from_slice(&self.gid(model));

        put_word(&mut data, INTERNAL_CLIENT_OFFSET, INTERNAL_CLIENT);
        put_word(&mut data, INTERNAL_DEVICE_OFFSET, INTERNAL_DEVICE);
        put_word(&mut data, INTERNAL_SUBDEVICE_OFFSET, INTERNAL_SUBDEVICE);
        data
    }
}
