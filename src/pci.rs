/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

use rustix::event::{poll, PollFd, PollFlags, Timespec};
use rustix::fs::{fallocate, memfd_create, FallocateFlags, MemfdFlags};
use vfio_bindings::bindings::vfio::{
    vfio_region_info, vfio_region_sparse_mmap_area, VFIO_IRQ_INFO_AUTOMASKED,
    VFIO_IRQ_INFO_EVENTFD, VFIO_IRQ_INFO_MASKABLE, VFIO_IRQ_SET_ACTION_MASK,
    VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_ACTION_UNMASK, VFIO_IRQ_SET_DATA_EVENTFD,
    VFIO_PCI_CONFIG_REGION_INDEX, VFIO_PCI_ERR_IRQ_INDEX, VFIO_PCI_INTX_IRQ_INDEX,
    VFIO_PCI_MSIX_IRQ_INDEX, VFIO_PCI_MSI_IRQ_INDEX, VFIO_PCI_NUM_IRQS, VFIO_PCI_NUM_REGIONS,
    VFIO_PCI_REQ_IRQ_INDEX, VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ,
    VFIO_REGION_INFO_FLAG_WRITE,
};
use vfio_user::{DmaMapFlags, DmaUnmapFlags, IrqInfo, ServerBackend, ServerRegion, SparseArea};

use crate::cx7::{Cx7, MSI_X_PBA, MSI_X_TABLE, MSI_X_VECTORS};
use crate::dma::DmaMappings;
use crate::fabric::{management::ManagementPort, GpuEndpoint, SwitchEndpoint};
use crate::gpu::bar2;
use crate::gpu::fsp::Mailbox;
use crate::gpu::Model;
use crate::nvswitch::Ls10;

const CONFIG_SIZE: usize = 256;
const PCIE_CONFIG_SIZE: usize = 4096;
const MEMORY_64: u32 = 0x04;
const PREFETCHABLE_MEMORY_64: u32 = 0x0c;
pub(crate) const NVIDIA_BAR0_SIZE: u64 = 16 * 1024 * 1024;
// Small framebuffer backing used by isolated unit fixtures. Device capacity
// comes from Model::framebuffer_bytes and is reflected in its PCI BARs.
#[cfg(test)]
pub(crate) const NVIDIA_FRAMEBUFFER_SIZE: u64 = 256 * 1024 * 1024;
// NVIDIA's GB202 XAL window register.
const BAR0_WINDOW_BASE_REGISTER: u64 = 0x10fd40;
const BAR0_WINDOW_BASE_MASK: u32 = (1 << 23) - 1;
// The driver's kbusSetupDefaultBar0Window uses NV_PRAMIN from GM107 dev_ram.h.
// BAR0 registers starting at 0x800000 must never alias the selected framebuffer.
const PRAMIN_START: u64 = 0x700000;
const PRAMIN_SIZE: u64 = 1024 * 1024;
const PRAMIN_BASE_GRANULARITY: u64 = 1 << 16;
pub(crate) const PCI_REVISION_ID: u8 = 0;
// GB202 uses the Turing software interrupt HAL and the physical function
// interrupt tree at NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET.
const INTR_BASE: u64 = 0x00b8_0000;
const SOFTWARE_VECTOR: u32 = 129;
const SOFTWARE_LEAF: u64 = (SOFTWARE_VECTOR / 32) as u64 * 4;
const SOFTWARE_BIT: u32 = 1 << (SOFTWARE_VECTOR % 32);
const SOFTWARE_SUBTREE: u32 = 1 << (SOFTWARE_VECTOR / 64);
// Blackwell dev_vm.h places GSP_INTR_0 in the same leaf as SWGEN.
const GSP_STATUS_BIT: u32 = 1 << (155 % 32);
const STATUS_LEAF_BITS: u32 = SOFTWARE_BIT | GSP_STATUS_BIT;
const REPLAYABLE_FAULT_VECTOR: u32 = 64;
const REPLAYABLE_FAULT_LEAF: u64 = (REPLAYABLE_FAULT_VECTOR / 32) as u64 * 4;
const REPLAYABLE_FAULT_BIT: u32 = 1 << (REPLAYABLE_FAULT_VECTOR % 32);
const REPLAYABLE_FAULT_SUBTREE: u32 = 1 << (REPLAYABLE_FAULT_VECTOR / 64);
const PCI_STATUS: u64 = 0x06;
const PCI_STATUS_INTERRUPT: u8 = 1 << 3;
const INTR_LEAF: u64 = INTR_BASE + 0x1000 + SOFTWARE_LEAF;
const INTR_LEAF_EN_SET: u64 = INTR_BASE + 0x1200 + SOFTWARE_LEAF;
const INTR_LEAF_EN_CLEAR: u64 = INTR_BASE + 0x1400 + SOFTWARE_LEAF;
const INTR_TOP: u64 = INTR_BASE + 0x1600;
const INTR_TOP_EN_SET: u64 = INTR_BASE + 0x1608;
const INTR_TOP_EN_CLEAR: u64 = INTR_BASE + 0x1610;
const INTR_LEAF_TRIGGER: u64 = INTR_BASE + 0x1640;

#[derive(Default)]
struct SoftwareInterrupt {
    top_enabled: u32,
    leaf_enabled: u32,
    pending: u32,
    delivered: u32,
    fault_leaf_enabled: bool,
    fault_pending: bool,
    fault_delivered: bool,
    masked: bool,
}

impl SoftwareInterrupt {
    fn asserted(&self) -> bool {
        (self.pending & self.leaf_enabled != 0 && self.top_enabled & SOFTWARE_SUBTREE != 0)
            || (self.fault_pending
                && self.fault_leaf_enabled
                && self.top_enabled & REPLAYABLE_FAULT_SUBTREE != 0)
    }

    fn read(&self, offset: u64) -> Option<u32> {
        Some(match offset {
            INTR_TOP => {
                ((u32::from(self.pending & self.leaf_enabled != 0) * SOFTWARE_SUBTREE)
                    | (u32::from(self.fault_pending && self.fault_leaf_enabled)
                        * REPLAYABLE_FAULT_SUBTREE))
                    & self.top_enabled
            }
            INTR_TOP_EN_SET | INTR_TOP_EN_CLEAR => self.top_enabled,
            INTR_LEAF => self.pending,
            INTR_LEAF_EN_SET | INTR_LEAF_EN_CLEAR => self.leaf_enabled,
            offset if offset == INTR_BASE + 0x1000 + REPLAYABLE_FAULT_LEAF => {
                u32::from(self.fault_pending) * REPLAYABLE_FAULT_BIT
            }
            offset
                if offset == INTR_BASE + 0x1200 + REPLAYABLE_FAULT_LEAF
                    || offset == INTR_BASE + 0x1400 + REPLAYABLE_FAULT_LEAF =>
            {
                u32::from(self.fault_leaf_enabled) * REPLAYABLE_FAULT_BIT
            }
            _ => return None,
        })
    }

    fn write(&mut self, offset: u64, value: u32) -> bool {
        match offset {
            INTR_TOP_EN_SET => self.top_enabled |= value,
            INTR_TOP_EN_CLEAR => self.top_enabled &= !value,
            INTR_LEAF_EN_SET => self.leaf_enabled |= value & STATUS_LEAF_BITS,
            INTR_LEAF_EN_CLEAR => self.leaf_enabled &= !value,
            INTR_LEAF => {
                self.pending &= !value;
                self.delivered &= !value;
            }
            INTR_LEAF_TRIGGER if value == SOFTWARE_VECTOR => self.pending |= SOFTWARE_BIT,
            offset if offset == INTR_BASE + 0x1200 + REPLAYABLE_FAULT_LEAF => {
                self.fault_leaf_enabled |= value & REPLAYABLE_FAULT_BIT != 0;
            }
            offset if offset == INTR_BASE + 0x1400 + REPLAYABLE_FAULT_LEAF => {
                self.fault_leaf_enabled &= value & REPLAYABLE_FAULT_BIT == 0;
            }
            offset if offset == INTR_BASE + 0x1000 + REPLAYABLE_FAULT_LEAF => {
                if value & REPLAYABLE_FAULT_BIT != 0 {
                    log::debug!("Guest acknowledged replayable fault interrupt");
                    self.fault_pending = false;
                    self.fault_delivered = false;
                }
            }
            INTR_LEAF_TRIGGER => {}
            _ => return false,
        }
        true
    }

    fn signal(&mut self, fd: Option<&File>, intx: bool) -> io::Result<()> {
        let status = if self.top_enabled & SOFTWARE_SUBTREE != 0 {
            self.pending & self.leaf_enabled & !self.delivered
        } else {
            0
        };
        let fault = self.fault_pending
            && self.fault_leaf_enabled
            && self.top_enabled & REPLAYABLE_FAULT_SUBTREE != 0;
        if (status != 0 || fault && !self.fault_delivered) && (!intx || !self.masked) {
            if let Some(mut fd) = fd {
                fd.write_all(&1u64.to_ne_bytes())?;
                if fault && !self.fault_delivered {
                    log::debug!("Delivered replayable GPU fault interrupt");
                }
                self.delivered |= status;
                self.fault_delivered |= fault;
                if intx {
                    self.masked = true;
                }
            }
        }
        Ok(())
    }

    fn raise_fault(&mut self) {
        self.fault_pending = true;
        log::debug!(
            "Replayable GPU fault interrupt pending (leaf_enabled={}, top_enabled={})",
            self.fault_leaf_enabled,
            self.top_enabled & REPLAYABLE_FAULT_SUBTREE != 0
        );
    }

    fn set_gsp_status(&mut self, pending: bool) -> bool {
        let changed = (self.pending & GSP_STATUS_BIT != 0) != pending;
        if pending {
            self.pending |= GSP_STATUS_BIT;
        } else {
            self.pending &= !GSP_STATUS_BIT;
            self.delivered &= !GSP_STATUS_BIT;
        }
        changed
    }

    fn unmask_intx(&mut self) {
        self.masked = false;
        // INTx is level triggered. A pending leaf must be asserted again when
        // QEMU resamples the line after the guest completes an interrupt.
        self.delivered = 0;
        self.fault_delivered = false;
    }
}

#[derive(Clone, Copy)]
pub struct PciIdentity {
    pub vendor: u16,
    pub device: u16,
    pub class: u32,
}

impl PciIdentity {
    pub const GB202: Self = Self {
        vendor: 0x10de,
        device: 0x2b85,
        class: 0x030000,
    };

    pub(crate) fn device_vendor_id(self) -> u32 {
        (u32::from(self.device) << 16) | u32::from(self.vendor)
    }
}

#[derive(Clone, Copy)]
pub enum Profile {
    Fixture,
    Nvidia(Model),
    Ls10,
    Cx7,
}

struct Bar {
    index: usize,
    len: u64,
    flags: u32,
    file_backed: bool,
}

// In NVIDIA RM aperture order: registers, framebuffer, instance memory.
const fn nvidia_bars(framebuffer_bytes: u64) -> [Bar; 3] {
    [
        Bar {
            index: 0,
            len: NVIDIA_BAR0_SIZE,
            flags: 0,
            file_backed: false,
        },
        Bar {
            index: 1,
            len: framebuffer_bytes,
            flags: PREFETCHABLE_MEMORY_64,
            file_backed: true,
        },
        Bar {
            index: 3,
            len: bar2::SIZE,
            flags: PREFETCHABLE_MEMORY_64,
            // QEMU must send region requests so the model can apply the BAR2 tables.
            file_backed: false,
        },
    ]
}

const NVIDIA_GB202_BARS: [Bar; 3] = nvidia_bars(Model::RTX_5090.framebuffer_bytes());
const NVIDIA_B200_B300_BARS: [Bar; 3] = nvidia_bars(Model::Gb100.framebuffer_bytes());
const NVIDIA_GH100_BARS: [Bar; 3] = nvidia_bars(Model::H100_SXM.framebuffer_bytes());

pub(crate) fn nvidia_bar_sizes(model: Model) -> [u64; 3] {
    nvidia_bars(model.framebuffer_bytes()).map(|bar| bar.len)
}

impl Profile {
    fn bars(self) -> &'static [Bar] {
        match self {
            Self::Fixture => &[Bar {
                index: 0,
                len: 4096,
                flags: 0,
                file_backed: true,
            }],
            Self::Nvidia(Model::Gb100 | Model::Gb110) => &NVIDIA_B200_B300_BARS,
            Self::Nvidia(Model::Gh100(_) | Model::Gr100) => &NVIDIA_GH100_BARS,
            Self::Nvidia(Model::Gb202(_)) => &NVIDIA_GB202_BARS,
            Self::Cx7 => &[Bar {
                index: 0,
                len: Cx7::BAR0_SIZE,
                flags: MEMORY_64,
                file_backed: false,
            }],
            Self::Ls10 => &[Bar {
                index: 0,
                len: Ls10::BAR0_SIZE,
                flags: MEMORY_64,
                file_backed: false,
            }],
        }
    }
}

const PCIE_CAP: usize = 0x40;
const GR100_MSIX_CAP: usize = 0x7c;
// QEMU owns MSI-X table and pending-bit access in these two BAR0 pages.
const GR100_MSIX_TABLE: u32 = NVIDIA_BAR0_SIZE as u32 - 0x2000;
const GR100_MSIX_PBA: u32 = NVIDIA_BAR0_SIZE as u32 - 0x1000;
const VPD_CAP: usize = 0x40;
const MSIX_CAP: usize = 0x48;
const GH100_PCIE_CAP: usize = 0x60;
// dev_xtl_ep_pri.h and dev_xtl_ep_pcfg_gpu.h define the link register mirror.
const GH100_PCIE_CONFIG_MIRROR: u64 = 0x92000;
const GH100_LINK_CAPABILITIES: u64 = 0x6c;
const GH100_LINK_CONTROL_STATUS: u64 = 0x70;
// dev_vm.h defines 4096 notification entries per access counter buffer.
const ACCESS_COUNTER_BUFFER_SIZE: u64 = INTR_BASE + 0x3110;
const SECOND_ACCESS_COUNTER_BUFFER_SIZE: u64 = INTR_BASE + 0x3210;
pub(crate) const ACCESS_COUNTER_ENTRIES: u32 = 4096;

struct PciConfig {
    bytes: Vec<u8>,
    writable: Vec<u8>,
    vpd: Option<Vec<u8>>,
}

impl PciConfig {
    fn new(identity: PciIdentity, profile: Profile) -> Self {
        let pcie_cap = match profile {
            Profile::Nvidia(Model::Gb100 | Model::Gb110 | Model::Gr100) => Some(PCIE_CAP),
            Profile::Nvidia(Model::Gh100(_) | Model::Gb202(_)) => Some(GH100_PCIE_CAP),
            Profile::Fixture | Profile::Ls10 | Profile::Cx7 => None,
        };
        // QEMU limits a 256-byte VFIO region to conventional PCI config space.
        let size = if pcie_cap.is_some() {
            PCIE_CONFIG_SIZE
        } else {
            CONFIG_SIZE
        };
        let rubin = matches!(profile, Profile::Nvidia(Model::Gr100));
        let mut config = Self {
            bytes: vec![0; size],
            writable: vec![0; size],
            vpd: matches!(profile, Profile::Cx7).then(cx7_vpd),
        };
        let device_vendor = identity.device_vendor_id().to_le_bytes();
        config.bytes[..4].copy_from_slice(&device_vendor);
        config.bytes[8] = PCI_REVISION_ID;
        config.bytes[0x09..0x0c].copy_from_slice(&identity.class.to_le_bytes()[..3]);
        config.bytes[0x2c..0x30].copy_from_slice(&device_vendor);
        if let Profile::Nvidia(model) = profile {
            config.bytes[0x2e..0x30].copy_from_slice(&model.subsystem_id(identity).to_le_bytes());
        }
        config.bytes[0x3d] = 1; // INTA.

        config.writable[4..6].copy_from_slice(&0x07ffu16.to_le_bytes());
        config.writable[0x0c..0x0e].fill(0xff);
        config.writable[0x3c] = 0xff;

        if let Some(capability) = pcie_cap {
            // NVIDIA's BIF HAL obtains the link rate for UVM registration.
            config.bytes[6] |= 0x10; // PCI_STATUS_CAP_LIST.
            config.bytes[0x34] = capability as u8;
            config.bytes[capability] = 0x10; // PCI Express capability.
            config.bytes[capability + 2] = 2; // Version 2 endpoint.

            // Match the Gen1 link already reported by GSP-RM, with one lane.
            const GEN1_X1: u8 = 0x11;
            config.bytes[capability + 0x0c] = GEN1_X1; // Link Capabilities.
            config.bytes[capability + 0x12] = GEN1_X1; // Link Status.
            config.bytes[capability + 0x2c] = 1 << 1; // Supported Link Speeds.
            if rubin {
                config.bytes[capability + 1] = GR100_MSIX_CAP as u8;
                config.add_msix(GR100_MSIX_CAP, 1, GR100_MSIX_TABLE, GR100_MSIX_PBA);
            } else {
                config.bytes[capability + 0x30] = 1; // Target Link Speed.
            }
        }

        if matches!(profile, Profile::Ls10) {
            config.bytes[6] = 0x10; // PCI_STATUS_CAP_LIST.
            config.bytes[0x34] = 0x40;
            config.bytes[0x40] = 0x05; // MSI, with one 64-bit message address.
            config.bytes[0x42] = 0x80;
            config.writable[0x42] = 0x01;
            config.writable[0x44..0x4e].fill(0xff);
            config.writable[0x44] = 0xfc;
        }

        if config.vpd.is_some() {
            config.bytes[6] = 0x10; // PCI_STATUS_CAP_LIST.
            config.bytes[0x34] = VPD_CAP as u8;
            config.bytes[VPD_CAP..VPD_CAP + 2].copy_from_slice(&[0x03, MSIX_CAP as u8]);
            config.writable[VPD_CAP + 2..VPD_CAP + 4].copy_from_slice(&[0xfc, 0xff]);
            config.add_msix(
                MSIX_CAP,
                MSI_X_VECTORS,
                MSI_X_TABLE as u32,
                MSI_X_PBA as u32,
            );
        }

        for bar in profile.bars() {
            let first = 0x10 + bar.index * 4;
            let width = if bar.flags & MEMORY_64 != 0 { 8 } else { 4 };
            config.bytes[first..first + 4].copy_from_slice(&bar.flags.to_le_bytes());
            // PCI BAR sizing uses the writable address bits on readback.
            let mask = (!(bar.len - 1)).to_le_bytes();
            config.writable[first..first + width].copy_from_slice(&mask[..width]);
        }
        config
    }

    fn add_msix(&mut self, offset: usize, vectors: usize, table: u32, pba: u32) {
        self.bytes[offset] = 0x11; // MSI-X capability.
        self.bytes[offset + 2..offset + 4].copy_from_slice(&((vectors - 1) as u16).to_le_bytes());
        self.writable[offset + 3] = 0xc0;
        self.bytes[offset + 4..offset + 8].copy_from_slice(&table.to_le_bytes());
        self.bytes[offset + 8..offset + 12].copy_from_slice(&pba.to_le_bytes());
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> io::Result<()> {
        let offset = checked_offset(self.bytes.len() as u64, offset, data.len())?;
        data.copy_from_slice(&self.bytes[offset..offset + data.len()]);
        Ok(())
    }

    fn write(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        let offset = checked_offset(self.bytes.len() as u64, offset, data.len())?;
        for (index, value) in data.iter().enumerate() {
            let index = offset + index;
            let mask = self.writable[index];
            self.bytes[index] = (self.bytes[index] & !mask) | (value & mask);
        }
        if let Some(vpd) = &self.vpd {
            let address = VPD_CAP + 2;
            if offset < address + 2 && offset + data.len() > address {
                let request =
                    u16::from_le_bytes(self.bytes[address..address + 2].try_into().unwrap());
                // RO VPD fetches a dword and sets the completion flag. Writes
                // are unsupported because this function has no writeable VPD.
                if request & 0x8000 == 0 {
                    let offset = usize::from(request);
                    let payload = vpd.get(offset..offset + 4).unwrap_or(&[0xff; 4]);
                    self.bytes[VPD_CAP + 4..VPD_CAP + 8].copy_from_slice(payload);
                    self.bytes[address + 1] |= 0x80;
                }
            }
        }
        Ok(())
    }
}

// PCI VPD: identifier, read-only keyword data, checksum, end tag.
fn cx7_vpd() -> Vec<u8> {
    let name = b"Virtual ConnectX-7 NVLink Management";
    let marker = b"MLX:MN=MLNX:SMDL=SW_MNG";
    let mut vpd = vec![0x82, name.len() as u8, 0];
    vpd.extend_from_slice(name);
    vpd.extend_from_slice(&[
        0x90,
        (marker.len() + 7) as u8,
        0,
        b'V',
        b'A',
        marker.len() as u8,
    ]);
    vpd.extend_from_slice(marker);
    vpd.extend_from_slice(b"RV\x01");
    let checksum = vpd.iter().fold(0u8, |sum, byte| sum.wrapping_sub(*byte));
    vpd.extend_from_slice(&[checksum, 0x78]);
    vpd.resize(vpd.len().next_multiple_of(4), 0xff);
    vpd
}

mod worker;
pub(crate) use worker::serve;

pub struct Device {
    profile: Profile,
    config: PciConfig,
    bars: [Option<File>; 6],
    bar0_window_base: u32,
    fsp: Option<Mailbox>,
    ls10: Option<Ls10>,
    cx7: Option<Cx7>,
    dma: DmaMappings,
    interrupts: [Option<File>; VFIO_PCI_NUM_IRQS as usize],
    intx_mask_event: Option<File>,
    intx_unmask_event: Option<File>,
    software_interrupt: SoftwareInterrupt,
}

impl Device {
    pub fn new(profile: Profile, identity: PciIdentity) -> io::Result<Self> {
        let mut device = Self {
            profile,
            config: PciConfig::new(identity, profile),
            bars: Default::default(),
            bar0_window_base: 0,
            fsp: None,
            ls10: matches!(profile, Profile::Ls10).then(Ls10::new),
            cx7: matches!(profile, Profile::Cx7).then(Cx7::default),
            dma: DmaMappings::default(),
            interrupts: Default::default(),
            intx_mask_event: None,
            intx_unmask_event: None,
            software_interrupt: SoftwareInterrupt::default(),
        };
        for bar in profile.bars().iter().filter(|bar| bar.file_backed) {
            let compute_framebuffer = bar.index == 1
                && matches!(profile, Profile::Nvidia(model) if model.has_compute_channels());
            let file = if compute_framebuffer {
                bar2::allocate_framebuffer(bar.len)?
            } else {
                let file = File::from(memfd_create("virtual-gpu-bar", MemfdFlags::CLOEXEC)?);
                file.set_len(bar.len)?;
                file
            };
            device.bars[bar.index] = Some(file);
        }
        if let (Profile::Nvidia(model), Some(framebuffer)) = (profile, &device.bars[1]) {
            device.fsp = Some(Mailbox::new(model, identity, framebuffer.try_clone()?));
        }
        device.reset()?;
        Ok(device)
    }

    pub(crate) fn connect_gpu(&mut self, endpoint: GpuEndpoint) {
        self.fsp.as_mut().unwrap().connect_fabric(endpoint);
    }

    pub(crate) fn connect_switch(&mut self, endpoint: SwitchEndpoint) {
        self.ls10.as_mut().unwrap().connect_fabric(endpoint);
    }

    pub fn regions(&self) -> Vec<ServerRegion> {
        (0..VFIO_PCI_NUM_REGIONS)
            .map(|index| {
                let length = if index == VFIO_PCI_CONFIG_REGION_INDEX {
                    self.config.bytes.len() as u64
                } else {
                    self.bar(index).map_or(0, |bar| bar.len)
                };
                // CPU-RM manages BAR1 mappings for compute, including its message
                // page. Keep the framebuffer file private to the backend.
                let mmap_fd = if index == 1
                    && matches!(self.profile, Profile::Nvidia(model) if model.has_compute_channels())
                {
                    None
                } else {
                    self.bars
                        .get(index as usize)
                        .and_then(Option::as_ref)
                        .map(AsRawFd::as_raw_fd)
                };
                let mut flags = 0;
                if length != 0 {
                    flags |= VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
                }
                let sparse_areas = if mmap_fd.is_some() {
                    flags |= VFIO_REGION_INFO_FLAG_MMAP;
                    vec![SparseArea {
                        area: vfio_region_sparse_mmap_area {
                            offset: 0,
                            size: length,
                        },
                    }]
                } else {
                    Vec::new()
                };
                ServerRegion {
                    region_info: vfio_region_info {
                        argsz: size_of::<vfio_region_info>() as u32,
                        flags,
                        index,
                        size: length,
                        ..Default::default()
                    },
                    sparse_areas,
                    mmap_fd,
                }
            })
            .collect()
    }

    pub(crate) fn attach_cx7(&mut self, cx7: Cx7) {
        *self.cx7.as_mut().unwrap() = cx7;
    }

    pub(crate) fn connect_management(
        &mut self,
        endpoint: SwitchEndpoint,
        port: ManagementPort,
    ) -> io::Result<()> {
        self.cx7
            .as_mut()
            .unwrap()
            .connect_management(endpoint, port)
    }

    pub fn irqs(&self) -> Vec<IrqInfo> {
        (0..VFIO_PCI_NUM_IRQS)
            .map(|index| {
                let count = match index {
                    VFIO_PCI_MSIX_IRQ_INDEX if self.cx7.is_some() => MSI_X_VECTORS as u32,
                    VFIO_PCI_MSIX_IRQ_INDEX
                        if matches!(self.profile, Profile::Nvidia(Model::Gr100)) =>
                    {
                        1
                    }
                    VFIO_PCI_MSI_IRQ_INDEX if self.ls10.is_some() => 1,
                    VFIO_PCI_INTX_IRQ_INDEX | VFIO_PCI_ERR_IRQ_INDEX | VFIO_PCI_REQ_IRQ_INDEX => 1,
                    _ => 0,
                };
                let flags = if index == VFIO_PCI_INTX_IRQ_INDEX {
                    VFIO_IRQ_INFO_EVENTFD | VFIO_IRQ_INFO_MASKABLE | VFIO_IRQ_INFO_AUTOMASKED
                } else if count != 0 {
                    VFIO_IRQ_INFO_EVENTFD
                } else {
                    0
                };
                IrqInfo {
                    index,
                    flags,
                    count,
                }
            })
            .collect()
    }

    fn signal_software_interrupt(&mut self) -> io::Result<()> {
        if let (Profile::Nvidia(Model::Gr100), Some(msix)) = (
            self.profile,
            &self.interrupts[VFIO_PCI_MSIX_IRQ_INDEX as usize],
        ) {
            return self.software_interrupt.signal(Some(msix), false);
        }
        let intx = self.interrupts[VFIO_PCI_INTX_IRQ_INDEX as usize].as_ref();
        self.software_interrupt.signal(intx, true)
    }

    fn poll_intx_events(&mut self) -> io::Result<()> {
        fn notified(event: &File) -> io::Result<bool> {
            let mut fds = [PollFd::new(event, PollFlags::IN)];
            let now = Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            if poll(&mut fds, Some(&now))? == 0 {
                return Ok(false);
            }
            let mut bytes = [0; 8];
            let mut event = event;
            event.read_exact(&mut bytes)?;
            Ok(true)
        }

        if let Some(event) = &self.intx_mask_event {
            if notified(event)? {
                self.software_interrupt.masked = true;
            }
        }
        if let Some(event) = &self.intx_unmask_event {
            if notified(event)? {
                self.software_interrupt.unmask_intx();
            }
        }
        Ok(())
    }

    fn bar(&self, index: u32) -> Option<&Bar> {
        self.profile
            .bars()
            .iter()
            .find(|bar| bar.index == index as usize)
    }

    fn check_bar(&self, region: u32, offset: u64, len: usize) -> io::Result<()> {
        let size = self.bar(region).map_or(0, |bar| bar.len);
        checked_offset(size, offset, len)?;
        Ok(())
    }

    fn pramin_framebuffer_offset(&self, offset: u64, len: usize) -> io::Result<Option<u64>> {
        if !(PRAMIN_START..PRAMIN_START + PRAMIN_SIZE).contains(&offset) {
            return Ok(None);
        }
        let relative = offset - PRAMIN_START;
        checked_offset(PRAMIN_SIZE, relative, len)?;
        let framebuffer_offset =
            u64::from(self.bar0_window_base) * PRAMIN_BASE_GRANULARITY + relative;
        self.check_bar(1, framebuffer_offset, len)?;
        Ok(Some(framebuffer_offset))
    }
}

fn checked_offset(size: u64, offset: u64, len: usize) -> io::Result<usize> {
    if offset
        .checked_add(len as u64)
        .is_some_and(|end| end <= size)
    {
        return Ok(offset as usize);
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "PCI region access is out of bounds",
    ))
}

impl ServerBackend for Device {
    fn region_read(&mut self, region: u32, offset: u64, data: &mut [u8]) -> io::Result<()> {
        if region == VFIO_PCI_CONFIG_REGION_INDEX {
            self.config.read(offset, data)?;
            // Linux VFIO checks PCI status before forwarding a shared INTx.
            if let Some(status) = PCI_STATUS
                .checked_sub(offset)
                .filter(|_| self.software_interrupt.asserted())
                .and_then(|index| data.get_mut(index as usize))
            {
                *status |= PCI_STATUS_INTERRUPT;
            }
            return Ok(());
        }
        self.check_bar(region, offset, data.len())?;
        if let Some(cx7) = &self.cx7 {
            cx7.read(offset, data);
            return Ok(());
        }
        if let Some(ls10) = &mut self.ls10 {
            ls10.read(offset, data);
            return Ok(());
        }
        if let Some(fsp) = self.fsp.as_ref().filter(|_| {
            region == 1
                && matches!(self.profile, Profile::Nvidia(model) if model.has_compute_channels())
        }) {
            return fsp.read_bar1(offset, data, &self.dma).inspect_err(|error| {
                log::debug!(
                    "BAR1 read at {offset:#x} of {} bytes failed: {error}",
                    data.len()
                );
            });
        }
        if let Some(file) = self.bars.get(region as usize).and_then(Option::as_ref) {
            return file.read_exact_at(data, offset);
        }
        if let (3, Some(fsp)) = (region, &self.fsp) {
            return fsp
                .bar2()
                .and_then(|bar2| bar2.read(offset, data, &self.dma))
                .inspect_err(|error| {
                    log::debug!("BAR2 read of {} bytes failed: {error}", data.len());
                });
        }
        if region == 0 && data.len() == 4 && self.fsp.is_some() {
            let pcie_register = offset.wrapping_sub(GH100_PCIE_CONFIG_MIRROR);
            if matches!(
                self.profile,
                Profile::Nvidia(Model::Gh100(_) | Model::Gb202(_))
            ) && matches!(
                pcie_register,
                GH100_LINK_CAPABILITIES | GH100_LINK_CONTROL_STATUS
            ) {
                return self.config.read(pcie_register, data);
            }
            if matches!(
                (self.profile, offset),
                (
                    Profile::Nvidia(Model::Gh100(_) | Model::Gb202(_)),
                    ACCESS_COUNTER_BUFFER_SIZE
                ) | (
                    Profile::Nvidia(Model::Gb100 | Model::Gb110),
                    ACCESS_COUNTER_BUFFER_SIZE | SECOND_ACCESS_COUNTER_BUFFER_SIZE
                )
            ) {
                data.copy_from_slice(&ACCESS_COUNTER_ENTRIES.to_le_bytes());
                return Ok(());
            }
            if let Some(value) = self.software_interrupt.read(offset) {
                data.copy_from_slice(&value.to_le_bytes());
                return Ok(());
            }
        }
        if let (0, Some(fsp), 4) = (region, &mut self.fsp, data.len()) {
            if let Some(value) = fsp.read(offset) {
                data.copy_from_slice(&value.to_le_bytes());
                return Ok(());
            }
        }
        if let (0, Some(framebuffer)) = (region, &self.bars[1]) {
            if offset == BAR0_WINDOW_BASE_REGISTER && data.len() == size_of::<u32>() {
                data.copy_from_slice(&self.bar0_window_base.to_le_bytes());
                return Ok(());
            }
            if let Some(offset) = self.pramin_framebuffer_offset(offset, data.len())? {
                return framebuffer.read_exact_at(data, offset);
            }
        }

        data.fill(0);
        if let (0, Profile::Nvidia(model)) = (region, self.profile) {
            for (address, value) in model.boot_registers() {
                for (index, byte) in value.to_le_bytes().into_iter().enumerate() {
                    if let Some(position) = (address + index as u64).checked_sub(offset) {
                        if let Some(target) = data.get_mut(position as usize) {
                            *target = byte;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn region_write(&mut self, region: u32, offset: u64, data: &[u8]) -> io::Result<()> {
        if region == VFIO_PCI_CONFIG_REGION_INDEX {
            return self.config.write(offset, data);
        }
        self.check_bar(region, offset, data.len())?;
        if let Some(cx7) = &mut self.cx7 {
            return cx7.write(offset, data);
        }
        if let Some(ls10) = &mut self.ls10 {
            ls10.write(offset, data, &self.dma);
            return Ok(());
        }
        if let Some(fsp) = self.fsp.as_mut().filter(|_| {
            region == 1
                && matches!(self.profile, Profile::Nvidia(model) if model.has_compute_channels())
        }) {
            return fsp
                .write_bar1(offset, data, &self.dma)
                .inspect_err(|error| {
                    log::debug!(
                        "BAR1 write at {offset:#x} of {} bytes failed: {error}",
                        data.len()
                    );
                });
        }
        if let Some(file) = self.bars.get(region as usize).and_then(Option::as_ref) {
            return file.write_all_at(data, offset);
        }
        if let (3, Some(fsp)) = (region, &mut self.fsp) {
            return fsp
                .write_bar2(offset, data, &self.dma)
                .inspect_err(|error| {
                    log::debug!("BAR2 write of {} bytes failed: {error}", data.len());
                });
        }
        if let (0, Some(fsp), Ok(bytes)) = (region, &mut self.fsp, data.try_into()) {
            let value = u32::from_le_bytes(bytes);
            if self.software_interrupt.write(offset, value) {
                return self.signal_software_interrupt();
            }
            if fsp.write(offset, value, &self.dma) {
                if self
                    .software_interrupt
                    .set_gsp_status(fsp.status_interrupt_pending())
                {
                    return self.signal_software_interrupt();
                }
                return Ok(());
            }
        }
        if let (0, Some(framebuffer)) = (region, &self.bars[1]) {
            if let (BAR0_WINDOW_BASE_REGISTER, Ok(bytes)) = (offset, data.try_into()) {
                self.bar0_window_base = u32::from_le_bytes(bytes) & BAR0_WINDOW_BASE_MASK;
                return Ok(());
            }
            if let Some(offset) = self.pramin_framebuffer_offset(offset, data.len())? {
                return framebuffer.write_all_at(data, offset);
            }
        }
        Ok(())
    }

    fn dma_map(
        &mut self,
        flags: DmaMapFlags,
        offset: u64,
        address: u64,
        size: u64,
        file: Option<File>,
    ) -> io::Result<()> {
        if let Some(cx7) = &mut self.cx7 {
            return cx7.dma_map(flags, offset, address, size, file);
        }
        self.dma.map(flags, offset, address, size, file)
    }

    fn dma_unmap(&mut self, flags: DmaUnmapFlags, address: u64, size: u64) -> io::Result<()> {
        if let Some(cx7) = &mut self.cx7 {
            return cx7.dma_unmap(flags, address, size);
        }
        self.dma.unmap(flags, address, size)
    }

    fn reset(&mut self) -> io::Result<()> {
        if let Some(cx7) = &mut self.cx7 {
            cx7.reset();
        }
        if let Some(ls10) = &mut self.ls10 {
            ls10.reset();
        }
        if let Some(fsp) = &mut self.fsp {
            self.bar0_window_base = 0;
            self.software_interrupt = SoftwareInterrupt::default();
            fsp.reset();
        }
        for bar in self.profile.bars() {
            if let Some(file) = &self.bars[bar.index] {
                let clear = FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE;
                fallocate(file, clear, 0, bar.len)?;
            }
        }
        if let Some(file) = &self.bars[0] {
            file.write_all_at(b"VFIO", 0)?;
        }
        Ok(())
    }

    fn set_irqs(
        &mut self,
        index: u32,
        flags: u32,
        start: u32,
        count: u32,
        mut fds: Vec<File>,
    ) -> io::Result<()> {
        if let (VFIO_PCI_MSIX_IRQ_INDEX, Some(cx7)) = (index, &mut self.cx7) {
            if flags & VFIO_IRQ_SET_ACTION_TRIGGER != 0 {
                return cx7.set_interrupts(start, count, fds);
            }
            return Ok(());
        }
        if flags & VFIO_IRQ_SET_ACTION_TRIGGER != 0 {
            let current = self.interrupts.get_mut(index as usize).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "Invalid PCI interrupt index")
            })?;
            if count == 0 {
                *current = None;
            } else if flags & VFIO_IRQ_SET_DATA_EVENTFD != 0 {
                if start != 0 || count != 1 || fds.len() > 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Invalid PCI interrupt range",
                    ));
                }
                *current = fds.pop();
            }
        }
        if index == VFIO_PCI_MSI_IRQ_INDEX {
            if let Some(ls10) = &self.ls10 {
                let fd = self.interrupts[index as usize]
                    .as_ref()
                    .map(File::try_clone)
                    .transpose()?;
                ls10.set_msi(fd)?;
            }
        }
        if index == VFIO_PCI_INTX_IRQ_INDEX && self.fsp.is_some() {
            if flags & VFIO_IRQ_SET_ACTION_MASK != 0 {
                if flags & VFIO_IRQ_SET_DATA_EVENTFD != 0 {
                    if start != 0 || count != 1 || fds.len() > 1 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid INTx mask event",
                        ));
                    }
                    self.intx_mask_event = fds.pop();
                } else {
                    self.software_interrupt.masked = true;
                }
            } else if flags & VFIO_IRQ_SET_ACTION_UNMASK != 0 {
                if flags & VFIO_IRQ_SET_DATA_EVENTFD != 0 {
                    if start != 0 || count != 1 || fds.len() > 1 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid INTx unmask event",
                        ));
                    }
                    self.intx_unmask_event = fds.pop();
                } else {
                    self.software_interrupt.unmask_intx();
                }
            }
            self.signal_software_interrupt()?;
        }
        if index == VFIO_PCI_MSIX_IRQ_INDEX && matches!(self.profile, Profile::Nvidia(Model::Gr100))
        {
            self.signal_software_interrupt()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replayable_fault_interrupt_uses_the_uvm_leaf() {
        let mut interrupt = SoftwareInterrupt::default();
        let leaf = INTR_BASE + 0x1000 + REPLAYABLE_FAULT_LEAF;
        let enable = INTR_BASE + 0x1200 + REPLAYABLE_FAULT_LEAF;
        assert!(interrupt.write(INTR_TOP_EN_SET, REPLAYABLE_FAULT_SUBTREE));
        assert!(interrupt.write(enable, REPLAYABLE_FAULT_BIT));
        interrupt.raise_fault();
        assert!(interrupt.asserted());
        assert_eq!(interrupt.read(INTR_TOP), Some(REPLAYABLE_FAULT_SUBTREE));
        assert_eq!(interrupt.read(leaf), Some(REPLAYABLE_FAULT_BIT));
        assert_eq!(interrupt.read(INTR_LEAF), Some(0));
        assert!(interrupt.write(leaf, REPLAYABLE_FAULT_BIT));
        assert!(!interrupt.asserted());
    }

    #[test]
    fn gsp_status_and_software_vectors_can_share_a_leaf() {
        let mut interrupt = SoftwareInterrupt::default();
        interrupt.write(INTR_TOP_EN_SET, SOFTWARE_SUBTREE);
        interrupt.write(INTR_LEAF_EN_SET, SOFTWARE_BIT | GSP_STATUS_BIT);
        interrupt.write(INTR_LEAF_TRIGGER, SOFTWARE_VECTOR);
        assert!(interrupt.set_gsp_status(true));
        assert_eq!(
            interrupt.read(INTR_LEAF),
            Some(SOFTWARE_BIT | GSP_STATUS_BIT)
        );
        interrupt.write(INTR_LEAF, SOFTWARE_BIT);
        assert_eq!(interrupt.read(INTR_LEAF), Some(GSP_STATUS_BIT));
        assert!(interrupt.asserted());
        assert!(interrupt.set_gsp_status(false));
        assert!(!interrupt.asserted());
    }

    #[test]
    fn nvidia_signals_the_armed_software_vector_and_clears_it_on_acknowledgement() {
        check_software_interrupt(Model::RTX_5090, VFIO_PCI_INTX_IRQ_INDEX);
        check_software_interrupt(Model::Gr100, VFIO_PCI_MSIX_IRQ_INDEX);
    }

    #[test]
    fn pending_intx_fault_is_signaled_again_after_guest_unmasks() {
        use rustix::event::{eventfd, EventfdFlags};

        let model = Model::RTX_5090;
        let mut device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
        let trigger = File::from(eventfd(0, EventfdFlags::CLOEXEC).unwrap());
        let mut trigger_reader = trigger.try_clone().unwrap();
        device
            .set_irqs(
                VFIO_PCI_INTX_IRQ_INDEX,
                VFIO_IRQ_SET_ACTION_TRIGGER | VFIO_IRQ_SET_DATA_EVENTFD,
                0,
                1,
                vec![trigger],
            )
            .unwrap();
        let unmask = File::from(eventfd(0, EventfdFlags::CLOEXEC).unwrap());
        let mut unmask_writer = unmask.try_clone().unwrap();
        device
            .set_irqs(
                VFIO_PCI_INTX_IRQ_INDEX,
                VFIO_IRQ_SET_ACTION_UNMASK | VFIO_IRQ_SET_DATA_EVENTFD,
                0,
                1,
                vec![unmask],
            )
            .unwrap();
        device
            .software_interrupt
            .write(INTR_TOP_EN_SET, REPLAYABLE_FAULT_SUBTREE);
        device.software_interrupt.write(
            INTR_BASE + 0x1200 + REPLAYABLE_FAULT_LEAF,
            REPLAYABLE_FAULT_BIT,
        );
        device.software_interrupt.raise_fault();
        device.signal_software_interrupt().unwrap();
        let mut count = [0; 8];
        trigger_reader.read_exact(&mut count).unwrap();
        assert_eq!(u64::from_ne_bytes(count), 1);
        assert!(device.software_interrupt.masked);

        unmask_writer.write_all(&1u64.to_ne_bytes()).unwrap();
        device.poll_intx_events().unwrap();
        assert!(!device.software_interrupt.masked);
        device.signal_software_interrupt().unwrap();
        trigger_reader.read_exact(&mut count).unwrap();
        assert_eq!(u64::from_ne_bytes(count), 1);
    }

    fn check_software_interrupt(model: Model, index: u32) {
        use std::io::Read;
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;

        let mut device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
        let (output, mut input) = UnixStream::pair().unwrap();
        input.set_nonblocking(true).unwrap();
        if index == VFIO_PCI_MSIX_IRQ_INDEX {
            device
                .set_irqs(
                    VFIO_PCI_INTX_IRQ_INDEX,
                    VFIO_IRQ_SET_ACTION_MASK,
                    0,
                    1,
                    vec![],
                )
                .unwrap();
        }
        device
            .set_irqs(
                index,
                VFIO_IRQ_SET_ACTION_TRIGGER | VFIO_IRQ_SET_DATA_EVENTFD,
                0,
                1,
                vec![File::from(OwnedFd::from(output))],
            )
            .unwrap();
        let mut signal = [0; 8];
        for (register, value) in [
            (INTR_LEAF_TRIGGER, SOFTWARE_VECTOR),
            (INTR_LEAF_EN_SET, SOFTWARE_BIT),
            (INTR_TOP_EN_SET, SOFTWARE_SUBTREE),
        ] {
            device
                .region_write(0, register, &value.to_le_bytes())
                .unwrap();
        }
        input.read_exact(&mut signal).unwrap();
        assert_eq!(u64::from_ne_bytes(signal), 1);
        let mut command_status = [0; 4];
        device
            .region_read(VFIO_PCI_CONFIG_REGION_INDEX, 4, &mut command_status)
            .unwrap();
        assert_ne!(command_status[2] & PCI_STATUS_INTERRUPT, 0);
        let mut leaf = [0; 4];
        device.region_read(0, INTR_LEAF, &mut leaf).unwrap();
        assert_eq!(u32::from_le_bytes(leaf), SOFTWARE_BIT);
        device
            .region_write(0, INTR_LEAF, &SOFTWARE_BIT.to_le_bytes())
            .unwrap();
        device.region_read(0, INTR_TOP, &mut leaf).unwrap();
        assert_eq!(u32::from_le_bytes(leaf), 0);
        device
            .region_read(VFIO_PCI_CONFIG_REGION_INDEX, 4, &mut command_status)
            .unwrap();
        assert_eq!(command_status[2] & PCI_STATUS_INTERRUPT, 0);
        assert_eq!(
            input.read(&mut signal).unwrap_err().kind(),
            io::ErrorKind::WouldBlock,
        );
    }

    #[test]
    fn nvidia_endpoints_expose_empty_extended_pcie_configuration() {
        let region = VFIO_PCI_CONFIG_REGION_INDEX;
        for model in [
            Model::RTX_PRO_6000_WORKSTATION,
            Model::RTX_PRO_6000_SERVER,
            Model::RTX_5090,
            Model::H100_SXM,
            Model::H100_PCIE,
            Model::H200_SXM,
            Model::Gb100,
            Model::Gb110,
            Model::Gr100,
        ] {
            let mut device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
            assert_eq!(
                device.regions()[region as usize].region_info.size,
                4096,
                "{model:?}"
            );

            let mut data = [0xff; 4];
            device.region_read(region, 0x100, &mut data).unwrap();
            assert_eq!(data, [0; 4], "{model:?} extended capability header");
            device.region_read(region, 0xffc, &mut data).unwrap();
            assert_eq!(data, [0; 4], "{model:?} final config DWORD");
            assert!(device.region_read(region, 0xffd, &mut data).is_err());
        }
    }

    #[test]
    fn gr100_exposes_one_msix_vector() {
        let mut device =
            Device::new(Profile::Nvidia(Model::Gr100), Model::Gr100.identity()).unwrap();
        let config = VFIO_PCI_CONFIG_REGION_INDEX;
        let mut header = [0xff; 4];
        let mut pointer = [0];
        device.region_read(config, 0x34, &mut pointer).unwrap();
        device
            .region_read(config, u64::from(pointer[0]), &mut header)
            .unwrap();
        assert_eq!(header[0], 0x10); // PCI Express.
        device
            .region_read(config, u64::from(header[1]), &mut header)
            .unwrap();
        assert_eq!(header, [0x11, 0, 0, 0]); // MSI-X, one vector, disabled at reset.
        assert_eq!(device.irqs()[VFIO_PCI_MSIX_IRQ_INDEX as usize].count, 1);
    }

    #[test]
    fn pci_fixture_reset_restores_the_bar_signature() {
        let mut device = Device::new(Profile::Fixture, PciIdentity::GB202).unwrap();
        device.region_write(0, 0, b"changed!").unwrap();
        device.reset().unwrap();
        let mut data = [0xff; 8];
        device.region_read(0, 0, &mut data).unwrap();
        assert_eq!(&data, b"VFIO\0\0\0\0");
    }

    #[test]
    fn gb202_reset_clears_framebuffer_and_pramin_window() {
        let mut device = Device::new(Profile::Nvidia(Model::RTX_5090), PciIdentity::GB202).unwrap();
        let framebuffer = device.bars[1].as_ref().unwrap().try_clone().unwrap();
        framebuffer.write_all_at(b"VRAM", 0).unwrap();
        let mut data = [0; 4];
        device
            .region_write(0, BAR0_WINDOW_BASE_REGISTER, &1u32.to_le_bytes())
            .unwrap();
        device
            .region_write(0, PRAMIN_START + PRAMIN_BASE_GRANULARITY, b"PDE3")
            .unwrap();
        let mut directory = [0; 4];
        framebuffer
            .read_exact_at(&mut directory, 2 * PRAMIN_BASE_GRANULARITY)
            .unwrap();
        assert_eq!(&directory, b"PDE3");
        device
            .region_read(0, PRAMIN_START + PRAMIN_BASE_GRANULARITY, &mut directory)
            .unwrap();
        assert_eq!(&directory, b"PDE3");
        let fsp_emem_control = 0x8f2ac0;
        device
            .region_write(0, fsp_emem_control, &0x100_0004u32.to_le_bytes())
            .unwrap();
        device
            .region_read(0, fsp_emem_control, &mut directory)
            .unwrap();
        assert_eq!(u32::from_le_bytes(directory), 0x100_0004);
        framebuffer
            .read_exact_at(
                &mut directory,
                PRAMIN_BASE_GRANULARITY + fsp_emem_control - PRAMIN_START,
            )
            .unwrap();
        assert_eq!(directory, [0; 4]);
        assert!(device
            .region_read(0, PRAMIN_START + PRAMIN_SIZE - 3, &mut directory)
            .is_err());
        let beyond_framebuffer =
            (Model::RTX_5090.framebuffer_bytes() / PRAMIN_BASE_GRANULARITY) as u32;
        device
            .region_write(
                0,
                BAR0_WINDOW_BASE_REGISTER,
                &beyond_framebuffer.to_le_bytes(),
            )
            .unwrap();
        assert!(device.region_write(0, PRAMIN_START, b"BAD!").is_err());
        device.reset().unwrap();
        for offset in [0, 2 * PRAMIN_BASE_GRANULARITY] {
            framebuffer.read_exact_at(&mut data, offset).unwrap();
            assert_eq!(data, [0; 4]);
        }
        device
            .region_read(0, BAR0_WINDOW_BASE_REGISTER, &mut data)
            .unwrap();
        assert_eq!(data, [0; 4]);
    }

    #[test]
    fn gb202_bar0_register_access_is_independent_of_pramin_selector() {
        let mut device = Device::new(Profile::Nvidia(Model::RTX_5090), PciIdentity::GB202).unwrap();
        // The first short read recorded in the nested VT-d run in #118.
        let register = 0x8a1d5c;
        let mut initial = [0; 4];
        device.region_read(0, register, &mut initial).unwrap();

        let last_window =
            (Model::RTX_5090.framebuffer_bytes() / PRAMIN_BASE_GRANULARITY - 1) as u32;
        device
            .region_write(0, BAR0_WINDOW_BASE_REGISTER, &last_window.to_le_bytes())
            .unwrap();
        let mut selected = [0; 4];
        device.region_read(0, register, &mut selected).unwrap();
        assert_eq!(selected, initial);
        device.region_write(0, register, &initial).unwrap();
    }

    #[test]
    fn nvidia_board_variants_expose_their_pci_identities() {
        for (model, device, subsystem, class_code) in [
            (Model::H100_SXM, 0x2330, 0x16c0, 0x030200u32),
            (Model::H100_PCIE, 0x2331, 0x1626, 0x030200),
            (Model::H200_SXM, 0x2335, 0x18be, 0x030200),
            (Model::RTX_5090, 0x2b85, 0x2b85, 0x030000),
            (Model::RTX_PRO_6000_SERVER, 0x2bb5, 0x204e, 0x030200),
            (Model::RTX_PRO_6000_WORKSTATION, 0x2bb1, 0x204b, 0x030000),
        ] {
            let config = PciConfig::new(model.identity(), Profile::Nvidia(model));
            let mut vendor_device = [0; 4];
            let mut vendor_subsystem = [0; 4];
            let mut class = [0; 3];
            config.read(0x00, &mut vendor_device).unwrap();
            config.read(0x2c, &mut vendor_subsystem).unwrap();
            config.read(0x09, &mut class).unwrap();
            assert_eq!(u32::from_le_bytes(vendor_device), (device << 16) | 0x10de);
            assert_eq!(
                u32::from_le_bytes(vendor_subsystem),
                (subsystem << 16) | 0x10de
            );
            assert_eq!(class, class_code.to_le_bytes()[..3]);
        }
    }

    #[test]
    fn pramin_stops_before_adjacent_bar0_registers() {
        for model in [
            Model::H100_SXM,
            Model::RTX_5090,
            Model::Gb100,
            Model::Gb110,
            Model::Gr100,
        ] {
            let mut device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
            let framebuffer = device.bars[1].as_ref().unwrap().try_clone().unwrap();
            device.region_write(0, 0x7ffffc, b"LAST").unwrap();
            let mut data = [0; 4];
            framebuffer.read_exact_at(&mut data, 0x0ffffc).unwrap();
            assert_eq!(&data, b"LAST");

            framebuffer.write_all_at(b"VRAM", 0x100000).unwrap();
            device.region_read(0, 0x800000, &mut data).unwrap();
            assert_ne!(&data, b"VRAM");
            device.region_write(0, 0x800000, b"BAR0").unwrap();
            framebuffer.read_exact_at(&mut data, 0x100000).unwrap();
            assert_eq!(&data, b"VRAM");
        }
    }

    #[test]
    fn blackwell_bar0_registers_are_independent_of_the_pramin_selector() {
        for model in [Model::Gb100, Model::Gb110] {
            let mut device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
            // The stock driver selects the final MiB of the framebuffer.
            let window = ((model.framebuffer_bytes() - 0x100000) / PRAMIN_BASE_GRANULARITY) as u32;
            device
                .region_write(0, BAR0_WINDOW_BASE_REGISTER, &window.to_le_bytes())
                .unwrap();

            // NV_POOBHUB_RCV_INDIRECT_CMS2_MEM_RD_ADDR and _DATA (issue #412).
            device
                .region_write(0, 0x8aa374, &0x50u32.to_le_bytes())
                .unwrap();
            device.region_read(0, 0x8aa378, &mut [0; 4]).unwrap();
            for fuse_register in [0x82074c, 0x8f033c] {
                let mut data = [0xff; 4];
                device.region_read(0, fuse_register, &mut data).unwrap();
                assert_eq!(data, [0; 4]);
            }
        }
    }
}
