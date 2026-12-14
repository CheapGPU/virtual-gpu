/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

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
// NV_PROM_DATA in NVIDIA's dev_ext_devices.h and the GA100 driver's ROM reader.
const VBIOS_START: u64 = 0x0030_0000;
const VBIOS_WINDOW: u64 = 1 << 20;
const MEMORY_64: u32 = 0x04;
const PREFETCHABLE_MEMORY_64: u32 = 0x0c;
pub(crate) const NVIDIA_BAR0_SIZE: u64 = 16 * 1024 * 1024;
pub(crate) const NVIDIA_FRAMEBUFFER_SIZE: u64 = 256 * 1024 * 1024;
// NVIDIA's GB202 XAL window register and GM107 PRAMIN aperture.
const BAR0_WINDOW_BASE_REGISTER: u64 = 0x10fd40;
const BAR0_WINDOW_BASE_MASK: u32 = (1 << 23) - 1;
const PRAMIN_START: u64 = 0x700000;
const PRAMIN_SIZE: u64 = 2 * 1024 * 1024;
// NVIDIA 580.196.07's GB202, GH100, and Turing boot HAL dev_ram.h end NV_PRAMIN at 0x007fffff.
const PRAMIN_1_MIB_SIZE: u64 = 1024 * 1024;
const PRAMIN_BASE_GRANULARITY: u64 = 1 << 16;
pub(crate) const PCI_REVISION_ID: u8 = 0;
// GB202 uses the Turing software interrupt HAL and the physical function
// interrupt tree at NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET.
const INTR_BASE: u64 = 0x00b8_0000;
const SOFTWARE_VECTOR: u32 = 129;
const SOFTWARE_LEAF: u64 = (SOFTWARE_VECTOR / 32) as u64 * 4;
const SOFTWARE_BIT: u32 = 1 << (SOFTWARE_VECTOR % 32);
const SOFTWARE_SUBTREE: u32 = 1 << (SOFTWARE_VECTOR / 64);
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
    top_enabled: bool,
    leaf_enabled: bool,
    pending: bool,
    delivered: bool,
    masked: bool,
}

impl SoftwareInterrupt {
    fn asserted(&self) -> bool {
        self.pending && self.leaf_enabled && self.top_enabled
    }

    fn read(&self, offset: u64) -> Option<u32> {
        Some(match offset {
            INTR_TOP => u32::from(self.asserted()) * SOFTWARE_SUBTREE,
            INTR_TOP_EN_SET | INTR_TOP_EN_CLEAR => u32::from(self.top_enabled) * SOFTWARE_SUBTREE,
            INTR_LEAF => u32::from(self.pending) * SOFTWARE_BIT,
            INTR_LEAF_EN_SET | INTR_LEAF_EN_CLEAR => u32::from(self.leaf_enabled) * SOFTWARE_BIT,
            _ => return None,
        })
    }

    fn write(&mut self, offset: u64, value: u32) -> bool {
        match offset {
            INTR_TOP_EN_SET => self.top_enabled |= value & SOFTWARE_SUBTREE != 0,
            INTR_TOP_EN_CLEAR => self.top_enabled &= value & SOFTWARE_SUBTREE == 0,
            INTR_LEAF_EN_SET => self.leaf_enabled |= value & SOFTWARE_BIT != 0,
            INTR_LEAF_EN_CLEAR => self.leaf_enabled &= value & SOFTWARE_BIT == 0,
            INTR_LEAF if value & SOFTWARE_BIT != 0 => {
                self.pending = false;
                self.delivered = false;
            }
            INTR_LEAF => {}
            INTR_LEAF_TRIGGER if value == SOFTWARE_VECTOR => self.pending = true,
            INTR_LEAF_TRIGGER => {}
            _ => return false,
        }
        true
    }

    fn signal(&mut self, fd: Option<&File>) -> io::Result<()> {
        if self.asserted() && !self.masked && !self.delivered {
            if let Some(mut fd) = fd {
                fd.write_all(&1u64.to_ne_bytes())?;
                self.delivered = true;
            }
        }
        Ok(())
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

const NVIDIA_BARS: [Bar; 3] = nvidia_bars(NVIDIA_FRAMEBUFFER_SIZE);
const NVIDIA_B200_B300_BARS: [Bar; 3] = nvidia_bars(Model::Gb100.framebuffer_bytes());
const NVIDIA_H100_BARS: [Bar; 3] = nvidia_bars(Model::Gh100.framebuffer_bytes());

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
            Self::Nvidia(Model::Gh100) => &NVIDIA_H100_BARS,
            Self::Nvidia(_) => &NVIDIA_BARS,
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

const VPD_CAP: usize = 0x40;
const MSIX_CAP: usize = 0x48;

struct PciConfig {
    bytes: [u8; CONFIG_SIZE],
    writable: [u8; CONFIG_SIZE],
    vpd: Option<Vec<u8>>,
}

impl PciConfig {
    fn new(identity: PciIdentity, profile: Profile) -> Self {
        let mut config = Self {
            bytes: [0; CONFIG_SIZE],
            writable: [0; CONFIG_SIZE],
            vpd: matches!(profile, Profile::Cx7).then(cx7_vpd),
        };
        let device_vendor = identity.device_vendor_id().to_le_bytes();
        config.bytes[..4].copy_from_slice(&device_vendor);
        config.bytes[8] = match profile {
            Profile::Nvidia(Model::Ga100) => 0xa1,
            _ => PCI_REVISION_ID,
        };
        config.bytes[0x09..0x0c].copy_from_slice(&identity.class.to_le_bytes()[..3]);
        config.bytes[0x2c..0x30].copy_from_slice(&device_vendor);
        if let Profile::Nvidia(model) = profile {
            config.bytes[0x2e..0x30].copy_from_slice(&model.subsystem_id(identity).to_le_bytes());
        }
        config.bytes[0x3d] = 1; // INTA.

        config.writable[4..6].copy_from_slice(&0x07ffu16.to_le_bytes());
        config.writable[0x0c..0x0e].fill(0xff);
        config.writable[0x3c] = 0xff;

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
            config.bytes[MSIX_CAP] = 0x11; // MSI-X capability.
            config.bytes[MSIX_CAP + 2] = (MSI_X_VECTORS - 1) as u8;
            config.writable[MSIX_CAP + 3] = 0xc0;
            config.bytes[MSIX_CAP + 4..MSIX_CAP + 8]
                .copy_from_slice(&(MSI_X_TABLE as u32).to_le_bytes());
            config.bytes[MSIX_CAP + 8..MSIX_CAP + 12]
                .copy_from_slice(&(MSI_X_PBA as u32).to_le_bytes());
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

    fn read(&self, offset: u64, data: &mut [u8]) -> io::Result<()> {
        let offset = checked_offset(CONFIG_SIZE as u64, offset, data.len())?;
        data.copy_from_slice(&self.bytes[offset..offset + data.len()]);
        Ok(())
    }

    fn write(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        let offset = checked_offset(CONFIG_SIZE as u64, offset, data.len())?;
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
    vbios: Option<Vec<u8>>,
    fsp: Option<Mailbox>,
    ls10: Option<Ls10>,
    cx7: Option<Cx7>,
    dma: DmaMappings,
    interrupts: [Option<File>; VFIO_PCI_NUM_IRQS as usize],
    software_interrupt: SoftwareInterrupt,
}

impl Device {
    pub fn new(profile: Profile, identity: PciIdentity) -> io::Result<Self> {
        let mut device = Self {
            profile,
            config: PciConfig::new(identity, profile),
            bars: Default::default(),
            bar0_window_base: 0,
            vbios: None,
            fsp: None,
            ls10: matches!(profile, Profile::Ls10).then(Ls10::new),
            cx7: matches!(profile, Profile::Cx7).then(Cx7::default),
            dma: DmaMappings::default(),
            interrupts: Default::default(),
            software_interrupt: SoftwareInterrupt::default(),
        };
        for bar in profile.bars().iter().filter(|bar| bar.file_backed) {
            let fd = memfd_create("virtual-gpu-bar", MemfdFlags::CLOEXEC)?;
            let file = File::from(fd);
            file.set_len(bar.len)?;
            device.bars[bar.index] = Some(file);
        }
        if let (Profile::Nvidia(model), Some(framebuffer)) = (profile, &device.bars[1]) {
            device.fsp = Some(Mailbox::new(model, identity, framebuffer.try_clone()?));
        }
        device.reset()?;
        Ok(device)
    }

    pub(crate) fn new_ga100(path: &Path) -> io::Result<Self> {
        let mut rom = Vec::new();
        File::open(path)?
            .take(VBIOS_WINDOW + 1)
            .read_to_end(&mut rom)?;
        if rom.len() < 2 || rom.len() as u64 > VBIOS_WINDOW {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GA100 VBIOS ROM size",
            ));
        }
        let mut device = Self::new(Profile::Nvidia(Model::Ga100), Model::Ga100.identity())?;
        device.vbios = Some(rom);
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
                    CONFIG_SIZE as u64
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
                let count = if index == VFIO_PCI_MSIX_IRQ_INDEX && self.cx7.is_some() {
                    MSI_X_VECTORS as u32
                } else if matches!(
                    index,
                    VFIO_PCI_INTX_IRQ_INDEX | VFIO_PCI_ERR_IRQ_INDEX | VFIO_PCI_REQ_IRQ_INDEX
                ) || (index == VFIO_PCI_MSI_IRQ_INDEX && self.ls10.is_some())
                {
                    1
                } else {
                    0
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
        let size = match self.profile {
            Profile::Nvidia(Model::Gb202 | Model::Gh100 | Model::Ga100) => PRAMIN_1_MIB_SIZE,
            _ => PRAMIN_SIZE,
        };
        if !(PRAMIN_START..PRAMIN_START + size).contains(&offset) {
            return Ok(None);
        }
        let relative = offset - PRAMIN_START;
        checked_offset(size, relative, len)?;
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
        if region == 0 && (VBIOS_START..VBIOS_START + VBIOS_WINDOW).contains(&offset) {
            if let Some(rom) = &self.vbios {
                let start = checked_offset(VBIOS_WINDOW, offset - VBIOS_START, data.len())?;
                let available = rom.len().saturating_sub(start).min(data.len());
                data.fill(0xff);
                if available != 0 {
                    data[..available].copy_from_slice(&rom[start..start + available]);
                }
                return Ok(());
            }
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
        // Dedicated FSP registers take precedence over the wide PRAMIN window.
        if region == 0 && data.len() == 4 && self.fsp.is_some() {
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
        if let (3, Some(fsp)) = (region, &self.fsp) {
            return fsp
                .bar2()
                .and_then(|bar2| bar2.write(offset, data, &self.dma))
                .inspect_err(|error| {
                    log::debug!("BAR2 write of {} bytes failed: {error}", data.len());
                });
        }
        if let (0, Some(fsp), Ok(bytes)) = (region, &mut self.fsp, data.try_into()) {
            let value = u32::from_le_bytes(bytes);
            if self.software_interrupt.write(offset, value) {
                return self
                    .software_interrupt
                    .signal(self.interrupts[VFIO_PCI_INTX_IRQ_INDEX as usize].as_ref());
            }
            if fsp.write(offset, value, &self.dma) {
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
        fds: Vec<File>,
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
                *current = fds.into_iter().next();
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
                self.software_interrupt.masked = true;
            } else if flags & VFIO_IRQ_SET_ACTION_UNMASK != 0 {
                self.software_interrupt.masked = false;
            }
            self.software_interrupt
                .signal(self.interrupts[index as usize].as_ref())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ga100_exposes_its_pci_identity_and_read_only_vbios() {
        let mut rom = File::from(memfd_create("test-vbios", MemfdFlags::CLOEXEC).unwrap());
        rom.write_all(&[0x55, 0xaa, 0x13]).unwrap();
        let path = format!("/proc/self/fd/{}", rom.as_raw_fd());
        let mut device = Device::new_ga100(Path::new(&path)).unwrap();

        let mut bytes = [0; 4];
        device
            .region_read(VFIO_PCI_CONFIG_REGION_INDEX, 0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0xde, 0x10, 0xf1, 0x20]);
        device
            .region_read(VFIO_PCI_CONFIG_REGION_INDEX, 0x2c, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0xde, 0x10, 0x5f, 0x14]);
        device.region_read(0, VBIOS_START, &mut bytes).unwrap();
        assert_eq!(bytes, [0x55, 0xaa, 0x13, 0xff]);
        device.region_write(0, VBIOS_START, &[0; 4]).unwrap();
        device.reset().unwrap();
        device.region_read(0, VBIOS_START, &mut bytes).unwrap();
        assert_eq!(bytes, [0x55, 0xaa, 0x13, 0xff]);
        assert!(device
            .region_read(0, VBIOS_START + VBIOS_WINDOW - 3, &mut bytes)
            .is_err());
    }

    #[test]
    fn gb202_signals_the_armed_software_vector_and_clears_it_on_acknowledgement() {
        use std::io::Read;
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;

        let mut device = Device::new(Profile::Nvidia(Model::Gb202), PciIdentity::GB202).unwrap();
        let (output, mut input) = UnixStream::pair().unwrap();
        input.set_nonblocking(true).unwrap();
        device
            .set_irqs(
                VFIO_PCI_INTX_IRQ_INDEX,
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
        let mut device = Device::new(Profile::Nvidia(Model::Gb202), PciIdentity::GB202).unwrap();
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
            .region_read(0, PRAMIN_START + PRAMIN_1_MIB_SIZE - 3, &mut directory)
            .is_err());
        let beyond_framebuffer = (NVIDIA_FRAMEBUFFER_SIZE / PRAMIN_BASE_GRANULARITY) as u32;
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
        let mut device = Device::new(Profile::Nvidia(Model::Gb202), PciIdentity::GB202).unwrap();
        // The first short read recorded in the nested VT-d run in #118.
        let register = 0x8a1d5c;
        let mut initial = [0; 4];
        device.region_read(0, register, &mut initial).unwrap();

        let last_window = (NVIDIA_FRAMEBUFFER_SIZE / PRAMIN_BASE_GRANULARITY - 1) as u32;
        device
            .region_write(0, BAR0_WINDOW_BASE_REGISTER, &last_window.to_le_bytes())
            .unwrap();
        let mut selected = [0; 4];
        device.region_read(0, register, &mut selected).unwrap();
        assert_eq!(selected, initial);
        device.region_write(0, register, &initial).unwrap();
    }

    #[test]
    fn gh100_pramin_stops_before_adjacent_bar0_registers() {
        let mut device =
            Device::new(Profile::Nvidia(Model::Gh100), Model::Gh100.identity()).unwrap();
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

    #[test]
    fn gb100_fsp_fuse_status_is_independent_of_the_pramin_selector() {
        let mut device =
            Device::new(Profile::Nvidia(Model::Gb100), Model::Gb100.identity()).unwrap();
        let outside_framebuffer = (NVIDIA_FRAMEBUFFER_SIZE / PRAMIN_BASE_GRANULARITY) as u32;
        device
            .region_write(
                0,
                BAR0_WINDOW_BASE_REGISTER,
                &outside_framebuffer.to_le_bytes(),
            )
            .unwrap();

        for fuse_register in [0x82074c, 0x8f033c] {
            let mut data = [0xff; 4];
            device.region_read(0, fuse_register, &mut data).unwrap();
            assert_eq!(data, [0; 4]);
        }
    }
}
