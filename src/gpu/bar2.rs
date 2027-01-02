/* SPDX-License-Identifier: MIT */

use std::fmt;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex, OnceLock};

use rustix::fs::{
    fallocate, fcntl_add_seals, fcntl_get_seals, memfd_create, FallocateFlags, MemfdFlags,
    SealFlags,
};
use vm_memory::{FileOffset, MmapRegion, VolatileMemory, VolatileSlice};

use super::Model;
use crate::atomic_memory::AtomicOperation;
use crate::dma::DmaMappings;
use crate::fabric::GpuEndpoint;

pub(crate) const SIZE: u64 = 32 * 1024 * 1024;
const PAGE: u64 = 4096;
// GSP's root page sits in a reserved framebuffer region aligned to large pages.
pub(crate) const RESERVED_SIZE: u64 = 2 * 1024 * 1024;
#[cfg(test)]
pub(crate) const DIRECTORY_BASE: u64 = Model::RTX_5090.usable_framebuffer_bytes();
pub(crate) const DIRECTORY_SHIFT: u64 = 56;
// BAR1 and BAR2 use separate roots inside GSP's reserved framebuffer.
#[cfg(test)]
const BAR1_DIRECTORY_BASE: u64 = DIRECTORY_BASE + PAGE;
// GB100 dev_vm.h defines this offset in the virtual-function register window.
const APERTURE_DOORBELL: u64 = 0x0003_0090;
const MESSAGE_KIND: u64 = 0xf;
pub(crate) const RPC_BAR_TYPE: u32 = 1;

const APERTURE_SHIFT: u32 = 1;
const APERTURE_MASK: u64 = 3;
const ADDRESS_MASK: u64 = (1 << 52) - 1;
const LEAF: u64 = 1;

pub(crate) fn allocate_framebuffer(size: u64) -> io::Result<File> {
    let file = File::from(memfd_create(
        "virtual-gpu-bar",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?);
    file.set_len(size)?;
    // GPU page walks and system atomics map this shared backing.
    fcntl_add_seals(&file, SealFlags::SHRINK | SealFlags::SEAL)?;
    Ok(file)
}

pub(crate) struct Bar2 {
    framebuffer: Arc<File>,
    framebuffer_mapping: OnceLock<MmapRegion<()>>,
    model: Model,
    fabric: Option<GpuEndpoint>,
    gpu_atomic: Mutex<()>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Address {
    Video(u64),
    Peer { id: u8, address: u64 },
    System(u64),
    Register(u64),
    SkedReflected(u64),
}

impl Address {
    fn offset(self, bytes: u64) -> Self {
        match self {
            Self::Video(address) => Self::Video(address + bytes),
            Self::Peer { id, address } => Self::Peer {
                id,
                address: address + bytes,
            },
            Self::System(address) => Self::System(address + bytes),
            Self::Register(address) => Self::Register(address + bytes),
            Self::SkedReflected(address) => Self::SkedReflected(address + bytes),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct VirtualDirectory {
    address: Address,
    shift: u8,
    register_mappings: bool,
    peer_mappings: bool,
}

impl VirtualDirectory {
    pub(crate) fn new(base: u64, system: bool, shift: u8) -> Self {
        let address = if system {
            Address::System(base)
        } else {
            Address::Video(base)
        };
        Self {
            address,
            shift,
            register_mappings: false,
            peer_mappings: true,
        }
    }

    fn bar1(model: Model) -> Self {
        Self {
            address: Address::Video(bar1_directory_base(model)),
            shift: DIRECTORY_SHIFT as u8,
            register_mappings: true,
            peer_mappings: false,
        }
    }

    fn limit(self) -> u64 {
        let index_bits = match self.shift {
            56 => 1,
            21 => 8,
            _ => 9,
        };
        1u64 << (self.shift + index_bits)
    }
}

struct Page {
    base: Address,
    size: u64,
    writable: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PageFaultKind {
    Directory,
    Page,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PageFault {
    pub address: u64,
    pub write: bool,
    pub kind: PageFaultKind,
}

impl fmt::Display for PageFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Unmapped BAR2 {}",
            match self.kind {
                PageFaultKind::Directory => "directory",
                PageFaultKind::Page => "page",
            }
        )
    }
}

impl std::error::Error for PageFault {}

impl Bar2 {
    pub(crate) fn new(framebuffer: File, model: Model) -> Self {
        Self {
            framebuffer: Arc::new(framebuffer),
            framebuffer_mapping: OnceLock::new(),
            model,
            fabric: None,
            gpu_atomic: Mutex::new(()),
        }
    }

    pub(crate) fn model(&self) -> Model {
        self.model
    }

    pub(crate) fn connect_fabric(&mut self, endpoint: GpuEndpoint) {
        endpoint.attach_framebuffer(Arc::clone(&self.framebuffer));
        self.fabric = Some(endpoint);
    }

    fn peer_endpoint(&self) -> io::Result<&GpuEndpoint> {
        self.fabric
            .as_ref()
            .ok_or_else(|| invalid("GPU peer memory requires an HGX fabric"))
    }

    pub(crate) fn validate_root(&self, entry: u64, dma: &DmaMappings) -> io::Result<()> {
        if entry == 0 {
            return Ok(());
        }
        self.read_entry(Self::directory(entry, PAGE)?, dma)
            .map(|_| ())
    }

    pub(crate) fn root(&self) -> io::Result<u64> {
        let mut bytes = [0; 8];
        self.framebuffer
            .read_exact_at(&mut bytes, self.model.usable_framebuffer_bytes())?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn write_root(&self, entry: u64) -> io::Result<()> {
        self.framebuffer
            .write_all_at(&entry.to_le_bytes(), self.model.usable_framebuffer_bytes())
    }

    pub(crate) fn directory_root_entry(
        &self,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<u64> {
        self.read_entry(directory.address, dma)
    }

    pub(crate) fn write_directory_root_entry(
        &self,
        directory: VirtualDirectory,
        entry: u64,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        self.write_accesses(vec![(directory.address, 8)], &entry.to_le_bytes(), dma)
    }

    pub(crate) fn read(&self, offset: u64, buffer: &mut [u8], dma: &DmaMappings) -> io::Result<()> {
        Self::check_virtual_range(offset, buffer.len(), SIZE)?;
        self.read_virtual(self.bar2_directory()?, offset, buffer, dma)
    }

    pub(crate) fn write(
        &self,
        offset: u64,
        buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<Option<u32>> {
        Self::check_virtual_range(offset, buffer.len(), SIZE)?;
        self.write_aperture(self.bar2_directory()?, offset, buffer, dma)
    }

    fn bar2_directory(&self) -> io::Result<VirtualDirectory> {
        Ok(VirtualDirectory {
            address: Self::directory(self.root()?, PAGE)?,
            shift: 47,
            // The R620 driver can map the usermode doorbell through BAR2.
            register_mappings: true,
            peer_mappings: matches!(self.model, Model::Gb100 | Model::Gb110),
        })
    }

    pub(crate) fn read_bar1(
        &self,
        offset: u64,
        buffer: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        self.read_virtual(VirtualDirectory::bar1(self.model), offset, buffer, dma)
    }

    pub(crate) fn write_bar1(
        &self,
        offset: u64,
        buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<Option<u32>> {
        self.write_aperture(VirtualDirectory::bar1(self.model), offset, buffer, dma)
    }

    fn write_aperture(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<Option<u32>> {
        let accesses = self.accesses(directory, offset, buffer.len(), true, dma)?;
        if let [(Address::Register(APERTURE_DOORBELL), 4)] = accesses.as_slice() {
            return Ok(Some(u32::from_le_bytes(buffer.try_into().unwrap())));
        }
        self.write_accesses(accesses, buffer, dma)?;
        Ok(None)
    }

    fn check_framebuffer(&self, address: u64, len: usize) -> io::Result<()> {
        if address
            .checked_add(len as u64)
            .is_some_and(|end| end <= self.model.framebuffer_bytes())
        {
            return Ok(());
        }
        Err(invalid("BAR2 translation exceeds framebuffer storage"))
    }

    pub(crate) fn read_framebuffer(&self, address: u64, buffer: &mut [u8]) -> io::Result<()> {
        self.check_framebuffer(address, buffer.len())?;
        self.framebuffer.read_exact_at(buffer, address)
    }

    pub(crate) fn write_framebuffer(&self, address: u64, buffer: &[u8]) -> io::Result<()> {
        self.check_framebuffer(address, buffer.len())?;
        self.framebuffer.write_all_at(buffer, address)
    }

    pub(crate) fn clear_framebuffer(&self, address: u64, size: u64) -> io::Result<()> {
        Self::check_clear_range(self.model, address, size)?;
        fallocate(
            &self.framebuffer,
            FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE,
            address,
            size,
        )?;
        Ok(())
    }

    pub(crate) fn check_clear_range(model: Model, address: u64, size: u64) -> io::Result<()> {
        if size == 0
            || address
                .checked_add(size)
                .is_none_or(|end| end > model.usable_framebuffer_bytes())
        {
            return Err(invalid("Scrub range exceeds the usable framebuffer"));
        }
        Ok(())
    }

    pub(crate) fn check_virtual_write(
        &self,
        directory: VirtualDirectory,
        address: u64,
        size: usize,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        self.check_virtual_access(directory, address, size, true, dma)
    }

    pub(crate) fn check_virtual_read(
        &self,
        directory: VirtualDirectory,
        address: u64,
        size: usize,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        self.check_virtual_access(directory, address, size, false, dma)
    }

    fn check_virtual_access(
        &self,
        directory: VirtualDirectory,
        address: u64,
        size: usize,
        write: bool,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        for (target, length) in self.accesses(directory, address, size, write, dma)? {
            match target {
                Address::Video(base) => {
                    Self::check_virtual_range(base, length, self.model.usable_framebuffer_bytes())?
                }
                Address::Peer { id, address } if !write => self
                    .peer_endpoint()?
                    .with_peer_framebuffer(id, address, length, |_, _, _| Ok(()))?,
                Address::Peer { .. } => {}
                Address::System(base) if !write => dma.check_read(base, length)?,
                Address::System(_) => {}
                Address::Register(_) | Address::SkedReflected(_) => {
                    return Err(invalid("GPU DMA cannot access message mappings"))
                }
            }
        }
        Ok(())
    }

    pub(crate) fn read_virtual(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        buffer: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let accesses = self.accesses(directory, offset, buffer.len(), false, dma)?;
        self.read_accesses(accesses, buffer, dma, |_| {})
    }

    pub(crate) fn read_virtual_framebuffer(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        buffer: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<bool> {
        let accesses = self.accesses(directory, offset, buffer.len(), false, dma)?;
        if !matches!(accesses.as_slice(), [(Address::Video(_), _)]) {
            return Ok(false);
        }
        self.read_accesses(accesses, buffer, dma, |_| {})?;
        Ok(true)
    }

    pub(crate) fn copy_virtual(
        &self,
        directory: VirtualDirectory,
        source: u64,
        destination: u64,
        length: usize,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let source = self.accesses(directory, source, length, false, dma)?;
        let destination = self.accesses(directory, destination, length, true, dma)?;
        let mut nvlink = !source.is_empty()
            && source
                .iter()
                .all(|(address, _)| matches!(address, Address::Peer { .. }))
            && destination
                .iter()
                .all(|(address, _)| matches!(address, Address::Video(_)));
        // Read the source first so aliased GPU mappings copy correctly.
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).map_err(io::Error::other)?;
        bytes.resize(length, 0);
        let mut source_module = None;
        self.read_accesses(source, &mut bytes, dma, |module| {
            nvlink &= source_module
                .replace(module)
                .is_none_or(|previous| previous == module);
        })?;
        self.write_accesses(destination, &bytes, dma)?;
        if let (Some(source), Some(destination)) =
            (source_module.filter(|_| nvlink), self.fabric.as_ref())
        {
            log::debug!(
                target: "virtual_gpu::nvlink_copy",
                "NVLINK_COPY_SRC_GPU={source} NVLINK_COPY_DST_GPU={} NVLINK_COPY_BYTES={length}",
                destination.module()
            );
        }
        Ok(())
    }

    fn read_accesses(
        &self,
        accesses: Vec<(Address, usize)>,
        mut buffer: &mut [u8],
        dma: &DmaMappings,
        mut peer_read: impl FnMut(u8),
    ) -> io::Result<()> {
        for (destination, count) in accesses {
            let (segment, remainder) = buffer.split_at_mut(count);
            match destination {
                Address::Video(address) => {
                    let slice = self.framebuffer_slice(address, segment.len())?;
                    if slice.copy_to(segment) != segment.len() {
                        return Err(io::Error::new(
                            ErrorKind::UnexpectedEof,
                            "failed to fill whole buffer",
                        ));
                    }
                }
                Address::Peer { id, address } => self.peer_endpoint()?.with_peer_framebuffer(
                    id,
                    address,
                    count,
                    |module, framebuffer, offset| {
                        framebuffer.read_exact_at(segment, offset)?;
                        peer_read(module);
                        Ok(())
                    },
                )?,
                Address::System(address) => dma.read_exact(address, segment)?,
                Address::Register(APERTURE_DOORBELL) if count == 4 => segment.fill(0),
                Address::Register(_) => {
                    return Err(invalid("Unsupported GPU aperture register read"))
                }
                Address::SkedReflected(_) => {
                    return Err(invalid("SKED reflected mapping has no readable backing"))
                }
            }
            buffer = remainder;
        }
        Ok(())
    }

    pub(crate) fn write_virtual(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let accesses = self.accesses(directory, offset, buffer.len(), true, dma)?;
        self.write_accesses(accesses, buffer, dma)
    }

    pub(crate) fn add_virtual_u64(
        &self,
        directory: VirtualDirectory,
        address: u64,
        value: u64,
        dma: &DmaMappings,
    ) -> io::Result<Option<u64>> {
        let accesses = self.accesses(directory, address, 8, true, dma)?;
        // Cluster workers share this GPU-scope reduction gate.
        let _atomic = self.gpu_atomic.lock().unwrap();
        match accesses.as_slice() {
            [(Address::System(physical), 8)] => dma.add_u64(*physical, value).map(|()| None),
            [(Address::Video(physical), 8)] => {
                let mut bytes = [0; 8];
                self.framebuffer.read_exact_at(&mut bytes, *physical)?;
                let result = u64::from_le_bytes(bytes).wrapping_add(value);
                self.framebuffer
                    .write_all_at(&result.to_le_bytes(), *physical)
                    .map(|()| None)
            }
            // The device queue worker acknowledges an already scheduled QMD.
            [(Address::SkedReflected(0), 8)] if value >> 32 == 1 && value as u32 != 0 => Ok(None),
            [(Address::SkedReflected(0), 8)] if value >> 32 == 3 && value as u32 != 0 => {
                Ok(Some(u64::from(value as u32) << 8))
            }
            _ => Err(invalid(
                "GPU-scope reduction requires local video or mapped host memory",
            )),
        }
    }

    pub(crate) fn worker_atomic(
        &self,
        directory: VirtualDirectory,
        address: u64,
        operation: AtomicOperation,
        dma: &DmaMappings,
    ) -> io::Result<u128> {
        let width = operation.width();
        let accesses = self.accesses(directory, address, width, true, dma)?;
        // Cluster workers may execute concurrently; serialize the complete
        // read/modify/write operation at GPU scope.
        let _atomic = self.gpu_atomic.lock().unwrap();
        let mut word = [0; 16];
        let previous = match accesses.as_slice() {
            [(Address::System(physical), count)] if *count == width => {
                dma.read_exact(*physical, &mut word[..width])?;
                let previous = u128::from_le_bytes(word);
                if let Some(value) = operation.replacement(previous) {
                    dma.write_all(*physical, &value.to_le_bytes()[..width])?;
                }
                previous
            }
            [(Address::Video(physical), count)] if *count == width => {
                self.framebuffer
                    .read_exact_at(&mut word[..width], *physical)?;
                let previous = u128::from_le_bytes(word);
                if let Some(value) = operation.replacement(previous) {
                    self.framebuffer
                        .write_all_at(&value.to_le_bytes()[..width], *physical)?;
                }
                previous
            }
            _ => {
                return Err(invalid(
                    "GPU-scoped atomics require local video or mapped host memory",
                ))
            }
        };
        Ok(previous)
    }

    pub(crate) fn system_atomic(
        &self,
        directory: VirtualDirectory,
        address: u64,
        operation: AtomicOperation,
        dma: &DmaMappings,
    ) -> io::Result<u128> {
        let width = operation.width();
        let accesses = self.accesses(directory, address, width, true, dma)?;
        // System-scoped operations also participate in this GPU's ordering
        // with its SM- and GPU-scoped cluster workers.
        let _atomic = self.gpu_atomic.lock().unwrap();
        match accesses.as_slice() {
            [(Address::System(physical), count)] if *count == width => {
                dma.system_atomic(*physical, operation)
            }
            [(Address::Video(physical), count)] if *count == width => {
                Self::check_virtual_range(*physical, width, self.model.usable_framebuffer_bytes())?;
                operation.execute(&self.framebuffer, *physical)
            }
            _ => Err(invalid(
                "System atomics require local video or mapped guest memory",
            )),
        }
    }

    fn write_accesses(
        &self,
        accesses: Vec<(Address, usize)>,
        mut buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        if accesses
            .iter()
            .any(|(address, _)| matches!(address, Address::Register(_) | Address::SkedReflected(_)))
        {
            return Err(invalid("Unsupported GPU aperture register write"));
        }
        for (destination, count) in accesses {
            let (segment, remainder) = buffer.split_at(count);
            match destination {
                Address::Video(address) => {
                    self.framebuffer_slice(address, count)?.copy_from(segment);
                }
                Address::System(address) => dma.write_all(address, segment)?,
                Address::Peer { id, address } => {
                    let source = self.peer_endpoint()?;
                    source.with_peer_framebuffer(
                        id,
                        address,
                        count,
                        |_, framebuffer, offset| framebuffer.write_all_at(segment, offset),
                    )?;
                    log::debug!(
                        target: "virtual_gpu::nvlink_write",
                        "NVLINK_WRITE_GPU={} NVLINK_WRITE_BYTES={count}",
                        source.module()
                    );
                }
                Address::Register(_) | Address::SkedReflected(_) => unreachable!(),
            }
            buffer = remainder;
        }
        Ok(())
    }

    fn check_virtual_range(offset: u64, length: usize, limit: u64) -> io::Result<()> {
        if offset
            .checked_add(length as u64)
            .is_some_and(|end| end <= limit)
        {
            Ok(())
        } else {
            Err(invalid("GPU memory access exceeds the aperture"))
        }
    }

    fn accesses(
        &self,
        directory: VirtualDirectory,
        mut offset: u64,
        mut count: usize,
        write: bool,
        dma: &DmaMappings,
    ) -> io::Result<Vec<(Address, usize)>> {
        Self::check_virtual_range(offset, count, directory.limit())?;
        let mut accesses = Vec::new();
        while count != 0 {
            let page = self.walk(directory, offset, write, dma)?;
            let page_offset = offset & (page.size - 1);
            let segment = count.min((page.size - page_offset) as usize);
            let address = page.base.offset(page_offset);
            if write {
                if !page.writable {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "Read-only GPU page",
                    ));
                }
                match address {
                    Address::Peer { id, address } => self.peer_endpoint()?.with_peer_framebuffer(
                        id,
                        address,
                        segment,
                        |_, _, _| Ok(()),
                    )?,
                    Address::System(address) => dma.check_write(address, segment)?,
                    _ => {}
                }
            }
            if let Address::Video(address) = address {
                self.check_framebuffer(address, segment)?;
            }
            accesses.push((address, segment));
            offset += segment as u64;
            count -= segment;
        }
        Ok(accesses)
    }

    fn walk(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        write: bool,
        dma: &DmaMappings,
    ) -> io::Result<Page> {
        let fault = |kind| {
            io::Error::other(PageFault {
                address: offset,
                write,
                kind,
            })
        };
        let mut table = directory.address;
        let mut shift = directory.shift;
        while shift > 21 {
            let entry = self.read_entry(table.offset(((offset >> shift) & 511) * 8), dma)?;
            if shift == 29 && entry & LEAF != 0 {
                return Self::page(entry, 1 << 29, directory);
            }
            if aperture(entry) == 0 {
                return Err(fault(PageFaultKind::Directory));
            }
            table = Self::directory(entry, PAGE)?;
            shift -= if shift == 29 { 8 } else { 9 };
        }
        let dual = table.offset(((offset >> 21) & 255) * 16);
        let big_directory = self.read_entry(dual, dma)?;
        if big_directory & LEAF != 0 {
            return Self::page(big_directory, 1 << 21, directory);
        }

        // GMMU v3 walks the 64 KiB table first. Only an empty big PTE
        // permits a 4 KiB lookup. UVM can leave stale small entries under
        // an unmapped big page (NO_VALID_4KB_PAGE in PCF bits 7:3).
        const NO_VALID_4KB_PAGE: u64 = 3 << 3;
        let has_big_table = aperture(big_directory) != 0;
        if has_big_table {
            let big_table = Self::directory(big_directory, 256)?;
            let entry = self.read_entry(big_table.offset(((offset >> 16) & 31) * 8), dma)?;
            if entry == NO_VALID_4KB_PAGE {
                return Err(fault(PageFaultKind::Page));
            }
            if entry != 0 {
                return Self::page(entry, 1 << 16, directory);
            }
        }
        let small_directory = self.read_entry(dual.offset(8), dma)?;
        if aperture(small_directory) != 0 {
            let small_table = Self::directory(small_directory, PAGE)?;
            let entry = self.read_entry(small_table.offset(((offset >> 12) & 511) * 8), dma)?;
            if entry != 0 {
                return Self::page(entry, PAGE, directory);
            }
            return Err(fault(PageFaultKind::Page));
        }
        Err(fault(if has_big_table {
            PageFaultKind::Page
        } else {
            PageFaultKind::Directory
        }))
    }

    // A validated run may cover only a few bytes of a sparsely written
    // page. Use the shared mapping for those exact bytes on both paths.
    fn framebuffer_slice(&self, address: u64, len: usize) -> io::Result<VolatileSlice<'_>> {
        let offset = usize::try_from(address).map_err(io::Error::other)?;
        let mapping = match self.framebuffer_mapping.get() {
            Some(mapping) => mapping,
            None => self.map_framebuffer()?,
        };
        mapping
            .get_slice(offset, len)
            .map_err(|error| io::Error::new(ErrorKind::UnexpectedEof, error))
    }

    fn map_framebuffer(&self) -> io::Result<&MmapRegion<()>> {
        // Check the seal before measuring the file so it cannot shrink
        // between checking the range and accessing the mapping.
        if !fcntl_get_seals(self.framebuffer.as_ref())?.contains(SealFlags::SHRINK) {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "GPU framebuffer mapping requires shrink-sealed video memory",
            ));
        }
        let size = usize::try_from(self.framebuffer.metadata()?.len()).map_err(io::Error::other)?;
        let mapping =
            MmapRegion::from_file(FileOffset::from_arc(Arc::clone(&self.framebuffer), 0), size)
                .map_err(io::Error::other)?;
        Ok(self.framebuffer_mapping.get_or_init(|| mapping))
    }

    fn read_entry(&self, address: Address, dma: &DmaMappings) -> io::Result<u64> {
        let mut bytes = [0; 8];
        match address {
            Address::Video(address) => {
                self.check_framebuffer(address, bytes.len())?;
                let mapping = match self.framebuffer_mapping.get() {
                    Some(mapping) => mapping,
                    None => self.map_framebuffer()?,
                };
                let offset = usize::try_from(address).map_err(io::Error::other)?;
                // Read the live entry each time. Updates via the framebuffer
                // file and its other mappings are visible through this view.
                bytes = mapping
                    .get_ref::<[u8; 8]>(offset)
                    .map(|entry| entry.load())
                    .map_err(|error| io::Error::new(ErrorKind::UnexpectedEof, error))?;
            }
            Address::System(address) => dma.read_exact(address, &mut bytes)?,
            Address::Peer { .. } | Address::Register(_) | Address::SkedReflected(_) => {
                return Err(invalid(
                    "GPU directory must reside in local or system memory",
                ));
            }
        }
        Ok(u64::from_le_bytes(bytes))
    }

    fn directory(entry: u64, alignment: u64) -> io::Result<Address> {
        if entry & LEAF != 0 || entry & !(ADDRESS_MASK & !(alignment - 1) | 0x3e) != 0 {
            return Err(invalid("Invalid BAR2 directory entry"));
        }
        let address = entry & ADDRESS_MASK & !(alignment - 1);
        match aperture(entry) {
            1 => Ok(Address::Video(address)),
            2 | 3 => Ok(Address::System(address)),
            _ => Err(invalid("Unmapped BAR2 directory")),
        }
    }

    fn page(entry: u64, size: u64, directory: VirtualDirectory) -> io::Result<Page> {
        let address = entry & ADDRESS_MASK & !(PAGE - 1);
        let kind = (entry >> 8) & 0xf;
        if entry & LEAF == 0 || !address.is_multiple_of(size) {
            return Err(invalid("Invalid BAR2 page entry"));
        }
        let base = match (kind, aperture(entry)) {
            (0 | 6, 0) => Address::Video(address),
            (0 | 6, 2 | 3) => Address::System(address),
            // UVM's SKED-reflected dynamic-parallelism PTE has exactly this
            // encoding and no physical backing; BAR register pages differ.
            (MESSAGE_KIND, 3) if entry == 0xf0f && !directory.register_mappings => {
                Address::SkedReflected(0)
            }
            (MESSAGE_KIND, 2 | 3) if directory.register_mappings => Address::Register(address),
            (0 | 6, 1) if directory.peer_mappings => Address::Peer {
                id: (entry >> 61) as u8,
                address,
            },
            _ => return Err(invalid("Unsupported GPU page kind or aperture")),
        };
        // In GMMU v3's valid PTE PCF, bit 2 requests read-only access.
        let writable = entry & (1 << 5) == 0;
        Ok(Page {
            base,
            size,
            writable,
        })
    }
}

fn aperture(entry: u64) -> u64 {
    (entry >> APERTURE_SHIFT) & APERTURE_MASK
}

pub(crate) const fn bar1_directory_base(model: Model) -> u64 {
    model.usable_framebuffer_bytes() + PAGE
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;
    use crate::pci::NVIDIA_FRAMEBUFFER_SIZE;

    #[test]
    fn framebuffer_mapping_requires_a_shrink_seal() {
        let framebuffer = File::from(
            memfd_create(
                "bar2-page-table",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        );
        framebuffer.set_len(PAGE).unwrap();
        let bar2 = Bar2::new(framebuffer.try_clone().unwrap(), Model::RTX_5090);
        let dma = DmaMappings::default();
        let entry = Address::Video(0);
        assert_eq!(
            bar2.read_entry(entry, &dma).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let directory = VirtualDirectory::new(0, false, 21);
        assert_eq!(
            bar2.write_directory_root_entry(directory, 7, &dma)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        fcntl_add_seals(&framebuffer, SealFlags::SHRINK).unwrap();
        assert_eq!(bar2.read_entry(entry, &dma).unwrap(), 0);
        framebuffer.write_all_at(&1u64.to_le_bytes(), 0).unwrap();
        assert_eq!(bar2.read_entry(entry, &dma).unwrap(), 1);
        bar2.write_directory_root_entry(directory, 2, &dma).unwrap();
        let mut value = [0; 8];
        framebuffer.read_exact_at(&mut value, 0).unwrap();
        assert_eq!(u64::from_le_bytes(value), 2);

        // An out-of-range write must not grow the backing file.
        let beyond = VirtualDirectory::new(PAGE, false, 21);
        assert!(bar2.write_directory_root_entry(beyond, 3, &dma).is_err());
        assert_eq!(framebuffer.metadata().unwrap().len(), PAGE);
    }

    #[test]
    fn sked_reflected_page_accepts_only_page_head_reduction() {
        let framebuffer = allocate_framebuffer(NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(framebuffer, Model::RTX_5090);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 47);
        for (address, entry) in [
            (0x1000, 0x2002u64),
            (0x2000, 0x3002),
            (0x3000, 0x4002),
            (0x4008, 0x5002),
            (0x5000, 0xf0f),
        ] {
            bar2.write_framebuffer(address, &entry.to_le_bytes())
                .unwrap();
        }
        assert_eq!(
            bar2.add_virtual_u64(directory, 0, 0x30203b188, &dma)
                .unwrap(),
            Some(0x203b18800)
        );
        assert_eq!(
            bar2.add_virtual_u64(directory, 0, 0x10203b188, &dma)
                .unwrap(),
            None
        );
        assert!(bar2.add_virtual_u64(directory, 8, 1, &dma).is_err());
        assert!(bar2.write_virtual(directory, 0, &[0; 8], &dma).is_err());
        assert!(bar2.read_virtual(directory, 0, &mut [0; 8], &dma).is_err());
        bar2.write_framebuffer(0x5000, &(0x30000u64 | 0xf0f).to_le_bytes())
            .unwrap();
        assert!(bar2.add_virtual_u64(directory, 0, 1, &dma).is_err());
    }

    #[test]
    fn bar1_routes_only_the_mapped_register_and_preserves_framebuffer_contents() {
        let framebuffer = allocate_framebuffer(NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(framebuffer, Model::RTX_5090);
        let dma = DmaMappings::default();
        for (address, entry) in [
            (BAR1_DIRECTORY_BASE, 0x1002u64),
            (0x1000, 0x2002),
            (0x2000, 0x3002),
            (0x3000, 0x4002),
            (0x4008, 0x5002),
            (0x5000, 0x6001),
            (0x5008, 0x30000 | (MESSAGE_KIND << 8) | 5),
        ] {
            bar2.write_framebuffer(address, &entry.to_le_bytes())
                .unwrap();
        }
        assert_eq!(bar2.write_bar1(0x8c, b"USER", &dma).unwrap(), None);
        let mut bytes = [0; 4];
        bar2.read_framebuffer(0x608c, &mut bytes).unwrap();
        assert_eq!(&bytes, b"USER");
        bar2.read_framebuffer(0x8c, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 4]);

        let token = 0x0001_0003u32;
        assert_eq!(
            bar2.write_bar1(0x1090, &token.to_le_bytes(), &dma).unwrap(),
            Some(token),
        );
        assert!(bar2.write_bar1(0x1094, &token.to_le_bytes(), &dma).is_err());
        bar2.write_framebuffer(
            0x5008,
            &(0x30000u64 | (MESSAGE_KIND << 8) | 0x25).to_le_bytes(),
        )
        .unwrap();
        assert_eq!(
            bar2.write_bar1(0x1090, &token.to_le_bytes(), &dma)
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied,
        );
        bar2.read_framebuffer(0x30090, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 4]);
    }

    #[test]
    fn bar2_routes_the_mapped_user_doorbell() {
        for model in [
            Model::RTX_5090,
            Model::Gb100,
            Model::Gb110,
            Model::H100_SXM,
            Model::Gr100,
        ] {
            let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
            let aperture = Bar2::new(framebuffer, model);
            let dma = DmaMappings::default();
            aperture.write_root(0x1002).unwrap();
            for (address, entry) in [
                (0x1000, 0x2002u64),
                (0x2000, 0x3002),
                (0x3000, 0x4002),
                (0x4008, 0x5002),
                (0x5000, 0x30000 | (MESSAGE_KIND << 8) | 5),
                (0x5008, (2 << 61) | 0x6000 | 3),
            ] {
                aperture
                    .write_framebuffer(address, &entry.to_le_bytes())
                    .unwrap();
            }

            let token = 0x4001_0003u32;
            assert_eq!(
                aperture.write(0x90, &token.to_le_bytes(), &dma).unwrap(),
                Some(token),
                "{model:?}",
            );
            assert!(aperture.write(0x94, &token.to_le_bytes(), &dma).is_err());
            if matches!(model, Model::Gb100 | Model::Gb110) {
                let directory = aperture.bar2_directory().unwrap();
                assert_eq!(
                    aperture.walk(directory, 0x1000, false, &dma).unwrap().base,
                    Address::Peer {
                        id: 2,
                        address: 0x6000
                    },
                );
            }
        }
    }

    #[test]
    fn unmapped_big_page_faults_before_stale_small_mappings_and_replays() {
        let framebuffer = allocate_framebuffer(0x40000).unwrap();
        let bar = Bar2::new(framebuffer.try_clone().unwrap(), Model::RTX_5090);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        let write = |offset, value: u64| {
            framebuffer
                .write_all_at(&value.to_le_bytes(), offset)
                .unwrap();
        };
        write(0x1000, 0x2002);
        write(0x1008, 0x3002);
        write(0x3080, 0x4001);
        let address = 0x10004;
        // All-zero big PTE allows the small mapping.
        bar.write_virtual(directory, address, b"A", &dma).unwrap();
        write(0x2008, 0x18);
        let mut data = [0];
        for (write, error) in [
            (
                false,
                bar.read_virtual(directory, address, &mut data, &dma)
                    .unwrap_err(),
            ),
            (
                true,
                bar.write_virtual(directory, address, b"B", &dma)
                    .unwrap_err(),
            ),
        ] {
            assert_eq!(
                error.get_ref().unwrap().downcast_ref::<PageFault>(),
                Some(&PageFault {
                    address,
                    write,
                    kind: PageFaultKind::Page
                })
            );
        }
        // A sparse PTE is distinct from the unmapped encoding.
        write(0x2008, 0x08);
        assert_eq!(
            bar.write_virtual(directory, address, b"C", &dma)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        write(0x2008, 0x20001);
        bar.write_virtual(directory, address, b"D", &dma).unwrap();
        framebuffer.read_exact_at(&mut data, 0x20004).unwrap();
        assert_eq!(&data, b"D");
        framebuffer.read_exact_at(&mut data, 0x4004).unwrap();
        assert_eq!(&data, b"A");
    }

    #[test]
    fn translates_bar2_to_framebuffer_and_guest_dma() {
        let model = Model::Gb100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let local_address = NVIDIA_FRAMEBUFFER_SIZE + 0x6000;
        let system = File::from(memfd_create("bar2-dma-test", MemfdFlags::CLOEXEC).unwrap());
        system.set_len(PAGE).unwrap();
        let system_address = 0x1_0000_0000;
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            system_address,
            PAGE,
            Some(system.try_clone().unwrap()),
        )
        .unwrap();

        // PD3, PD2 and PD1 contain one valid pointer. PD0 points at a 4 KiB PT.
        for (address, entry) in [
            (0x1000, 0x2002u64),
            (0x2000, 0x3002),
            (0x3000, 0x4002),
            (0x4008, 0x5002),
            (0x5000, local_address | 1),
            (0x5008, system_address | 5),
        ] {
            framebuffer
                .write_all_at(&entry.to_le_bytes(), address)
                .unwrap();
        }

        let bar2 = Bar2::new(framebuffer.try_clone().unwrap(), model);
        bar2.validate_root(0x1002, &dma).unwrap();
        bar2.write_root(0x1002).unwrap();
        bar2.write(PAGE - 2, b"VRAM", &dma).unwrap();
        let mut data = [0; 4];
        bar2.read(PAGE - 2, &mut data, &dma).unwrap();
        assert_eq!(&data, b"VRAM");
        framebuffer
            .read_exact_at(&mut data[..2], local_address + PAGE - 2)
            .unwrap();
        assert_eq!(&data[..2], b"VR");
        system.read_exact_at(&mut data[..2], 0).unwrap();
        assert_eq!(&data[..2], b"AM");

        // A protected second page rejects the complete write.
        framebuffer
            .write_all_at(&(system_address | 0x25).to_le_bytes(), 0x5008)
            .unwrap();
        assert_eq!(
            bar2.write(PAGE - 2, b"fail", &dma).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
        bar2.read(PAGE - 2, &mut data, &dma).unwrap();
        assert_eq!(&data, b"VRAM");
        assert!(bar2.read(SIZE - 2, &mut data, &dma).is_err());
        bar2.write_root(0).unwrap();
        assert!(bar2.read(0, &mut data, &dma).is_err());

        let bar2 = Bar2::new(allocate_framebuffer(0x3004).unwrap(), model);
        let truncated_directory = VirtualDirectory::new(0x3000, false, 21);
        assert_eq!(
            bar2.read_virtual(truncated_directory, 0, &mut data, &dma)
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
    }
}
