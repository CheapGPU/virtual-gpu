/* SPDX-License-Identifier: MIT */

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::{Arc, Weak};

use rustix::fs::{fcntl_getfl, OFlags};
use rustix::io::Errno;
use vfio_user::{DmaMapFlags, DmaUnmapFlags};

use crate::atomic_memory::AtomicOperation;

#[derive(Clone)]
struct Mapping {
    last: u64,
    file_offset: u64,
    access: DmaMapFlags,
    file: Option<Arc<File>>,
}

#[derive(Eq, Hash, PartialEq)]
struct FileIdentity {
    device: u64,
    inode: u64,
    status_flags: u32,
}

#[derive(Default)]
pub struct DmaMappings {
    ranges: BTreeMap<u64, Mapping>,
    files: HashMap<FileIdentity, Weak<File>>,
}

enum BackingSpan<'a> {
    Single(&'a File, u64),
    Segments(Vec<(&'a File, u64, usize)>),
}

fn range_last(address: u64, size: u64) -> Option<u64> {
    address.checked_add(size.checked_sub(1)?)
}

impl DmaMappings {
    pub fn map(
        &mut self,
        flags: DmaMapFlags,
        file_offset: u64,
        address: u64,
        size: u64,
        file: Option<File>,
    ) -> io::Result<()> {
        let last = range_last(address, size)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Invalid DMA mapping range"))?;
        if self
            .ranges
            .range(..=last)
            .next_back()
            .is_some_and(|(_, mapping)| mapping.last >= address)
        {
            return Err(Errno::EXIST.into());
        }

        let access = flags & (DmaMapFlags::READ | DmaMapFlags::WRITE);
        let file = if access.is_empty() {
            None
        } else {
            file.map(|file| self.share_file(file, file_offset, size, access))
                .transpose()?
        };
        self.ranges.insert(
            address,
            Mapping {
                last,
                file_offset: file.as_ref().map_or(0, |_| file_offset),
                access,
                file,
            },
        );
        Ok(())
    }

    fn share_file(
        &mut self,
        file: File,
        offset: u64,
        size: u64,
        access: DmaMapFlags,
    ) -> io::Result<Arc<File>> {
        let metadata = file.metadata()?;
        if !metadata.is_file()
            || !offset
                .checked_add(size)
                .is_some_and(|end| end <= metadata.len())
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "DMA mapping exceeds its backing file",
            ));
        }
        let flags = fcntl_getfl(&file)?;
        let mode = flags & OFlags::ACCMODE;
        if flags.contains(OFlags::PATH)
            || (access.contains(DmaMapFlags::READ)
                && !matches!(mode, OFlags::RDONLY | OFlags::RDWR))
            || (access.contains(DmaMapFlags::WRITE)
                && (!matches!(mode, OFlags::WRONLY | OFlags::RDWR)
                    || flags.contains(OFlags::APPEND)))
        {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "DMA backing file does not support the requested access",
            ));
        }

        // QEMU duplicates its RAM descriptor for each range. Coalesce those
        // descriptors without relaxing either the file or the range permissions.
        let identity = FileIdentity {
            device: metadata.dev(),
            inode: metadata.ino(),
            status_flags: flags.bits(),
        };
        let cached = self.files.entry(identity).or_default();
        if let Some(shared) = cached.upgrade() {
            return Ok(shared);
        }
        let shared = Arc::new(file);
        *cached = Arc::downgrade(&shared);
        Ok(shared)
    }

    pub fn unmap(&mut self, flags: DmaUnmapFlags, address: u64, size: u64) -> io::Result<()> {
        if flags == DmaUnmapFlags::UNMAP_ALL && address == 0 && size == 0 {
            self.ranges.clear();
            self.files.clear();
            return Ok(());
        }
        if !flags.is_empty() {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "Unsupported DMA unmap flags",
            ));
        }
        let last = range_last(address, size)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Invalid DMA unmap range"))?;
        // QEMU's IOMMU listener can invalidate a range across several mappings and holes.
        let first = self
            .ranges
            .range(..address)
            .next_back()
            .filter(|(_, mapping)| mapping.last >= address)
            .map_or(address, |(&start, _)| start);
        let removed: Vec<_> = self
            .ranges
            .range(first..=last)
            .map(|(&start, _)| start)
            .collect();
        for start in removed {
            let mapping = self.ranges.remove(&start).unwrap();
            if start < address {
                self.ranges.insert(
                    start,
                    Mapping {
                        last: address - 1,
                        ..mapping.clone()
                    },
                );
            }
            if mapping.last > last {
                let right = last + 1;
                self.ranges.insert(
                    right,
                    Mapping {
                        file_offset: mapping.file_offset + (right - start),
                        ..mapping
                    },
                );
            }
        }
        self.files.retain(|_, file| file.strong_count() != 0);
        Ok(())
    }

    pub fn read_exact(&self, address: u64, data: &mut [u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        match self.backing_span(address, data.len(), DmaMapFlags::READ)? {
            BackingSpan::Single(file, offset) => file.read_exact_at(data, offset),
            BackingSpan::Segments(segments) => {
                let mut consumed = 0;
                for (file, offset, length) in segments {
                    file.read_exact_at(&mut data[consumed..consumed + length], offset)?;
                    consumed += length;
                }
                Ok(())
            }
        }
    }

    pub fn check_write(&self, address: u64, length: usize) -> io::Result<()> {
        self.backing_span(address, length, DmaMapFlags::WRITE)
            .map(|_| ())
    }

    pub fn check_read(&self, address: u64, length: usize) -> io::Result<()> {
        self.backing_span(address, length, DmaMapFlags::READ)
            .map(|_| ())
    }

    pub fn write_all(&self, address: u64, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        match self.backing_span(address, data.len(), DmaMapFlags::WRITE)? {
            BackingSpan::Single(file, offset) => file.write_all_at(data, offset),
            BackingSpan::Segments(segments) => {
                let mut consumed = 0;
                for (file, offset, length) in segments {
                    file.write_all_at(&data[consumed..consumed + length], offset)?;
                    consumed += length;
                }
                Ok(())
            }
        }
    }

    pub(crate) fn add_u64(&self, address: u64, value: u64) -> io::Result<()> {
        let mut bytes = [0; 8];
        self.read_exact(address, &mut bytes)?;
        let updated = u64::from_le_bytes(bytes).wrapping_add(value);
        self.write_all(address, &updated.to_le_bytes())
    }

    pub(crate) fn system_atomic(
        &self,
        address: u64,
        operation: AtomicOperation,
    ) -> io::Result<u128> {
        let (file, offset) = self.backing(
            address,
            operation.width(),
            DmaMapFlags::READ | DmaMapFlags::WRITE,
        )?;
        operation.execute(file, offset)
    }

    fn backing(
        &self,
        address: u64,
        length: usize,
        access: DmaMapFlags,
    ) -> io::Result<(&Arc<File>, u64)> {
        let last = range_last(address, length as u64);
        let (&start, mapping) = self
            .ranges
            .range(..=address)
            .next_back()
            .filter(|(_, mapping)| last.is_some_and(|last| last <= mapping.last))
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Unmapped DMA access range"))?;
        if !mapping.access.contains(access) {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "DMA mapping does not permit the requested access",
            ));
        }
        let file = mapping.file.as_ref().ok_or_else(|| {
            io::Error::new(ErrorKind::Unsupported, "DMA mapping has no backing file")
        })?;
        // The full interval, including the file offset, was validated when mapped.
        Ok((file, mapping.file_offset + (address - start)))
    }

    fn backing_span(
        &self,
        address: u64,
        length: usize,
        access: DmaMapFlags,
    ) -> io::Result<BackingSpan<'_>> {
        // QEMU can register contiguous guest RAM as separate DMA_MAP entries.
        // Keep the common single-map access allocation-free.
        match self.backing(address, length, access) {
            Ok((file, offset)) => return Ok(BackingSpan::Single(file, offset)),
            Err(error) if error.kind() != ErrorKind::InvalidInput => return Err(error),
            Err(_) => {}
        }

        let last = range_last(address, length as u64)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Unmapped DMA access range"))?;
        let mut cursor = address;
        let mut segments = Vec::new();
        loop {
            let (&start, mapping) = self
                .ranges
                .range(..=cursor)
                .next_back()
                .filter(|(_, mapping)| cursor <= mapping.last)
                .ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidInput, "Unmapped DMA access range")
                })?;
            if !mapping.access.contains(access) {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "DMA mapping does not permit the requested access",
                ));
            }
            let file = mapping.file.as_deref().ok_or_else(|| {
                io::Error::new(ErrorKind::Unsupported, "DMA mapping has no backing file")
            })?;
            let segment_last = mapping.last.min(last);
            let segment_length = (segment_last - cursor + 1) as usize;
            segments.push((file, mapping.file_offset + (cursor - start), segment_length));
            if segment_last == last {
                break;
            }
            cursor = segment_last + 1;
        }
        // Validate every segment before any caller writes to a backing file.
        Ok(BackingSpan::Segments(segments))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;

    use rustix::fs::{memfd_create, MemfdFlags};

    use super::*;

    #[test]
    fn duplicate_backing_descriptors_keep_independent_offsets_and_lifetimes() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(8192).unwrap();
        file.write_all_at(b"left", 0).unwrap();
        file.write_all_at(b"tail", 4096).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ,
            0,
            0x10000,
            4096,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        dma.map(DmaMapFlags::READ, 4096, 0x11000, 4096, Some(file))
            .unwrap();
        let first = dma.ranges[&0x10000].file.as_ref().unwrap();
        let second = dma.ranges[&0x11000].file.as_ref().unwrap();
        assert_eq!(first.as_raw_fd(), second.as_raw_fd());
        let backing = Arc::downgrade(first);

        let mut bytes = [0; 4];
        dma.read_exact(0x10000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"left");
        dma.unmap(DmaUnmapFlags::empty(), 0x10000, 4096).unwrap();
        assert!(dma.read_exact(0x10000, &mut bytes).is_err());
        dma.read_exact(0x11000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"tail");
        dma.unmap(DmaUnmapFlags::empty(), 0x11000, 4096).unwrap();
        assert!(backing.upgrade().is_none());
    }

    #[test]
    fn a_shared_file_cannot_make_a_write_only_descriptor_readable() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        let write_only = OpenOptions::new()
            .write(true)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
            .unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::READ, 0, 0x10000, 4096, Some(file))
            .unwrap();
        let error = dma
            .map(DmaMapFlags::READ, 0, 0x11000, 4096, Some(write_only))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    }

    #[test]
    fn dma_read_honors_file_offset_bounds_and_unmap() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(8192).unwrap();
        file.write_all_at(b"boot", 8192 - 4).unwrap();
        let mut dma = DmaMappings::default();
        let mut bytes = [0; 4];

        dma.map(DmaMapFlags::READ, 4096, 0x10000, 4096, Some(file))
            .unwrap();
        dma.read_exact(0x10ffc, &mut bytes).unwrap();
        assert_eq!(&bytes, b"boot");
        assert!(dma.read_exact(0x10ffd, &mut bytes).is_err());
        assert!(dma.read_exact(u64::MAX, &mut bytes).is_err());

        dma.unmap(DmaUnmapFlags::empty(), 0x10000, 2048).unwrap();
        dma.read_exact(0x10ffc, &mut bytes).unwrap();
        dma.unmap(DmaUnmapFlags::empty(), 0x10000, 4096).unwrap();
        assert!(dma.read_exact(0x10ffc, &mut bytes).is_err());
    }

    #[test]
    fn range_invalidation_preserves_bytes_outside_the_range() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(12288).unwrap();
        file.write_all_at(b"left", 0).unwrap();
        file.write_all_at(b"tail", 8192).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::READ, 0, 0x10000, 12288, Some(file))
            .unwrap();
        dma.map(DmaMapFlags::READ, 0, 0x14000, 4096, None).unwrap();

        // Split a mapping, then revoke the middle again to verify idempotence.
        for _ in 0..2 {
            dma.unmap(DmaUnmapFlags::empty(), 0x11000, 4096).unwrap();
        }
        let mut bytes = [0; 4];
        dma.read_exact(0x10000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"left");
        assert!(dma.read_exact(0x11000, &mut bytes).is_err());
        dma.read_exact(0x12000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"tail");

        // A single notification can span the end of one mapping and an unmapped hole.
        dma.unmap(DmaUnmapFlags::empty(), 0x12000, 12288).unwrap();
        assert!(dma.read_exact(0x12000, &mut bytes).is_err());
        dma.map(DmaMapFlags::READ, 0, 0x14000, 4096, None).unwrap();
        dma.unmap(DmaUnmapFlags::UNMAP_ALL, 0, 0).unwrap();
        assert!(dma.read_exact(0x10000, &mut bytes).is_err());
    }

    #[test]
    fn unavailable_mappings_cannot_supply_bytes() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::WRITE, 0, 0x2000, 4096, Some(file))
            .unwrap();
        let error = dma.read_exact(0x2000, &mut [0; 4]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);

        dma.map(DmaMapFlags::READ, 0, 0x3000, 4096, None).unwrap();
        let error = dma.read_exact(0x3000, &mut [0; 4]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    #[test]
    fn adjacent_dma_maps_cover_a_multi_page_guest_buffer() {
        const PAGE_SIZE: u64 = 4096;
        const ADDRESS: u64 = 0x10000;
        const BUFFER_SIZE: usize = 16_405;

        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4 * PAGE_SIZE).unwrap();
        let tail = File::from(memfd_create("guest-memory-tail", MemfdFlags::CLOEXEC).unwrap());
        tail.set_len(PAGE_SIZE).unwrap();
        let mut dma = DmaMappings::default();
        for page in 0..5 {
            let (offset, backing) = if page == 4 {
                (0, tail.try_clone().unwrap())
            } else {
                (page * PAGE_SIZE, file.try_clone().unwrap())
            };
            dma.map(
                DmaMapFlags::READ | DmaMapFlags::WRITE,
                offset,
                ADDRESS + page * PAGE_SIZE,
                PAGE_SIZE,
                Some(backing),
            )
            .unwrap();
        }

        let expected = vec![0xa5; BUFFER_SIZE];
        dma.check_write(ADDRESS, BUFFER_SIZE).unwrap();
        dma.check_read(ADDRESS, BUFFER_SIZE).unwrap();
        dma.write_all(ADDRESS, &expected).unwrap();
        let mut actual = vec![0; BUFFER_SIZE];
        dma.read_exact(ADDRESS, &mut actual).unwrap();
        assert_eq!(actual, expected);

        dma.unmap(DmaUnmapFlags::empty(), ADDRESS + 2 * PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        assert_eq!(
            dma.check_write(ADDRESS, BUFFER_SIZE).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(dma.write_all(ADDRESS, &vec![0x5a; BUFFER_SIZE]).is_err());
        let mut first = [0; 4];
        dma.read_exact(ADDRESS, &mut first).unwrap();
        assert_eq!(first, [0xa5; 4]);

        dma.map(
            DmaMapFlags::READ,
            2 * PAGE_SIZE,
            ADDRESS + 2 * PAGE_SIZE,
            PAGE_SIZE,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        assert_eq!(
            dma.check_write(ADDRESS, BUFFER_SIZE).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );

        dma.unmap(DmaUnmapFlags::empty(), ADDRESS + 2 * PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            ADDRESS + 2 * PAGE_SIZE,
            PAGE_SIZE,
            None,
        )
        .unwrap();
        assert_eq!(
            dma.check_write(ADDRESS, BUFFER_SIZE).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn overlapping_dma_registration_returns_eexist_and_preserves_original_bytes() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        file.write_all_at(b"data", 0).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::READ, 0, 0x2000, 4096, Some(file))
            .unwrap();

        let error = dma
            .map(DmaMapFlags::READ, 0, 0x1000, 8192, None)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        assert_eq!(error.raw_os_error(), Some(Errno::EXIST.raw_os_error()));

        let mut bytes = [0; 4];
        dma.read_exact(0x2000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"data");
    }

    #[test]
    fn the_final_dma_page_can_be_read_and_invalidated() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        file.write_all_at(b"last", 4092).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::READ, 0, u64::MAX - 4095, 4096, Some(file))
            .unwrap();
        let mut bytes = [0; 4];
        dma.read_exact(u64::MAX - 3, &mut bytes).unwrap();
        assert_eq!(&bytes, b"last");
        dma.unmap(DmaUnmapFlags::empty(), 1 << 63, 1 << 63).unwrap();
        assert!(dma.read_exact(u64::MAX - 3, &mut bytes).is_err());
    }
}
