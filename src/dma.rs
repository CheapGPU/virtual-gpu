/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use vfio_user::{DmaMapFlags, DmaUnmapFlags};

#[derive(Clone)]
struct Mapping {
    last: u64,
    file_offset: u64,
    readable: bool,
    file: Option<Arc<File>>,
}

#[derive(Default)]
pub struct DmaMappings(BTreeMap<u64, Mapping>);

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
        mut file: Option<File>,
    ) -> io::Result<()> {
        let last = range_last(address, size)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Invalid DMA mapping range"))?;
        if self
            .0
            .range(..=last)
            .next_back()
            .is_some_and(|(_, mapping)| mapping.last >= address)
        {
            return Err(io::Error::new(
                ErrorKind::AlreadyExists,
                "Overlapping DMA mappings",
            ));
        }

        let readable = flags.contains(DmaMapFlags::READ);
        if !readable {
            file = None;
        }
        if let Some(file) = &file {
            let metadata = file.metadata()?;
            if !metadata.is_file()
                || !file_offset
                    .checked_add(size)
                    .is_some_and(|end| end <= metadata.len())
            {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "DMA mapping exceeds its backing file",
                ));
            }
        }
        self.0.insert(
            address,
            Mapping {
                last,
                file_offset: file.as_ref().map_or(0, |_| file_offset),
                readable,
                file: file.map(Arc::new),
            },
        );
        Ok(())
    }

    pub fn unmap(&mut self, flags: DmaUnmapFlags, address: u64, size: u64) -> io::Result<()> {
        if flags == DmaUnmapFlags::UNMAP_ALL && address == 0 && size == 0 {
            self.0.clear();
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
            .0
            .range(..address)
            .next_back()
            .filter(|(_, mapping)| mapping.last >= address)
            .map_or(address, |(&start, _)| start);
        let removed: Vec<_> = self
            .0
            .range(first..=last)
            .map(|(&start, _)| start)
            .collect();
        for start in removed {
            let mapping = self.0.remove(&start).unwrap();
            if start < address {
                self.0.insert(
                    start,
                    Mapping {
                        last: address - 1,
                        ..mapping.clone()
                    },
                );
            }
            if mapping.last > last {
                let right = last + 1;
                self.0.insert(
                    right,
                    Mapping {
                        file_offset: mapping.file_offset + (right - start),
                        ..mapping
                    },
                );
            }
        }
        Ok(())
    }

    pub fn read_exact(&self, address: u64, data: &mut [u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let last = range_last(address, data.len() as u64);
        let (&start, mapping) = self
            .0
            .range(..=address)
            .next_back()
            .filter(|(_, mapping)| last.is_some_and(|last| last <= mapping.last))
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "Unmapped DMA read range"))?;
        if !mapping.readable {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "DMA mapping does not permit reads",
            ));
        }
        let file = mapping.file.as_ref().ok_or_else(|| {
            io::Error::new(ErrorKind::Unsupported, "DMA mapping has no backing file")
        })?;
        // The full interval, including the file offset, was validated when mapped.
        file.read_exact_at(data, mapping.file_offset + (address - start))
    }
}

#[cfg(test)]
mod tests {
    use rustix::fs::{memfd_create, MemfdFlags};

    use super::*;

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
    fn unavailable_mappings_cannot_supply_bytes_or_replace_a_registration() {
        let file = File::from(memfd_create("guest-memory", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(4096).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::WRITE, 0, 0x2000, 4096, Some(file))
            .unwrap();
        let error = dma.read_exact(0x2000, &mut [0; 4]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);

        let error = dma
            .map(DmaMapFlags::READ, 0, 0x1000, 8192, None)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        dma.map(DmaMapFlags::READ, 0, 0x3000, 4096, None).unwrap();
        let error = dma.read_exact(0x3000, &mut [0; 4]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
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
