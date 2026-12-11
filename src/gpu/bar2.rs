/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::unix::fs::FileExt;

use rustix::fs::{fallocate, FallocateFlags};

use crate::dma::DmaMappings;
use crate::gpu::pci::NVIDIA_FRAMEBUFFER_SIZE;

pub(crate) const SIZE: u64 = 32 * 1024 * 1024;
const PAGE: u64 = 4096;
// GSP's root page sits in a reserved framebuffer region aligned to large pages.
pub(crate) const RESERVED_SIZE: u64 = 2 * 1024 * 1024;
pub(crate) const DIRECTORY_BASE: u64 = NVIDIA_FRAMEBUFFER_SIZE - RESERVED_SIZE;
pub(crate) const DIRECTORY_SHIFT: u64 = 56;
pub(crate) const RPC_BAR_TYPE: u32 = 1;

const APERTURE_SHIFT: u32 = 1;
const APERTURE_MASK: u64 = 3;
const ADDRESS_MASK: u64 = (1 << 52) - 1;
const LEAF: u64 = 1;

pub(crate) struct Bar2 {
    framebuffer: File,
}

#[derive(Clone, Copy)]
enum Address {
    Video(u64),
    System(u64),
}

impl Address {
    fn offset(self, bytes: u64) -> Self {
        match self {
            Self::Video(address) => Self::Video(address + bytes),
            Self::System(address) => Self::System(address + bytes),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VirtualDirectory {
    address: Address,
    shift: u8,
}

impl VirtualDirectory {
    pub(crate) fn new(base: u64, system: bool, shift: u8) -> Self {
        let address = if system {
            Address::System(base)
        } else {
            Address::Video(base)
        };
        Self { address, shift }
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

impl Bar2 {
    pub(crate) fn new(framebuffer: File) -> Self {
        Self { framebuffer }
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
        self.framebuffer.read_exact_at(&mut bytes, DIRECTORY_BASE)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn write_root(&self, entry: u64) -> io::Result<()> {
        self.framebuffer
            .write_all_at(&entry.to_le_bytes(), DIRECTORY_BASE)
    }

    pub(crate) fn read(&self, offset: u64, buffer: &mut [u8], dma: &DmaMappings) -> io::Result<()> {
        Self::check_virtual_range(offset, buffer.len(), SIZE)?;
        self.read_virtual(self.bar2_directory()?, offset, buffer, dma)
    }

    pub(crate) fn write(&self, offset: u64, buffer: &[u8], dma: &DmaMappings) -> io::Result<()> {
        Self::check_virtual_range(offset, buffer.len(), SIZE)?;
        self.write_virtual(self.bar2_directory()?, offset, buffer, dma)
    }

    fn bar2_directory(&self) -> io::Result<VirtualDirectory> {
        Ok(VirtualDirectory {
            address: Self::directory(self.root()?, PAGE)?,
            shift: 47,
        })
    }

    pub(crate) fn read_framebuffer(&self, address: u64, buffer: &mut [u8]) -> io::Result<()> {
        check_framebuffer(address, buffer.len())?;
        self.framebuffer.read_exact_at(buffer, address)
    }

    pub(crate) fn write_framebuffer(&self, address: u64, buffer: &[u8]) -> io::Result<()> {
        check_framebuffer(address, buffer.len())?;
        self.framebuffer.write_all_at(buffer, address)
    }

    pub(crate) fn clear_framebuffer(&self, address: u64, size: u64) -> io::Result<()> {
        Self::check_clear_range(address, size)?;
        fallocate(
            &self.framebuffer,
            FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE,
            address,
            size,
        )?;
        Ok(())
    }

    pub(crate) fn check_clear_range(address: u64, size: u64) -> io::Result<()> {
        if size == 0
            || address
                .checked_add(size)
                .is_none_or(|end| end > DIRECTORY_BASE)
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
        for (target, length) in self.accesses(directory, address, size, true, dma)? {
            if let Address::Video(base) = target {
                Self::check_virtual_range(base, length, DIRECTORY_BASE)?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_virtual(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        mut buffer: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        for (destination, count) in self.accesses(directory, offset, buffer.len(), false, dma)? {
            let (segment, remainder) = buffer.split_at_mut(count);
            match destination {
                Address::Video(address) => self.framebuffer.read_exact_at(segment, address)?,
                Address::System(address) => dma.read_exact(address, segment)?,
            }
            buffer = remainder;
        }
        Ok(())
    }

    pub(crate) fn write_virtual(
        &self,
        directory: VirtualDirectory,
        offset: u64,
        mut buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        for (destination, count) in self.accesses(directory, offset, buffer.len(), true, dma)? {
            let (segment, remainder) = buffer.split_at(count);
            match destination {
                Address::Video(address) => self.framebuffer.write_all_at(segment, address)?,
                Address::System(address) => dma.write_all(address, segment)?,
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
            let page = self.walk(directory, offset, dma)?;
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
                if let Address::System(address) = address {
                    dma.check_write(address, segment)?;
                }
            }
            if let Address::Video(address) = address {
                check_framebuffer(address, segment)?;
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
        dma: &DmaMappings,
    ) -> io::Result<Page> {
        let mut table = directory.address;
        let mut shift = directory.shift;
        while shift > 21 {
            let entry = self.read_entry(table.offset(((offset >> shift) & 511) * 8), dma)?;
            if shift == 29 && entry & LEAF != 0 {
                return Self::page(entry, 1 << 29);
            }
            table = Self::directory(entry, PAGE)?;
            shift -= if shift == 29 { 8 } else { 9 };
        }
        let dual = table.offset(((offset >> 21) & 255) * 16);
        let big_directory = self.read_entry(dual, dma)?;
        if big_directory & LEAF != 0 {
            return Self::page(big_directory, 1 << 21);
        }

        let small_directory = self.read_entry(dual.offset(8), dma)?;
        if aperture(small_directory) != 0 {
            let small_table = Self::directory(small_directory, PAGE)?;
            let entry = self.read_entry(small_table.offset(((offset >> 12) & 511) * 8), dma)?;
            if entry & LEAF != 0 {
                return Self::page(entry, PAGE);
            }
        }

        // A dual PDE can also point to a 64 KiB page table.
        let big_table = Self::directory(big_directory, 256)?;
        let entry = self.read_entry(big_table.offset(((offset >> 16) & 31) * 8), dma)?;
        Self::page(entry, 1 << 16)
    }

    fn read_entry(&self, address: Address, dma: &DmaMappings) -> io::Result<u64> {
        let mut bytes = [0; 8];
        match address {
            Address::Video(address) => {
                check_framebuffer(address, bytes.len())?;
                self.framebuffer.read_exact_at(&mut bytes, address)?;
            }
            Address::System(address) => dma.read_exact(address, &mut bytes)?,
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

    fn page(entry: u64, size: u64) -> io::Result<Page> {
        let address = entry & ADDRESS_MASK & !(PAGE - 1);
        let kind = (entry >> 8) & 0xf;
        if entry & LEAF == 0 || !matches!(kind, 0 | 6) || !address.is_multiple_of(size) {
            return Err(invalid("Invalid BAR2 page entry"));
        }
        let base = match aperture(entry) {
            0 => Address::Video(address),
            2 | 3 => Address::System(address),
            _ => return Err(invalid("Unsupported BAR2 page aperture")),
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

fn check_framebuffer(address: u64, len: usize) -> io::Result<()> {
    if address
        .checked_add(len as u64)
        .is_some_and(|end| end <= NVIDIA_FRAMEBUFFER_SIZE)
    {
        return Ok(());
    }
    Err(invalid("BAR2 translation exceeds framebuffer storage"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    #[test]
    fn translates_bar2_to_framebuffer_and_guest_dma() {
        let framebuffer = File::from(memfd_create("bar2-test", MemfdFlags::CLOEXEC).unwrap());
        framebuffer.set_len(NVIDIA_FRAMEBUFFER_SIZE).unwrap();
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
            (0x5000, 0x6001),
            (0x5008, system_address | 5),
        ] {
            framebuffer
                .write_all_at(&entry.to_le_bytes(), address)
                .unwrap();
        }

        let bar2 = Bar2::new(framebuffer.try_clone().unwrap());
        bar2.validate_root(0x1002, &dma).unwrap();
        bar2.write_root(0x1002).unwrap();
        bar2.write(PAGE - 2, b"VRAM", &dma).unwrap();
        let mut data = [0; 4];
        bar2.read(PAGE - 2, &mut data, &dma).unwrap();
        assert_eq!(&data, b"VRAM");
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
    }
}
