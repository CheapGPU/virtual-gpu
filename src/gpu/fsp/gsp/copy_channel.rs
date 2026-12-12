/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::{
    double_word, word, GMMU_V3_VA_SIZE, NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_ARGUMENT,
    NV_ERR_NOT_SUPPORTED, PAGE,
};

pub(super) const PARAMS_SIZE: usize = 368;
pub(super) const COPY_OBJECT_PARAMS_SIZE: usize = 8;
pub(super) const ENGINE_TYPE: u32 = 13;
pub(super) const RUNLIST_ID: u32 = 1;
pub(super) const CHANNEL_COUNT: u32 = 8;

const GP_ENTRY_SIZE: u64 = 8;
const GP_ENTRIES_MAX: u32 = 4096;
const USERD_SIZE: u64 = 512;
const USERD_GP_GET: u64 = 34 * 4;
const USERD_GP_PUT: u64 = 35 * 4;
const FAST_SCRUB_SEGMENT_SIZE: usize = 0x94;
const NOTIFIER_SIZE: u64 = 16;
const ADDRESS_SPACE_SYSTEM: u32 = 1;
const ADDRESS_SPACE_FB: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopyChannel {
    pub(super) handle: u32,
    pub(super) id: u32,
    pub(super) fifo_va: u64,
    pub(super) entries: u32,
    pub(super) userd: u64,
    pub(super) notifier: u64,
    pub(super) object: Option<u32>,
    pub(super) enabled: bool,
    model: Model,
    get: u32,
}

impl CopyChannel {
    pub(super) fn from_params(
        handle: u32,
        params: &[u8],
        dma: &DmaMappings,
        model: Model,
    ) -> Result<Self, u32> {
        // 580.196.07 alloc_channel.h and kernel_channel.c encode the
        // CPU-RM-assigned channel ID in the fixed USERD page and index fields.
        let flags = word(params, 20);
        let page = (flags >> 12) & 0x1ff;
        let index = (flags >> 8) & 7;
        let id = page * 8 + index;
        let fifo_va = double_word(params, 8);
        let entries = word(params, 16);
        if word(params, 128) != ENGINE_TYPE || word(params, 28) != 0 {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        if flags & (1 << 21) == 0
            || id >= CHANNEL_COUNT
            || !entries.is_power_of_two()
            || entries > GP_ENTRIES_MAX
            || !fifo_va.is_multiple_of(GP_ENTRY_SIZE)
            || !fifo_va
                .checked_add(u64::from(entries) * GP_ENTRY_SIZE)
                .is_some_and(|end| end <= GMMU_V3_VA_SIZE)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let instance = framebuffer_descriptor(params, 144, PAGE as u64)?;
        let userd = framebuffer_descriptor(params, 168, USERD_SIZE)?;
        if !instance.is_multiple_of(PAGE as u64) || !userd.is_multiple_of(USERD_SIZE) {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
        let notifier = double_word(params, 248);
        if word(params, 264) != ADDRESS_SPACE_SYSTEM
            || double_word(params, 256) < 2 * NOTIFIER_SIZE
            || !notifier.is_multiple_of(NOTIFIER_SIZE)
            || dma
                .check_write(notifier, (2 * NOTIFIER_SIZE) as usize)
                .is_err()
        {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
        Ok(Self {
            handle,
            id,
            fifo_va,
            entries,
            userd,
            notifier,
            object: None,
            enabled: false,
            model,
            get: 0,
        })
    }

    pub(super) fn token(self) -> u32 {
        // Blackwell sets SUBMIT_TO_ESCHED. GH100 uses the GA100 runlist/channel token.
        let esched = u32::from(matches!(
            self.model,
            Model::Gb100 | Model::Gb102 | Model::Gb202
        )) << 30;
        esched | (RUNLIST_ID << 16) | self.id
    }

    pub(super) fn service(
        &mut self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let mut put_bytes = [0; 4];
        bar2.read_framebuffer(self.userd + USERD_GP_PUT, &mut put_bytes)?;
        let put = u32::from_le_bytes(put_bytes);
        if put >= self.entries {
            return Err(invalid("Copy channel put index is outside its ring"));
        }
        let pushbuffer = self
            .fifo_va
            .checked_sub(u64::from(self.entries) * FAST_SCRUB_SEGMENT_SIZE as u64)
            .ok_or_else(|| invalid("Copy channel pushbuffer range underflows"))?;
        let host_semaphore = self.fifo_va + u64::from(self.entries) * GP_ENTRY_SIZE;
        while self.get != put {
            let next = (self.get + 1) & (self.entries - 1);
            // Hopper's channelFillGpFifo writes into the current ring entry
            // and points it at the next method block. The host semaphore
            // carries that same next index.
            let slot = match self.model {
                Model::Gb100 | Model::Gb102 | Model::Gb202 => self.get,
                Model::Gh100 => next,
            };
            let mut entry = [0; 8];
            let address = self.fifo_va + u64::from(self.get) * GP_ENTRY_SIZE;
            bar2.read_virtual(directory, address, &mut entry, dma)?;
            let lo = word(&entry, 0);
            let hi = word(&entry, 4);
            let bytes = (((hi >> 10) & 0x1f_ffff) as usize) * 4;
            let address = (u64::from(hi & 0xff) << 32) | u64::from(lo);
            let expected = pushbuffer + u64::from(slot) * FAST_SCRUB_SEGMENT_SIZE as u64;
            if hi & (1 << 9) != 0
                || address != expected
                || !(4..=FAST_SCRUB_SEGMENT_SIZE).contains(&bytes)
            {
                return Err(invalid("Invalid scrub pushbuffer entry"));
            }
            let mut segment = [0; FAST_SCRUB_SEGMENT_SIZE];
            bar2.read_virtual(directory, address, &mut segment[..bytes], dma)?;
            let transfer = Transfer::decode(&segment[..bytes], host_semaphore, slot, self.model)?;
            transfer.execute(bar2, directory, dma)?;
            bar2.write_framebuffer(self.userd + USERD_GP_GET, &next.to_le_bytes())?;
            self.get = next;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum CopyAddress {
    Framebuffer(u64),
    System(u64),
}

impl CopyAddress {
    fn physical(target: u32, address: u64) -> io::Result<Self> {
        match target {
            0 => Ok(Self::Framebuffer(address)),
            1 | 2 => Ok(Self::System(address)),
            _ => Err(invalid("Unsupported copy aperture")),
        }
    }

    fn check(self, length: usize, write: bool, dma: &DmaMappings) -> io::Result<()> {
        match self {
            Self::Framebuffer(offset) => Bar2::check_clear_range(offset, length as u64),
            Self::System(offset) if write => dma.check_write(offset, length),
            Self::System(offset) => dma.check_read(offset, length),
        }
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Clear(u64),
    Copy(CopyAddress, CopyAddress),
}

#[derive(Clone, Copy)]
struct Transfer {
    operation: Operation,
    size: u64,
    host_semaphore: u64,
    index: u32,
    payload: Option<u32>,
}

impl Transfer {
    fn decode(segment: &[u8], semaphore: u64, index: u32, model: Model) -> io::Result<Self> {
        let mut source = 0u64;
        let mut source_present = false;
        let mut source_target = 0;
        let mut destination = 0u64;
        let mut destination_present = false;
        let mut destination_target = 0;
        let mut remap_zero = false;
        let mut size = 0;
        let mut finish_semaphore = 0u64;
        let mut payload = None;
        let mut host_address = 0u64;
        let mut host_index = None;
        let mut object = false;
        let mut operation = None;
        let mut legacy_semaphore = false;
        let mut release = false;
        let mut cursor = 0;
        while cursor < segment.len() {
            // NVIDIA cl906f.h defines incrementing method headers.
            let header = word(segment, cursor);
            cursor += 4;
            let mut method = (header & 0xfff) * 4;
            let count = ((header >> 16) & 0x1fff) as usize;
            if header >> 29 != 1
                || header & (7 << 13) != 0
                || count == 0
                || count > (segment.len() - cursor) / 4
            {
                return Err(invalid("Unsupported copy method packet"));
            }
            for _ in 0..count {
                let value = word(segment, cursor);
                cursor += 4;
                if operation.is_some() && !matches!(method, 0x010..=0x01c | 0x05c..=0x06c) {
                    return Err(invalid("Copy methods must precede the launch"));
                }
                match method {
                    0x000 if value & 0xffff == model.copy_object_class() => object = true,
                    0x260 if model == Model::Gh100 && value <= 2 => source_target = value,
                    0x264 if value == 0 || (model == Model::Gh100 && value <= 2) => {
                        destination_target = value;
                    }
                    0x6fc | 0x700 | 0x704 if value == 0 => {}
                    0x708 if matches!(value, 4 | 5) => remap_zero = value == 4,
                    0x400 if model == Model::Gh100 => {
                        source = (source & u64::from(u32::MAX)) | (u64::from(value) << 32);
                    }
                    0x404 if model == Model::Gh100 => {
                        source = (source & !u64::from(u32::MAX)) | u64::from(value);
                        source_present = true;
                    }
                    0x408 => {
                        destination =
                            (destination & u64::from(u32::MAX)) | (u64::from(value) << 32);
                    }
                    0x40c => {
                        destination = (destination & !u64::from(u32::MAX)) | u64::from(value);
                        destination_present = true;
                    }
                    0x418 => size = u64::from(value),
                    0x240 => finish_semaphore = u64::from(value) << 32,
                    0x244 => finish_semaphore |= u64::from(value),
                    0x248 => payload = Some(value),
                    0x300 if object && destination_present => {
                        // clc8b5.h and clcab5.h share the pitch, semaphore,
                        // physical addressing, remap, and scrub launch fields.
                        const PITCH: u32 = 3 << 7;
                        const SOURCE_PHYSICAL: u32 = 1 << 12;
                        const DESTINATION_PHYSICAL: u32 = 1 << 13;
                        const REMAP: u32 = 1 << 10;
                        const FAST_SCRUB: u32 = 1 << 23;
                        const OPTIONAL: u32 = (1 << 26) | 0xf;
                        if value & PITCH != PITCH
                            || !matches!(value & 3, 1 | 2)
                            || (value & 8 != 0
                                && (finish_semaphore != semaphore + 4 || payload.is_none()))
                        {
                            return Err(invalid("Unsupported copy launch"));
                        }
                        let mode = value & !(OPTIONAL | PITCH);
                        operation = Some(match (mode, destination_target) {
                            (mode, 0)
                                if mode == FAST_SCRUB | SOURCE_PHYSICAL | DESTINATION_PHYSICAL =>
                            {
                                Bar2::check_clear_range(destination, size)?;
                                Operation::Clear(destination)
                            }
                            (mode, 0)
                                if model == Model::Gh100
                                    && mode == REMAP | DESTINATION_PHYSICAL
                                    && remap_zero =>
                            {
                                Bar2::check_clear_range(destination, size)?;
                                legacy_semaphore = true;
                                Operation::Clear(destination)
                            }
                            (mode, _)
                                if model == Model::Gh100
                                    && mode == SOURCE_PHYSICAL | DESTINATION_PHYSICAL
                                    && source_present
                                    && (source_target == 0 || destination_target == 0)
                                    && size != 0 =>
                            {
                                legacy_semaphore = true;
                                Operation::Copy(
                                    CopyAddress::physical(source_target, source)?,
                                    CopyAddress::physical(destination_target, destination)?,
                                )
                            }
                            _ => return Err(invalid("Unsupported copy launch mode")),
                        });
                        if value & 8 == 0 {
                            payload = None;
                        }
                    }
                    0x05c if !legacy_semaphore => host_address = u64::from(value),
                    0x060 if !legacy_semaphore => host_address |= u64::from(value) << 32,
                    0x064 if !legacy_semaphore => host_index = Some(value),
                    0x068 if !legacy_semaphore && value == 0 => {}
                    0x010 if legacy_semaphore => host_address = u64::from(value) << 32,
                    0x014 if legacy_semaphore => host_address |= u64::from(value),
                    0x018 if legacy_semaphore => host_index = Some(value),
                    0x06c | 0x01c
                        if operation.is_some()
                            && !release
                            && ((method, value, legacy_semaphore) == (0x06c, 1, false)
                                || (method, value, legacy_semaphore)
                                    == (0x01c, 0x0110_0002, true)) =>
                    {
                        if host_address != semaphore
                            || host_index != Some(index)
                            || cursor != segment.len()
                        {
                            return Err(invalid("Invalid host semaphore release"));
                        }
                        release = true;
                    }
                    _ => return Err(invalid("Unsupported copy method")),
                }
                method += 4;
            }
        }
        let operation = operation
            .filter(|_| release)
            .ok_or_else(|| invalid("Copy command has no launch or completion"))?;
        Ok(Self {
            operation,
            size,
            host_semaphore: semaphore,
            index,
            payload,
        })
    }

    fn execute(
        self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let semaphore_size = if self.payload.is_some() { 8 } else { 4 };
        bar2.check_virtual_write(directory, self.host_semaphore, semaphore_size, dma)?;
        match self.operation {
            Operation::Clear(destination) => bar2.clear_framebuffer(destination, self.size)?,
            Operation::Copy(source, destination) => {
                copy_physical(bar2, dma, source, destination, self.size as usize)?;
            }
        }
        if let Some(payload) = self.payload {
            bar2.write_virtual(
                directory,
                self.host_semaphore + 4,
                &payload.to_le_bytes(),
                dma,
            )?;
        }
        bar2.write_virtual(
            directory,
            self.host_semaphore,
            &self.index.to_le_bytes(),
            dma,
        )
    }
}

fn copy_physical(
    bar2: &Bar2,
    dma: &DmaMappings,
    source: CopyAddress,
    destination: CopyAddress,
    length: usize,
) -> io::Result<()> {
    source.check(length, false, dma)?;
    destination.check(length, true, dma)?;
    let backward = matches!(
        (source, destination),
        (CopyAddress::Framebuffer(source), CopyAddress::Framebuffer(destination))
            if destination > source && destination - source < length as u64
    );
    let mut buffer = [0; 4096];
    let mut copied = 0;
    while copied < length {
        let count = (length - copied).min(buffer.len());
        let offset = if backward {
            length - copied - count
        } else {
            copied
        } as u64;
        let bytes = &mut buffer[..count];
        match source {
            CopyAddress::Framebuffer(base) => bar2.read_framebuffer(base + offset, bytes)?,
            CopyAddress::System(base) => dma.read_exact(base + offset, bytes)?,
        }
        match destination {
            CopyAddress::Framebuffer(base) => bar2.write_framebuffer(base + offset, bytes)?,
            CopyAddress::System(base) => dma.write_all(base + offset, bytes)?,
        }
        copied += count;
    }
    Ok(())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn framebuffer_descriptor(params: &[u8], offset: usize, minimum: u64) -> Result<u64, u32> {
    let base = double_word(params, offset);
    let size = double_word(params, offset + 8);
    if word(params, offset + 16) != ADDRESS_SPACE_FB
        || size < minimum
        || !base
            .checked_add(size)
            .is_some_and(|end| end <= crate::gpu::bar2::DIRECTORY_BASE)
    {
        return Err(NV_ERR_INVALID_ADDRESS);
    }
    Ok(base)
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    #[test]
    fn clears_only_the_requested_bytes_before_reporting_completion() {
        check_scrub(Model::Gb202, 0);
        check_scrub(Model::Gh100, 1);
    }

    #[test]
    fn requires_a_writable_guest_mapping_for_framebuffer_copies() {
        let file = File::from(memfd_create("copy-framebuffer", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(file);
        bar2.write_framebuffer(0, b"copy").unwrap();

        let file = File::from(memfd_create("copy-guest", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(8192).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ,
            0,
            0x1000,
            4096,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            4096,
            0x2000,
            4096,
            Some(file),
        )
        .unwrap();
        let source = CopyAddress::Framebuffer(0);
        assert!(copy_physical(&bar2, &dma, source, CopyAddress::System(0x1000), 4).is_err());
        assert!(copy_physical(&bar2, &dma, source, CopyAddress::System(0x2ffe), 4).is_err());

        let mut bytes = [0; 4];
        dma.read_exact(0x1000, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 4]);
        copy_physical(&bar2, &dma, source, CopyAddress::System(0x2000), 4).unwrap();
        dma.read_exact(0x2000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"copy");
    }

    fn check_scrub(model: Model, slot: u32) {
        let file = File::from(memfd_create("scrub-framebuffer", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(file);
        let dma = DmaMappings::default();
        let root = 0x1000;
        let directory = VirtualDirectory::new(root, false, 21);
        let backing = 0x0020_0000u64;
        bar2.write_framebuffer(root, &(backing | 1).to_le_bytes())
            .unwrap();
        let mut channel = CopyChannel {
            handle: 1,
            id: 0,
            fifo_va: 0x4000,
            entries: 4,
            userd: 0x8000,
            notifier: 0,
            object: Some(2),
            enabled: true,
            model,
            get: 0,
        };

        let push_va =
            channel.fifo_va - u64::from(channel.entries - slot) * FAST_SCRUB_SEGMENT_SIZE as u64;
        let semaphore = channel.fifo_va + u64::from(channel.entries) * GP_ENTRY_SIZE;
        let destination = 0x0040_0000u64;
        let mut program = Vec::new();
        for (method, value) in [
            (0x000, channel.model.copy_object_class()),
            (0x264, 0),
            (0x408, 0),
            (0x40c, destination as u32 + 16),
            (0x418, 32),
            (0x240, 0),
            (0x244, semaphore as u32 + 4),
            (0x248, 7),
            (0x300, 0x0080_318d),
            (0x05c, semaphore as u32),
            (0x060, 0),
            (0x064, slot),
            (0x068, 0),
            (0x06c, 1),
        ] {
            let header = 0x2001_0000u32 | (method / 4);
            program.extend_from_slice(&header.to_le_bytes());
            program.extend_from_slice(&value.to_le_bytes());
        }
        let mut entry = [0; 8];
        entry[..4].copy_from_slice(&(push_va as u32).to_le_bytes());
        entry[4..].copy_from_slice(&(((program.len() / 4) as u32) << 10).to_le_bytes());
        bar2.write_framebuffer(backing + channel.fifo_va, &entry)
            .unwrap();
        bar2.write_framebuffer(backing + semaphore, &[0xff; 8])
            .unwrap();
        bar2.write_framebuffer(destination, &[0xa5; 64]).unwrap();
        bar2.write_framebuffer(channel.userd + USERD_GP_PUT, &1u32.to_le_bytes())
            .unwrap();

        // A malformed final packet never acknowledges or applies the scrub.
        let last_byte = program.len() - 4;
        program[last_byte] = 0;
        bar2.write_framebuffer(backing + push_va, &program).unwrap();
        assert!(channel.service(&bar2, directory, &dma).is_err());
        let mut region = [0; 64];
        bar2.read_framebuffer(destination, &mut region).unwrap();
        assert_eq!(region, [0xa5; 64]);
        let mut completion = [0; 8];
        bar2.read_framebuffer(backing + semaphore, &mut completion)
            .unwrap();
        assert_eq!(completion, [0xff; 8]);

        program[last_byte] = 1;
        bar2.write_framebuffer(backing + push_va, &program).unwrap();
        channel.service(&bar2, directory, &dma).unwrap();
        bar2.read_framebuffer(destination, &mut region).unwrap();
        assert_eq!(&region[..16], &[0xa5; 16]);
        assert_eq!(&region[16..48], &[0; 32]);
        assert_eq!(&region[48..], &[0xa5; 16]);
        bar2.read_framebuffer(backing + semaphore, &mut completion)
            .unwrap();
        assert_eq!(word(&completion, 0), slot);
        assert_eq!(word(&completion, 4), 7);
        let mut get = [0; 4];
        bar2.read_framebuffer(channel.userd + USERD_GP_GET, &mut get)
            .unwrap();
        assert_eq!(u32::from_le_bytes(get), 1);
    }
}
