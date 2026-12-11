/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};

use super::{
    double_word, word, GMMU_V3_VA_SIZE, NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_ARGUMENT,
    NV_ERR_NOT_SUPPORTED, PAGE,
};

pub(super) const CLASS: u32 = 0xca6f;
pub(super) const PARAMS_SIZE: usize = 368;
pub(super) const COPY_OBJECT_CLASS: u32 = 0xcab5;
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
    get: u32,
}

impl CopyChannel {
    pub(super) fn from_params(handle: u32, params: &[u8], dma: &DmaMappings) -> Result<Self, u32> {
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
            get: 0,
        })
    }

    pub(super) fn token(self) -> u32 {
        // GB202 dev_vm.h encodes the ESCHED doorbell bit, runlist and channel.
        (1 << 30) | (RUNLIST_ID << 16) | self.id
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
            let mut entry = [0; 8];
            let address = self.fifo_va + u64::from(self.get) * GP_ENTRY_SIZE;
            bar2.read_virtual(directory, address, &mut entry, dma)?;
            let lo = word(&entry, 0);
            let hi = word(&entry, 4);
            let bytes = (((hi >> 10) & 0x1f_ffff) as usize) * 4;
            let address = (u64::from(hi & 0xff) << 32) | u64::from(lo);
            let expected = pushbuffer + u64::from(self.get) * FAST_SCRUB_SEGMENT_SIZE as u64;
            if hi & (1 << 9) != 0
                || address != expected
                || !(4..=FAST_SCRUB_SEGMENT_SIZE).contains(&bytes)
            {
                return Err(invalid("Invalid scrub pushbuffer entry"));
            }
            let mut segment = [0; FAST_SCRUB_SEGMENT_SIZE];
            bar2.read_virtual(directory, address, &mut segment[..bytes], dma)?;
            let scrub = Scrub::decode(&segment[..bytes], host_semaphore, self.get)?;
            scrub.execute(bar2, directory, dma)?;
            let next = (self.get + 1) & (self.entries - 1);
            bar2.write_framebuffer(self.userd + USERD_GP_GET, &next.to_le_bytes())?;
            self.get = next;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Scrub {
    start: u64,
    size: u64,
    host_semaphore: u64,
    index: u32,
    payload: Option<u32>,
}

impl Scrub {
    fn decode(segment: &[u8], semaphore: u64, index: u32) -> io::Result<Self> {
        let mut start = 0u64;
        let mut destination_present = false;
        let mut size = 0;
        let mut finish_semaphore = 0u64;
        let mut payload = None;
        let mut host_address = 0u64;
        let mut host_index = None;
        let mut object = false;
        let mut launch = false;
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
                if launch && !matches!(method, 0x05c | 0x060 | 0x064 | 0x068 | 0x06c) {
                    return Err(invalid("Scrub methods must precede the launch"));
                }
                match method {
                    0x000 if value & 0xffff == COPY_OBJECT_CLASS => object = true,
                    0x264 | 0x6fc | 0x700 | 0x704 if value == 0 => {}
                    0x708 if matches!(value, 4 | 5) => {}
                    0x408 => start = (start & u64::from(u32::MAX)) | (u64::from(value) << 32),
                    0x40c => {
                        start = (start & !u64::from(u32::MAX)) | u64::from(value);
                        destination_present = true;
                    }
                    0x418 => size = u64::from(value),
                    0x240 => finish_semaphore = u64::from(value) << 32,
                    0x244 => finish_semaphore |= u64::from(value),
                    0x248 => payload = Some(value),
                    0x300 if object && destination_present && !release => {
                        // Fast physical clear in local framebuffer. The stock
                        // driver can request a one-word completion semaphore.
                        const REQUIRED: u32 = (1 << 23) | (3 << 12) | (3 << 7);
                        const SUPPORTED: u32 = REQUIRED | (1 << 26) | 0xf;
                        if value & REQUIRED != REQUIRED
                            || value & !SUPPORTED != 0
                            || !matches!(value & 3, 1 | 2)
                            || (value & 8 != 0
                                && (finish_semaphore != semaphore + 4 || payload.is_none()))
                        {
                            return Err(invalid("Unsupported framebuffer scrub launch"));
                        }
                        if value & 8 == 0 {
                            payload = None;
                        }
                        launch = true;
                    }
                    0x05c => host_address = u64::from(value),
                    0x060 => host_address |= u64::from(value) << 32,
                    0x064 => host_index = Some(value),
                    0x068 if value == 0 => {}
                    0x06c if value == 1 && launch && !release => {
                        if host_address != semaphore
                            || host_index != Some(index)
                            || cursor != segment.len()
                        {
                            return Err(invalid("Invalid host semaphore release"));
                        }
                        release = true;
                    }
                    _ => return Err(invalid("Unsupported scrub method")),
                }
                method += 4;
            }
        }
        if !launch || !release {
            return Err(invalid("Scrub command has no launch or completion"));
        }
        Bar2::check_clear_range(start, size)?;
        Ok(Self {
            start,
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
        bar2.clear_framebuffer(self.start, self.size)?;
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

    use super::*;

    #[test]
    fn clears_only_the_requested_bytes_before_reporting_completion() {
        let file = File::from(memfd_create("scrub-framebuffer", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(crate::gpu::pci::GB202_BAR1_SIZE).unwrap();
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
            get: 0,
        };

        let push_va = channel.fifo_va - u64::from(channel.entries) * FAST_SCRUB_SEGMENT_SIZE as u64;
        let semaphore = channel.fifo_va + u64::from(channel.entries) * GP_ENTRY_SIZE;
        let destination = 0x0040_0000u64;
        let mut program = Vec::new();
        for (method, value) in [
            (0x000, COPY_OBJECT_CLASS),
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
            (0x064, 0),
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
        assert_eq!(word(&completion, 0), 0);
        assert_eq!(word(&completion, 4), 7);
        let mut get = [0; 4];
        bar2.read_framebuffer(channel.userd + USERD_GP_GET, &mut get)
            .unwrap();
        assert_eq!(u32::from_le_bytes(get), 1);
    }
}
