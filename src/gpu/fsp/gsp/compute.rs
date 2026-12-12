/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::invalid;

mod sass;

// NVIDIA clcbc0qmd.h and clcdc0qmd.h define the supported 384-byte descriptors.
pub(super) const QMD_BYTES: usize = 384;
const GRID_NULL: u64 = 1;
const GRID_CTA: u64 = 2;
const MAX_CTA_THREADS: u32 = 1024;
const MAX_DEPENDENT_GRIDS: usize = 32;

struct QmdLayout {
    version: u8,
    version_bits: usize,
    grid_control: usize,
    wait_on_latch: usize,
    release_control: usize,
    release_addresses: [usize; 3],
    dependent_control: usize,
    dependent_stride: usize,
    dependent_address: usize,
    sass_version: usize,
    program: (usize, usize, u8),
    grid_dimensions: usize,
    thread_dimensions: usize,
    thread_depth_bits: usize,
    constant_valid: usize,
    constant_address: usize,
}

const QMD_4_1: QmdLayout = QmdLayout {
    version: 0x41,
    version_bits: 576,
    grid_control: 0,
    wait_on_latch: 29,
    release_control: 320,
    release_addresses: [640, 768, 896],
    dependent_control: 368,
    dependent_stride: 5,
    dependent_address: 448,
    sass_version: 536,
    program: (1216, 57, 0),
    grid_dimensions: 1024,
    thread_dimensions: 1152,
    thread_depth_bits: 8,
    constant_valid: 416,
    constant_address: 1536,
};

const QMD_4_0: QmdLayout = QmdLayout {
    version: 0x40,
    thread_depth_bits: 16,
    ..QMD_4_1
};

const QMD_5_0: QmdLayout = QmdLayout {
    version: 0x50,
    version_bits: 464,
    grid_control: 128,
    wait_on_latch: 731,
    release_control: 288,
    release_addresses: [480, 768, 896],
    dependent_control: 336,
    dependent_stride: 8,
    dependent_address: 384,
    sass_version: 448,
    program: (1024, 53, 4),
    grid_dimensions: 1248,
    thread_dimensions: 1088,
    thread_depth_bits: 8,
    constant_valid: 1856,
    constant_address: 1344,
};

struct Memory<'a> {
    bar: &'a Bar2,
    directory: VirtualDirectory,
    dma: &'a DmaMappings,
    sass_version: u8,
    layout: &'static QmdLayout,
}

impl<'a> Memory<'a> {
    fn new(
        bar: &'a Bar2,
        directory: VirtualDirectory,
        dma: &'a DmaMappings,
        model: Model,
    ) -> io::Result<Self> {
        let (major, minor) = model
            .compute_capability()
            .ok_or_else(|| invalid("Unsupported compute model"))?;
        let (layout, sass_version) = match model {
            // Blackwell B's QMD SASS field uses an ISA identifier, and CUDA
            // 580 uses 0xa4 for this model's sm_120 code.
            Model::Gb202 => (&QMD_5_0, 0xa4),
            Model::Gh100 => (&QMD_4_0, major << 4 | minor),
            Model::Gb100 | Model::Gb110 => (&QMD_4_1, major << 4 | minor),
        };
        Ok(Self {
            bar,
            directory,
            dma,
            sass_version,
            layout,
        })
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> io::Result<()> {
        self.bar
            .read_virtual(self.directory, address, bytes, self.dma)
    }

    fn check_write(&self, address: u64, length: usize) -> io::Result<()> {
        self.bar
            .check_virtual_write(self.directory, address, length, self.dma)
    }

    fn write(&self, address: u64, bytes: &[u8]) -> io::Result<()> {
        self.bar
            .write_virtual(self.directory, address, bytes, self.dma)
    }
}

struct Qmd {
    data: [u8; QMD_BYTES],
    layout: &'static QmdLayout,
}

impl Qmd {
    fn read(memory: &Memory, address: u64) -> io::Result<Self> {
        let mut data = [0; QMD_BYTES];
        memory.read(address, &mut data)?;
        Self::decode(data, memory.layout)
    }

    fn decode(data: [u8; QMD_BYTES], layout: &'static QmdLayout) -> io::Result<Self> {
        let qmd = Self { data, layout };
        if qmd.bits(layout.version_bits, 8) != u64::from(layout.version) {
            return Err(invalid("Unsupported QMD version"));
        }
        Ok(qmd)
    }

    fn grid_type(&self) -> u64 {
        self.bits(self.layout.grid_control + 23, 3)
    }

    fn bits(&self, first: usize, width: usize) -> u64 {
        let start = first / 8;
        let shift = first % 8;
        let count = (shift + width).div_ceil(8);
        let mut bytes = [0; 16];
        bytes[..count].copy_from_slice(&self.data[start..start + count]);
        ((u128::from_le_bytes(bytes) >> shift) & ((1u128 << width) - 1)) as u64
    }

    fn releases(&self, memory: &Memory) -> io::Result<[Option<(u64, u64, usize)>; 3]> {
        let mut releases = [None; 3];
        for (index, (slot, start)) in releases
            .iter_mut()
            .zip(self.layout.release_addresses)
            .enumerate()
        {
            let flags = self.bits(self.layout.release_control + index * 16, 16);
            if flags & 1 == 0 {
                continue;
            }
            // Support plain stores with an optional system memory barrier.
            // The VFIO backing store is coherent with subsequent accesses.
            if flags & !0x100f != 0 {
                return Err(invalid("Unsupported QMD semaphore flags"));
            }
            let size = match (flags >> 1) & 3 {
                1 if flags & 0x1000 == 0 => 4,
                2 if flags & 0x1000 != 0 => 8,
                _ => return Err(invalid("Unsupported QMD semaphore size")),
            };
            let address = self.bits(start, 57);
            if !address.is_multiple_of(size as u64) {
                return Err(invalid("Unaligned QMD semaphore"));
            }
            memory.check_write(address, size)?;
            *slot = Some((address, self.bits(start + 64, 64), size));
        }
        Ok(releases)
    }

    fn run_ctas(&self, memory: &Memory) -> io::Result<()> {
        let layout = self.layout;
        let (program_address, program_width, program_shift) = layout.program;
        let program = self.bits(program_address, program_width) << program_shift;
        let blocks = self.bits(layout.grid_dimensions, 32) as u32;
        let threads = self.bits(layout.thread_dimensions, 16) as u32;
        if self.bits(layout.sass_version, 8) != u64::from(memory.sass_version)
            || !program.is_multiple_of(16)
            || self.bits(layout.grid_dimensions + 32, 16) != 1
            || self.bits(layout.grid_dimensions + 64, 16) != 1
            || self.bits(layout.thread_dimensions + 16, 16) != 1
            || self.bits(layout.thread_dimensions + 32, layout.thread_depth_bits) != 1
            || blocks == 0
            || !(1..=MAX_CTA_THREADS).contains(&threads)
        {
            return Err(invalid("Unsupported QMD grid"));
        }

        let address = self.bits(layout.constant_address, 51) << 6;
        let length = (self.bits(layout.constant_address + 51, 13) << 4) as usize;
        if self.bits(layout.constant_valid, 1) == 0 || length == 0 {
            return Err(invalid("QMD has no constant bank zero"));
        }
        let mut constants = vec![0; length];
        memory.read(address, &mut constants)?;
        let writes = sass::run_grid(memory, program, &constants, blocks, threads)?;
        for (address, value) in writes {
            memory.write(address, &value.to_le_bytes())?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaitingGrid {
    address: u64,
    remaining: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ComputeQueue {
    waiting: [Option<WaitingGrid>; MAX_DEPENDENT_GRIDS],
}

impl ComputeQueue {
    pub(super) fn submit(
        &mut self,
        bar: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        address: u64,
        model: Model,
    ) -> io::Result<()> {
        let memory = Memory::new(bar, directory, dma, model)?;
        let mut remaining = MAX_DEPENDENT_GRIDS;
        self.schedule(&memory, address, &mut remaining)
    }

    pub(super) fn upload_inline(
        &mut self,
        bar: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        address: u64,
        data: &[u8],
        model: Model,
    ) -> io::Result<()> {
        let memory = Memory::new(bar, directory, dma, model)?;
        let data = data
            .try_into()
            .map_err(|_| invalid("Incomplete inline QMD"))?;
        let qmd = Qmd::decode(data, memory.layout)?;
        memory.write(address, &qmd.data)?;
        // Inline QMD data schedules the descriptor unless it asks for a
        // separate PCAS submission.
        if qmd.bits(memory.layout.grid_control + 30, 1) == 0 {
            let mut remaining = MAX_DEPENDENT_GRIDS;
            self.schedule_descriptor(&memory, address, qmd, &mut remaining)?;
        }
        Ok(())
    }

    fn schedule(&mut self, memory: &Memory, address: u64, remaining: &mut usize) -> io::Result<()> {
        self.schedule_descriptor(memory, address, Qmd::read(memory, address)?, remaining)
    }

    fn schedule_descriptor(
        &mut self,
        memory: &Memory,
        address: u64,
        qmd: Qmd,
        remaining: &mut usize,
    ) -> io::Result<()> {
        let pending = qmd.bits(qmd.layout.grid_control, 16) as u16;
        if qmd.grid_type() == GRID_NULL && pending != 0 {
            let slot = self
                .waiting
                .iter_mut()
                .find(|slot| slot.is_some_and(|waiting| waiting.address == address));
            if let Some(slot) = slot {
                *slot = Some(WaitingGrid {
                    address,
                    remaining: pending,
                });
            } else {
                let slot = self
                    .waiting
                    .iter_mut()
                    .find(|slot| slot.is_none())
                    .ok_or_else(|| invalid("Too many pending grids"))?;
                *slot = Some(WaitingGrid {
                    address,
                    remaining: pending,
                });
            }
            return Ok(());
        }
        if pending != 0 {
            return Err(invalid("Unsupported compute grid dependencies"));
        }
        self.complete(memory, qmd, remaining)
    }

    fn complete(&mut self, memory: &Memory, qmd: Qmd, remaining: &mut usize) -> io::Result<()> {
        // Bound the total work, including branches or cycles in dependent QMDs.
        if *remaining == 0 || qmd.bits(qmd.layout.wait_on_latch, 1) != 0 {
            return Err(invalid("Unsupported QMD dependency chain"));
        }
        *remaining -= 1;
        let releases = qmd.releases(memory)?;
        let mut dependents = [None; 2];
        for (index, slot) in dependents.iter_mut().enumerate() {
            let flags = qmd.bits(
                qmd.layout.dependent_control + index * qmd.layout.dependent_stride,
                5,
            );
            if flags & 1 == 0 {
                continue;
            }
            let action = (flags >> 1) & 7;
            let address = qmd.bits(qmd.layout.dependent_address + index * 32, 32) << 8;
            if !matches!(action, 1 | 4) || address == 0 {
                return Err(invalid("Unsupported QMD dependent action"));
            }
            if action == 4
                && !self
                    .waiting
                    .iter()
                    .flatten()
                    .any(|waiting| waiting.address == address)
            {
                return Err(invalid("QMD dependency was not scheduled"));
            }
            *slot = Some((action, address));
        }

        match qmd.grid_type() {
            GRID_CTA => qmd.run_ctas(memory)?,
            GRID_NULL => {}
            _ => return Err(invalid("Unsupported QMD grid type")),
        }
        for (address, value, width) in releases.into_iter().flatten() {
            memory.write(address, &value.to_le_bytes()[..width])?;
        }

        for (action, address) in dependents.into_iter().flatten() {
            if action == 1 {
                self.schedule(memory, address, remaining)?;
            } else {
                let slot = self
                    .waiting
                    .iter_mut()
                    .find(|slot| slot.is_some_and(|waiting| waiting.address == address))
                    .ok_or_else(|| invalid("QMD dependency was not scheduled"))?;
                let waiting = slot.as_mut().unwrap();
                waiting.remaining -= 1;
                if waiting.remaining == 0 {
                    *slot = None;
                    self.complete(memory, Qmd::read(memory, address)?, remaining)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};

    use super::super::put_word;
    use super::*;

    #[test]
    fn rejects_an_unmapped_shader_store_before_publishing_data_or_completion() {
        let backing = 0x20_0000;
        let framebuffer = File::from(memfd_create("gpu-qmd", MemfdFlags::CLOEXEC).unwrap());
        framebuffer
            .set_len(crate::pci::NVIDIA_FRAMEBUFFER_SIZE)
            .unwrap();
        let bar = Bar2::new(framebuffer);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &(backing | 1u64).to_le_bytes())
            .unwrap();
        let memory = Memory {
            bar: &bar,
            directory,
            dma: &dma,
            sass_version: 0xa3,
            layout: &QMD_4_1,
        };

        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 0, (GRID_CTA as u32) << 23);
        put_word(&mut qmd, 40, 3); // Release a single word.
        put_word(&mut qmd, 52, 1); // Constant bank zero is valid.
        qmd[67] = memory.sass_version;
        qmd[72] = QMD_4_1.version;
        put_word(&mut qmd, 80, 0x8000);
        put_word(&mut qmd, 88, 7);
        for offset in [128, 132, 136, 148] {
            put_word(&mut qmd, offset, 1);
        }
        put_word(&mut qmd, 144, 0x0001_0001);
        put_word(&mut qmd, 152, 0x5000);
        put_word(&mut qmd, 192, 0x6000 >> 6);
        put_word(&mut qmd, 196, 2 << 19);
        memory.write(0x3000, &qmd).unwrap();

        let mut shader = Vec::new();
        for (low, high) in [
            (0x0000_0000_ff02_7b82u64, 0x0a00u64), // Load the first pointer.
            (0x0000_0200_ff04_7b82, 0x0a00),       // Load the second pointer.
            (0x0000_0400_ff09_7b82, 0x0800),       // Load the word to store.
            (0x0000_0009_0200_7986, 0x0c10_1900),
            (0x0000_0009_0400_7986, 0x0c10_1900),
            (0x794d, 0x0380_0000),
        ] {
            shader.extend_from_slice(&low.to_le_bytes());
            shader.extend_from_slice(&high.to_le_bytes());
        }
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7000u64.to_le_bytes()).unwrap();
        memory.write(0x6008, &0x20_0000u64.to_le_bytes()).unwrap();
        memory.write(0x6010, &92u32.to_le_bytes()).unwrap();
        let mut queue = ComputeQueue::default();

        let read_word = |address| {
            let mut bytes = [0; 4];
            memory.read(address, &mut bytes).unwrap();
            u32::from_le_bytes(bytes)
        };
        assert!(queue
            .submit(&bar, directory, &dma, 0x3000, Model::Gb110)
            .is_err());
        assert_eq!(read_word(0x7000), 0);
        assert_eq!(read_word(0x8000), 0);

        memory.write(0x6008, &0x7004u64.to_le_bytes()).unwrap();
        queue
            .submit(&bar, directory, &dma, 0x3000, Model::Gb110)
            .unwrap();
        assert_eq!(read_word(0x7000), 92);
        assert_eq!(read_word(0x7004), 92);
        assert_eq!(read_word(0x8000), 7);
    }
}
