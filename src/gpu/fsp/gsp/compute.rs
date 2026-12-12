/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::invalid;

mod sass;

// NVIDIA clcbc0qmd.h and clcdc0qmd.h describe the Hopper 4.0 and Blackwell
// 4.1 descriptors. Both occupy 384 bytes and share the execution fields.
pub(super) const QMD_BYTES: usize = 384;
const QMD_VERSION_4_0: u8 = 0x40;
const QMD_VERSION_4_1: u8 = 0x41;
const GRID_NULL: u64 = 1;
const GRID_CTA: u64 = 2;
const MAX_CTA_THREADS: u32 = 1024;
const MAX_DEPENDENT_GRIDS: usize = 32;

struct Memory<'a> {
    bar: &'a Bar2,
    directory: VirtualDirectory,
    dma: &'a DmaMappings,
    sass_version: u8,
    qmd_version: u8,
}

impl Memory<'_> {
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

struct Qmd([u8; QMD_BYTES]);

impl Qmd {
    fn read(memory: &Memory, address: u64) -> io::Result<Self> {
        let mut data = Self([0; QMD_BYTES]);
        memory.read(address, &mut data.0)?;
        if data.bits(576, 8) != u64::from(memory.qmd_version) {
            return Err(invalid("Unsupported QMD version"));
        }
        Ok(data)
    }

    fn bits(&self, first: usize, width: usize) -> u64 {
        let start = first / 8;
        let shift = first % 8;
        let count = (shift + width).div_ceil(8);
        let mut bytes = [0; 16];
        bytes[..count].copy_from_slice(&self.0[start..start + count]);
        ((u128::from_le_bytes(bytes) >> shift) & ((1u128 << width) - 1)) as u64
    }

    fn releases(&self, memory: &Memory) -> io::Result<[Option<(u64, u64, usize)>; 3]> {
        let mut releases = [None; 3];
        for (index, (slot, start)) in releases.iter_mut().zip([640, 768, 896]).enumerate() {
            let flags = self.bits(320 + index * 16, 16);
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
        let program = self.bits(1216, 57);
        let blocks = self.bits(1024, 32) as u32;
        let threads = self.bits(1152, 16) as u32;
        let thread_depth_bits = if memory.qmd_version == QMD_VERSION_4_0 {
            16
        } else {
            8
        };
        if self.bits(536, 8) != u64::from(memory.sass_version)
            || !program.is_multiple_of(16)
            || self.bits(1056, 16) != 1
            || self.bits(1088, 16) != 1
            || self.bits(1168, 16) != 1
            || self.bits(1184, thread_depth_bits) != 1
            || blocks == 0
            || !(1..=MAX_CTA_THREADS).contains(&threads)
        {
            return Err(invalid("Unsupported QMD grid"));
        }

        let address = self.bits(1536, 51) << 6;
        let length = (self.bits(1587, 13) << 4) as usize;
        if self.bits(416, 1) == 0 || length == 0 {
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
        let (major, minor) = model
            .compute_capability()
            .ok_or_else(|| invalid("Unsupported compute model"))?;
        let memory = Memory {
            bar,
            directory,
            dma,
            sass_version: major << 4 | minor,
            qmd_version: if model == Model::Gh100 {
                QMD_VERSION_4_0
            } else {
                QMD_VERSION_4_1
            },
        };
        let mut remaining = MAX_DEPENDENT_GRIDS;
        self.schedule(&memory, address, &mut remaining)
    }

    fn schedule(&mut self, memory: &Memory, address: u64, remaining: &mut usize) -> io::Result<()> {
        let qmd = Qmd::read(memory, address)?;
        let pending = qmd.bits(0, 16) as u16;
        if qmd.bits(23, 3) == GRID_NULL && pending != 0 {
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
        if *remaining == 0 || qmd.bits(29, 1) != 0 {
            return Err(invalid("Unsupported QMD dependency chain"));
        }
        *remaining -= 1;
        let releases = qmd.releases(memory)?;
        let mut dependents = [None; 2];
        for (index, slot) in dependents.iter_mut().enumerate() {
            let flags = qmd.bits(368 + index * 5, 5);
            if flags & 1 == 0 {
                continue;
            }
            let action = (flags >> 1) & 7;
            let address = qmd.bits(448 + index * 32, 32) << 8;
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

        match qmd.bits(23, 3) {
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
            qmd_version: QMD_VERSION_4_1,
        };

        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 0, (GRID_CTA as u32) << 23);
        put_word(&mut qmd, 40, 3); // Release a single word.
        put_word(&mut qmd, 52, 1); // Constant bank zero is valid.
        qmd[67] = memory.sass_version;
        qmd[72] = QMD_VERSION_4_1;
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
