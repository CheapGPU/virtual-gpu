/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use rustix::fs::{fcntl_get_seals, SealFlags};
use rustix::param::page_size;
use vm_memory::{FileOffset, MmapRegion, VolatileMemory};

#[derive(Clone, Copy)]
pub(crate) enum SystemAtomic {
    CompareExchange32 { compare: u32, value: u32 },
    CompareExchange64 { compare: u64, value: u64 },
    Exchange64(u64),
}

impl SystemAtomic {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::CompareExchange32 { .. } => size_of::<u32>(),
            Self::CompareExchange64 { .. } | Self::Exchange64(_) => size_of::<u64>(),
        }
    }

    pub(crate) fn execute_shared(self, bytes: &mut [u8]) -> u64 {
        // CTA shared memory is exclusive to the executing GPU worker.
        let mut word = [0; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        let previous = u64::from_le_bytes(word);
        let replacement = match self {
            Self::CompareExchange32 { compare, value } if previous == u64::from(compare) => {
                u64::from(value)
            }
            Self::CompareExchange64 { compare, value } if previous == compare => value,
            Self::Exchange64(value) => value,
            _ => return previous,
        };
        bytes.copy_from_slice(&replacement.to_le_bytes()[..bytes.len()]);
        previous
    }

    pub(crate) fn execute(self, file: &Arc<File>, offset: u64) -> io::Result<u64> {
        let width = self.width();
        if !offset.is_multiple_of(width as u64) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "Unaligned atomic backing offset",
            ));
        }
        // Check the seal before checking the length so the backing cannot be
        // truncated between validation and the atomic access.
        if !fcntl_get_seals(file.as_ref()).is_ok_and(|seals| seals.contains(SealFlags::SHRINK)) {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "System atomics require shrink-sealed backing memory",
            ));
        }
        let file_length = file.metadata()?.len();
        if !offset
            .checked_add(width as u64)
            .is_some_and(|end| end <= file_length)
        {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "Atomic access exceeds its backing file",
            ));
        }

        let page_size = page_size() as u64;
        let within_page = (offset % page_size) as usize;
        let length = within_page + width;
        // The shared mapping lets the guest CPU and other device workers
        // participate in the same atomic operation on this physical word.
        let file_offset = FileOffset::from_arc(Arc::clone(file), offset - within_page as u64);
        let mapping = MmapRegion::<()>::from_file(file_offset, length).map_err(io::Error::other)?;
        let previous = match self {
            Self::CompareExchange32 { compare, value } => {
                let word = mapping
                    .get_atomic_ref::<AtomicU32>(within_page)
                    .map_err(io::Error::other)?;
                let result = word.compare_exchange(
                    compare.to_le(),
                    value.to_le(),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
                u64::from(u32::from_le(result.unwrap_or_else(|previous| previous)))
            }
            Self::CompareExchange64 { compare, value } => {
                let word = mapping
                    .get_atomic_ref::<AtomicU64>(within_page)
                    .map_err(io::Error::other)?;
                let result = word.compare_exchange(
                    compare.to_le(),
                    value.to_le(),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
                u64::from_le(result.unwrap_or_else(|previous| previous))
            }
            Self::Exchange64(value) => {
                let word = mapping
                    .get_atomic_ref::<AtomicU64>(within_page)
                    .map_err(io::Error::other)?;
                u64::from_le(word.swap(value.to_le(), Ordering::SeqCst))
            }
        };
        Ok(previous)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use rustix::fs::{fcntl_add_seals, memfd_create, MemfdFlags};

    use super::*;

    #[test]
    fn system_atomics_compete_with_a_separate_mapping() {
        const COUNT: u64 = 128;
        let file = Arc::new(File::from(
            memfd_create(
                "atomic-peers",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        ));
        let page = page_size() as u64;
        file.set_len(2 * page).unwrap();
        fcntl_add_seals(file.as_ref(), SealFlags::SHRINK).unwrap();
        let mapping =
            MmapRegion::<()>::from_file(FileOffset::from_arc(Arc::clone(&file), page), 8).unwrap();
        let cpu = mapping.get_atomic_ref::<AtomicU64>(0).unwrap();
        let start = Barrier::new(2);
        let previous = thread::scope(|scope| {
            let writer = scope.spawn(|| {
                start.wait();
                for _ in 0..COUNT {
                    cpu.fetch_add(1, Ordering::SeqCst);
                }
            });
            start.wait();
            let mut expected = 0;
            for _ in 0..COUNT {
                loop {
                    let value = expected + 1;
                    let old = SystemAtomic::CompareExchange64 {
                        compare: expected,
                        value,
                    }
                    .execute(&file, page)
                    .unwrap();
                    if old == expected {
                        expected = value;
                        break;
                    }
                    expected = old;
                }
            }
            writer.join().unwrap();
            SystemAtomic::Exchange64(u64::MAX)
                .execute(&file, page)
                .unwrap()
        });
        assert_eq!(previous, 2 * COUNT);
        assert_eq!(cpu.load(Ordering::SeqCst), u64::MAX);

        cpu.store(0, Ordering::SeqCst);
        let (cpu_previous, gpu_previous) = thread::scope(|scope| {
            let writer = scope.spawn(|| {
                start.wait();
                cpu.swap(1, Ordering::SeqCst)
            });
            start.wait();
            let previous = SystemAtomic::Exchange64(2).execute(&file, page).unwrap();
            (writer.join().unwrap(), previous)
        });
        let mut results = [cpu_previous, gpu_previous, cpu.load(Ordering::SeqCst)];
        results.sort_unstable();
        assert_eq!(results, [0, 1, 2]);
    }
}
