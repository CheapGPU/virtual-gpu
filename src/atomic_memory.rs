/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use rustc_apfloat::{
    ieee::{Double, Single},
    Float, Round,
};
use vm_memory::VolatileMemory;

#[derive(Clone, Copy)]
pub(crate) enum AtomicOperation {
    Add32(u32),
    Increment32(u32),
    Add64(u64),
    AddFloat32(u32),
    AddFloat64(u64),
    And32(u32),
    And64(u64),
    Or32(u32),
    Or64(u64),
    Xor32(u32),
    Xor64(u64),
    Extremum32 {
        value: u32,
        signed: bool,
        minimum: bool,
    },
    Extremum64 {
        value: u64,
        signed: bool,
        minimum: bool,
    },
    CompareExchange32 {
        compare: u32,
        value: u32,
    },
    CompareExchange64 {
        compare: u64,
        value: u64,
    },
    Exchange32(u32),
    Exchange64(u64),
    Exchange128 {
        compare: Option<u128>,
        value: u128,
    },
}

impl AtomicOperation {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::Add32(_)
            | Self::Increment32(_)
            | Self::AddFloat32(_)
            | Self::And32(_)
            | Self::Or32(_)
            | Self::Xor32(_)
            | Self::Extremum32 { .. }
            | Self::CompareExchange32 { .. }
            | Self::Exchange32(_) => size_of::<u32>(),
            Self::Add64(_)
            | Self::AddFloat64(_)
            | Self::And64(_)
            | Self::Or64(_)
            | Self::Xor64(_)
            | Self::Extremum64 { .. }
            | Self::CompareExchange64 { .. }
            | Self::Exchange64(_) => size_of::<u64>(),
            Self::Exchange128 { .. } => size_of::<u128>(),
        }
    }

    fn update(self, previous: u64) -> u64 {
        match self {
            Self::Add32(value) => u64::from((previous as u32).wrapping_add(value)),
            Self::Increment32(limit) => u64::from(if previous as u32 >= limit {
                0
            } else {
                previous as u32 + 1
            }),
            Self::Add64(value) => previous.wrapping_add(value),
            Self::And32(value) => u64::from(previous as u32 & value),
            Self::And64(value) => previous & value,
            Self::Or32(value) => u64::from(previous as u32 | value),
            Self::Or64(value) => previous | value,
            Self::Xor32(value) => u64::from(previous as u32 ^ value),
            Self::Xor64(value) => previous ^ value,
            Self::Extremum32 {
                value,
                signed,
                minimum,
            } => extremum(previous, u64::from(value), u64::from(signed) << 31, minimum),
            Self::Extremum64 {
                value,
                signed,
                minimum,
            } => extremum(previous, value, u64::from(signed) << 63, minimum),
            Self::AddFloat32(value) => {
                let flush = |bits: u32| {
                    if bits & 0x7fff_ffff < 0x0080_0000 {
                        bits & 0x8000_0000
                    } else {
                        bits
                    }
                };
                let left = Single::from_bits(u128::from(flush(previous as u32)));
                let right = Single::from_bits(u128::from(flush(value)));
                let sum = left.add_r(right, Round::NearestTiesToEven).value;
                u64::from(flush(sum.to_bits() as u32))
            }
            Self::AddFloat64(value) => {
                let left = Double::from_bits(u128::from(previous));
                let right = Double::from_bits(u128::from(value));
                left.add_r(right, Round::NearestTiesToEven).value.to_bits() as u64
            }
            _ => unreachable!("only unconditional updates use this memory operation"),
        }
    }

    pub(crate) fn replacement(self, previous: u128) -> Option<u128> {
        if let Self::Exchange128 { compare, value } = self {
            return compare
                .is_none_or(|expected| expected == previous)
                .then_some(value);
        }
        let previous = previous as u64;
        let replacement = match self {
            Self::Add32(_)
            | Self::Increment32(_)
            | Self::Add64(_)
            | Self::AddFloat32(_)
            | Self::AddFloat64(_)
            | Self::And32(_)
            | Self::And64(_)
            | Self::Or32(_)
            | Self::Or64(_)
            | Self::Xor32(_)
            | Self::Xor64(_)
            | Self::Extremum32 { .. }
            | Self::Extremum64 { .. } => self.update(previous),
            Self::CompareExchange32 { compare, value } if previous == u64::from(compare) => {
                u64::from(value)
            }
            Self::CompareExchange64 { compare, value } if previous == compare => value,
            Self::Exchange32(value) => u64::from(value),
            Self::Exchange64(value) => value,
            _ => return None,
        };
        Some(u128::from(replacement))
    }

    pub(crate) fn execute_shared(self, bytes: &mut [u8]) -> u128 {
        // CTA shared memory is exclusive to the executing GPU worker.
        let mut word = [0; 16];
        word[..bytes.len()].copy_from_slice(bytes);
        let previous = u128::from_le_bytes(word);
        if let Some(replacement) = self.replacement(previous) {
            bytes.copy_from_slice(&replacement.to_le_bytes()[..bytes.len()]);
        }
        previous
    }

    pub(crate) fn execute(self, file: &Arc<File>, offset: u64) -> io::Result<u128> {
        if let Self::Exchange128 { compare, value } = self {
            return mapped_atomics::exchange128(file, offset, compare, value);
        }
        let (mapping, within_page) = mapped_atomics::map_word(file, offset, self.width())?;
        let previous = match self {
            Self::Add32(_)
            | Self::Increment32(_)
            | Self::AddFloat32(_)
            | Self::And32(_)
            | Self::Or32(_)
            | Self::Xor32(_)
            | Self::Extremum32 { .. } => {
                let word = mapping
                    .get_atomic_ref::<AtomicU32>(within_page)
                    .map_err(io::Error::other)?;
                let mut raw = word.load(Ordering::SeqCst);
                loop {
                    let previous = u32::from_le(raw);
                    let next = (self.update(u64::from(previous)) as u32).to_le();
                    match word.compare_exchange_weak(raw, next, Ordering::SeqCst, Ordering::SeqCst)
                    {
                        Ok(_) => break u64::from(previous),
                        Err(current) => raw = current,
                    }
                }
            }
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
            Self::Exchange32(value) => {
                let word = mapping
                    .get_atomic_ref::<AtomicU32>(within_page)
                    .map_err(io::Error::other)?;
                u64::from(u32::from_le(word.swap(value.to_le(), Ordering::SeqCst)))
            }
            Self::Add64(_)
            | Self::AddFloat64(_)
            | Self::And64(_)
            | Self::Or64(_)
            | Self::Xor64(_)
            | Self::Extremum64 { .. } => {
                let word = mapping
                    .get_atomic_ref::<AtomicU64>(within_page)
                    .map_err(io::Error::other)?;
                let mut raw = word.load(Ordering::SeqCst);
                loop {
                    let previous = u64::from_le(raw);
                    let next = self.update(previous).to_le();
                    match word.compare_exchange_weak(raw, next, Ordering::SeqCst, Ordering::SeqCst)
                    {
                        Ok(_) => break previous,
                        Err(current) => raw = current,
                    }
                }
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
            Self::Exchange128 { .. } => unreachable!(),
        };
        Ok(u128::from(previous))
    }
}

fn extremum(previous: u64, value: u64, sign: u64, minimum: bool) -> u64 {
    // Flipping the sign bit maps signed order to unsigned order.
    if ((previous ^ sign) < (value ^ sign)) == minimum {
        previous
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use rustix::fs::{fcntl_add_seals, memfd_create, MemfdFlags, SealFlags};
    use rustix::param::page_size;
    use vm_memory::{FileOffset, MmapRegion};

    use super::*;

    #[test]
    fn system_wide_exchanges_return_each_complete_word_once_across_mappings() {
        let file = Arc::new(File::from(
            memfd_create(
                "wide-peers",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        ));
        let offset = page_size() as u64 + 16;
        file.set_len(offset + 16).unwrap();
        let pattern = |id: u64| (u128::from(id) << 64) | u128::from(!id);
        let exchange = |id| AtomicOperation::Exchange128 {
            compare: None,
            value: pattern(id),
        };
        assert_eq!(
            exchange(0).execute(&file, offset).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        fcntl_add_seals(file.as_ref(), SealFlags::SHRINK).unwrap();
        for (at, reason) in [
            (offset - 8, io::ErrorKind::InvalidInput),
            (offset + 16, io::ErrorKind::UnexpectedEof),
        ] {
            assert_eq!(exchange(1).execute(&file, at).unwrap_err().kind(), reason);
        }
        assert_eq!(exchange(0).execute(&file, offset).unwrap(), 0);
        let start = Barrier::new(2);
        let swap = |first| {
            start.wait();
            (first..=128)
                .step_by(2)
                .map(|id| exchange(id).execute(&file, offset).unwrap())
                .collect::<Vec<_>>()
        };
        let mut observed = thread::scope(|scope| {
            let odds = scope.spawn(|| swap(1));
            let mut words = swap(2);
            words.extend(odds.join().unwrap());
            words
        });
        observed.push(exchange(129).execute(&file, offset).unwrap());
        observed.sort_unstable();
        assert_eq!(observed, (0..=128).map(pattern).collect::<Vec<_>>());
    }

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
                    let old = AtomicOperation::CompareExchange64 {
                        compare: expected,
                        value,
                    }
                    .execute(&file, page)
                    .unwrap();
                    if old == u128::from(expected) {
                        expected = value;
                        break;
                    }
                    expected = old as u64;
                }
            }
            writer.join().unwrap();
            AtomicOperation::Exchange64(u64::MAX)
                .execute(&file, page)
                .unwrap()
        });
        assert_eq!(previous, u128::from(2 * COUNT));
        assert_eq!(cpu.load(Ordering::SeqCst), u64::MAX);

        cpu.store(0, Ordering::SeqCst);
        let (cpu_previous, gpu_previous) = thread::scope(|scope| {
            let writer = scope.spawn(|| {
                start.wait();
                cpu.swap(1, Ordering::SeqCst)
            });
            start.wait();
            let previous = AtomicOperation::Exchange64(2).execute(&file, page).unwrap();
            (writer.join().unwrap(), previous)
        });
        let mut results = [
            cpu_previous,
            gpu_previous as u64,
            cpu.load(Ordering::SeqCst),
        ];
        results.sort_unstable();
        assert_eq!(results, [0, 1, 2]);

        let word32 = mapping.get_atomic_ref::<AtomicU32>(4).unwrap();
        let (cpu_previous, gpu_previous) = thread::scope(|scope| {
            let writer = scope.spawn(|| {
                start.wait();
                word32.swap(1, Ordering::SeqCst)
            });
            start.wait();
            let previous = AtomicOperation::Exchange32(2)
                .execute(&file, page + 4)
                .unwrap();
            (writer.join().unwrap(), previous as u32)
        });
        let mut results = [cpu_previous, gpu_previous, word32.load(Ordering::SeqCst)];
        results.sort_unstable();
        assert_eq!(results, [0, 1, 2]);

        for (old, next) in [(6u32, 7u32), (7, 0), (8, 0), (u32::MAX, 0)] {
            word32.store(old.to_le(), Ordering::SeqCst);
            assert_eq!(
                AtomicOperation::Increment32(7)
                    .execute(&file, page + 4)
                    .unwrap(),
                u128::from(old)
            );
            assert_eq!(u32::from_le(word32.load(Ordering::SeqCst)), next);

            let mut shared = old.to_le_bytes();
            assert_eq!(
                AtomicOperation::Increment32(7).execute_shared(&mut shared),
                u128::from(old)
            );
            assert_eq!(u32::from_le_bytes(shared), next);
        }

        cpu.store(u64::MAX.to_le(), Ordering::SeqCst);
        assert_eq!(
            AtomicOperation::Add64(1).execute(&file, page).unwrap(),
            u128::from(u64::MAX)
        );
        assert_eq!(cpu.load(Ordering::SeqCst), 0);

        cpu.store(1.5_f64.to_bits().to_le(), Ordering::SeqCst);
        assert_eq!(
            AtomicOperation::AddFloat64(0.5_f64.to_bits())
                .execute(&file, page)
                .unwrap(),
            u128::from(1.5_f64.to_bits())
        );
        assert_eq!(u64::from_le(cpu.load(Ordering::SeqCst)), 2.0_f64.to_bits());

        let cpu32 = mapping.get_atomic_ref::<AtomicU32>(0).unwrap();
        let subnormal = 1u32;
        cpu32.store(subnormal.to_le(), Ordering::SeqCst);
        assert_eq!(
            AtomicOperation::AddFloat32(subnormal)
                .execute(&file, page)
                .unwrap(),
            u128::from(subnormal)
        );
        assert_eq!(cpu32.load(Ordering::SeqCst), 0);
    }
}
