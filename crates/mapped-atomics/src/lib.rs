/* SPDX-License-Identifier: MIT */

//! Atomic access to shrink-sealed guest and framebuffer files.
//! Keep the pointer required for a 16-byte word inside its mapping guard.

use std::fs::File;
use std::io::{self, ErrorKind};
use std::sync::{atomic::Ordering, Arc};

use portable_atomic::AtomicU128;
use rustix::fs::{fcntl_get_seals, SealFlags};
use rustix::param::page_size;
use vm_memory::{FileOffset, MmapRegion, VolatileMemory};

/// Map a complete, naturally aligned word in a file that cannot shrink.
pub fn map_word(
    file: &Arc<File>,
    offset: u64,
    width: usize,
) -> io::Result<(MmapRegion<()>, usize)> {
    if !matches!(width, 4 | 8 | 16) || !offset.is_multiple_of(width as u64) {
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
    Ok((mapping, within_page))
}

/// Exchange a little-endian word, optionally conditional on its prior value.
/// The returned value is the complete prior word even for a failed comparison.
pub fn exchange128(
    file: &Arc<File>,
    offset: u64,
    compare: Option<u128>,
    value: u128,
) -> io::Result<u128> {
    // A process-local lock cannot synchronize against a different mapping in QEMU.
    if !AtomicU128::is_lock_free() {
        return Err(io::Error::new(
            ErrorKind::Unsupported,
            "Host lacks lock-free 128-bit atomics",
        ));
    }
    let (mapping, within_page) = map_word(file, offset, size_of::<u128>())?;
    let bytes = mapping
        .get_slice(within_page, size_of::<u128>())
        .map_err(io::Error::other)?;
    let guard = bytes.ptr_guard_mut();
    let ptr = guard.as_ptr().cast::<u128>();
    if !ptr.is_aligned() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "Unaligned 128-bit mapping",
        ));
    }
    // SAFETY: map_word creates a writable, shrink-sealed shared mapping covering
    // all 16 aligned bytes. The guard and mapping outlive this single atomic
    // access. No reference escapes or other view accesses this mapping.
    let word = unsafe { AtomicU128::from_ptr(ptr) };
    let prior = match compare {
        Some(expected) => word
            .compare_exchange(
                expected.to_le(),
                value.to_le(),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .unwrap_or_else(|old| old),
        None => word.swap(value.to_le(), Ordering::SeqCst),
    };
    Ok(u128::from_le(prior))
}
