/* SPDX-License-Identifier: MIT */

use crate::dma::DmaMappings;
use crate::gpu::bar2::VirtualDirectory;
use crate::gpu::Model;

use super::{
    double_word, word, GMMU_V3_VA_SIZE, NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_ARGUMENT, PAGE,
};

pub(super) const PARAMS_SIZE: usize = 184;
const LEVELS_OFFSET: usize = 40;
const LEVEL_SIZE: usize = 24;
const MAX_LEVELS: usize = 6;
const PD0_COVERAGE: u64 = 1 << 21;
const SERVER_VA_SIZE: u64 = 1 << 29;

// GMMU_APERTURE values in the SDK's descriptors differ from encoded PTE bits.
const VIDEO: u32 = 1;
const SYSTEM_NONCOHERENT: u32 = 3;
const SYSTEM_COHERENT: u32 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Level {
    address: u64,
    size: u64,
    aperture: u32,
    shift: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct GlobalDirectory {
    start: u64,
    levels: [Option<Level>; MAX_LEVELS],
}

impl GlobalDirectory {
    pub(super) fn root(self) -> Option<VirtualDirectory> {
        self.levels
            .into_iter()
            .flatten()
            .find(|level| level.shift == 56)
            .map(|root| VirtualDirectory::new(root.address, root.aperture != VIDEO, root.shift))
    }

    pub(super) fn from_params(params: &[u8], dma: &DmaMappings, model: Model) -> Result<Self, u32> {
        let start = double_word(params, 16);
        let limit = double_word(params, 24);
        let count = word(params, 32) as usize;
        if word(params, 0) != 0
            || word(params, 4) != 0
            || double_word(params, 8) != PD0_COVERAGE
            || !start.is_multiple_of(PD0_COVERAGE)
            || start.checked_add(SERVER_VA_SIZE - 1) != Some(limit)
            || limit >= GMMU_V3_VA_SIZE
            || !(1..=MAX_LEVELS).contains(&count)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }

        let mut levels = [None; MAX_LEVELS];
        let mut seen = 0u64;
        for (level, descriptor) in levels
            .iter_mut()
            .zip(params[LEVELS_OFFSET..].chunks_exact(LEVEL_SIZE))
            .take(count)
        {
            let address = double_word(descriptor, 0);
            let size = double_word(descriptor, 8);
            let aperture = word(descriptor, 16);
            let shift = descriptor[20];
            if !matches!(shift, 21 | 29 | 38 | 47 | 56)
                || seen & (1u64 << shift) != 0
                || size == 0
                || size > PAGE as u64
                || !size.is_multiple_of(8)
                || !address.is_multiple_of(PAGE as u64)
            {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            match aperture {
                VIDEO
                    if address
                        .checked_add(size)
                        .is_some_and(|end| end <= model.framebuffer_bytes()) => {}
                SYSTEM_NONCOHERENT | SYSTEM_COHERENT
                    if dma.check_read(address, size as usize).is_ok() => {}
                VIDEO | SYSTEM_NONCOHERENT | SYSTEM_COHERENT => {
                    return Err(NV_ERR_INVALID_ADDRESS);
                }
                _ => return Err(NV_ERR_INVALID_ARGUMENT),
            }
            seen |= 1u64 << shift;
            *level = Some(Level {
                address,
                size,
                aperture,
                shift,
            });
        }
        Ok(Self { start, levels })
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;
    use crate::gpu::fsp::gsp::put_word;

    #[test]
    fn binds_only_backed_global_directory_levels() {
        let backing = File::from(memfd_create("global-va-test", MemfdFlags::CLOEXEC).unwrap());
        backing.set_len(PAGE as u64).unwrap();
        let address = 0x10_0000u64;
        let mut dma = DmaMappings::default();
        dma.map(DmaMapFlags::READ, 0, address, PAGE as u64, Some(backing))
            .unwrap();

        let mut params = [0; PARAMS_SIZE];
        params[8..16].copy_from_slice(&(1u64 << 21).to_le_bytes());
        params[24..32].copy_from_slice(&((1u64 << 29) - 1).to_le_bytes());
        put_word(&mut params, 32, 2);
        params[40..48].copy_from_slice(&address.to_le_bytes());
        params[48..56].copy_from_slice(&4096u64.to_le_bytes());
        put_word(&mut params, 56, 4);
        params[60] = 21;
        params[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
        params[72..80].copy_from_slice(&16u64.to_le_bytes());
        put_word(&mut params, 80, 1);
        params[84] = 29;

        let directory = GlobalDirectory::from_params(&params, &dma, Model::RTX_5090).unwrap();
        assert_eq!(directory.levels[0].unwrap().address, address);
        assert_eq!(directory.levels[1].unwrap().aperture, VIDEO);

        params[84] = 21;
        assert_eq!(
            GlobalDirectory::from_params(&params, &dma, Model::RTX_5090).err(),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
        params[84] = 29;
        params[40..48].copy_from_slice(&(address + PAGE as u64).to_le_bytes());
        assert_eq!(
            GlobalDirectory::from_params(&params, &dma, Model::RTX_5090).err(),
            Some(NV_ERR_INVALID_ADDRESS)
        );
    }
}
