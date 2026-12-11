/* SPDX-License-Identifier: MIT */

use std::io;

use sha2::{Digest, Sha384};

use crate::dma::DmaMappings;

// Packed NVDM_PAYLOAD_COT from NVIDIA 580.196.07's kern_fsp_cot_payload.h.
const COT_VERSION: u16 = 2;
const COT_SIZE: usize = 860;
const FMC_ADDRESS_WORD: usize = 4 / size_of::<u32>();
const FMC_DIGEST_WORD: usize = 36 / size_of::<u32>();
const GSP_ADDRESS_WORD: usize = 852 / size_of::<u32>();
// Native x86-64 GSP_FMC_BOOT_PARAMS from NVIDIA's gspifpub.h.
const GSP_ARGUMENTS_SIZE: usize = 88;

struct FmcImage {
    digest: [u8; 48],
    size: usize,
}

// COT carries the image's digest and address. The GB202 debug- and
// production-signed GSP-RM FMC bindata archives supply these image sizes.
const GB202_FMC_IMAGES: [FmcImage; 2] = [
    FmcImage {
        digest: [
            0x65, 0xde, 0xa2, 0x91, 0x8c, 0xff, 0x68, 0x6b, 0x45, 0x5b, 0xf7, 0x6f, 0x25, 0xc5,
            0x0c, 0x7b, 0xf6, 0xa6, 0xfc, 0xed, 0xc3, 0xb0, 0x2c, 0x26, 0x15, 0xd0, 0x44, 0x25,
            0x25, 0x21, 0x70, 0x69, 0x3a, 0xd2, 0x4b, 0xc5, 0xf4, 0xe6, 0xfe, 0x2f, 0x90, 0x99,
            0x17, 0x4a, 0xc1, 0x55, 0x57, 0xe7,
        ],
        size: 215_624,
    },
    FmcImage {
        digest: [
            0x40, 0x2f, 0x27, 0xdb, 0x8c, 0xe1, 0x6c, 0x43, 0x49, 0xb5, 0xef, 0xdc, 0x49, 0x22,
            0x6b, 0xce, 0xc1, 0xce, 0xaa, 0x89, 0x89, 0x10, 0xd9, 0x8d, 0x9d, 0x2d, 0x7b, 0x90,
            0x9a, 0x08, 0x19, 0x27, 0x40, 0xe0, 0x13, 0x5e, 0x5d, 0x52, 0xdb, 0xf3, 0x70, 0xf9,
            0x53, 0x39, 0xf2, 0x03, 0x91, 0xff,
        ],
        size: 215_624,
    },
];

struct CotRequest {
    fmc_address: u64,
    fmc_digest: [u8; 48],
    gsp_address: u64,
}

pub(super) struct BootInputs {
    pub fmc: Vec<u8>,
    pub gsp_arguments: [u8; GSP_ARGUMENTS_SIZE],
}

impl BootInputs {
    pub(super) fn read(payload: &[u32], dma: &DmaMappings) -> io::Result<Self> {
        CotRequest::decode(payload)?.read_inputs(dma, &GB202_FMC_IMAGES)
    }
}

impl CotRequest {
    fn decode(payload: &[u32]) -> io::Result<Self> {
        if size_of_val(payload) != COT_SIZE || (payload[0] >> 16) as usize != COT_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid COT payload size",
            ));
        }
        if payload[0] as u16 != COT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Unsupported COT payload version",
            ));
        }

        let dma_address = |word| u64::from(payload[word]) | (u64::from(payload[word + 1]) << 32);
        let fmc_address = dma_address(FMC_ADDRESS_WORD);
        let gsp_address = dma_address(GSP_ADDRESS_WORD);
        if fmc_address == u64::MAX || gsp_address == u64::MAX {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "COT lacks boot input addresses",
            ));
        }

        let mut fmc_digest = [0; 48];
        for (word, bytes) in payload[FMC_DIGEST_WORD..]
            .iter()
            .zip(fmc_digest.chunks_exact_mut(4))
        {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        Ok(Self {
            fmc_address,
            fmc_digest,
            gsp_address,
        })
    }

    fn read_inputs(&self, dma: &DmaMappings, images: &[FmcImage]) -> io::Result<BootInputs> {
        let image = images
            .iter()
            .find(|image| image.digest == self.fmc_digest)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Unrecognized GB202 FMC image digest",
                )
            })?;
        let mut fmc = vec![0; image.size];
        dma.read_exact(self.fmc_address, &mut fmc)
            .map_err(|error| {
                io::Error::new(error.kind(), format!("FMC DMA read failed: {error}"))
            })?;
        let digest: [u8; 48] = Sha384::digest(&fmc).into();
        if digest != image.digest {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "FMC image SHA-384 mismatch",
            ));
        }

        let mut gsp_arguments = [0; GSP_ARGUMENTS_SIZE];
        dma.read_exact(self.gsp_address, &mut gsp_arguments)
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("GSP boot arguments DMA read failed: {error}"),
                )
            })?;
        Ok(BootInputs { fmc, gsp_arguments })
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::*;

    const FMC: &[u8] = b"synthetic FMC image";
    const GSP_ARGS: [u8; GSP_ARGUMENTS_SIZE] = [0x37; GSP_ARGUMENTS_SIZE];
    const FMC_ADDRESS: u64 = 0x1_0000_1000;
    const GSP_ADDRESS: u64 = 0x2_0000_1000;

    fn map(dma: &mut DmaMappings, address: u64, data: &[u8]) {
        let file = File::from(memfd_create("cot-test", MemfdFlags::CLOEXEC).unwrap());
        file.write_all_at(data, 0).unwrap();
        dma.map(DmaMapFlags::READ, 0, address, data.len() as u64, Some(file))
            .unwrap();
    }

    fn request() -> (CotRequest, FmcImage) {
        let image = FmcImage {
            digest: Sha384::digest(FMC).into(),
            size: FMC.len(),
        };
        let mut payload = [0; COT_SIZE / size_of::<u32>()];
        payload[0] = 0x035c_0002;
        payload[1..3].copy_from_slice(&[0x1000, 1]);
        payload[213..215].copy_from_slice(&[0x1000, 2]);
        for (word, bytes) in payload[9..21].iter_mut().zip(image.digest.chunks_exact(4)) {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        (CotRequest::decode(&payload).unwrap(), image)
    }

    #[test]
    fn reads_complete_boot_inputs_from_cot_addresses() {
        let (request, image) = request();
        let mut dma = DmaMappings::default();
        map(&mut dma, FMC_ADDRESS, FMC);
        map(&mut dma, GSP_ADDRESS, &GSP_ARGS);
        let inputs = request.read_inputs(&dma, &[image]).unwrap();
        assert_eq!(inputs.fmc, FMC);
        assert_eq!(inputs.gsp_arguments, GSP_ARGS);
    }

    #[test]
    fn rejects_unknown_digest_before_reading_guest_memory() {
        let (request, _) = request();
        let error = request
            .read_inputs(&DmaMappings::default(), &GB202_FMC_IMAGES)
            .err()
            .unwrap();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn rejects_unmapped_and_truncated_boot_inputs() {
        let (request, image) = request();
        let images = [image];
        let mut dma = DmaMappings::default();
        let error = request.read_inputs(&dma, &images).err().unwrap();
        assert!(error.to_string().starts_with("FMC DMA read failed"));

        map(&mut dma, FMC_ADDRESS, FMC);
        map(&mut dma, GSP_ADDRESS, &GSP_ARGS[..GSP_ARGUMENTS_SIZE - 1]);
        let error = request.read_inputs(&dma, &images).err().unwrap();
        assert!(error
            .to_string()
            .starts_with("GSP boot arguments DMA read failed"));
    }

    #[test]
    fn rejects_changed_fmc_image() {
        let (request, image) = request();
        let mut dma = DmaMappings::default();
        map(&mut dma, FMC_ADDRESS, &[0; FMC.len()]);
        let error = request.read_inputs(&dma, &[image]).err().unwrap();
        assert_eq!(error.to_string(), "FMC image SHA-384 mismatch");
    }
}
