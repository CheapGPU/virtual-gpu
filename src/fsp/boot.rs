/* SPDX-License-Identifier: MIT */

use std::io;

use p384::ecdsa::{signature::hazmat::PrehashVerifier, Signature, VerifyingKey};
use sha2::{Digest, Sha384};

use crate::dma::DmaMappings;

// Packed NVDM_PAYLOAD_COT from NVIDIA 580.196.07's kern_fsp_cot_payload.h.
const COT_VERSION: u16 = 2;
const COT_SIZE: usize = 860;
const FMC_ADDRESS_WORD: usize = 4 / size_of::<u32>();
const FMC_DIGEST_WORD: usize = 36 / size_of::<u32>();
const FMC_PUBLIC_KEY_WORD: usize = 84 / size_of::<u32>();
const FMC_SIGNATURE_WORD: usize = 468 / size_of::<u32>();
const GSP_ADDRESS_WORD: usize = 852 / size_of::<u32>();
// Native x86-64 GSP_FMC_BOOT_PARAMS from NVIDIA's gspifpub.h.
const GSP_ARGUMENTS_SIZE: usize = 88;

struct FmcImage {
    digest: [u8; 48],
    public_key: [u8; 97],
    size: usize,
}

// COT carries the image's digest and address. The GB202 debug- and
// production-signed GSP-RM FMC bindata archives supply the image sizes and
// trusted SEC1 public keys for this profile.
const GB202_FMC_IMAGES: [FmcImage; 2] = [
    FmcImage {
        digest: [
            0x65, 0xde, 0xa2, 0x91, 0x8c, 0xff, 0x68, 0x6b, 0x45, 0x5b, 0xf7, 0x6f, 0x25, 0xc5,
            0x0c, 0x7b, 0xf6, 0xa6, 0xfc, 0xed, 0xc3, 0xb0, 0x2c, 0x26, 0x15, 0xd0, 0x44, 0x25,
            0x25, 0x21, 0x70, 0x69, 0x3a, 0xd2, 0x4b, 0xc5, 0xf4, 0xe6, 0xfe, 0x2f, 0x90, 0x99,
            0x17, 0x4a, 0xc1, 0x55, 0x57, 0xe7,
        ],
        public_key: [
            0x04, 0xd3, 0x0b, 0xd5, 0x4b, 0x30, 0xcc, 0x2c, 0x1f, 0x03, 0xb5, 0x44, 0xf6, 0x29,
            0xe0, 0x2e, 0x80, 0x34, 0x08, 0x6a, 0xb8, 0x06, 0x02, 0xa9, 0xb2, 0x29, 0x8e, 0x99,
            0x3d, 0x2b, 0x6a, 0xd6, 0xd1, 0xa1, 0x79, 0x97, 0xcc, 0xaf, 0xb0, 0xa9, 0x15, 0x29,
            0x08, 0xd2, 0x61, 0xb0, 0x2d, 0x92, 0x4b, 0x7c, 0x8b, 0x1d, 0x39, 0x7c, 0xf9, 0x54,
            0xbe, 0x9b, 0x96, 0xc9, 0xca, 0x08, 0xcf, 0xc7, 0xdc, 0x73, 0x0a, 0x3c, 0xf6, 0x61,
            0xe0, 0xb5, 0x4c, 0xca, 0xdd, 0x1c, 0x14, 0x2a, 0x30, 0xc4, 0x46, 0x65, 0x2e, 0x8c,
            0xf1, 0xb8, 0x04, 0xb0, 0x0e, 0x66, 0x37, 0x5f, 0xd4, 0x62, 0xa4, 0xe0, 0x1a,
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
        public_key: [
            0x04, 0x8b, 0xf1, 0x18, 0xbb, 0xeb, 0x9c, 0x0f, 0x5e, 0xa6, 0xd4, 0xa4, 0x1d, 0x73,
            0x19, 0xf5, 0x3d, 0x0c, 0xe2, 0xb9, 0x81, 0x74, 0x28, 0xa3, 0x0d, 0xe8, 0x8c, 0x99,
            0x74, 0x05, 0xe2, 0xef, 0x00, 0x8a, 0x6a, 0xb4, 0xbf, 0x2e, 0xdf, 0x7c, 0xf3, 0x2e,
            0x97, 0xea, 0x34, 0x99, 0x2b, 0x86, 0xaf, 0x9d, 0xf9, 0xa1, 0x48, 0x98, 0xa9, 0x89,
            0x8b, 0x37, 0x40, 0x2e, 0xda, 0xc7, 0x04, 0x0b, 0x45, 0xa5, 0xfe, 0xde, 0xbb, 0xe8,
            0x3b, 0x1a, 0x1c, 0x2d, 0xe1, 0xca, 0x6b, 0xab, 0xba, 0x01, 0x41, 0x17, 0x29, 0x34,
            0x95, 0x03, 0xda, 0x52, 0xb7, 0x3a, 0x81, 0x90, 0x71, 0x70, 0xc0, 0xbb, 0x04,
        ],
        size: 215_624,
    },
];

struct CotRequest {
    fmc_address: u64,
    fmc_digest: [u8; 48],
    fmc_public_key: [u8; 97],
    fmc_signature: [u8; 96],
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

fn cot_bytes<const N: usize>(payload: &[u32], word_offset: usize) -> [u8; N] {
    let mut field = [0; N];
    for (bytes, word) in field.chunks_mut(4).zip(&payload[word_offset..]) {
        bytes.copy_from_slice(&word.to_le_bytes()[..bytes.len()]);
    }
    field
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

        Ok(Self {
            fmc_address,
            fmc_digest: cot_bytes(payload, FMC_DIGEST_WORD),
            // The fixed-width COT slots are larger than the GB202 P-384 fields.
            fmc_public_key: cot_bytes(payload, FMC_PUBLIC_KEY_WORD),
            fmc_signature: cot_bytes(payload, FMC_SIGNATURE_WORD),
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
        if self.fmc_public_key != image.public_key {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "COT FMC public key does not match the GB202 image profile",
            ));
        }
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
        let key = VerifyingKey::from_sec1_bytes(&image.public_key)
            .map_err(|_| io::Error::other("Invalid built-in GB202 FMC public key"))?;
        let signature = Signature::from_slice(&self.fmc_signature).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GB202 FMC P-384 signature encoding",
            )
        })?;
        key.verify_prehash(&digest, &signature).map_err(|_| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "FMC signature verification failed",
            )
        })?;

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

    use p384::ecdsa::{signature::Signer, SigningKey};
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

    fn sign(seed: u8) -> ([u8; 97], [u8; 96]) {
        let key = SigningKey::from_slice(&[seed; 48]).unwrap();
        let public_key = key.verifying_key().to_encoded_point(false);
        let signature: Signature = key.sign(FMC);
        (
            public_key.as_bytes().try_into().unwrap(),
            signature.to_bytes()[..].try_into().unwrap(),
        )
    }

    fn request() -> (CotRequest, FmcImage) {
        let (public_key, signature) = sign(0x21);
        let image = FmcImage {
            digest: Sha384::digest(FMC).into(),
            public_key,
            size: FMC.len(),
        };
        let mut bytes = [0; COT_SIZE];
        bytes[0..4].copy_from_slice(&0x035c_0002u32.to_le_bytes());
        bytes[4..12].copy_from_slice(&FMC_ADDRESS.to_le_bytes());
        bytes[36..84].copy_from_slice(&image.digest);
        bytes[84..181].copy_from_slice(&public_key);
        bytes[468..564].copy_from_slice(&signature);
        bytes[852..860].copy_from_slice(&GSP_ADDRESS.to_le_bytes());
        let payload: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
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

    #[test]
    fn rejects_valid_signature_from_a_substituted_public_key() {
        let (mut request, image) = request();
        (request.fmc_public_key, request.fmc_signature) = sign(0x42);
        let mut dma = DmaMappings::default();
        map(&mut dma, FMC_ADDRESS, FMC);
        map(&mut dma, GSP_ADDRESS, &GSP_ARGS);
        let error = request.read_inputs(&dma, &[image]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(
            error.to_string(),
            "COT FMC public key does not match the GB202 image profile"
        );
    }

    #[test]
    fn rejects_changed_signature_with_the_pinned_key_and_image() {
        let (mut request, image) = request();
        request.fmc_signature[95] ^= 1;
        let mut dma = DmaMappings::default();
        map(&mut dma, FMC_ADDRESS, FMC);
        map(&mut dma, GSP_ADDRESS, &GSP_ARGS);
        let error = request.read_inputs(&dma, &[image]).err().unwrap();
        assert_eq!(error.to_string(), "FMC signature verification failed");
    }
}
