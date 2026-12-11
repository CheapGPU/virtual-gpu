/* SPDX-License-Identifier: MIT */

use super::Ls10;

// The LS10 driver reads a 1 MiB configuration ROM through SOE. This
// fixture encodes one PCI image and a BIT table with the NVLink parameters
// for a standalone switch. The remainder of the ROM is blank.
pub(super) const SIZE: usize = 1024 * 1024;
const PCI_IMAGE: usize = 0x100;
const PCI_DATA: usize = PCI_IMAGE + 0x20;
const BIT_HEADER: usize = PCI_IMAGE + 0x40;
const BIT_TOKEN: usize = BIT_HEADER + 12;
const NVINIT_POINTERS: usize = PCI_IMAGE + 0x60;
const NVLINK_CONFIG: usize = PCI_IMAGE + 0x80;
const IMAGE_SIZE: usize = 512;
const ROM_DATA_SIZE: usize = PCI_IMAGE + IMAGE_SIZE;
const ROM_DATA: [u8; ROM_DATA_SIZE] = make_rom();

const fn make_rom() -> [u8; ROM_DATA_SIZE] {
    let mut data = [0; ROM_DATA_SIZE];
    put(&mut data, PCI_IMAGE, &[0x55, 0xaa]);
    put(
        &mut data,
        PCI_IMAGE + 0x18,
        &((PCI_DATA - PCI_IMAGE) as u16).to_le_bytes(),
    );
    put(&mut data, PCI_DATA, b"PCIR");
    put(
        &mut data,
        PCI_DATA + 4,
        &Ls10::IDENTITY.vendor.to_le_bytes(),
    );
    put(
        &mut data,
        PCI_DATA + 6,
        &Ls10::IDENTITY.device.to_le_bytes(),
    );
    put(&mut data, PCI_DATA + 0x0a, &[0x1c, 0, 3, 0, 0x80, 0x06]);
    put(&mut data, PCI_DATA + 0x10, &[1, 0, 0, 0, 0x70, 0x80]);

    // BIT v1.00, with one six-byte NVINIT pointer token ('I').
    put(
        &mut data,
        BIT_HEADER,
        &[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 1, 12, 6, 1],
    );
    data[BIT_HEADER + 11] = checksum(&data, BIT_HEADER, 11);
    put(&mut data, BIT_TOKEN, &[b'I', 1, 30, 0]);
    put(
        &mut data,
        BIT_TOKEN + 4,
        &((NVINIT_POINTERS - PCI_IMAGE) as u16).to_le_bytes(),
    );
    put(
        &mut data,
        NVINIT_POINTERS + 28,
        &((NVLINK_CONFIG - PCI_IMAGE) as u16).to_le_bytes(),
    );

    // NVLink table v3, one position ID, and zero populated link entries.
    put(&mut data, NVLINK_CONFIG, &[3, 8, 1, 1, 10, 0, 0, 0, 0]);
    data[ROM_DATA_SIZE - 1] = checksum(&data, PCI_IMAGE, IMAGE_SIZE - 1);
    data
}

const fn put(data: &mut [u8], offset: usize, bytes: &[u8]) {
    let mut index = 0;
    while index < bytes.len() {
        data[offset + index] = bytes[index];
        index += 1;
    }
}

const fn checksum(data: &[u8], offset: usize, len: usize) -> u8 {
    let mut index = 0;
    let mut sum = 0u8;
    while index < len {
        sum = sum.wrapping_sub(data[offset + index]);
        index += 1;
    }
    sum
}

pub(super) fn read(offset: usize, buffer: &mut [u8], position: u8) {
    buffer.fill(0xff);
    if let Some(data) = ROM_DATA.get(offset..) {
        let length = data.len().min(buffer.len());
        buffer[..length].copy_from_slice(&data[..length]);
        // The position ID is also exposed by the board's GPIO straps.
        for (index, value) in [
            (NVLINK_CONFIG + 8, position),
            (
                ROM_DATA_SIZE - 1,
                ROM_DATA[ROM_DATA_SIZE - 1].wrapping_sub(position),
            ),
        ] {
            if let Some(byte) = index
                .checked_sub(offset)
                .and_then(|index| buffer.get_mut(index))
            {
                *byte = value;
            }
        }
    }
}
