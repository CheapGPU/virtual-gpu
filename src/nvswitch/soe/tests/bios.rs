/* SPDX-License-Identifier: MIT */

use std::sync::Arc;

use crate::fabric::HgxFabric;
use crate::nvswitch::{Ls10, SCRATCH_BASE, SOE};

use super::*;

const BIOS_DMA: u64 = 0x4000;

fn read_soe_register(switch: &mut Ls10, register: u64) -> u32 {
    let mut word = [0; 4];
    switch.read(SOE + register, &mut word);
    u32::from_le_bytes(word)
}

fn read_bios_through_queue<const N: usize>(
    switch: &mut Ls10,
    dma: &DmaMappings,
    offset: u32,
    sequence: u8,
) -> [u8; N] {
    let command_start = read_soe_register(switch, COMMAND_TAIL);
    let message_start = read_soe_register(switch, MESSAGE_HEAD);
    let mut command = [0; 24];
    command[..5].copy_from_slice(&[UNIT_CORE, 24, 1, sequence, CORE_READ_BIOS]);
    command[8..16].copy_from_slice(&BIOS_DMA.to_le_bytes());
    command[16..20].copy_from_slice(&offset.to_le_bytes());
    command[20..24].copy_from_slice(&(N as u32).to_le_bytes());
    dma.write_all(BIOS_DMA, &[0xa5; N]).unwrap();

    let control = EMEM_INCREMENT_WRITE | (command_start - EMEM_START);
    switch.write(SOE + EMEM_CONTROL, &control.to_le_bytes(), dma);
    for word in command.chunks_exact(4) {
        switch.write(SOE + EMEM_DATA, word, dma);
    }
    let command_end = command_start + command.len() as u32;
    switch.write(SOE + COMMAND_HEAD, &command_end.to_le_bytes(), dma);
    assert_eq!(read_soe_register(switch, COMMAND_TAIL), command_end);

    let message_end = message_start + HEADER_SIZE as u32;
    assert_eq!(read_soe_register(switch, MESSAGE_HEAD), message_end);
    switch.write(
        SOE + EMEM_CONTROL,
        &(message_start - EMEM_START).to_le_bytes(),
        dma,
    );
    assert_eq!(
        read_soe_register(switch, EMEM_DATA).to_le_bytes(),
        [UNIT_CORE, HEADER_SIZE as u8, 0, sequence]
    );
    switch.write(SOE + MESSAGE_TAIL, &message_end.to_le_bytes(), dma);

    let mut bytes = [0; N];
    dma.read_exact(BIOS_DMA, &mut bytes).unwrap();
    bytes
}

fn le16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

#[test]
fn bios_reads_preserve_switch_position_and_pci_image_checksum() {
    let fabric = Arc::new(HgxFabric::default());
    let file = File::from(memfd_create("ls10-bios-test", MemfdFlags::CLOEXEC).unwrap());
    file.set_len(4096).unwrap();
    let mut dma = DmaMappings::default();
    dma.map(
        DmaMapFlags::READ | DmaMapFlags::WRITE,
        0,
        BIOS_DMA,
        4096,
        Some(file),
    )
    .unwrap();

    for position in [0, 1] {
        let mut switch = Ls10::new();
        switch.connect_fabric(fabric.switch(position));
        // The guest attaches the SOE queues through SAW scratch 13.
        switch.write(SCRATCH_BASE + 13 * 4, &1u32.to_le_bytes(), &dma);

        let rom = read_bios_through_queue::<1024>(&mut switch, &dma, 0, 1);
        let image_start = rom
            .windows(2)
            .position(|bytes| bytes == [0x55, 0xaa])
            .expect("PCI image signature");
        let data = image_start + usize::from(le16_at(&rom[image_start..], 0x18));
        assert_eq!(&rom[data..data + 4], b"PCIR");
        assert_eq!(le16_at(&rom, data + 4), Ls10::IDENTITY.vendor);
        assert_eq!(le16_at(&rom, data + 6), Ls10::IDENTITY.device);
        let image_size = usize::from(le16_at(&rom, data + 16)) * 512;
        let (image, blank) = rom[image_start..].split_at(image_size);
        assert_eq!(image.iter().copied().fold(0u8, u8::wrapping_add), 0);
        assert!(!blank.is_empty());
        assert!(blank.iter().all(|&byte| byte == 0xff));

        // Locate NVLink data through the BIT header and its NVINIT token.
        let bit = image
            .windows(5)
            .position(|bytes| bytes == b"\xff\xb8BIT")
            .expect("BIT header");
        let token = bit + usize::from(image[bit + 8]);
        assert_eq!(image[token], b'I');
        let nvinit = usize::from(le16_at(image, token + 4));
        let nvlink = usize::from(le16_at(image, nvinit + 28));
        let position_byte = nvlink + 8;
        assert_eq!(image[position_byte], position as u8);
        assert_eq!(
            read_bios_through_queue::<1>(
                &mut switch,
                &dma,
                (image_start + position_byte) as u32,
                2
            ),
            [position as u8],
        );

        let image_end = (image_start + image_size) as u32;
        let tail = read_bios_through_queue::<5>(&mut switch, &dma, image_end - 1, 3);
        assert_eq!(tail[0], image[image_size - 1]);
        assert_eq!(tail[1..], [0xff; 4]);
        assert_eq!(
            read_bios_through_queue::<4>(&mut switch, &dma, image_end, 4),
            [0xff; 4],
        );
    }
}
