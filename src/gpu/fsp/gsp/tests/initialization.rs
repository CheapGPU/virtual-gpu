/* SPDX-License-Identifier: MIT */

use super::{queue::GuestQueue, *};

const FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
const FIFO_ENTRIES_PER_PAGE: usize = 32;
const FIFO_HEADER_BYTES: usize = 12;

pub(in crate::gpu::fsp::gsp) fn verify_register_map(params: &[u8], bytes: usize) {
    let compressed_map = include_bytes!("../gb202-register-access-map.gz");
    assert_eq!(params.len(), bytes);
    assert_eq!(word(params, 0), 524_288);
    assert_eq!(word(params, 4), compressed_map.len() as u32);
    assert_eq!(&params[8..8 + compressed_map.len()], compressed_map);
    assert!(params[8 + compressed_map.len()..]
        .iter()
        .all(|&byte| byte == 0));
}

pub(in crate::gpu::fsp::gsp) fn verify_fifo_device_table(
    entry_bytes: usize,
    mut control: impl FnMut(u32, &[u8], u32) -> Vec<u8>,
) {
    let mut request = vec![0; FIFO_HEADER_BYTES + FIFO_ENTRIES_PER_PAGE * entry_bytes];
    for invalid_index in [1, 256] {
        put_word(&mut request, 0, invalid_index);
        control(
            FIFO_GET_DEVICE_INFO_TABLE,
            &request,
            NV_ERR_INVALID_ARGUMENT,
        );
    }

    put_word(&mut request, 0, 0);
    let table = control(FIFO_GET_DEVICE_INFO_TABLE, &request, NV_OK);
    assert_eq!(table.len(), request.len());
    assert_eq!(word(&table, 0), 0);
    assert_eq!(word(&table, 4), 4);
    let [graphics, paired_copy, scrub_copy, software] =
        std::array::from_fn(|i| &table[FIFO_HEADER_BYTES + i * entry_bytes..][..entry_bytes]);
    for (entry, name, pbdma_fault_id, has_pbdma) in [
        (graphics, b"GR", 86, 1),
        (paired_copy, b"CE", 86, 1),
        (scrub_copy, b"CE", 85, 1),
        (software, b"SW", 0, 0),
    ] {
        // The names and PBDMA fields move together in the expanded R620 entry.
        assert_eq!(&entry[entry_bytes - 16..entry_bytes - 14], name);
        assert_eq!(word(entry, entry_bytes - 28), pbdma_fault_id);
        assert_eq!(word(entry, entry_bytes - 20), has_pbdma);
    }
    assert_eq!(word(graphics, 12), word(paired_copy, 12));
    assert_ne!(word(graphics, 12), word(scrub_copy, 12));
    assert!(table[FIFO_HEADER_BYTES + 4 * entry_bytes..]
        .iter()
        .all(|&byte| byte == 0));

    put_word(&mut request, 0, FIFO_ENTRIES_PER_PAGE as u32);
    let table = control(FIFO_GET_DEVICE_INFO_TABLE, &request, NV_OK);
    assert_eq!(table.len(), request.len());
    assert_eq!(word(&table, 0), FIFO_ENTRIES_PER_PAGE as u32);
    assert!(table[4..].iter().all(|&byte| byte == 0));
}

#[test]
fn gb202_returns_the_legacy_fifo_device_table_layout() {
    let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
    let mut guest = GuestQueue::new(file, dma, gsp);

    verify_fifo_device_table(100, |command, params, expected_status| {
        let reply = guest.control_reply(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, command, params);
        let header = RPC_OFFSET + RPC_HEADER_SIZE;
        let end = RPC_OFFSET + word(&reply, RPC_OFFSET + 8) as usize;
        assert_eq!(word(&reply, header + 12), expected_status);
        assert_eq!(word(&reply, header + 16) as usize, params.len());
        reply[header + rm_control::HEADER_SIZE..end].to_vec()
    });
}
