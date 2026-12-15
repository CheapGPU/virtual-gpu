/* SPDX-License-Identifier: MIT */

use super::*;

const VA: u64 = 0x1000_0000;
const BYTES: usize = 32;
const OFFSET: u64 = PAGE as u64 - 8;
const PHYSICAL_PAGES: [u64; 2] = [0x4000, 0x6000];

fn data_endpoint(remote_lid: u16) -> ManagementQueue {
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.rdma.data_port = true;
    assert_eq!(guest.rdma.destroy_qp(&object_command(guest.qp)), 0);
    assert_eq!(guest.rdma.destroy_mkey(&object_command(guest.lkey >> 8)), 0);
    let mut reply = [0; 16];
    let mut key = [0; CREATE_MKEY_BASE + 16];
    key[0x60..0x64].copy_from_slice(&1u32.to_be_bytes());
    let context = &mut key[16..80];
    context[7] = 0x25;
    set_bits(context, 0x14, 2, 3); // Local write and read.
    set_bits(context, 0x16, 2, 1); // Populated page translation table.
    set_bits(context, 0x20, 24, 0xff_ffff);
    set_bits(context, 0x68, 24, u64::from(guest.pd));
    set_bits(context, 0x80, 64, VA + OFFSET);
    set_bits(context, 0xc0, 64, BYTES as u64);
    set_bits(context, 0x1a0, 32, 1);
    set_bits(context, 0x1da, 6, PAGE.ilog2().into());
    for (entry, page) in key[CREATE_MKEY_BASE..]
        .chunks_exact_mut(8)
        .zip(PHYSICAL_PAGES)
    {
        entry.copy_from_slice(&(GUEST_BASE + page).to_be_bytes());
    }
    assert_eq!(guest.rdma.create_mkey(&key, &mut reply, &guest.dma), 0);
    guest.lkey = (word(&reply, 8) << 8) | 0x25;

    let mut create_qp = ring_command(QP_RING);
    let context = &mut create_qp[QP_CONTEXT];
    set_bits(context, 0x28, 24, u64::from(guest.pd));
    set_bits(context, 0x68, 24, u64::from(guest.uar));
    set_bits(context, 0x88, 24, u64::from(remote_lid + 1));
    set_bits(context, 0x3e8, 24, u64::from(guest.cq));
    set_bits(context, 0x4e8, 24, u64::from(guest.cq));
    set_bits(context, 0x500, 64, GUEST_BASE + QP_DOORBELL_RECORD);
    assert_eq!(
        guest
            .rdma
            .create_qp(&create_qp, &mut reply, &guest.events, &guest.dma),
        0
    );
    guest.qp = word(&reply, 8);

    let mut modify = [0; 256];
    modify[8..12].copy_from_slice(&guest.qp.to_be_bytes());
    let context = &mut modify[QP_CONTEXT];
    set_bits(context, 0x40, 3, 1);
    set_bits(context, 0xa8, 24, u64::from(guest.qp));
    set_bits(context, 0xf0, 16, u64::from(remote_lid));
    set_bits(context, 0x3c8, 24, 0xff_ffff);
    set_bits(context, 0x4a8, 24, 0xff_ffff);
    for opcode in [0x502, 0x503, 0x504] {
        assert_eq!(guest.rdma.modify_qp(opcode, &modify), 0);
    }
    guest
}

fn descriptor(lkey: u32) -> [u8; 16] {
    let mut sge = [0; 16];
    sge[..4].copy_from_slice(&(BYTES as u32).to_be_bytes());
    sge[4..8].copy_from_slice(&lkey.to_be_bytes());
    sge[8..].copy_from_slice(&(VA + OFFSET).to_be_bytes());
    sge
}

fn transfer(source: &mut ManagementQueue, dest: &mut ManagementQueue, remote_lid: u16, lkey: u32) {
    let mut wqe = [0; 32];
    wqe[3] = SEND_OPCODE;
    wqe[4..8].copy_from_slice(&((source.qp << 8) | 2).to_be_bytes());
    wqe[11] = 8;
    wqe[16..].copy_from_slice(&descriptor(lkey));
    source.memory.write_all_at(&wqe, QP_RING + 16).unwrap();
    dest.memory
        .write_all_at(&descriptor(dest.lkey), QP_RING)
        .unwrap();
    source
        .memory
        .write_all_at(&1u32.to_be_bytes(), QP_DOORBELL_RECORD + 4)
        .unwrap();
    dest.memory
        .write_all_at(&1u32.to_be_bytes(), QP_DOORBELL_RECORD)
        .unwrap();
    source
        .rdma
        .doorbell(
            u64::from(source.uar) * PAGE as u64 + 0x800,
            &wqe[..8],
            &source.dma,
            &mut source.events,
            &source.interrupts,
            &mut ManagementPort::default(),
            Some(DataLink {
                local_lid: 1,
                remote_lid,
                remote: &mut dest.rdma,
                events: &mut dest.events,
                dma: &dest.dma,
                interrupts: &dest.interrupts,
            }),
        )
        .unwrap();
}

#[test]
fn remote_send_copies_each_byte_before_completing_both_queues() {
    let mut source = data_endpoint(2);
    let mut dest = data_endpoint(1);
    let pattern: [u8; BYTES] = std::array::from_fn(|i| (i + 1) as u8);
    source
        .memory
        .write_all_at(&pattern[..8], PHYSICAL_PAGES[0] + OFFSET)
        .unwrap();
    source
        .memory
        .write_all_at(&pattern[8..], PHYSICAL_PAGES[1])
        .unwrap();
    let key = source.lkey;
    transfer(&mut source, &mut dest, 2, key);

    assert_eq!(dest.read::<8>(PHYSICAL_PAGES[0] + OFFSET), pattern[..8]);
    assert_eq!(dest.read::<24>(PHYSICAL_PAGES[1]), pattern[8..]);
    let send = source.read::<CQE_SIZE>(CQ_RING);
    let recv = dest.read::<CQE_SIZE>(CQ_RING);
    assert_eq!(send[63] >> 4, 0);
    assert_eq!(word(&send, 32), 3);
    assert_eq!(recv[63] >> 4, 2);
    assert_eq!(word(&recv, 32), 2);
    assert_eq!(word(&recv, 44), BYTES as u32);
}

#[test]
fn remote_send_rejects_wrong_lid_and_unregistered_memory() {
    for (lid, invalid_key, syndrome) in [(3, false, 0x15), (2, true, 4)] {
        let mut source = data_endpoint(2);
        let mut dest = data_endpoint(1);
        let key = source.lkey + u32::from(invalid_key);
        transfer(&mut source, &mut dest, lid, key);

        let send = source.read::<CQE_SIZE>(CQ_RING);
        assert_eq!(send[63] >> 4, 13);
        assert_eq!(send[55], syndrome);
        assert_eq!(dest.rdma.completion_queues[&dest.cq].producer, 0);
        assert_eq!(dest.read::<8>(PHYSICAL_PAGES[0] + OFFSET), [0; 8]);
        assert_eq!(dest.read::<24>(PHYSICAL_PAGES[1]), [0; 24]);
    }
}
