/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io::{self, Read};
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;

use rustix::fs::{memfd_create, MemfdFlags};
use vfio_user::DmaMapFlags;

use crate::cx7::MSI_X_VECTORS;
use crate::fabric::management::{ManagementPort, MAD_SIZE};

use super::*;

mod data;
mod gsi;

const GUEST_BASE: u64 = 0x10000;
const EQ_RING: u64 = 0;
const CQ_RING: u64 = 0x1000;
const QP_RING: u64 = 0x2000;
const CQ_DOORBELL_RECORD: u64 = 0x3000;
const QP_DOORBELL_RECORD: u64 = 0x3010;
const RECEIVE_BUFFERS: u64 = 0x4000;
const GUEST_SIZE: u64 = 0x7000;
const BUFFER_STRIDE: u64 = 512;
const RECEIVE_ENTRIES: usize = 4;
const RECEIVE_WQE_BYTES: u64 = 16;
const SEND_BUFFER: u64 = RECEIVE_BUFFERS + RECEIVE_ENTRIES as u64 * BUFFER_STRIDE;
const SEND_OPCODE: u8 = 0x0a;
const SEND_WQE_BLOCKS: u16 = 2;
const CQE_SIZE: usize = 64;
const GRH_SIZE: usize = 40;
const RECEIVE_SIZE: usize = GRH_SIZE + MAD_SIZE;
const MSI_VECTOR: usize = 2;

// The mlx5 create commands place their first ring page after the fixed fields.
fn ring_command(page: u64) -> [u8; 0x118] {
    let mut input = [0; 0x118];
    input[0x110..].copy_from_slice(&(GUEST_BASE + page).to_be_bytes());
    input
}

fn object_command(id: u32) -> [u8; 16] {
    let mut input = [0; 16];
    input[8..12].copy_from_slice(&id.to_be_bytes());
    input
}

enum ManagementQp {
    SubnetManagement = 7,
    GeneralServices = 8,
}

struct ManagementQueue {
    memory: File,
    dma: DmaMappings,
    events: Events,
    rdma: Rdma,
    interrupts: [Option<File>; MSI_X_VECTORS],
    uar: u32,
    eq: u8,
    cq: u32,
    qp: u32,
    pd: u32,
    lkey: u32,
}

impl ManagementQueue {
    fn new(kind: ManagementQp) -> Self {
        let memory = File::from(memfd_create("cx7-rdma-guest", MemfdFlags::CLOEXEC).unwrap());
        memory.set_len(GUEST_SIZE).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            GUEST_BASE,
            GUEST_SIZE,
            Some(memory.try_clone().unwrap()),
        )
        .unwrap();

        let mut reply = [0; 16];
        let mut events = Events::default();
        assert_eq!(events.allocate_uar(&mut reply), 0);
        let uar = word(&reply, 8);
        let mut create_eq = ring_command(EQ_RING);
        let eq_context = &mut create_eq[16..];
        set_bits(eq_context, 0x63, 5, 1); // Two entries.
        set_bits(eq_context, 0x68, 24, u64::from(uar));
        set_bits(eq_context, 0xb4, 12, MSI_VECTOR as u64);
        assert_eq!(events.create(&create_eq, &mut reply, &dma), 0);
        let eq = reply[11];

        let mut rdma = Rdma::default();
        assert_eq!(rdma.allocate_pd(&mut reply), 0);
        let pd = word(&reply, 8);
        let mut create_key = [0; 0x110];
        let key_context = &mut create_key[16..];
        let key_tag = 0x42;
        key_context[7] = key_tag;
        set_bits(key_context, 0x14, 1, 1); // Local write.
        set_bits(key_context, 0x15, 1, 1); // Local read.
        set_bits(key_context, 0x20, 24, 0xff_ffff); // Any QP.
        set_bits(key_context, 0x60, 1, 1); // Whole physical address range.
        set_bits(key_context, 0x68, 24, u64::from(pd));
        assert_eq!(rdma.create_mkey(&create_key, &mut reply, &dma), 0);
        let lkey = (word(&reply, 8) << 8) | u32::from(key_tag);

        let mut create_cq = ring_command(CQ_RING);
        let cq_context = &mut create_cq[16..];
        set_bits(cq_context, 0x63, 5, 1); // Two entries.
        set_bits(cq_context, 0x68, 24, u64::from(uar));
        set_bits(cq_context, 0xa0, 32, u64::from(eq));
        set_bits(cq_context, 0x1c0, 64, GUEST_BASE + CQ_DOORBELL_RECORD);
        assert_eq!(rdma.create_cq(&create_cq, &mut reply, &events, &dma), 0);
        let cq = word(&reply, 8);

        let mut create_qp = ring_command(QP_RING);
        let qp_context = &mut create_qp[24..];
        set_bits(qp_context, 0x8, 8, kind as u64);
        set_bits(qp_context, 0x28, 24, u64::from(pd));
        set_bits(qp_context, 0x49, 4, u64::from(RECEIVE_ENTRIES.ilog2()));
        set_bits(qp_context, 0x51, 4, 1); // Two send work queue basic blocks.
        set_bits(qp_context, 0x68, 24, u64::from(uar));
        set_bits(qp_context, 0x3e8, 24, u64::from(cq));
        set_bits(qp_context, 0x4e8, 24, u64::from(cq));
        set_bits(qp_context, 0x500, 64, GUEST_BASE + QP_DOORBELL_RECORD);
        assert_eq!(rdma.create_qp(&create_qp, &mut reply, &events, &dma), 0);
        let qp = word(&reply, 8);
        let modify_qp = object_command(qp);
        // RESET -> INIT -> RTR -> RTS, as for the driver's management QP.
        for opcode in [0x502, 0x503, 0x504] {
            assert_eq!(rdma.modify_qp(opcode, &modify_qp), 0);
        }

        Self {
            memory,
            dma,
            events,
            rdma,
            interrupts: Default::default(),
            uar,
            eq,
            cq,
            qp,
            pd,
            lkey,
        }
    }

    fn post_receives(&self, count: u32) {
        for index in 0..u64::from(count) {
            let address = GUEST_BASE + RECEIVE_BUFFERS + index * BUFFER_STRIDE;
            let mut wqe = [0; 16];
            wqe[..4].copy_from_slice(&(RECEIVE_SIZE as u32).to_be_bytes());
            wqe[4..8].copy_from_slice(&self.lkey.to_be_bytes());
            wqe[8..16].copy_from_slice(&address.to_be_bytes());
            self.memory
                .write_all_at(&wqe, QP_RING + index * RECEIVE_WQE_BYTES)
                .unwrap();
        }
        self.memory
            .write_all_at(&count.to_be_bytes(), QP_DOORBELL_RECORD)
            .unwrap();
    }

    fn post_management_send(&self, index: u16, packet: &[u8; MAD_SIZE], (lid, qpn): (u16, u32)) {
        let mut wqe = [0; 96];
        // Four control/address segments followed by two data segments. This
        // WQE occupies two 64-byte blocks and requests a send completion.
        wqe[..4].copy_from_slice(&((u32::from(index) << 8) | u32::from(SEND_OPCODE)).to_be_bytes());
        wqe[4..8].copy_from_slice(&((self.qp << 8) | 6).to_be_bytes());
        wqe[11] = 8;
        wqe[24..28].copy_from_slice(&qpn.to_be_bytes());
        wqe[30..32].copy_from_slice(&lid.to_be_bytes());
        let (first, second) = packet.split_at(37);
        for (segment, offset, data) in [
            (64, SEND_BUFFER, first),
            (80, SEND_BUFFER + BUFFER_STRIDE, second),
        ] {
            self.memory.write_all_at(data, offset).unwrap();
            wqe[segment..segment + 4].copy_from_slice(&(data.len() as u32).to_be_bytes());
            wqe[segment + 4..segment + 8].copy_from_slice(&self.lkey.to_be_bytes());
            wqe[segment + 8..segment + 16].copy_from_slice(&(GUEST_BASE + offset).to_be_bytes());
        }
        // The send queue holds exactly one two-block WQE, so each send wraps here.
        self.memory
            .write_all_at(&wqe, QP_RING + RECEIVE_ENTRIES as u64 * RECEIVE_WQE_BYTES)
            .unwrap();
        let producer = u32::from(index.wrapping_add(SEND_WQE_BLOCKS));
        self.memory
            .write_all_at(&producer.to_be_bytes(), QP_DOORBELL_RECORD + 4)
            .unwrap();
    }

    fn ring_send_doorbell(&mut self, management: &mut ManagementPort) -> io::Result<()> {
        let mut doorbell = [0; 8];
        doorbell[4..].copy_from_slice(&(self.qp << 8).to_be_bytes());
        self.rdma.doorbell(
            u64::from(self.uar) * PAGE as u64 + 0x800,
            &doorbell,
            &self.dma,
            &mut self.events,
            &self.interrupts,
            management,
            None,
        )
    }

    fn arm_completion_interrupt(&mut self) -> UnixStream {
        let (output, input) = UnixStream::pair().unwrap();
        input.set_nonblocking(true).unwrap();
        self.interrupts[MSI_VECTOR] = Some(File::from(OwnedFd::from(output)));
        let uar_base = u64::from(self.uar) * PAGE as u64;
        self.events
            .doorbell(uar_base + 0x40, u32::from(self.eq) << 24, &self.interrupts)
            .unwrap();
        // The CQ doorbell carries the guest consumer index (zero) and CQ number.
        let mut cq_doorbell = [0; 8];
        cq_doorbell[4..].copy_from_slice(&self.cq.to_be_bytes());
        self.rdma
            .doorbell(
                uar_base + 0x20,
                &cq_doorbell,
                &self.dma,
                &mut self.events,
                &self.interrupts,
                &mut ManagementPort::default(),
                None,
            )
            .unwrap();
        input
    }

    fn deliver(&mut self, source_lid: u16, packet: &[u8; MAD_SIZE]) -> bool {
        self.rdma
            .receive_gsi(
                source_lid,
                packet,
                &self.dma,
                &mut self.events,
                &self.interrupts,
            )
            .unwrap()
    }

    fn read<const SIZE: usize>(&self, offset: u64) -> [u8; SIZE] {
        let mut data = [0; SIZE];
        self.memory.read_exact_at(&mut data, offset).unwrap();
        data
    }

    fn assert_receive_cqe(
        &self,
        slot: u64,
        (source_lid, source_qpn): (u16, u32),
        wqe: u16,
        owner: u8,
    ) {
        let cqe = self.read::<CQE_SIZE>(CQ_RING + slot * CQE_SIZE as u64);
        assert_eq!(&cqe[22..24], &source_lid.to_be_bytes());
        assert_eq!(word(&cqe, 24), source_qpn);
        assert_eq!(word(&cqe, 44), RECEIVE_SIZE as u32);
        assert_eq!(word(&cqe, 56), self.qp);
        assert_eq!(&cqe[60..62], &wqe.to_be_bytes());
        assert_eq!(cqe[63], 0x20 | owner); // Receive opcode and owner phase.
    }

    fn assert_send_cqe(&self, slot: u64, wqe: u16, owner: u8) {
        let send = self.read::<CQE_SIZE>(CQ_RING + slot * CQE_SIZE as u64);
        assert_eq!(word(&send, 56), (u32::from(SEND_OPCODE) << 24) | self.qp);
        assert_eq!(&send[60..62], &wqe.to_be_bytes());
        assert_eq!(send[63], owner); // Successful send and owner phase.
    }

    fn assert_management_cqes(
        &self,
        source: (u16, u32),
        (receive_wqe, send_wqe): (u16, u16),
        owner: u8,
    ) -> [u8; 2 * CQE_SIZE] {
        let completions = self.read::<{ 2 * CQE_SIZE }>(CQ_RING);
        let (receive_slot, send_slot) = if completions[63] >> 4 == 2 {
            (0, 1)
        } else {
            (1, 0)
        };
        self.assert_receive_cqe(receive_slot, source, receive_wqe, owner);
        self.assert_send_cqe(send_slot, send_wqe, owner);
        completions
    }
}

#[test]
fn management_receive_publishes_a_cqe_and_notifies_the_armed_cq() {
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(1);
    let mut interrupt = guest.arm_completion_interrupt();
    let mut signal = [0; 8];
    assert_eq!(
        interrupt.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );

    let packet = [0x5a; MAD_SIZE];
    assert!(guest.deliver(0x1234, &packet));
    let received = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS);
    assert_eq!(&received[..GRH_SIZE], &[0; GRH_SIZE]);
    assert_eq!(&received[GRH_SIZE..], &packet);
    guest.assert_receive_cqe(0, (0x1234, 1), 0, 0);

    let event = guest.read::<64>(EQ_RING);
    assert_eq!(event[1], 0); // CQ completion event.
    assert_eq!(word(&event, 56), guest.cq);
    assert_eq!(event[63], 0);
    interrupt.read_exact(&mut signal).unwrap();
    assert_eq!(u64::from_ne_bytes(signal), 1);
}

#[test]
fn management_queue_releases_cq_and_pd_only_after_their_dependents() {
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    let cq = object_command(guest.cq);
    let qp = object_command(guest.qp);
    let pd = object_command(guest.pd);
    let mkey = object_command(guest.lkey >> 8); // Exclude the low-byte key tag.

    assert_eq!(guest.rdma.destroy_cq(&cq), STATUS_BAD_PARAM, "CQ in use");
    assert_eq!(guest.rdma.deallocate_pd(&pd), STATUS_BAD_PARAM, "PD in use");

    // The rejected commands must leave the queue and its DMA key usable.
    guest.post_receives(2);
    let source_lid = 0x1234;
    let packet = [0x5a; MAD_SIZE];
    assert!(guest.deliver(source_lid, &packet));
    assert_eq!(
        &guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS)[GRH_SIZE..],
        &packet
    );
    guest.assert_receive_cqe(0, (source_lid, 1), 0, 0);
    guest
        .memory
        .write_all_at(&1u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();

    assert_eq!(guest.rdma.destroy_qp(&qp), 0);
    assert!(!guest.deliver(source_lid, &packet));
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + BUFFER_STRIDE),
        [0; RECEIVE_SIZE]
    );
    assert_eq!(guest.rdma.destroy_cq(&cq), 0);
    assert!(!guest.rdma.eq_in_use(guest.eq));

    assert_eq!(
        guest.rdma.deallocate_pd(&pd),
        STATUS_BAD_PARAM,
        "the memory key still references the PD"
    );
    assert_eq!(guest.rdma.destroy_mkey(&mkey), 0);
    assert_eq!(guest.rdma.deallocate_pd(&pd), 0);
    assert_eq!(guest.rdma.deallocate_pd(&pd), STATUS_BAD_PARAM);
}

#[test]
fn full_cq_preserves_unread_completions_until_the_guest_advances_the_consumer() {
    let mut guest = ManagementQueue::new(ManagementQp::GeneralServices);
    guest.post_receives(3);
    assert!(guest.deliver(0x101, &[1; MAD_SIZE]));
    assert!(guest.deliver(0x102, &[2; MAD_SIZE]));
    guest.assert_receive_cqe(0, (0x101, 1), 0, 0);
    guest.assert_receive_cqe(1, (0x102, 1), 1, 0);
    let unread = guest.read::<{ 2 * CQE_SIZE }>(CQ_RING);

    let packet = [3; MAD_SIZE];
    assert!(!guest.deliver(0x103, &packet));
    assert_eq!(guest.read::<{ 2 * CQE_SIZE }>(CQ_RING), unread);
    let third_buffer = RECEIVE_BUFFERS + 2 * BUFFER_STRIDE;
    assert_eq!(guest.read::<RECEIVE_SIZE>(third_buffer), [0; RECEIVE_SIZE]);

    guest
        .memory
        .write_all_at(&1u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    assert!(guest.deliver(0x103, &packet));
    guest.assert_receive_cqe(0, (0x103, 1), 2, 1);
    assert_eq!(
        guest.read::<CQE_SIZE>(CQ_RING + CQE_SIZE as u64),
        unread[CQE_SIZE..]
    );
    assert_eq!(
        &guest.read::<RECEIVE_SIZE>(third_buffer)[GRH_SIZE..],
        &packet
    );
}

#[test]
fn smp_send_returns_switch_node_info_and_completes_once() {
    let mut guest = ManagementQueue::new(ManagementQp::SubnetManagement);
    let mut management = ManagementPort::default();
    guest.post_receives(2);
    let mut interrupt = guest.arm_completion_interrupt();

    // A directed-route NodeInfo GET on the standalone CX7 link to switch port 1.
    let mut request = [0; MAD_SIZE];
    request[..4].copy_from_slice(&[1, 0x81, 1, 1]);
    request[6..8].copy_from_slice(&[1, 1]);
    request[8..16].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_be_bytes());
    request[16..18].copy_from_slice(&0x0011u16.to_be_bytes());
    request[32..36].fill(0xff); // Permissive source and destination LIDs.
    request[129] = 1;
    guest.post_management_send(0, &request, (0xffff, 0)); // Permissive LID and QP0.
    guest.ring_send_doorbell(&mut management).unwrap();

    let received = guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS);
    let reply = &received[GRH_SIZE..];
    assert_eq!(&received[..GRH_SIZE], &[0; GRH_SIZE]);
    assert_eq!(&reply[..6], &[1, 0x81, 1, 0x81, 0x80, 0]);
    assert_eq!(&reply[8..18], &request[8..18]);
    assert_eq!(reply[66], 2); // Switch node type.
    assert_eq!(dword(reply, 76), 0x0200_0000_0000_0100);
    assert_eq!(reply[193], 1); // Return path starts on switch port 1.

    let completions = guest.assert_management_cqes((0, 0), (0, 0), 0);

    let mut signal = [0; 8];
    interrupt.read_exact(&mut signal).unwrap();
    assert_eq!(u64::from_ne_bytes(signal), 1);

    // Free CQ space and leave the next receive posted so a repeated send could
    // create observable writes if the consumer failed to advance.
    guest
        .memory
        .write_all_at(&2u32.to_be_bytes(), CQ_DOORBELL_RECORD)
        .unwrap();
    guest.ring_send_doorbell(&mut management).unwrap();
    assert_eq!(guest.read::<{ 2 * CQE_SIZE }>(CQ_RING), completions);
    assert_eq!(
        guest.read::<RECEIVE_SIZE>(RECEIVE_BUFFERS + BUFFER_STRIDE),
        [0; RECEIVE_SIZE]
    );
    assert_eq!(
        interrupt.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}
