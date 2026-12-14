/* SPDX-License-Identifier: MIT */

use crate::fabric::GpuEndpoint;

use super::*;

// LS10 MINION group 10 serves ports 40 through 43. The H100 fixture connects
// GPU 0 link 3 to lane 1 and GPU 1 link 15 to lane 2 on switch 0.
const GROUP_BASE: u64 = 0x440000 + 10 * 0x4000;
const LANES: [u64; 2] = [1, 2];
const INTERRUPT_STATUS: u64 = 0x2810;
const BOOT_STATUS: u64 = 0x2830;
const COMMAND: u64 = 0x2900;
const COMMAND_DATA: u64 = 0x2920;
const DATA_STATUS_DATA: u64 = 0x29c0;
const LINK_INTERRUPT: u64 = 0x2a00;
const READY: u32 = 1 << 31;
const INBAND_AVAILABLE: u32 = 0x22;
const TRANSFER_COMPLETE: u32 = 1 << 25;
const START_END_FLAGS: u32 = 5 << 16;
const RECEIVE_START: u8 = 0x30;
const RECEIVE_WORD: u8 = 0x31;
const RECEIVE_DONE: u8 = 0x32;
const SEND_START: u8 = 0x33;
const SEND_WORD: u8 = 0x34;
const SEND_DONE: u8 = 0x35;
const PROBE_HEADER_BYTES: usize = 28;
const PROBE_RESPONSE_BYTES: usize = 102;

struct MinionGuest {
    switch: Ls10,
    dma: DmaMappings,
}

impl MinionGuest {
    fn with_pending_probes() -> (Self, [GpuEndpoint; 2]) {
        let fabric = Arc::new(HgxFabric::default());
        let mut switch = Ls10::new();
        switch.connect_fabric(fabric.switch(0));
        let mut guest = Self {
            switch,
            dma: DmaMappings::default(),
        };
        assert_eq!(guest.read(BOOT_STATUS), 1);
        let gpus = [fabric.gpu(0), fabric.gpu(1)];
        gpus[0].enable_links(1 << 3);
        gpus[1].enable_links(1 << 15);
        assert!(gpus[0].start_probe(0x100, [0x11; 16], 0));
        assert!(gpus[1].start_probe(0x200, [0x22; 16], 0));
        (guest, gpus)
    }

    fn read(&mut self, register: u64) -> u32 {
        read_word(&mut self.switch, GROUP_BASE + register)
    }

    fn write(&mut self, register: u64, value: u32) {
        self.switch
            .write(GROUP_BASE + register, &value.to_le_bytes(), &self.dma);
    }

    fn command(&mut self, lane: u64, opcode: u8) {
        let offset = COMMAND + lane * 4;
        self.write(offset, u32::from(opcode));
        assert_eq!(self.read(offset), READY | u32::from(opcode));
    }

    fn receive_probe(&mut self, lane: u64) -> Vec<u8> {
        self.command(lane, RECEIVE_START);
        let descriptor = self.read(COMMAND_DATA + lane * 4);
        assert_eq!(descriptor & !0xff, START_END_FLAGS);
        let mut packet = vec![0; (descriptor & 0xff) as usize + 1];
        for bytes in packet.chunks_mut(4) {
            self.command(lane, RECEIVE_WORD);
            let word = self.read(COMMAND_DATA + lane * 4).to_le_bytes();
            bytes.copy_from_slice(&word[..bytes.len()]);
        }
        self.command(lane, RECEIVE_DONE);
        packet
    }

    fn send_response(&mut self, lane: u64, packet: &[u8]) {
        self.write(
            COMMAND_DATA + lane * 4,
            START_END_FLAGS | (packet.len() as u32 - 1),
        );
        self.command(lane, SEND_START);
        for bytes in packet.chunks(4) {
            let mut word = [0; 4];
            word[..bytes.len()].copy_from_slice(bytes);
            self.write(COMMAND_DATA + lane * 4, u32::from_le_bytes(word));
            self.command(lane, SEND_WORD);
        }
        self.command(lane, SEND_DONE);
    }
}

#[test]
fn minion_reads_the_full_probe_and_acknowledges_only_the_addressed_lane() {
    let (mut guest, gpus) = MinionGuest::with_pending_probes();
    let [first, second] = LANES;
    let first_pending = 1 << (16 + first);
    let second_pending = 1 << (16 + second);
    assert_eq!(guest.read(INTERRUPT_STATUS), first_pending | second_pending);
    for lane in LANES {
        assert_eq!(
            guest.read(LINK_INTERRUPT + lane * 4),
            READY | INBAND_AVAILABLE
        );
    }

    let first_probe = gpus[0].pending_probe().unwrap();
    assert_eq!(guest.receive_probe(first), first_probe);
    assert_eq!(guest.read(INTERRUPT_STATUS), first_pending | second_pending);
    guest.write(LINK_INTERRUPT + first * 4, READY);
    assert_eq!(guest.read(LINK_INTERRUPT + first * 4), 0);
    assert_eq!(
        guest.read(LINK_INTERRUPT + second * 4),
        READY | INBAND_AVAILABLE
    );
    assert_eq!(guest.read(INTERRUPT_STATUS), second_pending);

    let second_probe = gpus[1].pending_probe().unwrap();
    assert_eq!(guest.receive_probe(second), second_probe);
    guest.write(LINK_INTERRUPT + second * 4, READY);
    assert_eq!(guest.read(INTERRUPT_STATUS), 0);
}

#[test]
fn minion_transmits_a_probe_response_to_its_originating_gpu() {
    let (mut guest, gpus) = MinionGuest::with_pending_probes();
    let [first, second] = LANES;
    let other_probe = gpus[0].pending_probe().unwrap();
    let request = guest.receive_probe(second);
    guest.write(LINK_INTERRUPT + second * 4, READY);

    let mut response = request[..PROBE_HEADER_BYTES].to_vec();
    response[14..16].copy_from_slice(&1u16.to_le_bytes()); // GPU probe response.
    response[16..20].copy_from_slice(&(PROBE_RESPONSE_BYTES as u32).to_le_bytes());
    response.resize(PROBE_HEADER_BYTES + PROBE_RESPONSE_BYTES, 0);
    // A recognizable partial final word detects either truncation or a padded transfer.
    response[PROBE_HEADER_BYTES + PROBE_RESPONSE_BYTES - 2..].copy_from_slice(&[0x5a, 0xa5]);
    guest.send_response(second, &response);

    assert_eq!(guest.read(DATA_STATUS_DATA + second * 4), TRANSFER_COMPLETE);
    assert_eq!(guest.read(DATA_STATUS_DATA + first * 4), 0);
    assert_eq!(gpus[1].take_probe_response(), Some(response));
    assert_eq!(gpus[0].take_probe_response(), None);
    assert_eq!(gpus[0].pending_probe(), Some(other_probe));
    assert_eq!(guest.read(INTERRUPT_STATUS), 1 << (16 + first));
}
