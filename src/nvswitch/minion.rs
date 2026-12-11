/* SPDX-License-Identifier: MIT */

use crate::fabric::SwitchEndpoint;

// Four firmware channels per MINION, independent of the port number in PCI.
const INTERRUPT_STATUS: u64 = 0x2810;
const STALL_ENABLE: u64 = 0x2818;
const COMMAND: u64 = 0x2900;
const COMMAND_DATA: u64 = 0x2920;
const DATA_STATUS: u64 = 0x2980;
const DATA_STATUS_DATA: u64 = 0x29c0;
const LINK_INTERRUPT: u64 = 0x2a00;
const READY: u32 = 1 << 31;
const FAULT: u32 = 1 << 30;
const TRANSFER_COMPLETE: u32 = 1 << 25;
const TRANSFER_FAILED: u32 = 1 << 26;
const INBAND_AVAILABLE: u32 = 0x22;

#[derive(Default)]
pub(super) struct Minion {
    interrupt_enable: u32,
    ports: [Port; 4],
}

#[derive(Default)]
struct Port {
    command: u32,
    data: u32,
    status_index: u8,
    status_data: u32,
    buffer_ready: u32,
    rx: Vec<u8>,
    rx_index: usize,
    tx: Vec<u8>,
    tx_size: usize,
}

impl Minion {
    pub(super) fn read(&self, group: usize, offset: u64, switch: &SwitchEndpoint) -> Option<u32> {
        let pending = (switch.pending_inband_ports() >> (group * 4)) as u32 & 0xf;
        match offset {
            INTERRUPT_STATUS => return Some(pending << 16),
            STALL_ENABLE => return Some(self.interrupt_enable),
            _ => {}
        }
        for base in [
            COMMAND,
            COMMAND_DATA,
            DATA_STATUS,
            DATA_STATUS_DATA,
            LINK_INTERRUPT,
        ] {
            if let Some(lane) = super::word_index(offset, base, self.ports.len()) {
                let port = &self.ports[lane];
                return Some(match base {
                    COMMAND => port.command | READY,
                    COMMAND_DATA => port.data,
                    DATA_STATUS => READY | (u32::from(port.status_index) << 16),
                    DATA_STATUS_DATA => port.status_data,
                    LINK_INTERRUPT if pending & (1 << lane) != 0 => READY | INBAND_AVAILABLE,
                    LINK_INTERRUPT => 0,
                    _ => unreachable!(),
                });
            }
        }
        None
    }

    pub(super) fn write(
        &mut self,
        group: usize,
        offset: u64,
        value: u32,
        switch: &SwitchEndpoint,
    ) -> bool {
        if offset == STALL_ENABLE {
            self.interrupt_enable = value;
            return true;
        }
        for base in [COMMAND, COMMAND_DATA, DATA_STATUS, LINK_INTERRUPT] {
            if let Some(lane) = super::word_index(offset, base, self.ports.len()) {
                let number = (group * 4 + lane) as u8;
                let port = &mut self.ports[lane];
                match base {
                    COMMAND => port.execute(value as u8, number, switch),
                    COMMAND_DATA => port.data = value,
                    DATA_STATUS => port.status_index = (value >> 16) as u8,
                    LINK_INTERRUPT if value & READY != 0 => switch.acknowledge_inband(number),
                    LINK_INTERRUPT => {}
                    _ => unreachable!(),
                }
                return true;
            }
        }
        false
    }
}

impl Port {
    fn execute(&mut self, opcode: u8, number: u8, switch: &SwitchEndpoint) {
        let succeeded = match opcode {
            0x00 => true, // NOP also clears a previous command fault.
            0x70 => true, // DLSTAT_CLR_DLERRCNT. The model has no physical link errors.
            0x30 => {
                if let Some(packet) = switch.receive_probe(number) {
                    self.rx = packet;
                    self.rx_index = 0;
                    // Size minus one and the START|END flags of a single transfer.
                    self.data = (self.rx.len() as u32 - 1) | (5 << 16);
                    true
                } else {
                    false
                }
            }
            0x31 if self.rx_index < self.rx.len() => {
                let bytes = &self.rx[self.rx_index..];
                let count = bytes.len().min(4);
                let mut word = [0; 4];
                word[..count].copy_from_slice(&bytes[..count]);
                self.data = u32::from_le_bytes(word);
                self.rx_index += count;
                true
            }
            0x32 if self.rx_index == self.rx.len() && !self.rx.is_empty() => {
                self.rx.clear();
                true
            }
            0x33 if (self.data >> 16) as u8 == 5 => {
                self.tx.clear();
                self.tx_size = (self.data & 0xff) as usize + 1;
                self.status_data = 0;
                true
            }
            0x34 if self.tx.len() < self.tx_size => {
                let count = (self.tx_size - self.tx.len()).min(4);
                self.tx.extend_from_slice(&self.data.to_le_bytes()[..count]);
                true
            }
            0x35 if self.tx.len() == self.tx_size && self.tx_size != 0 => {
                let packet = std::mem::take(&mut self.tx);
                self.tx_size = 0;
                self.status_data = if switch.reply_to_probe(number, packet) {
                    TRANSFER_COMPLETE
                } else {
                    TRANSFER_FAILED
                };
                true
            }
            0x36 => {
                self.rx.clear();
                true
            }
            0x37 => {
                self.tx.clear();
                self.tx_size = 0;
                self.status_data = TRANSFER_COMPLETE;
                true
            }
            0x60 if self.data & !3 == 0 => {
                self.buffer_ready |= self.data;
                true
            }
            _ => {
                log::debug!(
                    "Unimplemented or invalid MINION command {opcode:#04x} on port {number}"
                );
                false
            }
        };
        self.command = u32::from(opcode) | if succeeded { 0 } else { FAULT };
    }
}
