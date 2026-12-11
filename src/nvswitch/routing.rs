/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;

// dev_ingress_ip.h. Each port has an address/selector register, a separate
// multicast address register, and six data words per routing entry.
const ADDRESS: u64 = 0x1080;
const MULTICAST_ADDRESS: u64 = 0x1084;
const REMAP_DATA: u64 = 0x1090;
const RID_DATA: u64 = 0x10b0;
const RLAN_DATA: u64 = 0x10d0;
const MULTICAST_DATA: u64 = 0x10f0;
const ADDRESS_MASK: u32 = 0x3fff;
const SELECTOR_MASK: u32 = 0x7 << 16;
const AUTO_INCREMENT: u32 = 1 << 31;
const TABLE_DEPTHS: [u32; 6] = [4096, 2048, 2048, 64, 64, 128];
const MULTICAST_TABLE: usize = 5;

#[derive(Default)]
pub(super) struct Routing {
    address: u32,
    multicast_address: u32,
    entries: [BTreeMap<u16, [u32; 6]>; TABLE_DEPTHS.len()],
}

impl Routing {
    pub(super) fn read(&self, register: u64) -> Option<u32> {
        match register {
            ADDRESS => Some(self.address),
            MULTICAST_ADDRESS => Some(self.multicast_address),
            _ => {
                let (table, word, address) = self.data_location(register)?;
                let index = (address & ADDRESS_MASK) as u16;
                Some(
                    self.entries[table]
                        .get(&index)
                        .map_or(0, |entry| entry[word]),
                )
            }
        }
    }

    pub(super) fn write(&mut self, register: u64, value: u32) -> bool {
        match register {
            ADDRESS => self.address = value & (ADDRESS_MASK | SELECTOR_MASK | AUTO_INCREMENT),
            MULTICAST_ADDRESS => self.multicast_address = value & (0x7f | AUTO_INCREMENT),
            _ => {
                let Some((table, word, address)) = self.data_location(register) else {
                    return false;
                };
                let index = address & ADDRESS_MASK;
                let depth = TABLE_DEPTHS[table];
                if index < depth {
                    self.entries[table].entry(index as u16).or_default()[word] = value;
                    // The driver commits the entry by writing the first word last.
                    if word == 0 && address & AUTO_INCREMENT != 0 {
                        let next = (address & !ADDRESS_MASK) | ((index + 1) % depth);
                        if table == MULTICAST_TABLE {
                            self.multicast_address = next;
                        } else {
                            self.address = next;
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn initialize(&mut self, value: u32) {
        // Remap, requester ID, LAN and multicast RAM each have a clear bit.
        for (bank, bit) in [9, 10, 11, 9, 9, 12].into_iter().enumerate() {
            if value & (1 << bit) != 0 {
                self.entries[bank].clear();
            }
        }
    }

    fn data_location(&self, offset: u64) -> Option<(usize, usize, u32)> {
        let selected = ((self.address & SELECTOR_MASK) >> 16) as usize;
        for (base, table, address) in [
            (REMAP_DATA, selected, self.address),
            (RID_DATA, 1, self.address),
            (RLAN_DATA, 2, self.address),
            (MULTICAST_DATA, MULTICAST_TABLE, self.multicast_address),
        ] {
            let uses_remap = base == REMAP_DATA && matches!(selected, 0 | 3 | 4);
            let uses_selected_bank = base != REMAP_DATA && selected == table;
            if base == MULTICAST_DATA || uses_remap || uses_selected_bank {
                if let Some(word) = super::word_index(offset, base, 6) {
                    return Some((table, word, address));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_entries_use_the_selected_port_ram_and_increment_on_word_zero() {
        let mut ram = Routing::default();
        let address = (2 << 16) | 7;
        assert!(ram.write(ADDRESS, AUTO_INCREMENT | address));
        assert!(ram.write(RLAN_DATA + 4, 0x1234));
        assert_eq!(ram.read(ADDRESS), Some(AUTO_INCREMENT | address));
        assert!(ram.write(RLAN_DATA, 0x124));
        assert_eq!(ram.read(ADDRESS), Some(AUTO_INCREMENT | (address + 1)));
        assert_eq!(ram.read(RLAN_DATA), Some(0));
        assert!(ram.write(ADDRESS, address));
        assert_eq!(ram.read(RLAN_DATA), Some(0x124));
        assert_eq!(ram.read(RLAN_DATA + 4), Some(0x1234));
        ram.initialize(1 << 11);
        assert_eq!(ram.read(RLAN_DATA), Some(0));
    }
}
