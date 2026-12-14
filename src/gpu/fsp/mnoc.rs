/* SPDX-License-Identifier: MIT */

use std::collections::VecDeque;

use crate::dma::DmaMappings;

use super::Mailbox;

// GR100 uses FSP MNOC port 2. These addresses are the aperture at
// NV_PFSP_MNOC_RX_FIFO_DATA(0) plus the port's dev_mnoc_pri_zb.h offsets.
const FROM_FSP_INFO: u64 = 0x8f1f1c;
const FROM_FSP_DATA: u64 = 0x8f1f20;
const TO_FSP_INFO: u64 = 0x8f1f9c;
const TO_FSP_DATA: u64 = 0x8f1fa0;
const MESSAGE_SIZE: u32 = (1 << 20) - 1;
const TRIGGER: u32 = 1 << 20;
const READY: u32 = 1 << 24;
const CREDIT: u32 = 1 << 26;
const MAX_PACKET_BYTES: usize = 1024;

#[derive(Default)]
pub(super) struct Mnoc {
    request: Vec<u32>,
    request_words: usize,
    response: VecDeque<u32>,
}

impl Mailbox {
    pub(super) fn read_mnoc(&mut self, offset: u64) -> Option<u32> {
        match offset {
            FROM_FSP_INFO => {
                let bytes = (self.mnoc.response.len() * size_of::<u32>()) as u32;
                Some(if bytes == 0 { 0 } else { READY | bytes })
            }
            FROM_FSP_DATA => Some(self.mnoc.response.pop_front().unwrap_or_default()),
            TO_FSP_INFO => Some(READY | CREDIT),
            _ => None,
        }
    }

    pub(super) fn write_mnoc(&mut self, offset: u64, value: u32, dma: &DmaMappings) -> bool {
        match offset {
            TO_FSP_INFO if value & TRIGGER != 0 => {
                let bytes = (value & MESSAGE_SIZE) as usize;
                self.mnoc.request.clear();
                self.mnoc.request_words = if (2 * size_of::<u32>()..=MAX_PACKET_BYTES)
                    .contains(&bytes)
                    && bytes.is_multiple_of(size_of::<u32>())
                {
                    bytes / size_of::<u32>()
                } else {
                    0
                };
            }
            TO_FSP_DATA if self.mnoc.request_words > 0 => {
                self.mnoc.request.push(value);
                if self.mnoc.request.len() == self.mnoc.request_words {
                    let request = std::mem::take(&mut self.mnoc.request);
                    self.mnoc.request_words = 0;
                    if let Some(response) = self.reply_to_packet(&request, dma) {
                        self.mnoc.response.extend(response);
                    }
                }
            }
            FROM_FSP_INFO | TO_FSP_INFO | TO_FSP_DATA => {}
            _ => return false,
        }
        true
    }
}
