/* SPDX-License-Identifier: MIT */

use super::*;

pub(super) struct GuestQueue {
    pub(super) file: File,
    dma: DmaMappings,
    gsp: Gsp,
    sequence: u32,
    status_slot: u32,
}

impl GuestQueue {
    pub(super) fn new(file: File, dma: DmaMappings, gsp: Gsp) -> Self {
        Self {
            file,
            dma,
            gsp,
            sequence: 2,
            status_slot: 1, // The guest has consumed INIT_DONE in slot 0.
        }
    }

    pub(super) fn submit(
        &mut self,
        function: u32,
        payload: &[u8],
        trailing_params: &[u8],
    ) -> [u8; PAGE] {
        // Match the boot fixture's command order, including its noncontiguous pages.
        let command_pages = [5, 4, 6];
        let command_slot = self.sequence as usize % command_pages.len();
        let next_command = ((command_slot + 1) % command_pages.len()) as u32;
        let mut request = rpc(function, self.sequence);
        let body_offset = RPC_OFFSET + RPC_HEADER_SIZE;
        let end = body_offset + payload.len();
        request[body_offset..end].copy_from_slice(payload);
        request[end..end + trailing_params.len()].copy_from_slice(trailing_params);
        put_word(&mut request, 32, 0);
        put_word(
            &mut request,
            RPC_OFFSET + 8,
            (RPC_HEADER_SIZE + payload.len()) as u32,
        );
        put_word(&mut request, RPC_SEQUENCE, self.sequence);
        let sum = checksum(&request[..end.next_multiple_of(8)]);
        put_word(&mut request, 32, sum);
        self.file
            .write_all_at(&request, (command_pages[command_slot] * PAGE) as u64)
            .unwrap();
        self.file
            .write_all_at(
                &next_command.to_le_bytes(),
                (COMMAND + TX_WRITE_INDEX) as u64,
            )
            .unwrap();
        let reply = self.receive_status();
        assert_eq!(word(&reply, RPC_SEQUENCE), self.sequence);
        assert_eq!(word(&reply, RPC_OFFSET + 12), function);
        assert_eq!(word(&reply, RPC_RESULT), NV_OK);
        self.sequence += 1;
        reply
    }

    pub(super) fn receive_status(&mut self) -> [u8; PAGE] {
        // Tell GSP the guest consumed the previous record before polling for the next one.
        let status_slot = self.status_slot;
        self.file
            .write_all_at(
                &status_slot.to_le_bytes(),
                (COMMAND + RX_HEADER_OFFSET) as u64,
            )
            .unwrap();
        self.gsp.service_commands(&self.dma).unwrap();

        let next_slot = (status_slot + 1) % 2;
        assert_eq!(self.status_write_index(), next_slot);
        let reply = self.read_status_slot(status_slot);
        self.status_slot = next_slot;
        reply
    }

    pub(super) fn assert_status_backpressure(&mut self, unread: &[u8; PAGE]) {
        let write_slot = self.status_slot;
        let unread_slot = (write_slot + 1) % 2;
        assert_eq!(self.status_write_index(), write_slot);
        assert_eq!(&self.read_status_slot(unread_slot), unread);

        // Poll GSP without advancing the guest's status consumer.
        let error = self.gsp.service_commands(&self.dma).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::WouldBlock);
        assert_eq!(self.status_write_index(), write_slot);
        assert_eq!(&self.read_status_slot(unread_slot), unread);
    }

    fn status_write_index(&self) -> u32 {
        let mut write_index = [0; 4];
        self.file
            .read_exact_at(&mut write_index, (STATUS + TX_WRITE_INDEX) as u64)
            .unwrap();
        u32::from_le_bytes(write_index)
    }

    fn read_status_slot(&self, slot: u32) -> [u8; PAGE] {
        let mut reply = [0; PAGE];
        self.file
            .read_exact_at(&mut reply, (STATUS + (1 + slot as usize) * PAGE) as u64)
            .unwrap();
        reply
    }

    pub(super) fn control(&mut self, client: u32, object: u32, command: u32, params: &[u8]) -> u32 {
        let reply = self.control_reply(client, object, command, params);
        word(&reply, RPC_OFFSET + RPC_HEADER_SIZE + 12)
    }

    pub(super) fn control_reply(
        &mut self,
        client: u32,
        object: u32,
        command: u32,
        params: &[u8],
    ) -> [u8; PAGE] {
        let mut body = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut body, 0, client);
        put_word(&mut body, 4, object);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(params);
        let reply = self.submit(GSP_RM_CONTROL, &body, &[]);
        let header = &reply[RPC_OFFSET + RPC_HEADER_SIZE..];
        assert_eq!(word(header, 8), command);
        reply
    }
}
