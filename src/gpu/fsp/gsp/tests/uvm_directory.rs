/* SPDX-License-Identifier: MIT */

use super::*;

const NV01_ROOT: u32 = 0;
const NV01_DEVICE_0: u32 = 0x80;
const FERMI_VASPACE_A: u32 = 0x90f1;
const VASPACE_UVM: u32 = (1 << 3) | (1 << 6);
const VASPACE_COPY_RESERVED_PDES: u32 = 0x90f1_0106;
const SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
const UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;
const RM_DIRECTORY: usize = PAGES * PAGE;
const UVM_DIRECTORY: usize = RM_DIRECTORY + PAGE;
const SECOND_UVM_DIRECTORY: usize = UVM_DIRECTORY + PAGE;
const RM_ENTRIES: [u64; 2] = [0x3002, 0x4002];
const UVM_ENTRIES: [u64; 2] = [0, 0x5002];
const SECOND_UVM_ENTRIES: [u64; 2] = [0, 0x6002];

#[derive(Clone, Copy)]
struct VaSpace {
    client: u32,
    device: u32,
    handle: u32,
}

const ORIGINAL: VaSpace = VaSpace {
    client: 0xc123_0001,
    device: 0xc123_0002,
    handle: 0xc123_0003,
};
const ALIAS: VaSpace = VaSpace {
    client: 0xc124_0001,
    device: 0xc124_0002,
    handle: 0xc124_0003,
};
const SECOND_ALIAS: VaSpace = VaSpace {
    handle: 0xc124_0004,
    ..ALIAS
};

struct DirectoryGuest {
    file: File,
    dma: DmaMappings,
    gsp: Gsp,
    sequence: u32,
}

impl DirectoryGuest {
    fn new() -> Self {
        let access = DmaMapFlags::READ | DmaMapFlags::WRITE;
        let (args, file, mut dma) = boot_memory(access);
        file.set_len((SECOND_UVM_DIRECTORY + PAGE) as u64).unwrap();
        dma.map(
            access,
            RM_DIRECTORY as u64,
            BASE + RM_DIRECTORY as u64,
            (3 * PAGE) as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        for (offset, entries) in [
            (RM_DIRECTORY, RM_ENTRIES),
            (UVM_DIRECTORY, UVM_ENTRIES),
            (SECOND_UVM_DIRECTORY, SECOND_UVM_ENTRIES),
        ] {
            for (index, entry) in entries.into_iter().enumerate() {
                file.write_all_at(&entry.to_le_bytes(), (offset + 8 * index) as u64)
                    .unwrap();
            }
        }
        let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        let mut guest = Self {
            file,
            dma,
            gsp,
            sequence: 2,
        };
        for space in [ORIGINAL, ALIAS] {
            guest.allocate(space.client, 0, 0, NV01_ROOT, &[0; 120]);
            guest.allocate(
                space.client,
                space.client,
                space.device,
                NV01_DEVICE_0,
                &[0; 56],
            );
        }
        let mut vaspace_params = [0; 56];
        put_word(&mut vaspace_params, 4, VASPACE_UVM);
        guest.allocate(
            ORIGINAL.client,
            ORIGINAL.device,
            ORIGINAL.handle,
            FERMI_VASPACE_A,
            &vaspace_params,
        );
        guest.register_rm_directory();
        for alias in [ALIAS, SECOND_ALIAS] {
            let mut request = [0; 28];
            put_word(&mut request, 0, alias.client);
            put_word(&mut request, 4, alias.device);
            put_word(&mut request, 8, alias.handle);
            put_word(&mut request, 12, ORIGINAL.client);
            put_word(&mut request, 16, ORIGINAL.handle);
            let reply = guest.submit(DUP_OBJECT, &request, &[]);
            assert_eq!(word(&reply, RPC_OFFSET + RPC_HEADER_SIZE + 24), NV_OK);
        }
        guest
    }

    fn submit(&mut self, function: u32, payload: &[u8], allocation_params: &[u8]) -> [u8; PAGE] {
        // Match the boot fixture's command order, including its noncontiguous pages.
        let command_pages = [5, 4, 6];
        let command_slot = self.sequence as usize % command_pages.len();
        let next_command = ((command_slot + 1) % command_pages.len()) as u32;
        // The first status slot holds INIT_DONE. Consume the previous record before each request.
        let status_slot = (self.sequence - 1) % 2;

        let mut request = rpc(function, self.sequence);
        let body_offset = RPC_OFFSET + RPC_HEADER_SIZE;
        let end = body_offset + payload.len();
        request[body_offset..end].copy_from_slice(payload);
        request[end..end + allocation_params.len()].copy_from_slice(allocation_params);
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
        self.file
            .write_all_at(
                &status_slot.to_le_bytes(),
                (COMMAND + RX_HEADER_OFFSET) as u64,
            )
            .unwrap();
        self.gsp.service_commands(&self.dma).unwrap();

        let mut reply = [0; PAGE];
        self.file
            .read_exact_at(
                &mut reply,
                (STATUS + (1 + status_slot as usize) * PAGE) as u64,
            )
            .unwrap();
        assert_eq!(word(&reply, RPC_SEQUENCE), self.sequence);
        assert_eq!(word(&reply, RPC_OFFSET + 12), function);
        assert_eq!(word(&reply, RPC_RESULT), NV_OK);
        self.sequence += 1;
        reply
    }

    fn allocate(&mut self, client: u32, parent: u32, object: u32, class: u32, params: &[u8]) {
        let mut header = [0; 32];
        put_word(&mut header, 0, client);
        put_word(&mut header, 4, parent);
        put_word(&mut header, 8, object);
        put_word(&mut header, 12, class);
        put_word(&mut header, 20, params.len() as u32);
        let reply = self.submit(GSP_RM_ALLOC, &header, params);
        assert_eq!(word(&reply, RPC_OFFSET + RPC_HEADER_SIZE + 16), NV_OK);
    }

    fn control(&mut self, client: u32, object: u32, command: u32, params: &[u8]) -> u32 {
        let mut body = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut body, 0, client);
        put_word(&mut body, 4, object);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(params);
        let reply = self.submit(GSP_RM_CONTROL, &body, &[]);
        let header = &reply[RPC_OFFSET + RPC_HEADER_SIZE..];
        assert_eq!(word(header, 8), command);
        word(header, 12)
    }

    fn register_rm_directory(&mut self) {
        let mut params = [0; global_va::PARAMS_SIZE];
        params[8..16].copy_from_slice(&(1u64 << 21).to_le_bytes());
        params[24..32].copy_from_slice(&((1u64 << 29) - 1).to_le_bytes());
        put_word(&mut params, 32, 1);
        params[40..48].copy_from_slice(&(BASE + RM_DIRECTORY as u64).to_le_bytes());
        params[48..56].copy_from_slice(&16u64.to_le_bytes());
        put_word(&mut params, 56, 4); // Coherent system memory.
        params[60] = 56; // Top-level directory shift.
        assert_eq!(
            self.control(
                ORIGINAL.client,
                ORIGINAL.handle,
                VASPACE_COPY_RESERVED_PDES,
                &params
            ),
            NV_OK
        );
    }

    fn bind(&mut self, space: VaSpace, directory: usize) -> u32 {
        let mut params = [0; 32];
        params[..8].copy_from_slice(&(BASE + directory as u64).to_le_bytes());
        put_word(&mut params, 8, 2);
        put_word(&mut params, 12, (1 << 3) | 1); // External directory in system memory.
        put_word(&mut params, 16, space.handle);
        self.control(space.client, space.device, SET_PAGE_DIRECTORY, &params)
    }

    fn unbind(&mut self, space: VaSpace) -> u32 {
        let mut params = [0; 8];
        put_word(&mut params, 0, space.handle);
        self.control(space.client, space.device, UNSET_PAGE_DIRECTORY, &params)
    }

    fn directory_entries(&self, directory: usize) -> [u64; 2] {
        let mut bytes = [0; 16];
        self.file
            .read_exact_at(&mut bytes, directory as u64)
            .unwrap();
        [double_word(&bytes, 0), double_word(&bytes, 8)]
    }
}

#[test]
fn uvm_binding_preserves_the_rm_entry_and_is_shared_by_vaspace_aliases() {
    let mut guest = DirectoryGuest::new();
    assert_eq!(guest.bind(ORIGINAL, UVM_DIRECTORY), NV_OK);
    assert_eq!(guest.directory_entries(RM_DIRECTORY), RM_ENTRIES);
    assert_eq!(
        guest.directory_entries(UVM_DIRECTORY),
        [RM_ENTRIES[0], UVM_ENTRIES[1]]
    );

    assert_eq!(guest.unbind(ALIAS), NV_OK);
    assert_eq!(guest.bind(SECOND_ALIAS, SECOND_UVM_DIRECTORY), NV_OK);
    assert_eq!(
        guest.directory_entries(SECOND_UVM_DIRECTORY),
        [RM_ENTRIES[0], SECOND_UVM_ENTRIES[1]]
    );
    assert_eq!(guest.unbind(ORIGINAL), NV_OK);
}

#[test]
fn repeated_uvm_bind_and_unbind_leave_the_directory_state_intact() {
    let mut guest = DirectoryGuest::new();
    assert_eq!(guest.unbind(ORIGINAL), NV_ERR_INVALID_STATE);
    assert_eq!(guest.bind(ORIGINAL, UVM_DIRECTORY), NV_OK);
    let bound_entries = guest.directory_entries(UVM_DIRECTORY);

    assert_eq!(
        guest.bind(SECOND_ALIAS, SECOND_UVM_DIRECTORY),
        NV_ERR_INVALID_STATE
    );
    assert_eq!(guest.directory_entries(UVM_DIRECTORY), bound_entries);
    assert_eq!(
        guest.directory_entries(SECOND_UVM_DIRECTORY),
        SECOND_UVM_ENTRIES
    );

    assert_eq!(guest.unbind(ALIAS), NV_OK);
    assert_eq!(guest.unbind(ORIGINAL), NV_ERR_INVALID_STATE);
    assert_eq!(guest.unbind(SECOND_ALIAS), NV_ERR_INVALID_STATE);
    assert_eq!(guest.directory_entries(UVM_DIRECTORY), bound_entries);
    assert_eq!(
        guest.directory_entries(SECOND_UVM_DIRECTORY),
        SECOND_UVM_ENTRIES
    );
    assert_eq!(guest.bind(ORIGINAL, SECOND_UVM_DIRECTORY), NV_OK);
}
