/* SPDX-License-Identifier: MIT */

use crate::gpu::fsp::gsp::{
    copy_channel, global_va, ALLOC_MEMORY, FREE, NV_ERR_INSUFFICIENT_RESOURCES,
    NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_OBJECT_HANDLE, NV_ERR_INVALID_STATE,
};

use super::*;

const MEMORY_LIST_SYSTEM: u32 = 0x81;
const MEMORY_LIST_FBMEM: u32 = 0x82;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const FERMI_VASPACE_A: u32 = 0x90f1;
const VASPACE_COPY_RESERVED_PDES: u32 = 0x90f1_0106;
const DATA_ADDRESS: u64 = BASE + GUEST_BYTES as u64;
const DATA_BYTES: u64 = 3 * PAGE as u64;

fn map_data_pages(guest: &mut RubinGuest) {
    guest
        .memory
        .set_len(GUEST_BYTES as u64 + DATA_BYTES)
        .unwrap();
    guest
        .dma
        .map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            GUEST_BYTES as u64,
            DATA_ADDRESS,
            DATA_BYTES,
            Some(guest.memory.try_clone().unwrap()),
        )
        .unwrap();
}

fn register_pages(guest: &mut RubinGuest, handle: u32, class: u32, pages: &[u64]) -> u32 {
    // R620 ALLOC_MEMORY carries an inline array of page numbers after its fixed body.
    let count = pages.len() as u32;
    let size = pages.len() * PAGE;
    let mut body = vec![0; 64];
    put_word(&mut body, 0, CLIENT);
    put_word(&mut body, 4, DEVICE);
    put_word(&mut body, 8, handle);
    put_word(&mut body, 12, class);
    body[32..40].copy_from_slice(&(size as u64).to_le_bytes());
    put_word(&mut body, 40, count);
    put_word(&mut body, 44, PAGE as u32);
    put_word(&mut body, 56, count << 16);
    for &address in pages {
        body.extend_from_slice(&(address / PAGE as u64).to_le_bytes());
    }
    let reply = guest.submit_rpc(ALLOC_MEMORY, &body, &[]);
    word(&reply.payload, 16)
}

fn free(guest: &mut RubinGuest, handle: u32) -> u32 {
    let mut body = [0; 16];
    put_word(&mut body, 0, CLIENT);
    put_word(&mut body, 8, handle);
    let reply = guest.submit_rpc(FREE, &body, &[]);
    let status = word(&reply.payload, 16);
    assert_eq!(word(&reply.payload, RPC_HEADER_SIZE + 12), status);
    status
}

#[test]
fn memory_handles_can_be_registered_again_after_release() {
    let mut guest = RubinGuest::boot();
    guest.allocate_device();
    let handle = 0xc123_0010;
    let system_pages = [DATA_ADDRESS, DATA_ADDRESS + 2 * PAGE as u64];
    let framebuffer = [Model::Gr100.usable_framebuffer_bytes() - PAGE as u64];

    assert_eq!(
        register_pages(&mut guest, handle, MEMORY_LIST_SYSTEM, &system_pages),
        NV_ERR_INVALID_ADDRESS
    );
    map_data_pages(&mut guest);
    assert_eq!(
        register_pages(&mut guest, handle, MEMORY_LIST_SYSTEM, &system_pages),
        NV_OK
    );
    assert_eq!(
        register_pages(&mut guest, handle, MEMORY_LIST_FBMEM, &framebuffer),
        NV_ERR_INVALID_OBJECT_NEW
    );
    assert_eq!(free(&mut guest, handle), NV_OK);
    assert_eq!(free(&mut guest, handle), NV_ERR_INVALID_OBJECT_HANDLE);
    assert_eq!(
        register_pages(&mut guest, handle, MEMORY_LIST_FBMEM, &framebuffer),
        NV_OK
    );
    assert_eq!(free(&mut guest, handle), NV_OK);
}

fn register_directory(guest: &mut RubinGuest, vaspace: u32) {
    let mut params = [0; global_va::PARAMS_SIZE];
    params[8..16].copy_from_slice(&(1u64 << 21).to_le_bytes());
    params[24..32].copy_from_slice(&((1u64 << 29) - 1).to_le_bytes());
    put_word(&mut params, 32, 1);
    params[40..48].copy_from_slice(&DATA_ADDRESS.to_le_bytes());
    params[48..56].copy_from_slice(&16u64.to_le_bytes());
    put_word(&mut params, 56, 4); // Coherent system memory.
    params[60] = 56; // Top-level directory shift.

    let mut body = [0; rm_control::HEADER_SIZE];
    put_word(&mut body, 0, CLIENT);
    put_word(&mut body, 4, vaspace);
    put_word(&mut body, 8, VASPACE_COPY_RESERVED_PDES);
    put_word(&mut body, 16, params.len() as u32);
    let request = [&body[..], &params].concat();
    let reply = guest.submit_rpc(GSP_RM_CONTROL, &request, &[]);
    assert_eq!(word(&reply.payload, 16), NV_OK);
    assert_eq!(word(&reply.payload, RPC_HEADER_SIZE + 12), NV_OK);
}

fn copy_channel_params(notifier: u64) -> Vec<u8> {
    let mut params = vec![0; copy_channel::params_size(Model::Gr100)];
    params[8..16].copy_from_slice(&0x1000u64.to_le_bytes()); // GPFIFO virtual address.
    put_word(&mut params, 16, 2);
    put_word(&mut params, 20, 1 << 21); // Fixed USERD page and index.
    put_word(&mut params, 136, copy_channel::ENGINE_TYPE);
    for (offset, address, size) in [(152, 0x2000u64, PAGE as u64), (176, 0x3000, 512)] {
        params[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
        params[offset + 8..offset + 16].copy_from_slice(&size.to_le_bytes());
        put_word(&mut params, offset + 16, 2); // Framebuffer aperture.
    }
    params[256..264].copy_from_slice(&notifier.to_le_bytes());
    params[264..272].copy_from_slice(&32u64.to_le_bytes());
    put_word(&mut params, 272, 1); // System-memory notifier.
    params
}

#[test]
fn copy_channel_allocation_can_be_retried_and_its_slot_reused() {
    let mut guest = RubinGuest::boot();
    guest.allocate_device();
    map_data_pages(&mut guest);
    let vaspace = 0xc123_0020;
    let channel = 0xc123_0021;
    let replacement = 0xc123_0022;
    let class = Model::Gr100.copy_channel_class();
    let params = copy_channel_params(DATA_ADDRESS + PAGE as u64);
    assert_eq!(
        guest.allocate(DEVICE, channel, class, &params),
        NV_ERR_INVALID_STATE
    );

    let mut va_params = [0; 56];
    put_word(&mut va_params, 0, 3); // Device VA space.
    assert_eq!(
        guest.allocate(DEVICE, vaspace, FERMI_VASPACE_A, &va_params),
        NV_OK
    );
    register_directory(&mut guest, vaspace);

    let unmapped = copy_channel_params(DATA_ADDRESS + DATA_BYTES);
    assert_eq!(
        guest.allocate(DEVICE, channel, class, &unmapped),
        NV_ERR_INVALID_ADDRESS
    );
    assert_eq!(free(&mut guest, channel), NV_ERR_INVALID_OBJECT_HANDLE);
    assert_eq!(guest.allocate(DEVICE, channel, class, &params), NV_OK);
    assert_eq!(
        guest.allocate(DEVICE, replacement, class, &params),
        NV_ERR_INSUFFICIENT_RESOURCES
    );
    assert_eq!(free(&mut guest, channel), NV_OK);
    assert_eq!(guest.allocate(DEVICE, replacement, class, &params), NV_OK);
    assert_eq!(free(&mut guest, replacement), NV_OK);
}
