/* SPDX-License-Identifier: MIT */

use crate::gpu::fsp::gsp::{
    copy_channel, global_va, ALLOC_MEMORY, FREE, NV_ERR_INSUFFICIENT_RESOURCES,
    NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_ARGUMENT, NV_ERR_INVALID_OBJECT_HANDLE,
    NV_ERR_INVALID_STATE, NV_ERR_NOT_SUPPORTED,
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

    control(guest, vaspace, VASPACE_COPY_RESERVED_PDES, &params, NV_OK);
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

fn control(
    guest: &mut RubinGuest,
    handle: u32,
    command: u32,
    params: &[u8],
    expected_status: u32,
) -> Packet {
    let mut request = vec![0; rm_control::HEADER_SIZE];
    put_word(&mut request, 0, CLIENT);
    put_word(&mut request, 4, handle);
    put_word(&mut request, 8, command);
    put_word(&mut request, 16, params.len() as u32);
    request.extend_from_slice(params);
    let reply = guest.submit_rpc(GSP_RM_CONTROL, &request, &[]);
    assert_eq!(word(&reply.payload, 16), NV_OK, "{command:#x}");
    assert_eq!(
        word(&reply.payload, RPC_HEADER_SIZE + 12),
        expected_status,
        "{command:#x}"
    );
    reply
}

#[test]
fn channel_group_controls_set_timeslices_and_schedule_members() {
    const KEPLER_CHANNEL_GROUP: u32 = 0xa06c;
    const CHANNEL_SCHEDULE: u32 = 0xa06f_0103;
    const CHANNEL_STOP: u32 = 0xa06f_0112;
    const GROUP_SCHEDULE: u32 = 0xa06c_0101;
    const GROUP_SET_TIMESLICE: u32 = 0xa06c_0103;
    const GROUP_GET_TIMESLICE: u32 = 0xa06c_0104;
    const GROUP_PREEMPT: u32 = 0xa06c_0105;
    const GR_SET_CTXSW_PREEMPTION_MODE: u32 = 0x2080_1210;
    const VASPACE: u32 = 0xc123_0030;
    const COPY_GROUP: u32 = 0xc123_0031;
    const GRAPHICS_GROUP: u32 = 0xc123_0032;
    const CHANNELS: [u32; 2] = [0xc123_0033, 0xc123_0034];
    const OBJECTS: [u32; 2] = [0xc123_0035, 0xc123_0036];

    let model = Model::Gr100;
    let mut guest = RubinGuest::boot();
    guest.allocate_device();
    map_data_pages(&mut guest);
    assert_eq!(guest.allocate(DEVICE, SUBDEVICE, 0x2080, &[0; 4]), NV_OK);
    assert_eq!(
        guest.allocate(DEVICE, VASPACE, FERMI_VASPACE_A, &[0; 56]),
        NV_OK
    );
    let mut group_params = [0; 32];
    put_word(&mut group_params, 8, VASPACE);
    for (group, engine) in [(COPY_GROUP, copy_channel::ENGINE_TYPE), (GRAPHICS_GROUP, 1)] {
        put_word(&mut group_params, 12, engine);
        assert_eq!(
            guest.allocate(DEVICE, group, KEPLER_CHANNEL_GROUP, &group_params),
            NV_OK
        );
    }

    let timeslice = |guest: &mut RubinGuest, group, command, value: u64| {
        let reply = control(guest, group, command, &value.to_le_bytes(), NV_OK);
        let start = RPC_HEADER_SIZE + rm_control::HEADER_SIZE;
        u64::from_le_bytes(reply.payload[start..start + 8].try_into().unwrap())
    };
    const DEFAULT_TIMESLICE: u64 = 1024;
    const NEW_TIMESLICE: u64 = 0x1_0000_0401;
    assert_eq!(
        timeslice(&mut guest, COPY_GROUP, GROUP_GET_TIMESLICE, 0),
        DEFAULT_TIMESLICE
    );
    assert_eq!(
        timeslice(&mut guest, COPY_GROUP, GROUP_SET_TIMESLICE, NEW_TIMESLICE),
        NEW_TIMESLICE
    );
    assert_eq!(
        timeslice(&mut guest, COPY_GROUP, GROUP_GET_TIMESLICE, 0),
        NEW_TIMESLICE
    );
    assert_eq!(
        timeslice(&mut guest, GRAPHICS_GROUP, GROUP_GET_TIMESLICE, 0),
        DEFAULT_TIMESLICE
    );

    control(
        &mut guest,
        COPY_GROUP,
        GROUP_SCHEDULE,
        &[1, 0, 0],
        NV_ERR_INVALID_STATE,
    );
    for (index, channel) in CHANNELS.into_iter().enumerate() {
        let mut params = copy_channel_params(DATA_ADDRESS + (PAGE + 32 * index) as u64);
        put_word(&mut params, 20, (1 << 21) | ((index as u32) << 8));
        assert_eq!(
            guest.allocate(COPY_GROUP, channel, model.copy_channel_class(), &params),
            NV_OK
        );
    }

    let enabled = |guest: &RubinGuest| {
        let root = &guest.gsp.root_clients[&CLIENT];
        CHANNELS.map(|handle| {
            root.fifo_channels()
                .find(|fifo| fifo.handle == handle)
                .unwrap()
                .enabled
        })
    };
    let mut object_params = [0; 8];
    put_word(&mut object_params, 0, 1);
    put_word(&mut object_params, 4, copy_channel::ENGINE_TYPE);
    assert_eq!(
        guest.allocate(
            CHANNELS[0],
            OBJECTS[0],
            model.copy_object_class(),
            &object_params
        ),
        NV_OK
    );
    control(
        &mut guest,
        COPY_GROUP,
        GROUP_SCHEDULE,
        &[1, 0, 0],
        NV_ERR_INVALID_STATE,
    );
    assert_eq!(enabled(&guest), [false, false]);
    assert_eq!(
        guest.allocate(
            CHANNELS[1],
            OBJECTS[1],
            model.copy_object_class(),
            &object_params
        ),
        NV_OK
    );

    control(
        &mut guest,
        COPY_GROUP,
        GROUP_SCHEDULE,
        &[1, 1, 0],
        NV_ERR_INVALID_ARGUMENT,
    );
    assert_eq!(enabled(&guest), [false, false]);
    control(&mut guest, COPY_GROUP, GROUP_SCHEDULE, &[1, 0, 0], NV_OK);
    assert_eq!(enabled(&guest), [true, true]);
    control(&mut guest, CHANNELS[0], CHANNEL_STOP, &[1], NV_OK);
    assert_eq!(enabled(&guest), [false, true]);
    control(&mut guest, CHANNELS[0], CHANNEL_SCHEDULE, &[1, 0, 0], NV_OK);
    assert_eq!(enabled(&guest), [true, true]);

    let mut preempt = [0, 1, 0, 0, 0, 0, 0, 0];
    put_word(&mut preempt, 4, 10_000);
    control(&mut guest, COPY_GROUP, GROUP_PREEMPT, &preempt, NV_OK);
    put_word(&mut preempt, 4, 1_000_001);
    control(
        &mut guest,
        COPY_GROUP,
        GROUP_PREEMPT,
        &preempt,
        NV_ERR_INVALID_ARGUMENT,
    );
    assert_eq!(enabled(&guest), [true, true]);
    control(&mut guest, COPY_GROUP, GROUP_SCHEDULE, &[0, 0, 0], NV_OK);
    assert_eq!(enabled(&guest), [false, false]);

    let mut mode = [0; 32];
    put_word(&mut mode, 0, 1); // Select compute preemption.
    put_word(&mut mode, 4, GRAPHICS_GROUP);
    put_word(&mut mode, 12, 2); // Instruction boundary.
    control(
        &mut guest,
        SUBDEVICE,
        GR_SET_CTXSW_PREEMPTION_MODE,
        &mode,
        NV_OK,
    );
    put_word(&mut mode, 12, 1);
    control(
        &mut guest,
        SUBDEVICE,
        GR_SET_CTXSW_PREEMPTION_MODE,
        &mode,
        NV_ERR_NOT_SUPPORTED,
    );
}
