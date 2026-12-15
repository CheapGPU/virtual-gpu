/* SPDX-License-Identifier: MIT */

use super::queue::GuestQueue;
use super::*;

const CLIENT: u32 = 0xc123_0001;
const DEVICE: u32 = 0xc123_0002;
const SUBDEVICE: u32 = 0xc123_0003;

const GET_BUFFER_ENABLED: u32 = 0x2080_0a0f;
const REGISTER_BUFFER: u32 = 0x2080_0a1d;
const UNREGISTER_BUFFER: u32 = 0x2080_0a1e;

const BUFFER_BYTES: usize = 128 * 1024;
const BUFFER_BASE: u64 = 0x2_0000_0000;
const WRITABLE_BYTES: usize = 3 * BUFFER_BYTES;
const READ_ONLY_PAGE: u64 = BUFFER_BASE + WRITABLE_BYTES as u64;
const REGISTER_BYTES: usize = 8 + 64 * 8;

pub(in crate::gpu::fsp::gsp) fn map_access_counter_buffers(dma: &mut DmaMappings) {
    let file = File::from(memfd_create("gsp-access-counters", MemfdFlags::CLOEXEC).unwrap());
    file.set_len((WRITABLE_BYTES + PAGE) as u64).unwrap();
    dma.map(
        DmaMapFlags::READ | DmaMapFlags::WRITE,
        0,
        BUFFER_BASE,
        WRITABLE_BYTES as u64,
        Some(file.try_clone().unwrap()),
    )
    .unwrap();
    dma.map(
        DmaMapFlags::READ,
        WRITABLE_BYTES as u64,
        READ_ONLY_PAGE,
        PAGE as u64,
        Some(file),
    )
    .unwrap();
}

fn registration(slot: u32, base: u64) -> [u8; REGISTER_BYTES] {
    let mut params = [0; REGISTER_BYTES];
    put_word(&mut params, 0, slot);
    put_word(&mut params, 4, BUFFER_BYTES as u32);
    for (index, field) in params[8..]
        .chunks_exact_mut(8)
        .take(BUFFER_BYTES / PAGE)
        .enumerate()
    {
        field.copy_from_slice(&(base + (index * PAGE) as u64).to_le_bytes());
    }
    params
}

pub(in crate::gpu::fsp::gsp) fn verify_access_counter_buffers(
    model: Model,
    mut submit: impl FnMut(u32, &[u8]) -> Vec<u8>,
) {
    for (parent, object, class, param_size) in [
        (0, 0, 0, 120),
        (CLIENT, DEVICE, 0x80, 56),
        (DEVICE, SUBDEVICE, 0x2080, 4),
    ] {
        let mut body = [0; 32];
        put_word(&mut body, 0, CLIENT);
        put_word(&mut body, 4, parent);
        put_word(&mut body, 8, object);
        put_word(&mut body, 12, class);
        // The guest page padding supplies the zeroed allocation parameters.
        put_word(&mut body, 20, param_size);
        assert_eq!(
            word(&submit(GSP_RM_ALLOC, &body), 16),
            NV_OK,
            "RM_ALLOC {class:#x}"
        );
    }

    let mut control = |command: u32, params: &[u8], expected_status| {
        let mut body = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut body, 0, CLIENT);
        put_word(&mut body, 4, SUBDEVICE);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(params);

        let mut reply = submit(GSP_RM_CONTROL, &body);
        assert_eq!(reply.len(), body.len(), "RM_CONTROL {command:#x}");
        put_word(&mut body, 12, expected_status);
        assert_eq!(
            &reply[..rm_control::HEADER_SIZE],
            &body[..rm_control::HEADER_SIZE],
            "RM_CONTROL {command:#x} reply header"
        );
        reply.split_off(rm_control::HEADER_SIZE)
    };

    let first = registration(0, BUFFER_BASE);
    let second = registration(1, BUFFER_BASE + BUFFER_BYTES as u64);
    let new_first = registration(0, BUFFER_BASE + 2 * BUFFER_BYTES as u64);
    let new_second = registration(1, BUFFER_BASE);

    control(
        REGISTER_BUFFER,
        &registration(2, BUFFER_BASE),
        NV_ERR_INVALID_ARGUMENT,
    );
    control(
        UNREGISTER_BUFFER,
        &2u32.to_le_bytes(),
        NV_ERR_INVALID_ARGUMENT,
    );
    let mut wrong_size = first;
    put_word(&mut wrong_size, 4, (BUFFER_BYTES - PAGE) as u32);
    control(REGISTER_BUFFER, &wrong_size, NV_ERR_INVALID_ARGUMENT);

    let mut read_only = first;
    let last_page = 8 + (BUFFER_BYTES / PAGE - 1) * 8;
    read_only[last_page..last_page + 8].copy_from_slice(&READ_ONLY_PAGE.to_le_bytes());
    control(REGISTER_BUFFER, &read_only, NV_ERR_INVALID_ADDRESS);
    control(
        REGISTER_BUFFER,
        &registration(0, BUFFER_BASE + 1),
        NV_ERR_INVALID_ADDRESS,
    );

    assert_eq!(control(REGISTER_BUFFER, &first, NV_OK), first);
    assert_eq!(control(REGISTER_BUFFER, &first, NV_OK), first);
    assert_eq!(control(REGISTER_BUFFER, &second, NV_OK), second);
    control(REGISTER_BUFFER, &new_first, NV_ERR_INVALID_STATE);

    let slot_zero = 0u32.to_le_bytes();
    let slot_one = 1u32.to_le_bytes();
    assert_eq!(control(UNREGISTER_BUFFER, &slot_zero, NV_OK), slot_zero);
    assert_eq!(control(REGISTER_BUFFER, &new_first, NV_OK), new_first);
    control(REGISTER_BUFFER, &new_second, NV_ERR_INVALID_STATE);

    assert_eq!(control(UNREGISTER_BUFFER, &slot_one, NV_OK), slot_one);
    assert_eq!(control(REGISTER_BUFFER, &new_second, NV_OK), new_second);
    control(REGISTER_BUFFER, &first, NV_ERR_INVALID_STATE);

    if model == Model::Gr100 {
        // Registering the slots does not expose an FBHUB access-counter buffer.
        assert_eq!(control(GET_BUFFER_ENABLED, &[1], NV_OK), [0]);
    }

    assert_eq!(control(UNREGISTER_BUFFER, &slot_zero, NV_OK), slot_zero);
    assert_eq!(control(UNREGISTER_BUFFER, &slot_one, NV_OK), slot_one);
}

#[test]
fn gb202_access_counter_slots_have_independent_lifecycles() {
    let (args, file, mut dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    map_access_counter_buffers(&mut dma);
    let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
    let mut queue = GuestQueue::new(file, dma, gsp);

    verify_access_counter_buffers(Model::RTX_5090, |function, body| {
        let reply = queue.submit(function, body, &[]);
        let length = word(&reply, RPC_OFFSET + 8) as usize;
        reply[RPC_OFFSET + RPC_HEADER_SIZE..RPC_OFFSET + length].to_vec()
    });
}
