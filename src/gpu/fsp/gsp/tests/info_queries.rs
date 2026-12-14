/* SPDX-License-Identifier: MIT */

use super::queue::GuestQueue;
use super::*;

const CLIENT: u32 = 0xc123_0001;
const DEVICE: u32 = 0xc123_0002;
const SUBDEVICE: u32 = 0xc123_0003;

const GPU_GET_INFO_V2: u32 = 0x2080_0102;
const FB_GET_INFO_V2: u32 = 0x2080_1303;
const BUS_GET_INFO_V2: u32 = 0x2080_1823;

const GPU_FORWARDED_CAPABILITY: u32 = 0x8000_0011;
const FB_FBP_COUNT: u32 = 0x19;
const FB_FBP_MASK: u32 = 0x1a;
const FB_L2_CACHE_SIZE: u32 = 0x1b;
const BUS_PCIE_GEN: u32 = 0x2d;

fn information_params(capacity: usize, entries: &[(u32, u32)]) -> Vec<u8> {
    let mut params = vec![0; 4 + capacity * 8];
    put_word(&mut params, 0, entries.len() as u32);
    for (entry, &(index, value)) in params[4..].chunks_exact_mut(8).zip(entries) {
        put_word(entry, 0, index);
        put_word(entry, 4, value);
    }
    params
}

pub(in crate::gpu::fsp::gsp) fn verify_information_queries(
    gpu_capacity: usize,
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
        let reply = submit(GSP_RM_ALLOC, &body);
        assert_eq!(word(&reply, 16), NV_OK, "RM_ALLOC class {class:#x}");
    }

    let mut control = |(client, object), command: u32, params: Vec<u8>, status| {
        let mut body = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut body, 0, client);
        put_word(&mut body, 4, object);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(&params);

        let mut reply = submit(GSP_RM_CONTROL, &body);
        assert_eq!(reply.len(), body.len(), "RM_CONTROL {command:#x}");
        put_word(&mut body, 12, status);
        assert_eq!(
            &reply[..rm_control::HEADER_SIZE],
            &body[..rm_control::HEADER_SIZE],
            "RM_CONTROL {command:#x} reply header"
        );
        reply.split_off(rm_control::HEADER_SIZE)
    };

    let subdevice = (CLIENT, SUBDEVICE);
    let internal_subdevice = (INTERNAL_CLIENT, INTERNAL_SUBDEVICE);
    let initial_value = 0xa5a5_a5a5;
    let last_gpu_index = gpu_capacity as u32 - 1;

    control(
        subdevice,
        GPU_GET_INFO_V2,
        information_params(gpu_capacity, &[(0x8000_0012, initial_value)]),
        NV_ERR_NOT_SUPPORTED,
    );
    control(
        subdevice,
        GPU_GET_INFO_V2,
        information_params(gpu_capacity, &[(gpu_capacity as u32, initial_value)]),
        NV_ERR_INVALID_ARGUMENT,
    );
    // The highest CPU-local index keeps its value while GSP fills the forwarded entry.
    let gpu_entries = [
        (last_gpu_index, initial_value),
        (GPU_FORWARDED_CAPABILITY, initial_value),
    ];
    assert_eq!(
        control(
            subdevice,
            GPU_GET_INFO_V2,
            information_params(gpu_capacity, &gpu_entries),
            NV_OK,
        ),
        information_params(
            gpu_capacity,
            &[
                (last_gpu_index, initial_value),
                (GPU_FORWARDED_CAPABILITY, 0)
            ]
        )
    );

    control(
        subdevice,
        FB_GET_INFO_V2,
        information_params(128, &[(FB_FBP_COUNT, initial_value), (0xff, initial_value)]),
        NV_ERR_NOT_SUPPORTED,
    );
    let fb_entries = [
        (FB_FBP_COUNT, initial_value),
        (FB_FBP_MASK, initial_value),
        (FB_L2_CACHE_SIZE, initial_value),
    ];
    assert_eq!(
        control(
            subdevice,
            FB_GET_INFO_V2,
            information_params(128, &fb_entries),
            NV_OK,
        ),
        information_params(
            128,
            &[(FB_FBP_COUNT, 1), (FB_FBP_MASK, 1), (FB_L2_CACHE_SIZE, 0)]
        )
    );

    control(
        internal_subdevice,
        BUS_GET_INFO_V2,
        information_params(52, &[(0x2e, initial_value)]),
        NV_ERR_NOT_SUPPORTED,
    );
    assert_eq!(
        control(
            internal_subdevice,
            BUS_GET_INFO_V2,
            information_params(52, &[(BUS_PCIE_GEN, initial_value)]),
            NV_OK,
        ),
        information_params(52, &[(BUS_PCIE_GEN, 0)])
    );
}

#[test]
fn gb202_information_queries_validate_entries_and_recover() {
    let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
    let mut queue = GuestQueue::new(file, dma, gsp);

    verify_information_queries(0x46, |function, body| {
        let reply = queue.submit(function, body, &[]);
        let length = word(&reply, RPC_OFFSET + 8) as usize;
        reply[RPC_OFFSET + RPC_HEADER_SIZE..RPC_OFFSET + length].to_vec()
    });
}
