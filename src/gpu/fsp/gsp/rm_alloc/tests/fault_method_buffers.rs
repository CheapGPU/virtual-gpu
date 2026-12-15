/* SPDX-License-Identifier: MIT */

use std::fs::File;

use rustix::fs::{memfd_create, MemfdFlags};
use vfio_user::DmaMapFlags;

use super::*;
use crate::gpu::fsp::gsp::{GSP_RM_CONTROL, RPC_RESULT};

fn buffer_descriptor(base: u64, aperture: u32) -> [u8; FAULT_BUFFER_DESCRIPTOR_SIZE] {
    let mut descriptor = [0; FAULT_BUFFER_DESCRIPTOR_SIZE];
    descriptor[..8].copy_from_slice(&base.to_le_bytes());
    descriptor[8..16].copy_from_slice(&(PAGE as u64).to_le_bytes());
    put_word(&mut descriptor, 24, aperture);
    descriptor
}

#[test]
fn guest_fault_buffer_updates_preserve_existing_slots_on_rejection() {
    const GROUP_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 0xa06c_010a;
    const OWNER: u32 = 0xc123_0001;
    const DEVICE: u32 = 0xc123_0002;
    const GROUP: u32 = 0xc123_0003;
    const SYSTEM: u64 = 0x10_0000;
    const FRAMEBUFFER: u64 = 0x20_0000;
    const MAPPED_BYTES: u64 = 2 * PAGE as u64;

    let memory =
        File::from(memfd_create("gsp-channel-fault-buffers", MemfdFlags::CLOEXEC).unwrap());
    memory.set_len(MAPPED_BYTES).unwrap();
    let mut dma = DmaMappings::default();
    dma.map(
        DmaMapFlags::READ | DmaMapFlags::WRITE,
        0,
        SYSTEM,
        MAPPED_BYTES,
        Some(memory),
    )
    .unwrap();

    let mut group_params = [0; CHANNEL_GROUP_PARAMS_SIZE];
    put_word(&mut group_params, 12, GRAPHICS_ENGINE_TYPE);
    let mut root = Some(
        allocate_channel_group(
            &allocation_header(OWNER, DEVICE, GROUP),
            Some(client_with_device(OWNER, DEVICE)),
            &group_params,
            None,
            1,
        )
        .unwrap(),
    );
    let model = Model::Gr100;
    let mut state = rm_control::State::new(model);
    let mut promote = |root: &mut Option<RootClient>, params: &[u8], expected_status| {
        let mut body = [0; rm_control::HEADER_SIZE + FAULT_BUFFER_PARAMS_SIZE];
        put_word(&mut body, 0, OWNER);
        put_word(&mut body, 4, GROUP);
        put_word(&mut body, 8, GROUP_PROMOTE_FAULT_METHOD_BUFFERS);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(params);

        let (response, status) = rm_control::reply(
            &rpc(GSP_RM_CONTROL, &body),
            model.identity(),
            [0; 3],
            &dma,
            root,
            &mut state,
            2,
        )
        .unwrap();
        assert_eq!(word(&response, RPC_RESULT), NV_OK);
        let reply = &response[RPC_OFFSET + RPC_HEADER_SIZE..];
        assert_eq!(word(reply, 12), expected_status);
        assert_eq!(status, expected_status);
    };
    let slots = |root: &Option<RootClient>| {
        root.as_ref()
            .unwrap()
            .device
            .as_ref()
            .unwrap()
            .channel_groups[&GROUP]
            .fault_buffers
    };

    let mut params = [0; FAULT_BUFFER_PARAMS_SIZE];
    params[..32].copy_from_slice(&buffer_descriptor(SYSTEM, MEMORY_DESCRIPTOR_SYSTEM));
    params[32..64].copy_from_slice(&buffer_descriptor(
        FRAMEBUFFER,
        MEMORY_DESCRIPTOR_FRAMEBUFFER,
    ));
    put_word(&mut params, 80, 2);
    promote(&mut root, &params, NV_OK);
    let registered = [
        Some(FaultMethodBuffer::System(SYSTEM)),
        Some(FaultMethodBuffer::Framebuffer(FRAMEBUFFER)),
    ];
    assert_eq!(slots(&root), registered);

    // The second page is outside the guest mapping. The valid replacement in
    // slot zero must not take effect when the complete request is rejected.
    params[..32].copy_from_slice(&buffer_descriptor(
        SYSTEM + PAGE as u64,
        MEMORY_DESCRIPTOR_SYSTEM,
    ));
    params[32..64].copy_from_slice(&buffer_descriptor(
        SYSTEM + MAPPED_BYTES,
        MEMORY_DESCRIPTOR_SYSTEM,
    ));
    promote(&mut root, &params, NV_ERR_INVALID_ADDRESS);
    assert_eq!(slots(&root), registered);

    params[..64].fill(0);
    put_word(&mut params, 80, 1);
    promote(&mut root, &params, NV_OK);
    assert_eq!(slots(&root), [None, registered[1]]);
}
