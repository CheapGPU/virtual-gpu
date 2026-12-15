/* SPDX-License-Identifier: MIT */

use std::sync::Arc;

use crate::fabric::{Hgx, HgxFabric, SwitchEndpoint};

use super::{queue::GuestQueue, *};
use nvlink::{
    ENABLE_NVLINK_PEER, POST_SETUP_NVLINK_PEER, PRE_SETUP_NVLINK_PEER, REMOVE_MAPPINGS,
    UPDATE_PEER_LINK_MASK,
};

fn register_window(gpu: &GpuEndpoint, switch: &SwitchEndpoint, port: u8, base: u64) {
    const HEADER_SIZE: usize = 28;
    const RESPONSE_SIZE: usize = 102;
    assert!(gpu.start_probe(0x100, [0; 16], 0));
    let mut response = switch.receive_probe(port).unwrap()[..HEADER_SIZE].to_vec();
    response[14..16].copy_from_slice(&1u16.to_le_bytes()); // Probe response.
    put_word(&mut response, 16, RESPONSE_SIZE as u32);
    response.resize(HEADER_SIZE + RESPONSE_SIZE, 0);
    let body = &mut response[HEADER_SIZE..];
    body[38..46].copy_from_slice(&base.to_le_bytes());
    body[46..54].copy_from_slice(&(PAGE as u64).to_le_bytes());
    switch.acknowledge_inband(port);
    assert!(switch.reply_to_probe(port, response));
    gpu.take_probe_response()
        .expect("fabric registration response");
}

#[test]
fn nvlink_peer_reads_require_setup_and_stop_after_mapping_removal() {
    const NVLINK_ENABLE_COMPUTE_PEER: u32 = 0x2080_0aad;
    const PEER_ID: u8 = 2;
    const PEER_MASK: u32 = 1 << PEER_ID;
    const SOURCE_LINK_MASK: u32 = 1 << 2;
    const TARGET_BASE: u64 = 1 << 39;
    const TARGET_BYTE: u8 = 0x5a;

    let model = Model::H100_SXM;
    let board = Arc::new(HgxFabric::new(Hgx::H100));
    let source = board.gpu(0);
    let target = board.gpu(1);
    let switch = board.switch(0);
    // On HGX H100, GPU 0 link 2 and GPU 1 link 8 both connect to switch 0.
    source.enable_links(SOURCE_LINK_MASK);
    target.enable_links(1 << 8);

    let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    let source_fb = File::from(memfd_create("nvlink-source", MemfdFlags::CLOEXEC).unwrap());
    source_fb.set_len(PAGE as u64).unwrap();
    let target_fb = File::from(memfd_create("nvlink-target", MemfdFlags::CLOEXEC).unwrap());
    target_fb.set_len(PAGE as u64).unwrap();
    target_fb.write_all_at(&[TARGET_BYTE], 0).unwrap();
    target.attach_framebuffer(Arc::new(target_fb));
    let bar2 = Bar2::new(source_fb, model);
    let mut gsp = Gsp::boot(&args, &dma, model, model.identity(), bar2).unwrap();
    gsp.connect_fabric(source.clone());
    let mut guest = GuestQueue::new(file, dma, gsp);
    let mut control = |command, params: &[u8]| {
        guest.control(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, command, params)
    };

    let mut enable = [0; 8];
    put_word(&mut enable, 0, PEER_MASK);
    enable[4] = 1;
    assert_eq!(control(ENABLE_NVLINK_PEER, &enable), NV_OK);
    let mut link_mask = [0; 16];
    put_word(&mut link_mask, 8, SOURCE_LINK_MASK);
    assert_eq!(control(UPDATE_PEER_LINK_MASK, &link_mask), NV_OK);
    let mut prepare = [0; 24];
    put_word(&mut prepare, 0, u32::from(PEER_ID));
    put_word(&mut prepare, 8, SOURCE_LINK_MASK);
    prepare[17] = 1;
    assert_eq!(
        control(PRE_SETUP_NVLINK_PEER, &prepare),
        NV_ERR_INVALID_STATE
    );

    switch.set_ready(true);
    register_window(&source, &switch, 40, 0);
    register_window(&target, &switch, 46, TARGET_BASE);
    let read_peer = || {
        source.with_peer_framebuffer(PEER_ID, TARGET_BASE, 1, |framebuffer, offset| {
            let mut byte = [0];
            framebuffer.read_exact_at(&mut byte, offset)?;
            Ok(byte[0])
        })
    };
    let assert_read_denied = || {
        assert_eq!(read_peer().unwrap_err().kind(), ErrorKind::PermissionDenied);
    };

    let activate = PEER_MASK.to_le_bytes();
    assert_eq!(control(POST_SETUP_NVLINK_PEER, &activate), NV_OK);
    assert_read_denied(); // Post-setup cannot activate a peer whose pre-setup failed.
    assert_eq!(control(PRE_SETUP_NVLINK_PEER, &prepare), NV_OK);
    assert_read_denied();
    assert_eq!(control(POST_SETUP_NVLINK_PEER, &activate), NV_OK);
    assert_read_denied();
    assert_eq!(control(NVLINK_ENABLE_COMPUTE_PEER, &[]), NV_OK);
    assert_eq!(read_peer().unwrap(), TARGET_BYTE);

    let mut remove = [0; 12];
    put_word(&mut remove, 0, 2); // Remove this peer's mappings.
    put_word(&mut remove, 4, PEER_MASK);
    assert_eq!(control(REMOVE_MAPPINGS, &remove), NV_OK);
    assert_read_denied();
    assert_eq!(control(POST_SETUP_NVLINK_PEER, &activate), NV_OK);
    assert_read_denied();
}
