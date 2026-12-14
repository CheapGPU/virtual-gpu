/* SPDX-License-Identifier: MIT */

use std::sync::Arc;

use crate::fabric::{Hgx, HgxFabric};

use super::{queue::GuestQueue, *};

#[test]
fn nvle_lid_query_tracks_fabric_registration() {
    const GET_NVLE_LIDS: u32 = 0x2080_308d;
    const START_FABRIC_PROBE: u32 = 0x2080_01f5;
    const STOP_FABRIC_PROBE: u32 = 0x2080_01f6;
    const NVLINK_INBAND_RECEIVED_DATA_256: u32 = 0x1013;
    const CLID: u32 = 0x1051;
    const ALID: u16 = 0x823;

    let layout = Hgx::B200;
    let model = layout.gpu_model();
    let board = Arc::new(HgxFabric::new(layout));
    let gpu = board.gpu(0);
    board.switch(1).set_ready(true);
    gpu.enable_links(1);

    let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    let framebuffer = File::from(memfd_create("nvle-lid-test", MemfdFlags::CLOEXEC).unwrap());
    framebuffer.set_len(PAGE as u64).unwrap();
    let bar2 = Bar2::new(framebuffer, model);
    let mut gsp = Gsp::boot(&args, &dma, model, model.identity(), bar2).unwrap();
    gsp.connect_fabric(gpu.clone());
    let mut guest = GuestQueue::new(file, dma, gsp);
    let control = |guest: &mut GuestQueue, command, params: &[u8]| {
        guest.control_reply(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, command, params)
    };
    let status = |reply: &[u8]| word(reply, RPC_OFFSET + RPC_HEADER_SIZE + 12);
    let query = [0; 12];

    let reply = control(&mut guest, GET_NVLE_LIDS, &query);
    assert_eq!(status(&reply), NV_ERR_INVALID_STATE);
    assert_eq!(
        status(&control(&mut guest, START_FABRIC_PROBE, &[0; 2])),
        NV_OK
    );
    let reply = control(&mut guest, GET_NVLE_LIDS, &query);
    assert_eq!(status(&reply), NV_ERR_INVALID_STATE);

    gpu.complete_test_qm3_registration(CLID, ALID);
    let event = guest.receive_status();
    assert_eq!(
        word(&event, RPC_OFFSET + 12),
        NVLINK_INBAND_RECEIVED_DATA_256
    );
    let reply = control(&mut guest, GET_NVLE_LIDS, &query);
    assert_eq!(status(&reply), NV_OK);
    let params = &reply[RPC_OFFSET + RPC_HEADER_SIZE + rm_control::HEADER_SIZE..];
    assert_eq!(word(params, 4), CLID);
    assert_eq!(word(params, 8), u32::from(ALID));

    assert_eq!(status(&control(&mut guest, STOP_FABRIC_PROBE, &[])), NV_OK);
    let reply = control(&mut guest, GET_NVLE_LIDS, &query);
    assert_eq!(status(&reply), NV_ERR_INVALID_STATE);
}
