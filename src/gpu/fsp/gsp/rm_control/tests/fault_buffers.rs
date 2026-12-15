/* SPDX-License-Identifier: MIT */

use super::*;
use crate::gpu::fsp::gsp::{
    GSP_RM_CONTROL, RPC_HEADER_SIZE, RPC_HEADER_VERSION, RPC_OFFSET, RPC_RESULT, RPC_SIGNATURE,
};

const BASE: u64 = 0x10_0000;
const PAGE_BYTES: u64 = PAGE as u64;
const WRITABLE_BYTES: u64 = 6 * PAGE_BYTES;
const READ_ONLY: u64 = BASE + WRITABLE_BYTES;

fn fault_buffer_mapping() -> DmaMappings {
    let file = File::from(memfd_create("gsp-uvm-fault-buffers", MemfdFlags::CLOEXEC).unwrap());
    file.set_len(WRITABLE_BYTES + PAGE_BYTES).unwrap();
    let mut dma = DmaMappings::default();
    dma.map(
        DmaMapFlags::READ | DmaMapFlags::WRITE,
        0,
        BASE,
        WRITABLE_BYTES,
        Some(file.try_clone().unwrap()),
    )
    .unwrap();
    dma.map(
        DmaMapFlags::READ,
        WRITABLE_BYTES,
        READ_ONLY,
        PAGE_BYTES,
        Some(file),
    )
    .unwrap();
    dma
}

fn control(dma: &DmaMappings, state: &mut State, command: u32, params: &[u8]) -> u32 {
    let length = RPC_HEADER_SIZE + HEADER_SIZE + params.len();
    let mut data = vec![0; (RPC_OFFSET + length).next_multiple_of(PAGE)];
    put_word(&mut data, RPC_OFFSET, RPC_HEADER_VERSION);
    put_word(&mut data, RPC_OFFSET + 4, RPC_SIGNATURE);
    put_word(&mut data, RPC_OFFSET + 8, length as u32);
    put_word(&mut data, RPC_OFFSET + 12, GSP_RM_CONTROL);
    let header = &mut data[RPC_OFFSET + RPC_HEADER_SIZE..];
    put_word(header, 0, INTERNAL_CLIENT);
    put_word(header, 4, INTERNAL_SUBDEVICE);
    put_word(header, COMMAND, command);
    put_word(header, PARAMS_SIZE, params.len() as u32);
    header[HEADER_SIZE..HEADER_SIZE + params.len()].copy_from_slice(params);

    let (response, status) = reply(
        &Rpc { data, length },
        PciIdentity::GB202,
        [0; 3],
        dma,
        &mut None,
        state,
        1,
    )
    .unwrap();
    let header = &response[RPC_OFFSET + RPC_HEADER_SIZE..];
    assert_eq!(word(&response, RPC_RESULT), NV_OK);
    assert_eq!(word(header, COMMAND), command);
    assert_eq!(word(header, CONTROL_STATUS), status);
    status
}

#[test]
fn replayable_fault_buffer_allows_the_same_page_until_unregistered() {
    let dma = fault_buffer_mapping();
    let mut state = State::new(Model::RTX_5090);
    let register = |state: &mut State, page: u64| {
        let mut params = [0; GMMU_REGISTER_FAULT_BUFFER_SIZE];
        put_word(&mut params, 8, PAGE as u32);
        params[GMMU_FAULT_PAGE_OFFSET..GMMU_FAULT_PAGE_OFFSET + 8]
            .copy_from_slice(&page.to_le_bytes());
        control(&dma, state, GMMU_REGISTER_FAULT_BUFFER, &params)
    };

    let first = BASE;
    let replacement = BASE + PAGE_BYTES;
    assert_eq!(register(&mut state, READ_ONLY), NV_ERR_INVALID_ADDRESS);
    assert_eq!(state.replayable_fault_page, None);
    assert_eq!(register(&mut state, first), NV_OK);
    assert_eq!(register(&mut state, first), NV_OK);
    assert_eq!(register(&mut state, replacement), NV_ERR_INVALID_STATE);
    assert_eq!(state.replayable_fault_page, Some(first));

    assert_eq!(
        control(&dma, &mut state, GMMU_UNREGISTER_FAULT_BUFFER, &[]),
        NV_OK
    );
    assert_eq!(state.replayable_fault_page, None);
    assert_eq!(register(&mut state, replacement), NV_OK);
    assert_eq!(state.replayable_fault_page, Some(replacement));
}

#[test]
fn unregistering_one_shadow_fault_buffer_preserves_the_other_slot() {
    let dma = fault_buffer_mapping();
    let mut state = State::new(Model::RTX_5090);
    let register = |state: &mut State, slot: u32, (queue, page): (u64, u64)| {
        let mut params = vec![0; GMMU_REGISTER_SHADOW_FAULT_BUFFER_SIZE];
        params[..8].copy_from_slice(&queue.to_le_bytes());
        put_word(&mut params, 8, PAGE as u32);
        params[GMMU_FAULT_PAGE_OFFSET..GMMU_FAULT_PAGE_OFFSET + 8]
            .copy_from_slice(&page.to_le_bytes());
        put_word(&mut params, GMMU_SHADOW_FAULT_BUFFER_TYPE, slot);
        control(&dma, state, GMMU_REGISTER_SHADOW_FAULT_BUFFER, &params)
    };
    let unregister = |state: &mut State, slot: u32| {
        control(
            &dma,
            state,
            GMMU_UNREGISTER_SHADOW_FAULT_BUFFER,
            &slot.to_le_bytes(),
        )
    };

    let first = (BASE, BASE + PAGE_BYTES);
    let second = (BASE + 2 * PAGE_BYTES, BASE + 3 * PAGE_BYTES);
    let replacement = (BASE + 4 * PAGE_BYTES, BASE + 5 * PAGE_BYTES);
    assert_eq!(
        register(&mut state, 0, (first.0, READ_ONLY)),
        NV_ERR_INVALID_ADDRESS
    );
    assert_eq!(state.shadow_fault_buffers, [None, None]);
    assert_eq!(register(&mut state, 0, first), NV_OK);
    assert_eq!(register(&mut state, 1, second), NV_OK);
    assert_eq!(register(&mut state, 1, replacement), NV_ERR_INVALID_STATE);
    assert_eq!(state.shadow_fault_buffers, [Some(first), Some(second)]);

    assert_eq!(unregister(&mut state, 0), NV_OK);
    assert_eq!(state.shadow_fault_buffers, [None, Some(second)]);
    assert_eq!(register(&mut state, 0, replacement), NV_OK);
    assert_eq!(unregister(&mut state, 1), NV_OK);
    assert_eq!(state.shadow_fault_buffers, [Some(replacement), None]);
}
