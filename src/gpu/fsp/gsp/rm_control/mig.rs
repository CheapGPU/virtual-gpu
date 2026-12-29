/* SPDX-License-Identifier: MIT */

use super::{
    copy_channel, double_word, put_word, word, State, MIG_CHECK_CTS_ID, MIG_COMPUTE_CAPACITY,
    MIG_CREATE_COMPUTE_INSTANCE, MIG_DELETE_COMPUTE_INSTANCE, MIG_ENGINES,
    MIG_EXPORT_COMPUTE_INSTANCE, MIG_EXPORT_GPU_INSTANCE, MIG_GET_CAPACITY, MIG_GET_COMPUTE_IDS,
    MIG_GET_COMPUTE_INSTANCE, MIG_GET_COMPUTE_PROFILES, MIG_GET_GPU_INSTANCES,
    MIG_GET_GPU_PROFILES, MIG_GET_MEMORY_CONFIG, MIG_GET_MEMORY_PARTITION_TABLE,
    MIG_GET_MEMORY_RANGES, MIG_GET_PARTITIONABLE_ENGINES, MIG_IMPORT_COMPUTE_INSTANCE,
    MIG_IMPORT_GPU_INSTANCE, MIG_INSTANCE_SPAN_END, MIG_SET_GPU_INSTANCE,
    MIG_SET_PARTITIONABLE_MEMORY, MIG_SET_PARTITIONING_MODE, MIG_VEID_COUNT, MIG_VMMU_SEGMENT_SIZE,
    SMS_PER_TPC,
};

pub(super) fn encode(
    state: &mut State,
    command: u32,
    request_params: &[u8],
    params: &mut [u8],
    mig_response_uuid: Option<[u8; 16]>,
) {
    match command {
        MIG_CHECK_CTS_ID => {
            params.copy_from_slice(request_params);
            // The full compute profile occupies CTS ID 0 and the only emulated GPC.
            params[12] = u8::from(word(request_params, 0) == 0 && word(request_params, 8) == 0);
        }
        MIG_SET_PARTITIONABLE_MEMORY => {
            let start = double_word(request_params, 8);
            let end = start + double_word(request_params, 0) - 1;
            state.mig.memory = (start, end);
            params.copy_from_slice(request_params);
            params[24..32].copy_from_slice(&start.to_le_bytes());
            params[32..40].copy_from_slice(&end.to_le_bytes());
        }
        MIG_GET_MEMORY_RANGES => {
            let (start, end) = state.mig.memory;
            let segment = MIG_VMMU_SEGMENT_SIZE;
            let first = if start == 0 { 0 } else { start / segment + 1 };
            let last = (end + 1) / segment - 1;
            for entry in params.chunks_exact_mut(16) {
                entry[..8].copy_from_slice(&1u64.to_le_bytes());
            }
            params[..8].copy_from_slice(&first.to_le_bytes());
            params[8..16].copy_from_slice(&last.to_le_bytes());
        }
        MIG_GET_MEMORY_CONFIG | MIG_GET_MEMORY_PARTITION_TABLE | MIG_SET_PARTITIONING_MODE => {}
        MIG_CREATE_COMPUTE_INSTANCE | MIG_GET_COMPUTE_INSTANCE => {
            let info = if command == MIG_CREATE_COMPUTE_INSTANCE {
                params.copy_from_slice(request_params);
                12
            } else {
                if state.mig.compute_instance.is_none() {
                    return;
                }
                put_word(params, 0, 1);
                36
            };
            for (offset, value) in [
                (0, 1),
                (8, MIG_VEID_COUNT),
                (12, 1),
                (40, u32::from(SMS_PER_TPC)),
            ] {
                put_word(params, info + offset, value);
            }
            if command == MIG_CREATE_COMPUTE_INSTANCE {
                let id_offset = params.len() - 32;
                put_word(params, id_offset, 0);
            }
        }
        MIG_DELETE_COMPUTE_INSTANCE => params.copy_from_slice(request_params),
        MIG_GET_COMPUTE_IDS => {
            if let Some(uuid) = state.mig.compute_instance {
                put_word(params, 0, 1);
                let bits = u128::from_be_bytes(uuid);
                let major = bits >> 96;
                let minor = (bits >> 80) & 0xffff;
                let version = (bits >> 64) & 0xffff;
                let variant = (bits >> 48) & 0xffff;
                let node = bits & 0xffff_ffff_ffff;
                let name =
                    format!("MIG-{major:08x}-{minor:04x}-{version:04x}-{variant:04x}-{node:012x}");
                // The eight compute IDs are followed by the NUL-terminated device UUIDs.
                params[36..76].copy_from_slice(name.as_bytes());
            }
        }
        MIG_EXPORT_COMPUTE_INSTANCE => {
            params[40..56].copy_from_slice(&state.mig.compute_instance.unwrap());
            // A CI exports the GI's local engine indices. The GI itself exports physical IDs.
            let engines = (1 << 1) | (1 << copy_channel::mig_copy_engine_type(state.model));
            for (offset, value) in [(8, engines), (60, 1), (72, MIG_VEID_COUNT), (76, 2)] {
                put_word(params, offset, value);
            }
        }
        MIG_IMPORT_COMPUTE_INSTANCE => params.copy_from_slice(request_params),
        MIG_GET_CAPACITY | MIG_COMPUTE_CAPACITY => {
            let flags = word(request_params, 0);
            let static_info = if command == MIG_GET_CAPACITY {
                request_params[276]
            } else {
                0
            };
            put_word(params, 0, flags);
            params[276] = static_info;
            if flags == 0 {
                put_word(params, 140, 1);
                put_word(params, 272, 1);
                let (end, in_use) = if command == MIG_GET_CAPACITY {
                    (MIG_INSTANCE_SPAN_END, state.mig.gpu_instance.is_some())
                } else {
                    (0, state.mig.compute_instance.is_some())
                };
                params[152..160].copy_from_slice(&end.to_le_bytes());
                if !in_use && static_info == 0 {
                    put_word(params, 4, 1);
                    put_word(params, 136, 1);
                    params[16..24].copy_from_slice(&end.to_le_bytes());
                }
            }
        }
        MIG_SET_GPU_INSTANCE => {
            params.copy_from_slice(request_params);
            if let Some(uuid) = mig_response_uuid {
                put_word(params, 8, 0);
                params[12..28].copy_from_slice(&uuid);
            }
        }
        MIG_GET_GPU_INSTANCES => {
            params[1860] = request_params[1860];
            if state.mig.gpu_instance.is_some() {
                for (offset, value) in [
                    (8, 1),
                    (12, MIG_VEID_COUNT),
                    (16, 2),
                    (20, 1),
                    (40, 1),
                    (44, 1),
                    (52, 1),
                    (84, 1),
                    (148, MIG_VEID_COUNT),
                    (216, 1),
                    (1856, 1),
                ] {
                    put_word(params, offset, value);
                }
                let (start, end) = state.mig.memory;
                params[184..192].copy_from_slice(&(end - start + 1).to_le_bytes());
                params[200..208].copy_from_slice(&MIG_INSTANCE_SPAN_END.to_le_bytes());
                params[208] = 1;
            }
        }
        MIG_EXPORT_GPU_INSTANCE => {
            params[4..20].copy_from_slice(&state.mig.gpu_instance.unwrap());
            for (offset, value) in [(24, MIG_ENGINES), (60, 1), (64, 1), (72, MIG_VEID_COUNT)] {
                put_word(params, offset, value);
            }
        }
        MIG_IMPORT_GPU_INSTANCE => {
            params.copy_from_slice(request_params);
            params[4..20].copy_from_slice(&mig_response_uuid.unwrap());
        }
        MIG_GET_PARTITIONABLE_ENGINES => put_word(params, 0, MIG_ENGINES),
        MIG_GET_COMPUTE_PROFILES => {
            for (offset, value) in [(0, 1), (12, 1), (16, MIG_VEID_COUNT), (20, 2), (24, 1)] {
                put_word(params, offset, value);
            }
        }
        MIG_GET_GPU_PROFILES => {
            for (offset, value) in [
                (0, 1),
                (12, 1),
                (20, 1),
                (24, 1),
                (32, MIG_VEID_COUNT),
                (36, 2),
                (40, 1),
                (64, 1),
            ] {
                put_word(params, offset, value);
            }
        }
        _ => unreachable!("unrecognized MIG control reply"),
    }
}
