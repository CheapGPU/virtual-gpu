/* SPDX-License-Identifier: MIT */

use rustix::fs::{fcntl_add_seals, SealFlags};
use vfio_user::DmaMapFlags;

use super::*;

#[test]
fn system_atomics_return_previous_values_to_competing_lanes() {
    let model = Model::RTX_5090;
    let sealed_file = |length| {
        let file = File::from(
            memfd_create(
                "sass-atomic-test",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        );
        file.set_len(length).unwrap();
        fcntl_add_seals(&file, SealFlags::SHRINK).unwrap();
        file
    };
    let bar = Bar2::new(sealed_file(model.framebuffer_bytes()), model);
    let root = 0x1000;
    let mut dma = DmaMappings::default();
    let system = 0x0040_0000u64;
    dma.map(
        DmaMapFlags::READ | DmaMapFlags::WRITE,
        0,
        system,
        4096,
        Some(sealed_file(4096)),
    )
    .unwrap();
    bar.write_framebuffer(root, &0x20_0001u64.to_le_bytes())
        .unwrap();
    bar.write_framebuffer(root + 16, &(system | 5).to_le_bytes())
        .unwrap();
    let memory = Memory::new(&bar, VirtualDirectory::new(root, false, 21), &dma, model).unwrap();

    let program = 0x3000;
    let mut code = Vec::new();
    for (low, high) in [
        (0x0000_0010_0203_738bu64, 0x004e_a800_001f_4111u64), // CAS SYS R3, [R2], R16, R17
        (0x0000_080c_060a_738b, 0x0205_2800_0013_450e), // CAS.64 SYS P1, R10, [R6+8], R12, R14
        (0x8000_0808_0604_798a, 0x0002_a800_0c15_5524), // EXCH.64 SYS P2, R4, desc[UR36][R6+8], R8
        control_flow::EXIT,
    ] {
        code.extend_from_slice(&low.to_le_bytes());
        code.extend_from_slice(&high.to_le_bytes());
    }
    memory.write(program, &code).unwrap();

    const INITIAL: u64 = 0x89ab_cdef_1234_5678;
    const CAS_VALUES: [u64; 2] = [0x7654_3210_fedc_ba98, 0xfedc_ba98_7654_3210];
    const EXCHANGE_VALUES: [u64; 2] = [0x1111_1111_2222_2222, 0x3333_3333_4444_4444];
    let shared_target = (u64::from(SHARED_WINDOW_HIGH) << 32) | 16;
    for target in [0x100u64, 0x20_0100, shared_target] {
        let mut grid =
            Grid::new(program, Default::default(), [1; 3], [2, 1, 1], 32, [1; 3]).unwrap();
        let initial = [INITIAL as u32, (INITIAL >> 32) as u32];
        if target == shared_target {
            grid.ctas[0].shared[16..24].copy_from_slice(&INITIAL.to_le_bytes());
            grid.ctas[0].shared[24..32].copy_from_slice(&INITIAL.to_le_bytes());
        } else {
            // A system atomic must see writes staged by the same grid before it runs.
            grid.writes.stage(target, &initial).unwrap();
            grid.writes.stage(target + 8, &initial).unwrap();
        }
        for (lane, (cas, exchange)) in grid.ctas[0]
            .lanes
            .iter_mut()
            .zip(CAS_VALUES.into_iter().zip(EXCHANGE_VALUES))
        {
            set_pair(&mut lane.registers, 2, target).unwrap();
            set_pair(&mut lane.registers, 6, target).unwrap();
            set_pair(&mut lane.registers, 8, exchange).unwrap();
            set_pair(&mut lane.registers, 12, INITIAL).unwrap();
            set_pair(&mut lane.registers, 14, cas).unwrap();
            lane.registers[16] = INITIAL as u32;
            lane.registers[17] = cas as u32;
        }
        assert!((0..8).any(|_| grid.step(&memory, &mut 8).unwrap()));
        let lanes = &grid.ctas[0].lanes;
        let mut bytes = [0; 16];
        if target == shared_target {
            bytes.copy_from_slice(&grid.ctas[0].shared[16..32]);
        } else {
            memory.read(target, &mut bytes).unwrap();
        }
        let won_32 = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let exchanged = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let winner_32 = CAS_VALUES
            .iter()
            .position(|value| *value as u32 == won_32)
            .unwrap();
        let last_exchange = EXCHANGE_VALUES
            .iter()
            .position(|value| *value == exchanged)
            .unwrap();
        let won_64 = pair(&lanes[1 - last_exchange].registers, 4).unwrap();
        let winner_64 = CAS_VALUES
            .iter()
            .position(|value| *value == won_64)
            .unwrap();
        for (index, lane) in lanes.iter().enumerate() {
            assert_eq!(
                lane.registers[3],
                if index == winner_32 {
                    INITIAL as u32
                } else {
                    won_32
                }
            );
            assert_eq!(
                pair(&lane.registers, 10).unwrap(),
                if index == winner_64 { INITIAL } else { won_64 }
            );
            assert!(lane.predicates[1] && lane.predicates[2]);
        }
        assert_eq!(
            pair(&lanes[last_exchange].registers, 4).unwrap(),
            EXCHANGE_VALUES[1 - last_exchange]
        );
        assert_eq!(bytes[4..8], initial[1].to_le_bytes());
    }
}
