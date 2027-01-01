/* SPDX-License-Identifier: MIT */

use rustix::fs::{fcntl_add_seals, SealFlags};
use vfio_user::DmaMapFlags;

use super::*;

#[test]
fn cccl_shared_min_accepts_uniform_and_register_addresses() {
    for (instruction, register_address) in [
        // Released none_of: @P0 ATOMS.MIN RZ, [UR6+0x4], R2.
        ((0x0000_0402_ffff_098c, 0x0001_e200_0880_0006), false),
        // Released CDP: @P0 ATOMS.MIN RZ, [R15+0x4], R4.
        ((0x0000_0404_0fff_038c, 0x0001_e200_0080_0000), true),
    ] {
        let code = [instruction, control_flow::EXIT];
        for (initial, candidate, guard, expected) in [
            (0x8000_0005u32, 7u32, true, 7u32),
            (4, 7, true, 4),
            (10, 2, false, 10),
        ] {
            let grid = control_flow::execute(&code, 1, |grid| {
                grid.ctas[0].shared[24..28].copy_from_slice(&initial.to_le_bytes());
                let lane = &mut grid.ctas[0].lanes[0];
                lane.uniform[6] = 20;
                lane.registers[15] = 20;
                lane.registers[if register_address { 4 } else { 2 }] = candidate;
                lane.predicates[0] = guard;
            });
            let value = u32::from_le_bytes(grid.ctas[0].shared[24..28].try_into().unwrap());
            assert_eq!(value, expected);
        }
    }
}

#[test]
fn cccl_block_reduce_shared_add_uses_uniform_address_and_guard() {
    // @P0 ATOMS.ADD RZ, [UR5+0x10], R0 from the released SM120 CTest.
    let code = [
        (0x0000_1000_ffff_098c, 0x0003_e400_0800_0005),
        control_flow::EXIT,
    ];
    for (guard, expected) in [(true, 13u32), (false, 10)] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared[16..20].copy_from_slice(&10u32.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[5] = 0;
            lane.registers[0] = 3;
            lane.predicates[0] = guard;
        });
        assert_eq!(
            u32::from_le_bytes(grid.ctas[0].shared[16..20].try_into().unwrap()),
            expected
        );
    }
}

#[test]
fn competing_shared_atomics_return_a_serial_order_even_when_operands_alias() {
    // Accept either lane order. Each outcome lists both previous
    // values and the final shared value, including the upper words.
    let a = 0x1111_2222_3333_4444_5555_6666_7777_0001u128;
    let b = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_8888_0002u128;
    let add = [[1, a + 1, a + b + 1], [b + 1, 1, a + b + 1]];
    let or = [[1, a | 1, a | b | 1], [b | 1, 1, a | b | 1]];
    let exchange = [[1, a, b], [b, 1, a]];
    for (low, high, width, src, dst, outcomes) in [
        // ATOMS.ADD R2, [UR4], R2 and ATOMS.OR R3, [R18], R3.
        (0x0000_0002_ff02_098c, 0x0800_0004, 4, 2, 2, add),
        (0x0000_0003_1203_738c, 0x0300_0000, 4, 3, 3, or),
        // ATOMS.EXCH R0, [R0], R5 aliases the address. The wider
        // exchanges overwrite the source with the previous value.
        (0x0000_0005_0000_738c, 0x0400_0000, 4, 5, 0, exchange),
        (0x0000_0004_ff04_798c, 0x0c00_0404, 8, 4, 4, exchange),
        (0x0000_0004_ff04_798c, 0x0c00_0804, 16, 4, 4, exchange),
    ] {
        let grid = control_flow::execute(&[(low, high), control_flow::EXIT], 2, |grid| {
            let cta = &mut grid.ctas[0];
            cta.shared[16] = 1;
            for (lane, value) in cta.lanes.iter_mut().zip([a, b]) {
                lane.uniform[4] = 16;
                lane.registers[18] = 16;
                lane.registers[0] = 16;
                lane.predicates[0] = true;
                load_register_bytes(
                    &mut lane.registers[src..],
                    &value.to_le_bytes()[..width],
                    false,
                );
            }
        });
        let cta = &grid.ctas[0];
        let previous = |lane: &Lane| {
            let mut bytes = [0; 16];
            store_register_bytes(&lane.registers, dst, &mut bytes[..width]);
            u128::from_le_bytes(bytes)
        };
        let result = [
            previous(&cta.lanes[0]),
            previous(&cta.lanes[1]),
            u128::from_le_bytes(cta.shared[16..32].try_into().unwrap()),
        ];
        let mask = u128::MAX >> (8 * (16 - width));
        assert!(
            outcomes
                .into_iter()
                .any(|order| order.map(|word| word & mask) == result),
            "{low:x}: {result:x?}"
        );
    }
}

#[test]
fn cccl_shared_popcount_increment_counts_active_lanes() {
    // Radix sort uses R17/R65+URZ; topk also uses R0+UR40+0x400.
    for (instruction, address_register, base, uniform_register, uniform_value, location) in [
        (
            (0x0000_0000_11ff_7f8c, 0x0003_e200_0d80_00ff),
            17,
            24,
            4,
            0,
            24,
        ),
        (
            (0x0000_0000_41ff_7f8c, 0x0001_e200_0d80_00ff),
            65,
            24,
            4,
            0,
            24,
        ),
        (
            (0x0000_0000_00ff_7f8c, 0x0007_e800_0d80_0004),
            0,
            4,
            4,
            20,
            24,
        ),
        (
            (0x0004_0000_00ff_7f8c, 0x0003_e400_0d80_0028),
            0,
            4,
            40,
            20,
            0x418,
        ),
    ] {
        let code = [instruction, control_flow::EXIT];
        let grid = control_flow::execute(&code, 2, |grid| {
            grid.ctas[0].shared.resize(location + 4, 0);
            grid.ctas[0].shared[location..location + 4].copy_from_slice(&3u32.to_le_bytes());
            for lane in &mut grid.ctas[0].lanes {
                lane.registers[address_register] = base;
                lane.uniform[uniform_register] = uniform_value;
            }
        });
        assert_eq!(
            u32::from_le_bytes(
                grid.ctas[0].shared[location..location + 4]
                    .try_into()
                    .unwrap()
            ),
            5
        );
    }
}

#[test]
fn cccl_topk_shared_add_returns_previous_value_with_overlapping_address_register() {
    // ATOMS.ADD R0, [R0+0x82c], R5 from the released SM120 batched topk.
    let code = [
        (0x0008_2c05_0000_738c, 0x000e_6400_0000_0000),
        control_flow::EXIT,
    ];
    let grid = control_flow::execute(&code, 1, |grid| {
        grid.ctas[0].shared.resize(0x830, 0);
        grid.ctas[0].shared[0x82c..0x830].copy_from_slice(&10u32.to_le_bytes());
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[0] = 0;
        lane.registers[5] = 3;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[0], 10);
    assert_eq!(
        u32::from_le_bytes(grid.ctas[0].shared[0x82c..0x830].try_into().unwrap()),
        13
    );
}

#[test]
fn cccl_pstl_shared_cas_reports_whether_the_lane_won() {
    // Released replace_copy_if: ATOMS.CAST.SPIN.64 P0, [R3+0x8], R20, R22.
    let code = [
        (0x0000_0814_0300_758d, 0x000e_2400_0180_0416),
        control_flow::EXIT,
    ];
    const INITIAL: u64 = 0x1122_3344_5566_7788;
    const REPLACEMENT: u64 = 0x8877_6655_4433_2211;
    for (expected, won) in [(INITIAL, true), (INITIAL + 1, false)] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared[24..32].copy_from_slice(&INITIAL.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[3] = 16;
            set_pair(&mut lane.registers, 20, expected).unwrap();
            set_pair(&mut lane.registers, 22, REPLACEMENT).unwrap();
        });
        let value = u64::from_le_bytes(grid.ctas[0].shared[24..32].try_into().unwrap());
        assert_eq!(value, if won { REPLACEMENT } else { INITIAL });
        assert_eq!(grid.ctas[0].lanes[0].predicates[0], won);
    }
}

#[test]
fn cccl_block_reduce_shared_cas32_reports_whether_the_lane_won() {
    // ATOMS.CAST.SPIN P0, [R0+0x10], R2, R3 from the released SM120 CTest.
    let code = [
        (0x0000_1002_0000_758d, 0x000e_2400_0180_0003),
        control_flow::EXIT,
    ];
    for (compare, expected, won) in [(5u32, 9u32, true), (6, 5, false)] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared[16..20].copy_from_slice(&5u32.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[0] = 0;
            lane.registers[2] = compare;
            lane.registers[3] = 9;
        });
        assert_eq!(
            u32::from_le_bytes(grid.ctas[0].shared[16..20].try_into().unwrap()),
            expected
        );
        assert_eq!(grid.ctas[0].lanes[0].predicates[0], won);
    }
}

#[test]
fn cccl_block_reduce_shared_cas_returns_the_previous_value() {
    // ATOMS.CAS R5, [R2], R4, R5 from the released SM120 CTest.
    let code = [
        (0x0000_0004_0205_738d, 0x000e_6400_0000_0005),
        control_flow::EXIT,
    ];
    for (compare, expected) in [(5u32, 9u32), (6, 5)] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared[16..20].copy_from_slice(&5u32.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2] = 16;
            lane.registers[4] = compare;
            lane.registers[5] = 9;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[5], 5);
        assert_eq!(
            u32::from_le_bytes(grid.ctas[0].shared[16..20].try_into().unwrap()),
            expected
        );
    }
    // ATOMS.CAS.128 R8, [R19], R8, R12. A difference in the last
    // word must prevent the entire exchange even when the first 96 bits match.
    let code = [
        (0x0000_0008_1308_738d, 0x000e_2800_0000_080c),
        control_flow::EXIT,
    ];
    for last in [4, 5] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared[16..32]
                .copy_from_slice(&0x4000000030000000200000001u128.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[19] = 16;
            lane.registers[8..12].copy_from_slice(&[1, 2, 3, last]);
            lane.registers[12..16].fill(u32::MAX);
        });
        assert_eq!(&grid.ctas[0].lanes[0].registers[8..12], &[1, 2, 3, 4]);
        let expected = if last == 4 {
            u128::MAX
        } else {
            0x4000000030000000200000001
        };
        assert_eq!(&grid.ctas[0].shared[16..32], &expected.to_le_bytes());
    }
}

#[test]
fn cccl_global_atomic_updates() {
    // Released replace_copy_if: REDG.E.MIN.64.STRONG.GPU
    // desc[UR10][R4.64], R2.
    let instruction = Instruction::decode(0x0000_0002_0400_798e, 0x000f_e200_0c92_e50a).unwrap();
    // Released none_of: @P0 REDG.E.MIN.STRONG.GPU desc[UR12][R2.64], R7.
    let min32 = Instruction::decode(0x0000_0007_0200_098e, 0x001f_e200_0c92_e10c).unwrap();
    // Released device copy: @P0 REDG.E.MAX.STRONG.GPU desc[UR36][R2.64], R5.
    let max32 = Instruction::decode(0x0000_0005_0200_098e, 0x0085_e200_0d12_e124).unwrap();
    let model = Model::RTX_5090;
    let framebuffer = File::from(
        memfd_create(
            "sass-global-min-test",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .unwrap(),
    );
    framebuffer.set_len(model.framebuffer_bytes()).unwrap();
    fcntl_add_seals(&framebuffer, SealFlags::SHRINK).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let address = 0x4000;
    // The unsuffixed .64 minimum is unsigned; a signed minimum would retain
    // this high-bit initial value instead of accepting the first candidate.
    memory
        .write(address, &(u64::MAX - 1).to_le_bytes())
        .unwrap();
    let mut lane = Lane::default();
    set_pair(&mut lane.registers, 4, address).unwrap();
    let mut writes = StagedWrites::default();
    for (candidate, expected) in [(50, 50u64), (75, 50), (5, 5)] {
        set_pair(&mut lane.registers, 2, candidate).unwrap();
        lane.execute_for_test(&instruction, &memory, &mut writes)
            .unwrap();
        let mut bytes = [0; 8];
        memory.read(address, &mut bytes).unwrap();
        assert_eq!(u64::from_le_bytes(bytes), expected);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
    }
    let address32 = address + 16;
    memory
        .write(address32, &(u32::MAX - 1).to_le_bytes())
        .unwrap();
    set_pair(&mut lane.registers, 2, address32).unwrap();
    lane.predicates[0] = true;
    for (candidate, expected) in [(50, 50u32), (75, 50), (5, 5)] {
        lane.registers[7] = candidate;
        lane.execute_for_test(&min32, &memory, &mut writes).unwrap();
        let mut bytes = [0; 4];
        memory.read(address32, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), expected);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
    }

    // Released CDP: @P0 ATOMG.E.MIN.STRONG.GPU PT, RZ,
    // desc[UR6][R2.64], R5. The return value is discarded.
    let atomic_min = Instruction::decode(0x8000_0005_02ff_09a8, 0x004f_e200_089e_f106).unwrap();
    let atomic_address = address + 24;
    memory
        .write(atomic_address, &(u32::MAX - 1).to_le_bytes())
        .unwrap();
    set_pair(&mut lane.registers, 2, atomic_address).unwrap();
    lane.predicates[0] = true;
    for (candidate, expected) in [(50, 50u32), (75, 50), (5, 5)] {
        lane.registers[5] = candidate;
        lane.execute_for_test(&atomic_min, &memory, &mut writes)
            .unwrap();
        let mut bytes = [0; 4];
        memory.read(atomic_address, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), expected);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
    }
    let max_address = address + 32;
    memory.write(max_address, &5u32.to_le_bytes()).unwrap();
    set_pair(&mut lane.registers, 2, max_address).unwrap();
    for (candidate, expected) in [(7, 7u32), (3, 7), (u32::MAX, u32::MAX)] {
        lane.registers[5] = candidate;
        lane.execute_for_test(&max32, &memory, &mut writes).unwrap();
        let mut bytes = [0; 4];
        memory.read(max_address, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), expected);
    }

    // Released for_each_in_extents: REDG.E.ADD.STRONG.GPU
    // desc[UR36][R16.64+0x400], R3.
    let add = Instruction::decode(0x0004_0003_1000_798e, 0x000f_e200_0c12_e124).unwrap();
    let add_address = address + 0x400;
    memory.write(add_address, &10u32.to_le_bytes()).unwrap();
    set_pair(&mut lane.registers, 16, address).unwrap();
    lane.registers[3] = 3;
    lane.execute_for_test(&add, &memory, &mut writes).unwrap();
    let mut bytes = [0; 4];
    memory.read(add_address, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 13);

    // Histogram uses REDG.E.ADD.STRONG.SM and partition_if uses
    // REDG.E.OR.STRONG.GPU. Both discard the old value.
    for (low, high, base, src, value, expected) in [
        (
            0x0000_0015_0800_798e,
            0x0001_e400_0c12_a10c,
            8,
            21,
            u32::MAX,
            12,
        ),
        (
            0x0000_000d_0400_798e,
            0x0001_e800_0f12_e108,
            4,
            13,
            0x85,
            0x8d,
        ),
    ] {
        let reduction = Instruction::decode(low, high).unwrap();
        set_pair(&mut lane.registers, base, add_address).unwrap();
        lane.registers[src] = value;
        lane.execute_for_test(&reduction, &memory, &mut writes)
            .unwrap();
        memory.read(add_address, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), expected);
        assert_eq!(lane.registers[src], value);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        assert!(Instruction::decode(low | 1 << 16, high).is_err());
    }

    // Released DeviceReduce::Min: REDG.E.ADD.F32.FTZ.RN.STRONG.GPU
    // desc[UR36][R2.64], R17.
    let float_add = Instruction::decode(0x0000_0011_0200_79a6, 0x002f_e200_0c12_f324).unwrap();
    let float_address = address + 0x600;
    memory.write(float_address, &1.5f32.to_le_bytes()).unwrap();
    set_pair(&mut lane.registers, 2, float_address).unwrap();
    lane.registers[17] = 0.25f32.to_bits();
    lane.execute_for_test(&float_add, &memory, &mut writes)
        .unwrap();
    memory.read(float_address, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 1.75f32.to_bits());
    assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);

    // Device radix-sort keys uses ATOMG.E.ADD.STRONG.GPU with the destination
    // sharing the address pair's low register.
    let fetch_add = Instruction::decode(0x8000_0007_0404_79a8, 0x002e_a400_081e_f108).unwrap();
    let fetch_add_address = address + 0x500;
    memory
        .write(fetch_add_address, &10u32.to_le_bytes())
        .unwrap();
    set_pair(&mut lane.registers, 4, fetch_add_address).unwrap();
    lane.registers[7] = 3;
    lane.execute_for_test(&fetch_add, &memory, &mut writes)
        .unwrap();
    assert_eq!(lane.registers[4], 10);
    let mut bytes = [0; 4];
    memory.read(fetch_add_address, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 13);
}

#[test]
fn cccl_stat_reduces_signed_extrema_at_displaced_global_addresses() {
    use super::control_flow::{execute, EXIT};

    let code = [
        (0x0000_4007_1200_198e, 0x000f_e200_0d12_e324), // @P1 REDG.E.MAX.S32 desc[UR36][R18.64+0x40], R7
        (0x0000_4409_1200_198e, 0x000f_e800_0c92_e324), // @P1 REDG.E.MIN.S32 desc[UR36][R18.64+0x44], R9
        (0x0000_0000_020a_7980, 0x0c10_1900),           // LDG.E R10, [R2.64]
        (0x0000_0000_040b_7980, 0x0c10_1900),           // LDG.E R11, [R4.64]
        EXIT,
    ];
    let candidates = [-33i32, 9, -1, 2, i32::MIN, i32::MAX];
    let grid = execute(&code, candidates.len() as u32, |grid| {
        for (lane, value) in grid.ctas[0].lanes.iter_mut().zip(candidates) {
            lane.registers[18] = 0x4000;
            lane.registers[2] = 0x4040;
            lane.registers[4] = 0x4044;
            lane.registers[7] = value as u32;
            lane.registers[9] = value as u32;
            lane.predicates[1] = value != i32::MIN && value != i32::MAX;
            // Truncating the descriptor to five bits would address invalid UR4.
            lane.uniform[4] = 1;
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.registers[10] as i32, 9);
        assert_eq!(lane.registers[11] as i32, -33);
    }
}

#[test]
fn system_atomics_return_previous_values_to_competing_lanes() {
    let (bar, dma, directory) = atomic_backing();
    let memory = Memory::new(&bar, directory, &dma, Model::RTX_5090).unwrap();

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

fn atomic_backing() -> (Bar2, DmaMappings, VirtualDirectory) {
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
    (bar, dma, VirtualDirectory::new(root, false, 21))
}

#[test]
fn cccl_wide_atomics_capture_aliased_operands_and_return_the_entire_old_word() {
    let (bar, dma, directory) = atomic_backing();
    let memory = Memory::new(&bar, directory, &dma, Model::RTX_5090).unwrap();
    let mut writes = StagedWrites::default();
    // atomic_dd uses ATOMG.E.CAS.128, integral_ref uses ATOM.E with a byte displacement.
    for (cas, exchange, base, offset) in [
        (
            (0x0000_0010_0214_73a9, 0x001e_e914),
            (0x8000_1004_1804_798a, 0x0c1e_f904),
            2,
            0,
        ),
        (
            (0x0000_1008_180c_738b, 0x001e_e90c),
            (0x8000_1004_1804_798a, 0x0c1e_f904),
            24,
            16,
        ),
        (
            (0x0000_1008_180c_738b, 0x001f_490c),
            (0x8000_1004_1804_798a, 0x0c1f_5904),
            24,
            16,
        ),
    ] {
        let compare = (cas.0 >> 32) as u8 as usize;
        let dst = (cas.0 >> 16) as u8 as usize;
        let cas = Instruction::decode(cas.0, cas.1).unwrap();
        let exchange = Instruction::decode(exchange.0, exchange.1).unwrap();
        for address in [0x110u64, 0x20_0110] {
            let mut lane = Lane::default();
            let old = [1u32, 2, 3, 4];
            let new = [5u32, 6, 7, 8];
            memory.write(address, &[0; 16]).unwrap();
            set_pair(&mut lane.registers, 24, address - 16).unwrap();
            lane.registers[4..8].copy_from_slice(&old);
            lane.execute_for_test(&exchange, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[4..8], [0; 4]);

            set_pair(&mut lane.registers, base, address - offset).unwrap();
            lane.registers[compare..compare + 4].copy_from_slice(&old);
            lane.registers[compare + 3] ^= 1;
            for _ in 0..2 {
                lane.registers[dst..dst + 4].copy_from_slice(&new);
                lane.execute_for_test(&cas, &memory, &mut writes).unwrap();
                assert_eq!(lane.registers[dst..dst + 4], old);
                lane.registers[compare + 3] = old[3];
            }
            let mut bytes = [0; 16];
            memory.read(address, &mut bytes).unwrap();
            assert_eq!(bytes.as_slice(), new.map(u32::to_le_bytes).as_flattened());

            set_pair(&mut lane.registers, 24, address - 8).unwrap();
            assert!(lane
                .execute_for_test(&exchange, &memory, &mut writes)
                .is_err());
        }
    }
}
