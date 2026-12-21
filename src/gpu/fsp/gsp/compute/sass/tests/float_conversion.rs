/* SPDX-License-Identifier: MIT */

use super::*;

#[test]
fn double_arithmetic_keeps_low_bits_and_compares_unordered_values() {
    let code = [
        (0x3ff0_0000_0400_742a, 0x000e_e200_03f0_d000), // DSETP.NEU.AND P0, PT, R4, 1, PT.
        (0x4000_0000_0406_7429, 0x002e_2400_0000_0000), // DADD R6, R4, 2.
        super::control_flow::EXIT,
    ];
    let values = [1.0, 1.0 + 2.0 * f64::EPSILON, f64::NAN];
    let grid = super::control_flow::execute(&code, values.len() as u32, |grid| {
        for (lane, value) in grid.ctas[0].lanes.iter_mut().zip(values) {
            set_pair(&mut lane.registers, 4, value.to_bits()).unwrap();
        }
    });
    for (lane, value) in grid.ctas[0].lanes.iter().zip(values) {
        assert_eq!(lane.predicates[0], value != 1.0);
        let result = f64::from_bits(pair(&lane.registers, 6).unwrap());
        if value.is_nan() {
            assert!(result.is_nan());
        } else {
            assert_eq!(result, value + 2.0);
        }
    }
}

fn with_memory(test: impl FnOnce(&Memory<'_>)) {
    let model = Model::H100_SXM;
    let framebuffer =
        File::from(memfd_create("gpu-float-conversion", MemfdFlags::CLOEXEC).unwrap());
    let bar = Bar2::new(framebuffer, model);
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    test(&memory);
}

#[test]
fn cccl_fabric_widens_both_halves_of_a_packed_half_pair() {
    with_memory(|memory| {
        let low = Instruction::decode(0x2000_001a_ff00_7230, 0x002f_ca00_0000_4100).unwrap();
        let high = Instruction::decode(0x3000_001a_ff1a_7230, 0x000f_ca00_0000_4100).unwrap();
        let mut lane = Lane::default();
        lane.registers[26] = 0x4000_3c00; // 2.0 in H1, 1.0 in H0.
        let mut writes = StagedWrites::default();
        lane.execute_for_test(&low, memory, &mut writes).unwrap();
        lane.execute_for_test(&high, memory, &mut writes).unwrap();
        assert_eq!(lane.registers[0], 1.0f32.to_bits());
        assert_eq!(lane.registers[26], 2.0f32.to_bits());
    });
}

#[test]
fn cccl_fabric_packs_float_and_immediate_as_bfloat_pair() {
    with_memory(|memory| {
        let pack = Instruction::decode(0x4080_0000_1616_783e, 0x000f_ce00_0000_10ff).unwrap();
        for (input, expected_high) in [
            (1.5f32.to_bits(), 0x3fc0u32),
            (0x3f80_8000, 0x3f80), // Halfway rounds to the even BF16 value.
            (0x3f81_8000, 0x3f82),
        ] {
            let mut lane = Lane::default();
            lane.registers[22] = input;
            lane.execute_for_test(&pack, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[22], (expected_high << 16) | 0x4080);
        }
    });
}

#[test]
fn cccl_cub_adds_uniform_and_lane_floats() {
    with_memory(|memory| {
        let add = Instruction::decode(0x0000_0006_0304_7e21, 0x000f_d800_0800_0000).unwrap();
        let mut lane = Lane::default();
        lane.registers[3] = 1.5f32.to_bits();
        lane.uniform[6] = 2.25f32.to_bits();
        lane.execute_for_test(&add, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[4], 3.75f32.to_bits());

        let alias = Instruction::decode(0x0000_0006_0303_7e21, 0x000f_d800_0800_0000).unwrap();
        lane.execute_for_test(&alias, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[3], 3.75f32.to_bits());
    });
}

#[test]
fn cccl_pstl_compares_broadcast_bfloat_halves_unordered() {
    with_memory(|memory| {
        let compare = Instruction::decode(0x2000_0008_0400_7e34, 0x001f_da00_0bf0_d802).unwrap();
        for (left, right, expected) in [
            (0x1234_3f80, 0x5678_3f80, false),
            (0x1234_3fc0, 0x5678_3f80, true),
            (0x1234_7fc0, 0x5678_7fc0, true),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = left;
            lane.uniform[8] = right;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
    });
}

#[test]
fn cccl_pstl_compares_double_with_uniform_pair_unordered() {
    with_memory(|memory| {
        let compare = Instruction::decode(0x0000_0008_0200_7e2a, 0x001e_2400_0bf0_d000).unwrap();
        for (left, right, expected) in [
            (1.0f64.to_bits(), 1.0f64.to_bits(), false),
            (2.0f64.to_bits(), 1.0f64.to_bits(), true),
            (f64::NAN.to_bits(), f64::NAN.to_bits(), true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, left).unwrap();
            set_pair(&mut lane.uniform, 8, right).unwrap();
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
    });
}

#[test]
fn blackwell_fsetp_gt_compares_absolute_input_in_order() {
    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        for src in [3_usize, 4] {
            let low = 0x7e80_0000_0000_780b | ((src as u64) << 24);
            let instruction = Instruction::decode(low, 0x000f_c800_03f0_4200).unwrap();
            // Result bits observed on a physical RTX 5090.
            for (input, expected) in [
                (0x7e7f_ffff, false),
                (0x7e80_0000, false),
                (0x7e80_0001, true),
                (0xfe80_0001, true),
                (0x7fc0_0000, false),
                (0xffc0_0000, false),
                (0x7f80_0000, true),
            ] {
                let mut lane = Lane::default();
                lane.registers[src] = input;
                lane.predicates[0] = !expected;
                lane.execute_for_test(&instruction, memory, &mut writes)
                    .unwrap();
                assert_eq!(lane.predicates[0], expected, "R{src}: {input:08x}");
            }
        }
    });
}

#[test]
fn blackwell_tensor_division_selection_and_conversions() {
    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        let select = Instruction::decode(0x3e80_0000_0505_7808, 0x000f_e200_0400_0000).unwrap();
        let multiply = Instruction::decode(0x0000_0005_0404_7220, 0x000f_cc00_0040_0000).unwrap();
        let truncate = Instruction::decode(0x0000_0005_0205_7220, 0x000f_e200_0040_c000).unwrap();
        let to_unsigned =
            Instruction::decode(0x0000_0005_0005_7305, 0x000e_6400_0020_f000).unwrap();
        let mut lane = Lane::default();

        for (predicate, expected) in [(false, 0x7f80_0001), (true, 0x3e80_0000)] {
            lane.registers[5] = 0x7f80_0001;
            lane.predicates[0] = predicate;
            lane.execute_for_test(&select, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[5], expected);
        }
        for (input, multiplier, nearest, toward_zero) in [
            (0x3f80_0001, 0x3fc0_0000, 0x3fc0_0002, 0x3fc0_0001),
            (0xbf80_0001, 0x3fc0_0000, 0xbfc0_0002, 0xbfc0_0001),
            (3, 0x3f00_0000, 2, 1),
        ] {
            lane.registers[2] = input;
            lane.registers[4] = input;
            lane.registers[5] = multiplier;
            lane.execute_for_test(&multiply, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[4], nearest, "FMUL {input:08x}");
            lane.execute_for_test(&truncate, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[5], toward_zero, "FMUL.RZ {input:08x}");
        }
        for (input, expected) in [
            (0x3ff3_3333, 1),
            (0xbfcc_cccd, 0),
            (0x4f7f_ffff, 0xffff_ff00),
            (0x4f80_0000, u32::MAX),
            (0x7fc0_0001, 0),
            (1, 0),
        ] {
            lane.registers[5] = input;
            lane.execute_for_test(&to_unsigned, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[5], expected, "F2I {input:08x}");
        }
    });
}

#[test]
fn packed_half_conversion_preserves_rounding_and_signed_zero() {
    with_memory(|memory| {
        let pack = Instruction::decode(0x0000_0005_0408_723e, 0xff).unwrap();
        // HADD2.F32 widens the low half of R8 into R10.
        let widen = Instruction::decode(0x2000_0008_ff0a_7230, 0x4100).unwrap();
        let mut writes = StagedWrites::default();
        for (inputs, packed, expanded) in [
            // The midpoints around 1 + 2^-10 round to the even half on each side.
            ([0x3f80_3000, 0x3f80_1000], 0x3c02_3c00, 0x3f80_0000),
            ([0x3f80_1000, 0x3f80_3000], 0x3c00_3c02, 0x3f80_4000),
            // Negative zero and the smallest positive half subnormal.
            ([0x4000_0000, 0x8000_0000], 0x4000_8000, 0x8000_0000),
            ([0x8000_0000, 0x3380_0000], 0x8000_0001, 0x3380_0000),
            // Halfway between zero and the first subnormal, with both signs.
            ([0xb300_0000, 0x3300_0000], 0x8000_0000, 0),
        ] {
            let mut lane = Lane::default();
            lane.registers[4..6].copy_from_slice(&inputs);
            lane.registers[10] = u32::MAX;
            lane.execute_for_test(&pack, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[8], packed, "pack {inputs:08x?}");
            lane.execute_for_test(&widen, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[10], expanded, "widen {packed:08x}");
        }
    });
}

#[test]
fn blackwell_i2f_u16_converts_the_low_halfword_to_float() {
    with_memory(|memory| {
        // I2F.U16 R4, R3 from the CCCL Blackwell 4D tensor-copy kernel.
        let instruction =
            Instruction::decode(0x0000_0003_0004_7306, 0x000e_6200_0010_1000).unwrap();
        let mut writes = StagedWrites::default();
        for (input, expected) in [
            (0xffff_0000, 0.0f32),
            (0xabcd_8000, 32768.0),
            (u32::MAX, 65535.0),
        ] {
            let mut lane = Lane::default();
            lane.registers[3] = input;
            lane.execute_for_test(&instruction, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[4], expected.to_bits(), "input {input:08x}");
        }
    });
}

#[test]
fn packed_half_comparisons_distinguish_ordered_and_unordered_conditions() {
    with_memory(|memory| {
        let gt_half = Instruction::decode(0xc500_c500_1e00_7434, 0x03f0_4800).unwrap();
        let ge_bfloat = Instruction::decode(0x4000_4000_1e00_7434, 0x03f2_e802).unwrap();
        let ne_float = Instruction::decode(0x3f80_0000_1c00_780b, 0x03f4_d000).unwrap();
        let mut writes = StagedWrites::default();
        for (half, bfloat, float, expected) in [
            (0xc500, 0x4000, 1.0f32.to_bits(), [false, true, false]),
            (0xc400, 0x3f80, 2.0f32.to_bits(), [true, false, true]),
            (0x7e00, 0x7fc0, f32::NAN.to_bits(), [false, true, true]),
        ] {
            let mut lane = Lane::default();
            lane.registers[30] = 0x7e00_0000 | half;
            lane.execute_for_test(&gt_half, memory, &mut writes)
                .unwrap();
            lane.registers[30] = bfloat;
            lane.execute_for_test(&ge_bfloat, memory, &mut writes)
                .unwrap();
            lane.registers[28] = float;
            lane.execute_for_test(&ne_float, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[..3], expected);
        }
    });
}

#[test]
fn blackwell_i2fp_uses_encoded_rounding_for_unsigned_registers() {
    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        // The first two words come from the unchanged CCCL 4D and 5D kernels.
        for (low, high, src, dst) in [
            (0x0000_0002_0002_7245, 0x000f_e200_0020_d000, 2, 2),
            (0x0000_0000_0000_7245, 0x000f_e200_0020_d000, 0, 0),
            (0x0000_0002_0007_7245, 0x004f_ca00_0020_d000, 2, 7),
        ] {
            let instruction = Instruction::decode(low, high).unwrap();
            for (input, expected) in [
                (0, 0),
                (0x0100_0002, 0x4b80_0001), // 2^24 + 2 is exact.
                (0x0100_0003, 0x4b80_0001), // Nearest-even would produce 2^24 + 4.
                (0x8000_0000, 0x4f00_0000),
                (u32::MAX, 0x4f7f_ffff),
            ] {
                let mut lane = Lane::default();
                lane.registers[dst] = u32::MAX;
                lane.registers[src] = input;
                lane.execute_for_test(&instruction, memory, &mut writes)
                    .unwrap();
                assert_eq!(lane.registers[dst], expected, "R{dst}, R{src}: {input:08x}");
            }
        }
        let nearest = Instruction::decode(0x0000_0002_0003_7245, 0x000f_c800_0020_1000).unwrap();
        for (input, expected) in [
            (0x0100_0003, 0x4b80_0002), // Tie rounds to the even FP32 value.
            (u32::MAX, 0x4f80_0000),    // Nearest rounds up to 2^32.
        ] {
            let mut lane = Lane::default();
            lane.registers[2] = input;
            lane.execute_for_test(&nearest, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[3], expected);
        }
        let alias = Instruction::decode(0x0000_0002_0002_7245, 0x000f_c800_0020_1000).unwrap();
        let mut lane = Lane::default();
        lane.registers[2] = 0x0100_0003;
        lane.execute_for_test(&alias, memory, &mut writes).unwrap();
        assert_eq!(lane.registers[2], 0x4b80_0002);
    });
}

#[test]
fn integer_conversion_rounds_up_from_general_and_uniform_registers() {
    let unsigned = [
        (0x00ff_ffffu32, 0x4b7f_ffffu32), // 2^24 - 1 is exact.
        (0x0100_0000, 0x4b80_0000),       // 2^24 is exact.
        (0x0100_0001, 0x4b80_0001),       // 2^24 + 1 rounds up to 2^24 + 2.
        (0x0100_0002, 0x4b80_0001),       // 2^24 + 2 is exact.
        (u32::MAX, 0x4f80_0000),          // Rounds up to 2^32.
    ];
    let signed = [
        (0x0100_0001u32, 0x4b80_0001u32), // 2^24 + 1 rounds up to 2^24 + 2.
        (0xfeff_ffff, 0xcb80_0000),       // -(2^24 + 1) rounds up to -2^24.
        (0xfeff_fffd, 0xcb80_0001),       // -(2^24 + 3) rounds up to -(2^24 + 2).
        (0x8000_0000, 0xcf00_0000),       // i32::MIN is exact.
        (0x7fff_ffff, 0x4f00_0000),       // i32::MAX rounds up to 2^31.
        (u32::MAX, 0xbf80_0000),          // The same input bits represent -1.
    ];

    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        for (cases, register_mode, uniform_mode) in [
            (&unsigned[..], 0x0020_9000, 0x0820_9000),
            (&signed[..], 0x0020_9400, 0x0820_9400),
        ] {
            let register = Instruction::decode(0x0000_0004_0008_7306, register_mode).unwrap();
            let uniform = Instruction::decode(0x0000_0004_0008_7d06, uniform_mode).unwrap();
            for &(input, expected) in cases {
                // Keep a distinct value in the other bank so using it will fail.
                for (is_uniform, instruction) in [(false, &register), (true, &uniform)] {
                    let mut lane = Lane::default();
                    lane.registers[4] = if is_uniform { 7 } else { input };
                    lane.uniform[4] = if is_uniform { input } else { 7 };
                    lane.execute_for_test(instruction, memory, &mut writes)
                        .unwrap();
                    assert_eq!(
                        lane.registers[8], expected,
                        "input {input:08x}, mode {register_mode:08x}, uniform {is_uniform}"
                    );
                }
            }
        }
    });
}

#[test]
fn blackwell_hfma2_adds_packed_half_immediates_to_negated_zero() {
    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        for (low, dst, expected) in [
            // Unchanged CCCL 4D and 5D tensor-copy kernels, with halves (15, 0).
            (0x4b80_0000_ff05_7431, 5, 0x4b80_0000),
            (0x4b80_0000_ff04_7431, 4, 0x4b80_0000),
            // Distinct nonzero halves verify that neither lane is discarded or swapped.
            (0x3c00_0001_ff05_7431, 5, 0x3c00_0001),
            // -0 * +0 preserves a negative zero addend and yields +0 for a positive zero.
            (0x8000_0000_ff05_7431, 5, 0x8000_0000),
            // Blackwell canonicalizes NaN per half, leaving the other lane's -Inf intact.
            (0x7c01_fc00_ff05_7431, 5, 0x7fff_fc00),
        ] {
            let instruction = Instruction::decode(low, 0x000f_e200_0000_01ff).unwrap();
            let mut lane = Lane::default();
            lane.registers[4..6].fill(u32::MAX);
            lane.execute_for_test(&instruction, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[dst], expected, "instruction {low:016x}");
        }
    });
}
