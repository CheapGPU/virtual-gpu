/* SPDX-License-Identifier: MIT */

use crate::gpu::bar2::allocate_framebuffer;

use super::*;

#[test]
fn cccl_reduce_selects_float_extremum_from_uniform_register() {
    with_memory(|memory| {
        for (encoding, minimum) in [
            (0x003f_ca00_0b80_0000, true),
            (0x003f_ca00_0f80_0000, false),
        ] {
            let select = Instruction::decode(0x0000_0004_0005_7c09, encoding).unwrap();
            for left in [2.0f32, 4.0, f32::NAN] {
                let mut lane = Lane::default();
                lane.registers[0] = left.to_bits();
                lane.uniform[4] = 3.0f32.to_bits();
                lane.execute_for_test(&select, memory, &mut StagedWrites::default())
                    .unwrap();
                let expected = if minimum {
                    left.min(3.0)
                } else {
                    left.max(3.0)
                };
                assert_eq!(lane.registers[5], expected.to_bits());
            }
        }
    });
}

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

#[test]
fn cccl_block_reduce_selects_double_extremum_and_quiets_two_nans() {
    with_memory(|memory| {
        for (low, mode, uniform_right, minimum) in [
            (0x0000_0006_0400_722a, 0x002e_2200_0390_0000, false, true),
            (0x0000_0006_0400_722a, 0x002e_2200_0390_f000, false, false),
            (0x0000_0004_0400_7e2a, 0x000e_2800_0b90_0000, true, true),
            (0x0000_0004_0400_7e2a, 0x000e_2600_0b90_f000, true, false),
            (0x0000_0004_0200_7e2a, 0x000e_2600_0ba2_0000, true, true),
        ] {
            // DSETP.MIN/MAX.AND with register or uniform source and P0/P1 or P1/P2 outputs.
            let compare = Instruction::decode(low, mode).unwrap();
            for (left, right, selected, both_nan) in [
                (2.0, 3.0, minimum, false),
                (3.0, 2.0, !minimum, false),
                (f64::NAN, 2.0, false, false),
                (2.0, f64::NAN, true, false),
                (f64::NAN, f64::NAN, true, true),
            ] {
                let mut lane = Lane::default();
                set_pair(
                    &mut lane.registers,
                    ((low >> 24) & 0xff) as u8,
                    left.to_bits(),
                )
                .unwrap();
                if uniform_right {
                    set_pair(&mut lane.uniform, 4, right.to_bits()).unwrap();
                } else {
                    set_pair(&mut lane.registers, 6, right.to_bits()).unwrap();
                }
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[((mode >> 17) & 7) as usize],
                    selected,
                    "mode {mode:016x}"
                );
                assert_eq!(
                    lane.predicates[((mode >> 20) & 7) as usize],
                    both_nan,
                    "mode {mode:016x}"
                );
            }
        }
    });
}

#[test]
fn cccl_block_reduce_selects_float_minimum_or_maximum() {
    with_memory(|memory| {
        for (mode, minimum) in [
            (0x002f_e200_0380_0000, true),
            (0x002f_e200_0780_0000, false),
        ] {
            let select = Instruction::decode(0x0000_000d_0202_7209, mode).unwrap();
            let cases: [(f32, f32); 3] = [(2.0, 3.0), (3.0, 2.0), (f32::NAN, 2.0)];
            for (left, right) in cases {
                let mut lane = Lane::default();
                lane.registers[2] = left.to_bits();
                lane.registers[13] = right.to_bits();
                lane.execute_for_test(&select, memory, &mut StagedWrites::default())
                    .unwrap();
                let expected = if minimum {
                    left.min(right)
                } else {
                    left.max(right)
                };
                assert_eq!(lane.registers[2], expected.to_bits(), "mode {mode:016x}");
            }
        }
    });
}

fn with_memory(test: impl FnOnce(&Memory<'_>)) {
    let model = Model::H100_SXM;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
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
            (0xffc0_0123, 0x7fff),
        ] {
            let mut lane = Lane::default();
            lane.registers[22] = input;
            lane.execute_for_test(&pack, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[22], (expected_high << 16) | 0x4080);
        }
        // PACK_AB.RZ truncates both halves before overwriting the source.
        for (literal, expected) in [
            (0x0040_0000u64, 0xbf81_0040),
            (0x7f7f_ffff, 0xbf81_7f7f),
            (0xff7f_ffff, 0xbf81_ff7f),
        ] {
            let op = Instruction::decode(literal << 32 | 0x1616_783e, 0x0001_90ff).unwrap();
            let mut lane = Lane::default();
            lane.registers[22] = 0xbf81_ffff;
            lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[22], expected);
        }
    });
}

#[test]
fn rsq64h_uses_the_double_high_word_for_literals_and_registers() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        // SM120 rsqrt.approx.ftz.f64, including the immediates in libcu++ hypot and roots.
        let register = Instruction::decode(0x0000_0002_0005_7308, 0x1c00).unwrap();
        for (high, expected) in [
            (0x7ff8_0000u32, 0x7fff_ffff),
            (0xfff8_1234, 0x7fff_ffff),
            (0x7ff1_2345, 0x7fff_ffff),
            (0x7ff0_0000, 0),
            (0xfff0_0000, 0x7fff_ffff),
            (0, 0x7ff0_0000),
            (0x8000_0000, 0xfff0_0000),
            (0x000f_ffff, 0x7ff0_0000),
            (0x800f_ffff, 0xfff0_0000),
            (0x0010_0000, 0x5fe0_0000),
            (0xbff0_0000, 0x7fff_ffff),
            (0x4000_0000, 0x3fe6_a09e),
        ] {
            let literal = Instruction::decode(u64::from(high) << 32 | 0x0005_7908, 0x1c00).unwrap();
            lane.registers[2] = high;
            for op in [&literal, &register] {
                lane.registers[5] = !expected;
                lane.execute_for_test(op, memory, &mut writes).unwrap();
                assert_eq!(lane.registers[5], expected, "high word {high:#x}");
            }
        }
        // ptxas encodes a literal -0.0 as -RZ.
        let neg_zero = Instruction::decode(0x8000_00ff_0009_7308, 0x1c00).unwrap();
        lane.execute_for_test(&neg_zero, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[9], 0xfff0_0000);
        assert!(Instruction::decode(0x0000_0102_0005_7308, 0x1c00).is_err());
    });
}

#[test]
fn host_device_math_preserves_zero_and_canonicalizes_invalid_results() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        for (mode, input, expected) in [
            (0x0800, 3.0f32, 8.0f32.to_bits()),
            (0x0800, -1.0, 0x3f00_0000),
            (0x0800, -3.772_985_7, 0x3d95_d000),
            (0x0800, -4.280_183_3, 0x3d52_d000),
            (0x0800, -127.0, 0),
            (0x0800, 128.0, f32::INFINITY.to_bits()),
            (0x0800, f32::NAN, 0x7fff_ffff),
            (0x0c00, 0.5, 0xbf7f_fffe),
            (0x0c00, 1.0, 0),
            (0x0c00, 1.010_742_2, 0x3c7c_8fd4),
            (0x0c00, 0.999_023_44, 0xbab8_bf25),
            (0x0c00, f32::from_bits(1), f32::NEG_INFINITY.to_bits()),
            (0x0c00, f32::INFINITY, f32::INFINITY.to_bits()),
            (0x0800, f32::NEG_INFINITY, 0),
            (0x0c00, 8.0, 3.0f32.to_bits()),
            (0x0c00, -0.0, f32::NEG_INFINITY.to_bits()),
            (0x0c00, -1.0, 0x7fff_ffff),
            (0x2000, -1.0, 0x7fff_ffff),
            (0x2000, -0.0, 0x8000_0000),
        ] {
            lane.registers[0] = input.to_bits();
            let op = Instruction::decode(0x0000_0000_0004_7308, mode).unwrap();
            lane.execute_for_test(&op, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[4], expected);
        }
        let rsq = Instruction::decode(0x8000_0000_0005_7308, 0x0000_1400).unwrap();
        for (input, expected) in [
            (-4.0f32, 0.5f32.to_bits()),
            (0.0, f32::NEG_INFINITY.to_bits()),
            (f32::from_bits(0x8000_0001), f32::INFINITY.to_bits()),
            (1.0, 0x7fff_ffff),
        ] {
            lane.registers[0] = input.to_bits();
            lane.execute_for_test(&rsq, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[5], expected);
        }
        let pack = Instruction::decode(0x0000_0004_ff04_723e, 0xff).unwrap();
        lane.registers[4] = 0xff80_0001;
        lane.execute_for_test(&pack, memory, &mut writes).unwrap();
        assert_eq!(lane.registers[4], 0x7fff);
        let convert = Instruction::decode(0x0000_0003_0003_7305, 0x0020_3100).unwrap();
        for (input, expected) in [
            (1.5f32, 2),
            (2.5, 2),
            (-2.5, -2),
            (f32::NAN, 0),
            (f32::INFINITY, i32::MAX),
            (f32::NEG_INFINITY, i32::MIN),
        ] {
            lane.registers[3] = input.to_bits();
            lane.execute_for_test(&convert, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[3] as i32, expected);
        }
    });
}

#[test]
fn cccl_pstl_packs_float_register_as_low_bfloat_half() {
    with_memory(|memory| {
        // Released remove_copy_if: F2FP.BF16.F32.PACK_AB R20, RZ, R20.
        let pack = Instruction::decode(0x0000_0014_ff14_723e, 0x000f_e400_0000_10ff).unwrap();
        for (input, expected) in [
            (1.5f32.to_bits(), 0x3fc0),
            (0x3f80_8000, 0x3f80),
            (0x3f81_8000, 0x3f82),
        ] {
            let mut lane = Lane::default();
            lane.registers[20] = input;
            lane.execute_for_test(&pack, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[20], expected);
        }
    });
}

#[test]
fn cccl_pstl_adds_packed_bfloat_halves_from_uniform_broadcast() {
    with_memory(|memory| {
        let packed = Instruction::decode(0x2000_0004_160d_7e30, 0x002f_ca00_0820_0000).unwrap();
        let broadcast = Instruction::decode(0x2000_0004_0000_7e30, 0x002f_ca00_0820_0800).unwrap();
        let mut lane = Lane::default();
        lane.registers[22] = 0x4000_3fc0; // 2.0 and 1.5.
        lane.registers[0] = 0x4000_3fc0;
        lane.uniform[4] = 0x3f80; // Broadcast 1.0.
        lane.execute_for_test(&packed, memory, &mut StagedWrites::default())
            .unwrap();
        lane.execute_for_test(&broadcast, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[13], 0x4040_4020); // 3.0 and 2.5.
        assert_eq!(lane.registers[0], 0x4020_4020); // 2.5 in both halves.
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
fn cccl_pstl_compares_broadcast_packed_halves_unordered() {
    with_memory(|memory| {
        for (mode, cases) in [
            (
                0x001f_da00_0bf0_d802,
                [
                    (0x1234_3f80, 0x5678_3f80, false),
                    (0x1234_3fc0, 0x5678_3f80, true),
                    (0x1234_7fc0, 0x5678_7fc0, true),
                    (0x1234_8000, 0x5678_0000, false),
                ],
            ),
            (
                0x001f_da00_0bf0_d800,
                [
                    (0x1234_3c00, 0x5678_3c00, false),
                    (0x1234_4000, 0x5678_3c00, true),
                    (0x1234_7e00, 0x5678_7e00, true),
                    (0x1234_8000, 0x5678_0000, false),
                ],
            ),
        ] {
            for target in [0, 2] {
                let selected_mode = mode | ((target as u64) << 17);
                let compare = Instruction::decode(0x2000_0008_0400_7e34, selected_mode).unwrap();
                for (left, right, expected) in cases {
                    let mut lane = Lane::default();
                    lane.registers[4] = left;
                    lane.uniform[8] = right;
                    lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                        .unwrap();
                    assert_eq!(
                        lane.predicates[target], expected,
                        "mode {selected_mode:08x}"
                    );
                    assert!(!lane.predicates[if target == 0 { 2 } else { 0 }]);
                }
            }
        }
    });
}

#[test]
fn double_source_modifiers_follow_the_encoded_slot_through_fusion() {
    with_memory(|memory| {
        // (1 + 2^-27)(1 - 2^-27) rounds to 1 before subtraction if split.
        let delta = 2.0_f64.powi(-27);
        for (low, mode, r2, ur6, r4, expected) in [
            // DFMA R4, -R2, UR6, -R4. R4 must be read before it is overwritten.
            (
                0x0000_0006_0204_7c2b,
                0x0800_0904,
                -1.0 - delta,
                1.0 - delta,
                1.0_f64,
                -delta * delta,
            ),
            // DFMA R4, |R2|, -UR6, R4.
            (0x8000_0006_0204_7c2b, 0x0800_0204, -2.0, 3.0, 7.0, 1.0),
            // DFMA R4, R2, |R4|, -UR6.
            (0x8000_0006_0204_7e2b, 0x0800_0404, 2.0, 5.0, -3.0, 1.0),
            // DFMA R4, -R2, -0.25, R4.
            (0xbfd0_0000_0204_782b, 0x104, 2.0, 0.0, 1.0, 1.5),
            // DFMA R4, R2, -|R4|, 1.
            (0x3ff0_0000_0204_742b, 0xc04, 2.0, 0.0, -3.0, -5.0),
            // DFMA R4, RZ, UR6, R4.
            (0x0000_0006_ff04_7c2b, 0x0800_0004, 1.0, 9.0, 2.0, 2.0),
            // DMUL R4, R2, -R6. The low word of R6 is significant.
            (0x8000_0006_0204_7228, 0, 1.0, 0.0, 0.0, -1.0 - f64::EPSILON),
            // DMUL R4, |R2|, -UR6.
            (0x8000_0006_0204_7c28, 0x0800_0200, -0.0, 3.0, 0.0, -0.0),
            // DADD R4, |R2|, -|R4|.
            (0x0000_0000_0204_7229, 0xe04, -3.0, 0.0, -1.0, 2.0),
            (0x0000_0000_0204_7229, 0xe04, f64::NAN, 0.0, -1.0, f64::NAN),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, r2.to_bits()).unwrap();
            set_pair(&mut lane.registers, 4, r4.to_bits()).unwrap();
            set_pair(&mut lane.registers, 6, (1.0 + f64::EPSILON).to_bits()).unwrap();
            set_pair(&mut lane.uniform, 6, ur6.to_bits()).unwrap();
            let op = Instruction::decode(low, mode).unwrap();
            lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                .unwrap();
            let actual = pair(&lane.registers, 4).unwrap();
            if expected.is_nan() {
                assert!(f64::from_bits(actual).is_nan());
            } else {
                assert_eq!(actual, expected.to_bits(), "{low:x}/{mode:x}");
            }
        }
        for (low, mode) in [
            (0x8000_0005_0204_7228, 0),
            (0x0000_0080_0204_7c2b, 0x0800_0004),
            (0x0000_0006_0204_7c2b, 4),
            (0x0000_0006_0204_722b, 5),
        ] {
            assert!(Instruction::decode(low, mode).is_err());
        }
    });
}

#[test]
fn frnd_double_reads_both_words_before_rounding_in_place() {
    with_memory(|memory| {
        for (low, mode) in [
            (0x0000_0002_0002_7313, 0x0030_1800), // FRND.F64 R2, R2
            (0x4000_0002_0002_7313, 0x0030_d800), // FRND.F64.TRUNC R2, |R2|
        ] {
            let op = Instruction::decode(low, mode).unwrap();
            for value in [
                0.0,
                -0.0,
                -0.5,
                0.5 + f64::EPSILON,
                -1.5,
                2.5,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let mut lane = Lane::default();
                set_pair(&mut lane.registers, 2, value.to_bits()).unwrap();
                lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                    .unwrap();
                let actual = f64::from_bits(pair(&lane.registers, 2).unwrap());
                let expected = if mode == 0x0030_1800 {
                    value.round_ties_even()
                } else {
                    value.abs().trunc()
                };
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{value} {mode:x}");
                }
            }
        }
        assert!(Instruction::decode(0x4000_0003_0002_7313, 0x0030_d800).is_err());
    });
}

#[test]
fn double_comparisons_apply_modifiers_before_combining_the_original_predicate() {
    with_memory(|memory| {
        for (low, mode, left, right, guard, expected) in [
            // DSETP.LT.XOR P0, PT, R4, R6, !P0.
            (0x0000_0006_0400_722a, 0x0470_1800, 1.0, 2.0, false, false),
            (0x0000_0006_0400_722a, 0x0470_1800, 1.0, 2.0, true, true),
            // DSETP.GTU.AND P0, PT, R4, -R6, PT.
            (0x8000_0006_0400_722a, 0x03f0_c000, 1.0, 2.0, false, true),
            // Only the low word differs. Compare the full absolute uniform pair.
            (0x4000_0008_0400_7e2a, 0x0bf0_d200, -1.0, 1.0, false, false),
            (
                0x4000_0008_0400_7e2a,
                0x0bf0_d200,
                1.0,
                -1.0 - f64::EPSILON,
                false,
                true,
            ),
            // The immediate is the high word of the double.
            (0x3ff0_0000_0400_742a, 0x0470_2000, 1.0, 0.0, false, true),
            (0x3ff0_0000_0400_742a, 0x0470_2000, 1.0, 0.0, true, false),
            (0x0000_00ff_0400_722a, 0x03f0_2000, -0.0, 1.0, false, true),
            (
                0x7ff0_0000_0400_742a,
                0x03f0_5200,
                f64::NAN,
                0.0,
                false,
                false,
            ),
            (
                0x3ff0_0000_0400_742a,
                0x0470_b400,
                f64::NAN,
                0.0,
                true,
                true,
            ),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 4, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 6, right.to_bits()).unwrap();
            set_pair(&mut lane.uniform, 8, right.to_bits()).unwrap();
            lane.predicates[0] = guard;
            let op = Instruction::decode(low, mode).unwrap();
            lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected, "{low:x} {mode:x}");
        }
        // An unpaired source, reserved boolean operation or unknown second
        // destination must not turn into an ordinary comparison.
        for (low, high) in [
            (0x0000_0005_0400_722a, 0x03f0_2000),
            (0x0000_0080_0400_7e2a, 0x0bf0_2000),
            (0x0000_0006_0400_722a, 0x03f0_2c00),
            (0x0000_0006_0400_722a, 0x0390_2000),
        ] {
            assert!(Instruction::decode(low, high).is_err());
        }
    });
}

#[test]
fn cccl_pstl_compares_double_with_uniform_pair_unordered() {
    with_memory(|memory| {
        for (mode, target) in [(0x001e_2400_0bf0_d000, 0), (0x001e_2400_0bf4_d000, 2)] {
            let compare = Instruction::decode(0x0000_0008_0200_7e2a, mode).unwrap();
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
                assert_eq!(lane.predicates[target], expected, "target P{target}");
                assert!(!lane.predicates[if target == 0 { 2 } else { 0 }]);
            }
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
        // Released uninitialized_async_buffer: F2I.TRUNC.NTZ R2, R4.
        let to_signed = Instruction::decode(0x0000_0004_0002_7305, 0x0040_ac00_0020_f100).unwrap();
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
        let truncate = Instruction::decode(0x0000_0004_0018_7d05, 0x0820_f000).unwrap();
        let ceil = Instruction::decode(0x0000_0004_0004_725c, 0x0820_b000).unwrap();
        for (value, truncated, rounded_up) in [
            (3.25f32, 3, 4),
            (-1.25, 0, 0),
            (f32::NAN, 0, 0),
            (f32::from_bits(1), 0, 1),
            (f32::INFINITY, u32::MAX, u32::MAX),
        ] {
            lane.uniform[4] = value.to_bits();
            lane.registers[4] = 19.0f32.to_bits();
            lane.execute_for_test(&truncate, memory, &mut writes)
                .unwrap();
            lane.execute_for_test(&ceil, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[24], truncated);
            assert_eq!(lane.uniform[4], rounded_up);
        }
        // Both signed NTZ forms return zero for NaN on SM120.
        let uniform_to_signed =
            Instruction::decode(0x0000_0004_0004_725c, 0x020f_cc00_0820_f100).unwrap();
        for (input, expected) in [
            (3.75f32.to_bits(), 3),
            ((-3.75f32).to_bits(), (-3i32) as u32),
            (f32::NAN.to_bits(), 0),
            (f32::NEG_INFINITY.to_bits(), i32::MIN as u32),
        ] {
            lane.registers[4] = input;
            lane.uniform[4] = input;
            lane.execute_for_test(&to_signed, memory, &mut writes)
                .unwrap();
            lane.execute_for_test(&uniform_to_signed, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[2], expected, "F2I.TRUNC.NTZ {input:08x}");
            assert_eq!(lane.uniform[4], expected, "UF2I.TRUNC.NTZ {input:08x}");
        }
        for (literal, expected) in [
            (0x3fde_0652u64, 1),
            (0xbfde_0652, (-2i32) as u32),
            (0x8000_0001, u32::MAX),
            (0x7fc0_0000, 0),
        ] {
            let floor = Instruction::decode(literal << 32 | 0x0004_785c, 0x0820_7100).unwrap();
            lane.execute_for_test(&floor, memory, &mut writes).unwrap();
            assert_eq!(lane.uniform[4], expected);
        }
        // Released async buffer: F2I.F64.TRUNC R34, R4.
        let double_to_signed =
            Instruction::decode(0x0000_0004_0022_7311, 0x0040_ac00_0030_d100).unwrap();
        for (input, expected) in [
            (3.75f64, 3),
            (-3.75f64, (-3i32) as u32),
            (f64::NAN, i32::MIN as u32),
        ] {
            set_pair(&mut lane.registers, 4, input.to_bits()).unwrap();
            lane.execute_for_test(&double_to_signed, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[34], expected, "F2I.F64.TRUNC {input}");
        }
        // R620 also reads a uniform double pair: F2I.F64.TRUNC R0, UR4.
        let uniform_double_to_signed =
            Instruction::decode(0x0000_0004_0000_7d11, 0x020f_6400_0830_d100).unwrap();
        for (input, expected) in [(3.75f64, 3), (-3.75f64, (-3i32) as u32)] {
            set_pair(&mut lane.uniform, 4, input.to_bits()).unwrap();
            lane.execute_for_test(&uniform_double_to_signed, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[0], expected, "F2I.F64.TRUNC UR4 {input}");
        }
    });
}

#[test]
fn cccl_block_radix_sort_multiplies_by_uniform_float() {
    with_memory(|memory| {
        // Released block radix sort: FMUL R14, R14, UR6.
        let multiply = Instruction::decode(0x0000_0006_0e0e_7c20, 0x001f_c800_0840_0000).unwrap();
        let mut lane = Lane::default();
        lane.registers[14] = 1.5f32.to_bits();
        lane.uniform[6] = 2.0f32.to_bits();
        lane.execute_for_test(&multiply, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[14], 3.0f32.to_bits());
    });
}

#[test]
fn cccl_device_ui2f_converts_signed_short_in_uniform_register() {
    with_memory(|memory| {
        // Released device test: UI2F.S16 UR4, UR4.
        let convert = Instruction::decode(0x0000_0004_0004_725a, 0x020f_e200_0810_1400).unwrap();
        let mut lane = Lane::default();
        lane.uniform[4] = 0xffff_fffe;
        lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], (-2.0f32).to_bits());
    });
}

#[test]
fn cccl_block_reduce_ui2f_converts_unsigned_short_in_uniform_register() {
    with_memory(|memory| {
        // Released block reduce: UI2F.U16 UR9, UR9.
        let convert = Instruction::decode(0x0000_0009_0009_725a, 0x000f_e200_0810_1000).unwrap();
        let mut lane = Lane::default();
        lane.uniform[9] = 65_534;
        lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[9], 65_534.0f32.to_bits());
    });
}

#[test]
fn cccl_block_fma_and_subtraction_read_uniform_operands() {
    with_memory(|memory| {
        // Released block radix sort and scan encodings.
        let fma = Instruction::decode(0x0000_0007_0d0d_7c23, 0x000f_e200_0800_000e).unwrap();
        let subtract = Instruction::decode(0x8000_0004_1010_7e21, 0x002f_e400_0800_0000).unwrap();
        let mut lane = Lane::default();
        lane.registers[13] = 1.5f32.to_bits();
        lane.registers[14] = 0.25f32.to_bits();
        lane.uniform[7] = 2.0f32.to_bits();
        lane.registers[16] = 1.5f32.to_bits();
        lane.uniform[4] = 2.0f32.to_bits();
        lane.execute_for_test(&fma, memory, &mut StagedWrites::default())
            .unwrap();
        lane.execute_for_test(&subtract, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[13], 3.25f32.to_bits());
        assert_eq!(lane.registers[16], (-0.5f32).to_bits());
    });
}

#[test]
fn cccl_block_scan_negates_register_before_uniform_add() {
    with_memory(|memory| {
        // Released block scan: FADD R17, -R14, UR7.
        let add = Instruction::decode(0x0000_0007_0e11_7e21, 0x010f_e200_0800_0100).unwrap();
        let mut lane = Lane::default();
        lane.registers[14] = 3.5f32.to_bits();
        lane.uniform[7] = 2.0f32.to_bits();
        lane.execute_for_test(&add, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[17], (-1.5f32).to_bits());
    });
}

#[test]
fn cccl_block_reduce_detects_nan_with_absolute_operands() {
    with_memory(|memory| {
        // Released block reduce: FSETP.NAN.AND P2, PT, |R0|, |R0|, PT.
        let compare = Instruction::decode(0x4000_0000_0000_720b, 0x000f_c800_03f4_8200).unwrap();
        for (input, expected) in [(1.0f32, false), (f32::NAN, true)] {
            let mut lane = Lane::default();
            lane.registers[0] = input.to_bits();
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[2], expected);
        }
    });
}

#[test]
fn cccl_warp_bitonic_sort_ordered_float_not_equal() {
    with_memory(|memory| {
        // Released warp bitonic sort: FSETP.NE.AND P1, PT, R12, R15, PT.
        let compare = Instruction::decode(0x0000_000f_0c00_720b, 0x004f_da00_03f2_5000).unwrap();
        for (left, right, expected) in [
            (1.0f32, 2.0f32, true),
            (1.0, 1.0, false),
            (f32::NAN, 1.0, false),
            (1.0, f32::NAN, false),
        ] {
            let mut lane = Lane::default();
            lane.registers[12] = left.to_bits();
            lane.registers[15] = right.to_bits();
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
    });
}

#[test]
fn cccl_warp_bitonic_sort_xors_float_comparison_with_input_predicate() {
    with_memory(|memory| {
        // Released warp bitonic sort: LT.XOR with !P0, GEU.XOR with P0.
        for (low, high, compare) in [
            (0x0000_0009_0000_720b, 0x001f_ca00_0474_1800, 0usize),
            (0x0000_0005_0800_720b, 0x004f_e200_0074_e800, 1usize),
        ] {
            let instruction = Instruction::decode(low, high).unwrap();
            for (left, right) in [(1.0f32, 2.0f32), (2.0, 1.0), (1.0, 1.0), (f32::NAN, 1.0)] {
                for incoming in [false, true] {
                    let mut lane = Lane::default();
                    lane.registers[if compare == 0 { 0 } else { 8 }] = left.to_bits();
                    lane.registers[if compare == 0 { 9 } else { 5 }] = right.to_bits();
                    lane.predicates[0] = incoming;
                    lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                        .unwrap();
                    let compared = if compare == 0 {
                        left < right
                    } else {
                        left.is_nan() || right.is_nan() || left >= right
                    };
                    assert_eq!(lane.predicates[2], compared ^ (incoming ^ (compare == 0)));
                }
            }
        }
    });
}

#[test]
fn cccl_thrust_functional_writes_float_boolean_comparisons() {
    with_memory(|memory| {
        // The R580 and R620 functional CTests emit these FSET.BF forms.
        let equal_zero = Instruction::decode(0x0000_00ff_0404_720a, 0x002f_e200_0380_2000).unwrap();
        let unequal_or_nan =
            Instruction::decode(0x0000_0008_0404_720a, 0x002f_e200_0380_d000).unwrap();
        for (left, expected_equal, expected_unequal) in [
            (0.0f32, 1.0f32, 0.0f32),
            (2.0, 0.0, 1.0),
            (f32::NAN, 0.0, 1.0),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = left.to_bits();
            lane.execute_for_test(&equal_zero, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[4], expected_equal.to_bits());

            lane.registers[4] = left.to_bits();
            lane.registers[8] = 0.0f32.to_bits();
            lane.execute_for_test(&unequal_or_nan, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[4], expected_unequal.to_bits());
        }
    });
}

#[test]
fn cccl_thrust_set_intersection_xors_greater_comparison_with_predicate() {
    with_memory(|memory| {
        // FSETP.GT.XOR P4, PT, R0, R13, P0 from set_intersection_descending.
        let compare = Instruction::decode(0x0000_000d_0000_720b, 0x000f_ca00_0078_4800).unwrap();
        for (left, right) in [(3.0f32, 2.0f32), (2.0, 3.0), (f32::NAN, 1.0)] {
            for incoming in [false, true] {
                let mut lane = Lane::default();
                lane.registers[0] = left.to_bits();
                lane.registers[13] = right.to_bits();
                lane.predicates[0] = incoming;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.predicates[4], (left > right) ^ incoming);
            }
        }

        // The same CTest uses DSETP.GT.XOR with P2 and P5 as inputs.
        for (low, high, left_register, input_predicate, target) in [
            (0x0000_000c_0200_722a, 0x0004_e400_0178_4800, 2, 2, 4),
            (0x0000_000c_2600_722a, 0x0004_e400_02f2_4800, 38, 5, 1),
        ] {
            let compare_double = Instruction::decode(low, high).unwrap();
            for (left, right) in [(3.0f64, 2.0f64), (2.0, 3.0), (f64::NAN, 1.0)] {
                for incoming in [false, true] {
                    let mut lane = Lane::default();
                    set_pair(&mut lane.registers, left_register, left.to_bits()).unwrap();
                    set_pair(&mut lane.registers, 12, right.to_bits()).unwrap();
                    lane.predicates[input_predicate] = incoming;
                    lane.execute_for_test(&compare_double, memory, &mut StagedWrites::default())
                        .unwrap();
                    assert_eq!(lane.predicates[target], (left > right) ^ incoming);
                }
            }
        }
    });
}

#[test]
fn cccl_warp_bitonic_sort_uses_nonzero_input_predicate() {
    with_memory(|memory| {
        // Released group-0 LT.XOR P1, ..., !P1 and group-1 NE.AND P2, ..., !P1.
        let less_xor = Instruction::decode(0x0000_0015_1900_720b, 0x0c1f_e200_04f2_1800).unwrap();
        let unequal_and =
            Instruction::decode(0x0000_000c_1300_720b, 0x000f_c800_04f4_5000).unwrap();
        for (left, right) in [(1.0f32, 2.0f32), (2.0, 1.0), (1.0, 1.0), (f32::NAN, 1.0)] {
            for incoming in [false, true] {
                let mut lane = Lane::default();
                lane.registers[25] = left.to_bits();
                lane.registers[21] = right.to_bits();
                lane.registers[19] = left.to_bits();
                lane.registers[12] = right.to_bits();
                lane.predicates[1] = incoming;
                lane.execute_for_test(&less_xor, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.predicates[1], (left < right) ^ !incoming);
                lane.predicates[1] = incoming;
                lane.execute_for_test(&unequal_and, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[2],
                    (!left.is_nan() && !right.is_nan() && left != right) && !incoming
                );
            }
        }
    });
}

#[test]
fn cccl_warp_bitonic_sort_ors_unordered_equality_with_predicate() {
    with_memory(|memory| {
        // FSETP.EQU.OR P3, PT, R2, R7, P2 from released group-1 bitonic sort.
        let compare = Instruction::decode(0x0000_0007_0200_720b, 0x001f_da00_0176_a400).unwrap();
        for (left, right) in [(1.0f32, 1.0f32), (1.0, 2.0), (f32::NAN, 1.0)] {
            for incoming in [false, true] {
                let mut lane = Lane::default();
                lane.registers[2] = left.to_bits();
                lane.registers[7] = right.to_bits();
                lane.predicates[2] = incoming;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[3],
                    left.is_nan() || right.is_nan() || left == right || incoming
                );
            }
        }
    });
}

#[test]
fn cccl_warp_reduce_checks_bfloat_nan() {
    with_memory(|memory| {
        // The released warp reduce uses HSETP2.NAN with F16 and BF16 broadcasts.
        for (mode, values) in [
            (
                0x03f0_8802u64,
                [(0x3f80u32, false), (0x7f80, false), (0x7fc0, true)],
            ),
            (
                0x03f0_8800,
                [(0x3c00, false), (0x7c00, false), (0x7e00, true)],
            ),
        ] {
            let compare =
                Instruction::decode(0x2000_0002_0200_7234, 0x000f_e200_0000_0000 | mode).unwrap();
            for (value, expected) in values {
                let mut lane = Lane::default();
                lane.registers[2] = value;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.predicates[0], expected);
            }
        }
    });
}

#[test]
fn cccl_reductions_select_broadcast_half_minimum_and_maximum() {
    with_memory(|memory| {
        // HMNMX2 F16/BF16_V2 R2, R7.H0_H0, R2.H0_H0, PT/!PT from released warp reduce.
        let low = 0x2000_0002_0702_1240;
        for (mode, left, right, expected) in [
            (0x0380_0800u64, 0x3c00u32, 0x4000u32, 0x3c00u32),
            (0x0780_0800, 0x3c00, 0x4000, 0x4000),
            (0x0380_0800, 0x7e00, 0x4000, 0x4000),
            (0x0780_0800, 0x7e00, 0x4000, 0x4000),
            (0x03a0_0800, 0x3f80, 0x4000, 0x3f80),
            (0x07a0_0800, 0x3f80, 0x4000, 0x4000),
            (0x03a0_0800, 0x7fc0, 0x4000, 0x4000),
            (0x07a0_0800, 0x7fc0, 0x4000, 0x4000),
        ] {
            let instruction = Instruction::decode(low, 0x001f_ca00_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[7] = left;
            lane.registers[2] = right;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[2], expected | expected << 16);
        }

        // Segmented reduction reads UR4.H0_H0 into both halves of R2 (#862).
        let uniform = 0x2000_0004_0202_7c40;
        for (mode, left, right, expected) in [
            (0x0b80_0800u64, 0x4000u32, 0x3c00u32, 0x3c00u32),
            (0x0f80_0800, 0x4000, 0x3c00, 0x4000),
            // 0x7e00 is finite in BF16 but a NaN in FP16.
            (0x0ba0_0800, 0x4000, 0x7e00, 0x4000),
            (0x0fa0_0800, 0x4000, 0x7e00, 0x7e00),
        ] {
            let instruction = Instruction::decode(uniform, 0x002f_e200_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[2] = 0x4400_0000 | left;
            lane.registers[4] = 0;
            lane.uniform[4] = 0xc400_0000 | right;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[2], expected | expected << 16);
        }
        let minimum = 0x002f_e200_0b80_0800;
        assert!(Instruction::decode(0x2000_0080_0202_7c40, minimum).is_err()); // UR128
        assert!(Instruction::decode(0x1000_0004_0202_7c40, minimum).is_err()); // Reserved selector
        assert!(Instruction::decode(uniform, minimum ^ 0x0800_0000).is_err());
        assert!(Instruction::decode(low, minimum).is_err());
    });
}

#[test]
fn cccl_thread_reduce_selects_each_packed_bfloat_lane() {
    with_memory(|memory| {
        // HMNMX2.BF16_V2 R0, R0, R7, !PT from released thread.reduce.
        let instruction =
            Instruction::decode(0x0000_0007_0000_7240, 0x000f_c800_07a0_0000).unwrap();
        let mut lane = Lane::default();
        lane.registers[0] = 0x4080_4000;
        lane.registers[7] = 0x3fc0_4040;
        lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[0], 0x4080_4040);

        // In a zero tie min selects -0 and max selects +0, independently
        // of the source order. Use opposite signs in the two packed halves.
        for (mode, expected) in [(0x0380_0000, 0x8000_8000), (0x0780_0000, 0)] {
            let select = Instruction::decode(0x8000_0000_0000_7840, mode).unwrap();
            lane.registers[0] = 0x0000_8000;
            lane.execute_for_test(&select, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[0], expected);
        }

        // HMNMX2.BF16_V2 R0, R0.H0_H0, R0.H1_H1, !PT reduces one packed word.
        let reduce_pair =
            Instruction::decode(0x3000_0000_0000_7240, 0x000f_ca00_03a0_0800).unwrap();
        lane.registers[0] = 0x4000_4040;
        lane.execute_for_test(&reduce_pair, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[0], 0x4000_4000);
    });
}

#[test]
fn cccl_partial_thread_scans_multiply_broadcast_half_values() {
    with_memory(|memory| {
        for (mode, left, right, expected) in [
            (0x0000_0800u64, 0x3e00u32, 0x4000u32, 0x4200u32),
            (0x0020_0800, 0x3fc0, 0x4000, 0x4040),
        ] {
            // HMUL2[.BF16_V2] R9, R2.H0_H0, R9.H0_H0 from released scans.
            let instruction =
                Instruction::decode(0x2000_0009_0209_0232, 0x004f_e200_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[2] = left | 0xdead_0000;
            lane.registers[9] = right | 0xbeef_0000;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[9], expected | expected << 16);
        }

        // The libcu++ SIMD reductions scale both packed lanes by the low
        // half, or broadcast the high half of the left operand as well.
        for (encoding, mode, expected) in [
            (0x2000_0013_0000_7232, 0x0000_0000, 0x4400_4000),
            (0x2000_0013_0019_7232, 0x0000_0c00, 0x4400_4400),
            (0x3c00_3c00_0000_7832, 0x0000_0800, 0x3c00_3c00),
            (0x0000_0013_0000_7232, 0x0000_0800, 0x5678_4000),
        ] {
            let instruction = Instruction::decode(encoding, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = 0x4000_3c00;
            lane.registers[19] = 0x5678_4000;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[(encoding >> 16) as u8 as usize], expected);
        }

        // HFMA2[.BF16_V2] R0, R0, R7, -RZ from released thread.reduce.
        for (mode, left, right, expected) in [
            (
                0x0010_00ffu64,
                0x4200_3e00u32,
                0x3e00_4000u32,
                0x4480_4200u32,
            ),
            (0x0030_00ff, 0x4040_3fc0, 0x3fc0_4000, 0x4090_4040),
        ] {
            let instruction = Instruction::decode(0x0000_0007_0000_7231, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = left;
            lane.registers[7] = right;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[0], expected);
        }
        // HMUL2[.BF16_V2] R0, R0, R9 from the released reduction.
        for (mode, left, right, expected) in [
            (0u64, 0x4200_3e00u32, 0x3e00_4000u32, 0x4480_4200u32),
            (0x0020_0000, 0x4040_3fc0, 0x3fc0_4000, 0x4090_4040),
        ] {
            let instruction = Instruction::decode(0x0000_0009_0000_7232, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = left;
            lane.registers[9] = right;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[0], expected);
        }

        // HMUL2.BF16_V2 R0, R0.H0_H0, R0.H1_H1 from released thread.reduce.
        let reduce_pair =
            Instruction::decode(0x3000_0000_0000_7232, 0x000f_ca00_0020_0800).unwrap();
        let mut lane = Lane::default();
        lane.registers[0] = 0x4040_4000;
        lane.execute_for_test(&reduce_pair, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[0], 0x40c0_40c0);
    });
}

#[test]
fn cccl_cast_unpacks_the_low_two_fp8_bytes_in_half_order() {
    with_memory(|memory| {
        // SM120 F2FP.F16.{E4M3,E5M2}.UNPACK_B, including ignored high bits.
        for (pair, e4m3, e5m2) in [
            (0x1234_bc38u32, 0xbe00_3c00, 0xbc00_3800),
            (0x0101, 0x1800_1800, 0x0100_0100),
            (0x807f, 0x8000_7fff, 0x8000_7fff),
            (0x7f7e, 0x7fff_5f00, 0x7fff_7fff),
            (0xfc7c, 0xde00_5e00, 0xfc00_7c00),
        ] {
            for (mode, expected) in [(0x0200_06ff, e4m3), (0x0200_04ff, e5m2)] {
                let op = Instruction::decode(u64::from(pair) << 32 | 0xff27_783e, mode).unwrap();
                let mut lane = Lane::default();
                lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.registers[39], expected, "pair {pair:x} mode {mode:x}");
            }
        }
    });
}

#[test]
fn cccl_packs_saturated_fp8_in_lane_and_uniform_registers() {
    with_memory(|memory| {
        // Radix sort and set_exp use zero for both the upper input and merge source.
        let inputs = [
            0.0f32,
            -0.0,
            1.0,
            1.5,
            -2.0,
            60_000.0,
            62_000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for (mode, uniform_mode, expected) in [
            (
                0x0480_60ffu32,
                0x0c24_60ff,
                [0x00, 0x80, 0x3c, 0x3e, 0xc0, 0x7b, 0x7b, 0x7b, 0xfb, 0x7f],
            ),
            (
                0x0480_70ff,
                0x0c24_68ff,
                [0x00, 0x80, 0x38, 0x3c, 0xc0, 0x7e, 0x7e, 0x7e, 0xfe, 0x7f],
            ),
        ] {
            let pack = Instruction::decode(
                0x0000_000d_ff0d_723e,
                0x000f_ca00_0000_0000 | u64::from(mode),
            )
            .unwrap();
            let uniform = Instruction::decode(0x0000_0004_ff04_72ba, uniform_mode).unwrap();
            for (input, expected) in inputs.into_iter().zip(expected) {
                let mut lane = Lane::default();
                lane.registers[13] = input.to_bits();
                lane.uniform[4] = input.to_bits();
                lane.execute_for_test(&pack, memory, &mut StagedWrites::default())
                    .unwrap();
                lane.execute_for_test(&uniform, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.uniform[4], expected);
                assert_eq!(
                    lane.registers[13], expected,
                    "input {input:?} mode {mode:x}"
                );
            }
        }
        // A occupies bits 15:8, B occupies bits 7:0, and the low half of C is merged above.
        let mut lane = Lane::default();
        lane.uniform[6..9].copy_from_slice(&[1.0f32.to_bits(), (-2.0f32).to_bits(), 0xabcd_9876]);
        let op = Instruction::decode(0x0000_0007_0606_72ba, 0x0c24_6808).unwrap();
        lane.execute_for_test(&op, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[6], 0x9876_38c0);
        assert_eq!(lane.registers[6], 0);
        assert!(Instruction::decode(0x0000_00fe_ff04_72ba, 0x0c24_68ff).is_err());
        assert!(Instruction::decode(0x0000_0104_ff04_72ba, 0x0c24_68ff).is_err());
    });
}

#[test]
fn wide_f2i_respects_rounding_and_preserves_both_words() {
    with_memory(|memory| {
        // CUB adjacent_difference uses both signed and unsigned forms.
        let low = 0x0000_000f_000e_7311;
        for (high, input, expected) in [
            (0x000e_a400_0020_d900, -5.75f32, (-5i64) as u64),
            (0x000e_a400_0020_d900, f32::NAN, i64::MIN as u64),
            (0x000e_a400_0020_d800, (1u64 << 40) as f32, 1u64 << 40),
            (0x000e_a400_0020_d800, -5.75f32, 0),
            (0x0020_d800, f32::NAN, 1 << 63),
            (0x0020_1900, 2.5, 2),
            (0x0020_1900, -3.5, (-4i64) as u64),
            (0x0020_1900, f32::INFINITY, i64::MAX as u64),
        ] {
            let instruction = Instruction::decode(low, high).unwrap();
            let mut lane = Lane::default();
            lane.registers[15] = input.to_bits();
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.registers, 14).unwrap(),
                expected,
                "{input} {high:016x}"
            );
        }
        let uniform = Instruction::decode(0x0000_0004_0002_7d11, 0x0820_d900).unwrap();
        let mut lane = Lane::default();
        lane.uniform[4] = (-5.75f32).to_bits();
        lane.execute_for_test(&uniform, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 2).unwrap(), (-5i64) as u64);
        assert!(Instruction::decode(0x0000_0004_0003_7d11, 0x0820_d900).is_err());
    });
}

#[test]
fn double_to_integer_rounds_before_saturation_and_honors_the_lane_guard() {
    use super::control_flow::{execute, EXIT};
    for (mode, value, expected) in [
        (0x0030_9100, 1.0 + f64::EPSILON, 2u64),
        (0x0030_5100, -1.0 - f64::EPSILON, 0xffff_fffe),
        (0x0030_d000, f64::NAN, 0x8000_0000),
        (0x0030_d000, f64::INFINITY, u64::from(u32::MAX)),
        (0x0030_d000, -1.5, 0),
        (0x0030_1800, 4_294_967_297.5, 4_294_967_298),
        (0x0030_d800, f64::NAN, 1 << 63),
        (0x0030_9900, f64::INFINITY, i64::MAX as u64),
    ] {
        // @P0 F2I with overlapping input and output.
        let code = [(0x0000_0002_0002_0311, mode), EXIT];
        let grid = execute(&code, 2, |grid| {
            for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                set_pair(&mut lane.registers, 2, value.to_bits()).unwrap();
                lane.predicates[0] = i == 0;
            }
        });
        let lanes = &grid.ctas[0].lanes;
        let untouched = if mode & 0x800 == 0 {
            value.to_bits() & 0xffff_ffff_0000_0000
        } else {
            0
        };
        assert_eq!(pair(&lanes[0].registers, 2).unwrap(), expected | untouched);
        assert_eq!(pair(&lanes[1].registers, 2).unwrap(), value.to_bits());
    }
}

#[test]
fn cccl_bfloat_narrowing_rounds_lane_and_uniform_inputs_in_the_requested_direction() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        let register = Instruction::decode(0x0000_0000_0000_7304, 0x0020_e000).unwrap();
        for (input, toward_zero, upward) in [
            (0x3f80_0001u32, 0x3f80, 0x3f81),
            (0xbf80_ffff, 0xbf80, 0xbf80),
            (0x0000_0001, 0x0000, 0x0001),
            (0x8000_0001, 0x8000, 0x8000),
            (0x7f7f_ffff, 0x7f7f, 0x7f80),
            (0xff80_0001, 0x7fff, 0x7fff),
        ] {
            let literal = u64::from(input) << 32;
            let immediate = Instruction::decode(literal | 0x0001_7904, 0x0020_e000).unwrap();
            let uniform = Instruction::decode(literal | 0x0004_785b, 0x0820_a000).unwrap();
            lane.registers[0] = input;
            for op in [&register, &immediate, &uniform] {
                lane.execute_for_test(op, memory, &mut writes).unwrap();
            }
            assert_eq!(lane.registers[0], toward_zero);
            assert_eq!(lane.registers[1], toward_zero);
            assert_eq!(lane.uniform[4], upward);
        }
    });
}

#[test]
fn narrowing_applies_source_signs_and_preserves_native_nan_bits() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        let narrow = Instruction::decode(0x8000_0002_0002_7310, 0x0030_1000).unwrap();
        for (input, expected) in [
            (0, 0x8000_0000),
            (1 << 63, 0),
            // Halfway between zero and the smallest f32 subnormal, then one f64 ulp above.
            (0x3690_0000_0000_0000, 0x8000_0000),
            (0x3690_0000_0000_0001, 0x8000_0001),
            (0x3ff0_0000_1000_0000, 0xbf80_0000),
            (0x3ff0_0000_1000_0001, 0xbf80_0001),
            (0x7ff8_1234_4567_89ab, 0x7fc0_91a2),
            (0xfff0_0000_0000_0022, 0xffc0_0000),
        ] {
            set_pair(&mut lane.registers, 2, input).unwrap();
            lane.execute_for_test(&narrow, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[2], expected);
        }
        let uniform = Instruction::decode(0x8000_0006_0006_725b, 0x0820_0800).unwrap();
        let scalar = Instruction::decode(0x8000_0006_0006_7304, 0x0020_0800).unwrap();
        for (bits, expected) in [
            (0, 0x8000),
            (0x3f80_1000, 0xbc00),
            (0x3380_0000, 0x8001),
            (0x7f80_0000, 0xfc00),
            (0xffc0_0000, 0x7fff),
        ] {
            lane.uniform[6] = bits;
            lane.registers[6] = bits;
            lane.execute_for_test(&uniform, memory, &mut writes)
                .unwrap();
            lane.execute_for_test(&scalar, memory, &mut writes).unwrap();
            assert_eq!(lane.uniform[6], expected);
            assert_eq!(lane.registers[6], expected);
        }
    });
}

#[test]
fn packed_half_conversion_preserves_rounding_and_signed_zero() {
    with_memory(|memory| {
        let pack = Instruction::decode(0x0000_0005_0408_723e, 0xff).unwrap();
        // HADD2.F32 widens the low half of R8 into R10.
        let widen = Instruction::decode(0x2000_0008_ff0a_7230, 0x4100).unwrap();
        // HADD2 R13, R12, UR4.H0_H0 and HADD2 R7, R10.H0_H0, UR4.H0_H0.
        let add_pair = Instruction::decode(0x2000_0004_0c0d_7e30, 0x002f_c400_0800_0000).unwrap();
        let add_broadcast =
            Instruction::decode(0x2000_0004_0a07_7e30, 0x000f_e200_0800_0800).unwrap();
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
        let mut lane = Lane::default();
        lane.uniform[4] = 0xdead_3c00; // Only UR4.H0 contributes to either half.
        lane.registers[12] = 0x4000_3c00;
        lane.registers[10] = 0xc000_3800;
        lane.execute_for_test(&add_pair, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[13], 0x4200_4000);
        lane.execute_for_test(&add_broadcast, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[7], 0x3e00_3e00);

        // HADD2.BF16_V2 R0, R0.H0_H0, R5.H0_H0 from released thread.reduce.
        for (mode, left, right, expected) in [
            (0x0000_0800u64, 0x3e00u32, 0x4000u32, 0x4300u32),
            (0x0020_0800, 0x3fc0, 0x4000, 0x4060),
        ] {
            let add_register =
                Instruction::decode(0x2000_0005_0000_7230, 0x004f_c400_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = 0xdead_0000 | left;
            lane.registers[5] = 0xbeef_0000 | right;
            lane.execute_for_test(&add_register, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[0], expected | expected << 16);
        }

        // HADD2.BF16_V2 R0, R0.H0_H0, R0.H1_H1 from released thread.reduce.
        let add_halves = Instruction::decode(0x3000_0000_0000_7230, 0x000f_ca00_0020_0800).unwrap();
        let mut lane = Lane::default();
        lane.registers[0] = 0x4040_4000;
        lane.execute_for_test(&add_halves, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[0], 0x40a0_40a0);

        // The libcu++ SIMD test also uses RZ as a packed source and a
        // scalar low or high half for each destination lane.
        let mut lane = Lane::default();
        lane.registers[usize::from(ZERO_REGISTER)] = u32::MAX;
        lane.registers[17] = 0x1234_3c00;
        let packed_zero =
            Instruction::decode(0x3c00_3c00_ff17_7831, 0x000f_ca00_0000_00ff).unwrap();
        lane.execute_for_test(&packed_zero, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[23], 0);

        let add_half_to_zero =
            Instruction::decode(0x2000_00ff_1116_7230, 0x000f_ca00_0000_0800).unwrap();
        lane.execute_for_test(&add_half_to_zero, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[22], 0x3c00_3c00);

        let add_high_half =
            Instruction::decode(0x2000_0011_0d1a_7230, 0x000f_ca00_0000_0c00).unwrap();
        lane.registers[13] = 0x4000_3c00;
        lane.execute_for_test(&add_high_half, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[26], 0x4200_4200);

        let add_bfloat_scalar =
            Instruction::decode(0x2000_0016_0316_7230, 0x000f_c800_0020_0000).unwrap();
        lane.registers[3] = 0x4000_3f80;
        lane.registers[22] = 0xdead_3f80;
        lane.execute_for_test(&add_bfloat_scalar, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[22], 0x4040_4000);

        // HFMA2.BF16_V2 R0, R0, 1, 1, R7 from released thread.reduce.
        let add_pair = Instruction::decode(0x3f80_3f80_0000_7831, 0x000f_c800_0020_0007).unwrap();
        let mut lane = Lane::default();
        lane.registers[0] = 0x4040_3fc0;
        lane.registers[7] = 0x3fc0_4000;
        lane.execute_for_test(&add_pair, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[0], 0x4090_4060);

        // HFMA2 R0, R0, 1, 1, R7 from the same released CTest's half path.
        let add_half = Instruction::decode(0x3c00_3c00_0000_7831, 0x000f_c800_0000_0007).unwrap();
        lane.registers[0] = 0x4200_3e00;
        lane.registers[7] = 0x3e00_4000;
        lane.execute_for_test(&add_half, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[0], 0x4480_4300);

        // HADD2[.BF16_V2] R0, R0, R9 from released thread.reduce.
        for (mode, left, right, expected) in [
            (0u64, 0x4200_3e00u32, 0x3e00_4000u32, 0x4480_4300u32),
            (0x0020_0000, 0x4040_3fc0, 0x3fc0_4000, 0x4090_4060),
        ] {
            let add_register = Instruction::decode(0x0000_0009_0000_7230, mode).unwrap();
            lane.registers[0] = left;
            lane.registers[9] = right;
            lane.execute_for_test(&add_register, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[0], expected);
        }
    });
}

#[test]
fn thrust_copy_n_converts_signed_fields_of_packed_registers_to_float() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        lane.registers[12] = 0x007f_ff80;
        for (low, mode, expected) in [
            (0x0000_000c_0004_7306, 0x0000_1400, -128.0f32),
            (0x1000_000c_0004_7306, 0x0000_1400, -1.0),
            (0x2000_000c_0004_7306, 0x0000_1400, 127.0),
            (0x3000_000c_0004_7306, 0x0000_1400, 0.0),
            (0x0000_000c_0004_7306, 0x0010_1400, -128.0),
        ] {
            let convert = Instruction::decode(low, mode).unwrap();
            lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[4], expected.to_bits());
        }
        assert!(Instruction::decode(0x4000_000c_0004_7306, 0x0000_1400).is_err());
        assert!(Instruction::decode(0x2000_000c_0004_7306, 0x0010_1400).is_err());
    });
}

#[test]
fn blackwell_i2f_u16_converts_the_low_halfword_to_float() {
    with_memory(|memory| {
        // I2F.U16 R4, R3 from the CCCL Blackwell 4D tensor-copy kernel.
        // I2F.U16.RZ uses the same exact range in saturating_div_overflow.
        for mode in [0x0010_1000, 0x0010_d000] {
            let instruction = Instruction::decode(0x0000_0003_0004_7306, mode).unwrap();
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
        }
    });
}

#[test]
fn cccl_block_reduce_converts_uniform_u16_to_float() {
    with_memory(|memory| {
        // I2F.U16 R4, UR13 from the released SM120 CTest.
        let convert = Instruction::decode(0x0000_000d_0004_7d06, 0x000e_a200_0810_1000).unwrap();
        let mut lane = Lane::default();
        lane.uniform[13] = 0xabcd_8000;
        lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[4], 32768.0f32.to_bits());
    });
}

#[test]
fn cccl_pstl_i2f_narrow_modes_round_signed_integers() {
    with_memory(|memory| {
        // The released CCCL PSTL fill binary uses the same low word for both modes.
        let low = 0x0000_000b_000c_7306;
        let bfloat = Instruction::decode(low, 0x002e_6200_0020_2400).unwrap();
        let half = Instruction::decode(low, 0x002e_6200_0020_0c00).unwrap();
        let mut writes = StagedWrites::default();
        for (input, expected_bfloat, expected_half) in [
            (0, 0x0000, 0x0000),
            (1, 0x3f80, 0x3c00),
            (-1, 0xbf80, 0xbc00),
            (2048, 0x4500, 0x6800),
            (2049, 0x4500, 0x6800),
            (-2049, 0xc500, 0xe800),
            (100_000, 0x47c3, 0x7c00),
        ] {
            let mut lane = Lane::default();
            lane.registers[11] = input as u32;
            lane.execute_for_test(&bfloat, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[12], expected_bfloat, "BF16 input {input}");
            lane.execute_for_test(&half, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[12], expected_half, "F16 input {input}");
        }
    });
}

#[test]
fn cccl_pstl_uniform_narrow_conversions_write_the_selected_register_file() {
    with_memory(|memory| {
        for (mode, expected) in [(0x0820_2400, 0x4500), (0x0820_0c00, 0x6800)] {
            let to_lane = Instruction::decode(0x0000_0004_0007_7d06, mode).unwrap();
            let to_uniform = Instruction::decode(0x0000_0004_0007_725a, mode).unwrap();
            let mut lane = Lane::default();
            lane.uniform[4] = 2049;
            lane.registers[4] = 9;
            lane.execute_for_test(&to_lane, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[7], expected);
            assert_eq!(lane.uniform[7], 0);
            lane.execute_for_test(&to_uniform, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[7], expected);
        }
        // The released remove_copy_if executable uses literal 42 in both
        // uniform and lane forms of signed integer-to-narrow-float conversion.
        for (uniform_mode, lane_mode, expected) in [
            (0x000f_e200_0820_2400, 0x000e_a200_0020_2400, 0x4228),
            (0x000f_e200_0820_0c00, 0x000e_a200_0020_0c00, 0x5140),
        ] {
            let to_uniform = Instruction::decode(0x0000_002a_0005_785a, uniform_mode).unwrap();
            let to_lane = Instruction::decode(0x0000_002a_0005_b906, lane_mode).unwrap();
            let mut lane = Lane::default();
            lane.execute_for_test(&to_uniform, memory, &mut StagedWrites::default())
                .unwrap();
            lane.execute_for_test(&to_lane, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[5], expected);
            assert_eq!(lane.registers[5], expected);
        }
    });
}

#[test]
fn cccl_pstl_float_not_equal_reads_uniform_operand() {
    with_memory(|memory| {
        // FSETP.NEU.AND P0, PT, R4, UR8, PT in the released PSTL fill binary.
        let instruction =
            Instruction::decode(0x0000_0008_0400_7c0b, 0x001f_da00_0bf0_d000).unwrap();
        let mut writes = StagedWrites::default();
        for (left, right, expected) in [
            (1.0f32, 1.0f32, false),
            (1.0, 2.0, true),
            (f32::NAN, 1.0, true),
            (1.0, f32::NAN, true),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = left.to_bits();
            lane.registers[8] = 7.0f32.to_bits();
            lane.uniform[8] = right.to_bits();
            lane.execute_for_test(&instruction, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
    });
}

#[test]
fn signed_i2fp_respects_the_encoded_rounding_and_destination_bank() {
    with_memory(|memory| {
        // I2FP.F32.S32 R4, UR4 from the unchanged released PSTL fill executable.
        let nearest = Instruction::decode(0x0000_0004_0004_7c45, 0x002f_d200_0820_1400).unwrap();
        let to_uniform = Instruction::decode(0x0000_0004_0004_725e, 0x010f_e200_0820_1400).unwrap();
        let upward = Instruction::decode(0x0000_0004_0004_7306, 0x002e_6200_0020_9400).unwrap();
        // I2FP.F32.S32 R5, R11 from the released pstl_remove_copy_if executable.
        let lane_signed =
            Instruction::decode(0x0000_000b_0005_7245, 0x004f_e200_0020_1400).unwrap();
        let mut writes = StagedWrites::default();
        for (input, expected) in [
            (0i32, 0.0f32),
            (1, 1.0),
            (-1, -1.0),
            (16_777_217, 16_777_216.0),
            (-16_777_217, -16_777_216.0),
            (i32::MAX, 2_147_483_648.0),
            (i32::MIN, -2_147_483_648.0),
        ] {
            let mut lane = Lane::default();
            lane.uniform[4] = input as u32;
            lane.registers[4] = 0x7fc0_0000;
            lane.registers[11] = input as u32;
            lane.execute_for_test(&nearest, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[4], expected.to_bits(), "input {input}");
            lane.execute_for_test(&lane_signed, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[5], expected.to_bits(), "lane input {input}");
            lane.execute_for_test(&to_uniform, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform[4], expected.to_bits(), "uniform input {input}");
        }
        let mut lane = Lane::default();
        lane.registers[4] = 16_777_217;
        lane.execute_for_test(&upward, memory, &mut writes).unwrap();
        assert_eq!(lane.registers[4], 16_777_218.0f32.to_bits());
        for (input, expected) in [
            (16_777_219i32, 16_777_218.0f32),
            (-16_777_219, -16_777_218.0),
        ] {
            let register = Instruction::decode(0x0000_0004_0004_7245, 0x0020_d400).unwrap();
            let literal = u64::from(input as u32) << 32 | 0x0004_785e;
            let immediate = Instruction::decode(literal, 0x0820_d400).unwrap();
            lane.registers[4] = input as u32;
            lane.execute_for_test(&register, memory, &mut writes)
                .unwrap();
            lane.execute_for_test(&immediate, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[4], expected.to_bits());
            assert_eq!(lane.uniform[4], expected.to_bits());
        }
    });
}

#[test]
fn uniform_conversions_use_the_uniform_predicate_even_when_the_lane_disagrees() {
    use super::control_flow::{execute, EXIT};
    for enabled in [true, false] {
        let code = [
            (0x0100_0003_0004_085e, 0x0820_d400), // UI2FP.RZ
            (0x0000_0005_ff05_02ba, 0x0c24_68ff), // UF2FP.SATFINITE.E4M3
            (0x3f80_0001_0006_085b, 0x0820_a000), // UF2F.BF16.F32.RP
            EXIT,
        ];
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform_predicates[0] = enabled;
            lane.predicates[0] = !enabled;
            lane.uniform[4] = 42;
            lane.uniform[5] = 1.0f32.to_bits();
        });
        let expected = if enabled {
            16_777_218.0f32.to_bits()
        } else {
            42
        };
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected);
        assert_eq!(
            grid.ctas[0].lanes[0].uniform[5],
            if enabled { 0x38 } else { 1.0f32.to_bits() }
        );
        assert_eq!(
            grid.ctas[0].lanes[0].uniform[6],
            if enabled { 0x3f81 } else { 0 }
        );
    }
}

#[test]
fn cccl_pstl_i2f_f64_writes_an_exact_register_pair() {
    with_memory(|memory| {
        let instruction =
            Instruction::decode(0x0000_0004_0004_7d12, 0x002e_7400_0820_1c00).unwrap();
        // @!P0 I2F.F64 R22, R24 from the released pstl_shift_right executable.
        let lane_instruction =
            Instruction::decode(0x0000_0018_0016_8312, 0x0002_a200_0020_1c00).unwrap();
        for input in [0i32, -1, 16_777_217, i32::MAX, i32::MIN] {
            let mut lane = Lane::default();
            lane.uniform[4] = input as u32;
            lane.registers[4] = 0x7fc0_0000;
            lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.registers, 4).unwrap(),
                f64::from(input).to_bits()
            );
            lane.registers[24] = input as u32;
            lane.execute_for_test(&lane_instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.registers, 22).unwrap(),
                f64::from(input).to_bits()
            );
        }
        for (mode, expected) in [(0x0020_1c00, -1.0f64), (0x0020_1800, f64::from(u32::MAX))] {
            let op = Instruction::decode(0xffff_ffff_0002_7912, mode).unwrap();
            let mut lane = Lane::default();
            lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 2).unwrap(), expected.to_bits());
        }
        // fdim scales the converted 0x80000000 and 0xa0000000 high
        // words by 2^-62 and 2^-61, respectively, to get 2 and 5.
        for (literal, scale, expected) in [(0x8000_0000u64, -62, 2.0), (0xa000_0000, -61, 5.0)] {
            let op = Instruction::decode(literal << 32 | 0x0004_7912, 0x0030_1800).unwrap();
            let mut lane = Lane::default();
            lane.execute_for_test(&op, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                f64::from_bits(pair(&lane.registers, 4).unwrap()) * 2f64.powi(scale),
                expected
            );
        }
        // A negative S64 halfway between two doubles must round toward zero.
        let op = Instruction::decode(0x0000_0004_0004_7d12, 0x0830_dc00).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.uniform, 4, (-(1i64 << 53) - 3) as u64).unwrap();
        lane.execute_for_test(&op, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(
            pair(&lane.registers, 4).unwrap(),
            (-9_007_199_254_740_994.0f64).to_bits()
        );
    });
}

#[test]
fn cccl_mdspan_f2f_f64_f32_widens_the_observed_register_form() {
    with_memory(|memory| {
        // F2F.F64.F32 R4, R2 from the official SM120 mdspan copy executable.
        let widen = Instruction::decode(0x0000_0002_0004_7310, 0x004e_2600_0020_1800).unwrap();
        for input in [0.0f32, -0.0, 1.5, -3.25, f32::MAX, f32::INFINITY] {
            let mut lane = Lane::default();
            lane.registers[2] = input.to_bits();
            lane.execute_for_test(&widen, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.registers, 4).unwrap(),
                f64::from(input).to_bits()
            );
        }
    });
}

#[test]
fn half_predicate_outputs_share_the_original_input_and_select_distinct_immediates() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        lane.registers[3] = 0x4000_4000;
        lane.predicates[0] = true;
        // NEU.AND P0,P1,R3,3,2,P0. Updating P0 must not mask P1.
        let compare = Instruction::decode(0x4200_4000_0300_7434, 0x0010_d000).unwrap();
        lane.execute_for_test(&compare, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.predicates[..2], [false, true]);
        for (mode, prior, expected) in [
            (0x0470_8820, false, true), // NAN.OR !P0
            (0x0470_8820, true, false),
            (0x0070_2840, true, false), // EQ.XOR P0
            (0x0070_2840, false, true),
        ] {
            lane.predicates[0] = prior;
            let compare = Instruction::decode(0x4000_4000_0300_7434, mode).unwrap();
            lane.execute_for_test(&compare, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
        assert!(Instruction::decode(0x2000_00fe_0300_7e34, 0x0bf0_d800).is_err());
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
            let to_uniform = Instruction::decode(0x0000_0022_0008_725a, uniform_mode).unwrap();
            for &(input, expected) in cases {
                let mut lane = Lane::default();
                lane.uniform[34] = input;
                lane.execute_for_test(&to_uniform, memory, &mut writes)
                    .unwrap();
                assert_eq!(lane.uniform[8], expected);
                assert_eq!(lane.registers[8], 0);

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
fn blackwell_hfma2_fuses_both_halves_of_the_immediate_addend() {
    with_memory(|memory| {
        let mut writes = StagedWrites::default();
        for (low, dst, expected) in [
            // Segmented ArgMax clears both halves with HFMA2 Rd, -RZ, RZ, 0, 0.
            (0x0000_0000_ff05_7431, 5, 0),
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

        // (1 + 2^-10) * (1 - 2^-10) rounds to 1 if computed
        // separately. A fused subtraction from 1 leaves 2^-20.
        let mut lane = Lane::default();
        lane.registers[2] = 0x3bfe_3c01;
        for (low, mode, dst, expected) in [
            (0x4000_3c00_0202_7431, 0x0006_0902, 2, 0x3c00_0010),
            (0x4020_3fc0_ff00_7431, 0x0024_09ff, 0, 0x4020_3fc0),
        ] {
            let fused = Instruction::decode(low, mode).unwrap();
            lane.execute_for_test(&fused, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[dst], expected);
        }
    });
}

#[test]
fn released_pstl_unsigned_wide_to_float_uses_both_words_and_directed_rounding() {
    with_memory(|memory| {
        // I2F.U64 R27, R4 from the released SM120 pstl_remove_copy_if executable.
        let convert = Instruction::decode(0x0000_0004_001b_7312, 0x0003_e200_0030_1000).unwrap();
        // I2F.U64 R15, UR12 from the released SM120 CUB adjacent_difference.
        let from_uniform =
            Instruction::decode(0x0000_000c_000f_7d12, 0x001f_e200_0830_1000).unwrap();
        let upward = Instruction::decode(0x0000_0004_001b_7312, 0x0030_9000).unwrap();
        for (low, expected, rounded_up) in [
            (0, 0x4f80_0000, 0x4f80_0000),
            (1, 0x4f80_0000, 0x4f80_0001),
            (384, 0x4f80_0001, 0x4f80_0001),
            (768, 0x4f80_0002, 0x4f80_0002),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = low;
            lane.registers[5] = 1;
            lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[27], expected, "low word {low}");
            lane.execute_for_test(&upward, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[27], rounded_up, "RP low word {low}");
            lane.uniform[12] = low;
            lane.uniform[13] = 1;
            lane.execute_for_test(&from_uniform, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[15], expected, "uniform low word {low}");
        }
    });
}

#[test]
fn released_cub_uniform_float_subtraction_writes_uniform_destination() {
    with_memory(|memory| {
        // UFADD UR8, UR7, -UR6 in the released block adjacent-difference CTest.
        let instruction =
            Instruction::decode(0x0000_0000_0708_7254, 0x002f_e200_0800_0806).unwrap();
        let mut lane = Lane::default();
        lane.uniform[7] = 7.5f32.to_bits();
        lane.uniform[6] = 2.25f32.to_bits();
        lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[8], 5.25f32.to_bits());
        assert_eq!(lane.registers[8], 0);
    });
}

#[test]
fn released_cub_block_load_converts_signed_wide_uniform_and_multiplies_double() {
    with_memory(|memory| {
        // I2F.S64 R11, UR18 and DMUL R14, R14, UR18 in the released block-load CTest.
        let convert = Instruction::decode(0x0000_0012_000b_7d12, 0x001f_e200_0830_1400).unwrap();
        let multiply = Instruction::decode(0x0000_0012_0e0e_7c28, 0x001e_2200_0800_0000).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.uniform, 18, (-5i64) as u64).unwrap();
        lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[11], (-5f32).to_bits());
        let upward = Instruction::decode(0x0000_0012_0e0e_7c28, 0x001e_2200_0800_8000).unwrap();
        for (instruction, left, right, expected) in [
            (&multiply, -4.0, 2.5f64, (-10f64).to_bits()),
            (&multiply, -0.0, 1.0, (-0.0f64).to_bits()),
            (&multiply, f64::from_bits(1), 0.5, 0),
            (&multiply, f64::from_bits(3), 0.5, 2),
            (&upward, f64::from_bits(1), 0.5, 1),
            (&multiply, f64::MAX, 2.0, f64::INFINITY.to_bits()),
            (
                &multiply,
                f64::from_bits(0xfff0_0000_0000_0001),
                1.0,
                0xfff8_0000_0000_0001,
            ),
        ] {
            set_pair(&mut lane.uniform, 18, right.to_bits()).unwrap();
            set_pair(&mut lane.registers, 14, left.to_bits()).unwrap();
            lane.execute_for_test(instruction, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 14).unwrap(), expected);
        }
    });
}

#[test]
fn released_cub_adjacent_difference_fma_reads_uniform_addend() {
    with_memory(|memory| {
        // FFMA R8, R16, R9, UR6 from the released block adjacent-difference CTest.
        let instruction =
            Instruction::decode(0x0000_0006_1008_7e23, 0x000f_e200_0800_0009).unwrap();
        let mut lane = Lane::default();
        lane.registers[16] = 3f32.to_bits();
        lane.registers[9] = 4f32.to_bits();
        lane.uniform[6] = 5f32.to_bits();
        lane.execute_for_test(&instruction, memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[8], 17f32.to_bits());
    });
}

#[test]
fn released_pstl_packed_half_comparison_reads_lane_right_operand() {
    with_memory(|memory| {
        // Released sort compares both packed halves against the matching right half.
        for (mode, one, two, three, four) in [
            (0x0388_e002, 0x3f80u32, 0x4000u32, 0x4040u32, 0x4080u32),
            (0x0388_4002, 0x3f80, 0x4000, 0x4040, 0x4080),
            (0x0388_4000, 0x3c00, 0x4000, 0x4200, 0x4400),
            (0x0388_e000, 0x3c00, 0x4000, 0x4200, 0x4400),
        ] {
            let compare =
                Instruction::decode(0x0000_0021_1a00_7234, 0x000f_e400_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[26] = one | three << 16;
            lane.registers[33] = four | two << 16;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert!(!lane.predicates[4], "low half mode {mode:08x}");
            assert!(lane.predicates[0], "high half mode {mode:08x}");
        }
        for (mode, one, two, three, four) in [
            (0x039a_e002, 0x3f80u32, 0x4000u32, 0x4040u32, 0x4080u32),
            (0x039a_4000, 0x3c00, 0x4000, 0x4200, 0x4400),
        ] {
            // Released sort compares both halves into P5 and P1.
            let compare =
                Instruction::decode(0x0000_0025_0c00_7234, 0x000f_e400_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[12] = one | three << 16;
            lane.registers[37] = four | two << 16;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert!(!lane.predicates[5], "low half mode {mode:08x}");
            assert!(lane.predicates[1], "high half mode {mode:08x}");
        }
        // HSETP2.NEU.AND P0, PT, R5.H0_H0, R6.H0_H0, PT.
        let low = 0x2000_0006_0500_7234;
        for (mode, left, right, expected) in [
            (0x03f0_d800, 0x3c00, 0x3c00, false),
            (0x03f0_d800, 0x3c00, 0x4000, true),
            // 0x7c01 is NaN as FP16 but finite as BF16.
            (0x03f0_d800, 0x7c01, 0x7c01, true),
            (0x03f0_d802, 0x7c01, 0x7c01, false),
        ] {
            let compare = Instruction::decode(low, 0x004f_da00_0000_0000 | mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[5] = left;
            lane.registers[6] = right;
            lane.uniform[6] = left;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected, "mode {mode:08x}");
        }
        // Released PSTL sort: HSETP2.BF16_V2.GEU.AND P0, PT,
        // R5.H0_H0, R8.H0_H0, PT.
        let geu = Instruction::decode(0x2000_0008_0500_7234, 0x004f_da00_03f0_e802).unwrap();
        for (left, right, expected) in [
            (0x3f80, 0x3f80, true),
            (0x3f80, 0x4000, false),
            (0x4000, 0x3f80, true),
            (0x7fc1, 0x3f80, true),
        ] {
            let mut lane = Lane::default();
            lane.registers[5] = left;
            lane.registers[8] = right;
            lane.execute_for_test(&geu, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                lane.predicates[0], expected,
                "BF16 GEU {left:04x} {right:04x}"
            );
        }
        // GT interprets the same bits as either half or BF16. 0x7c01
        // encodes a half NaN but a finite BF16 value.
        for (mode, ordered) in [(0x03f0_4800, false), (0x03f0_4802, true)] {
            let gt =
                Instruction::decode(0x2000_0005_0800_7234, 0x004f_da00_0000_0000 | mode).unwrap();
            for (left, right, expected) in [
                (0x4000, 0x3f80, true),
                (0x3f80, 0x3f80, false),
                (0x3f80, 0x4000, false),
                (0x7fc1, 0x3f80, false),
                (0x7c01, 0x3f80, ordered),
            ] {
                let mut lane = Lane::default();
                lane.registers[8] = left;
                lane.registers[5] = right;
                lane.execute_for_test(&gt, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[0], expected,
                    "GT {mode:08x} {left:04x} {right:04x}"
                );
            }
        }
    });
}

#[test]
fn released_pstl_geu_ands_an_inverted_input_predicate() {
    with_memory(|memory| {
        // pstl_max_element: @P6 HSETP2[.BF16_V2].GEU.AND P0, PT,
        // R4.H0_H0, R3.H0_H0, !P0. The source P0 must be read before writing P0.
        for (mode, left, right) in [
            (0x000f_ca00_0470_e800, 0x4000, 0x3c00), // F16: 2 >= 1
            (0x000f_ca00_0470_e802, 0x4000, 0x3f80), // BF16: 2 >= 1
        ] {
            let compare = Instruction::decode(0x2000_0003_0400_6234, mode).unwrap();
            for (incoming, expected) in [(false, true), (true, false)] {
                let mut lane = Lane::default();
                lane.registers[4] = left;
                lane.registers[3] = right;
                lane.predicates[0] = incoming;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.predicates[0], expected, "mode {mode:016x}");
            }
        }
    });
}

#[test]
fn released_pstl_narrow_float_to_signed_truncates_the_source_half() {
    with_memory(|memory| {
        // pstl_replace_if: F2I.BF16.TRUNC.NTZ and F2I.F16.TRUNC.NTZ.
        for (mode, bits, expected) in [
            (0x00be_2400_0040_f100, 0x4180, 16u32),
            (0x00be_2400_0040_f100, 0xc180, (-16i32) as u32),
            (0x00be_2400_0040_f100, 0x7fc0, 0),
            (0x00be_2400_0010_f100, 0x4180, 2u32),
            (0x00be_2400_0010_f100, 0xc180, (-2i32) as u32),
            (0x00be_2400_0010_f100, 0x7e00, 0),
        ] {
            let convert = Instruction::decode(0x0000_001c_0010_7305, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[28] = 0xabcd_0000 | bits;
            lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                lane.registers[16], expected,
                "mode {mode:016x}, bits {bits:04x}"
            );
        }
    });
}

#[test]
fn released_pstl_uniform_s16_to_float_sign_extends_the_low_half() {
    with_memory(|memory| {
        // pstl_replace_if: I2F.S16 R31, UR4.
        let convert = Instruction::decode(0x0000_0004_001f_7d06, 0x002e_7600_0810_1400).unwrap();
        // The same released CTest also uses I2F.F64.S16 R16, UR4.
        let widen = Instruction::decode(0x0000_0004_0010_7d12, 0x002e_7400_0810_1c00).unwrap();
        for (source, expected) in [
            (0xabcd_7fff, 32767.0f32),
            (0xabcd_8000, -32768.0),
            (0xabcd_ffff, -1.0),
        ] {
            let mut lane = Lane::default();
            lane.uniform[4] = source;
            lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[31], expected.to_bits(), "UR4 {source:08x}");
            lane.execute_for_test(&widen, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.registers, 16).unwrap(),
                f64::from(expected).to_bits(),
                "UR4 {source:08x} to F64"
            );
        }
    });
}

#[test]
fn released_pstl_s16_to_narrow_float_sign_extends_the_low_half() {
    with_memory(|memory| {
        for (mode, expected) in [
            (0x001e_1800_0010_0c00, 0xbc00), // I2F.F16.S16 R3, R0
            (0x001e_1800_0010_2400, 0xbf80), // I2F.BF16.S16 R3, R0
        ] {
            let convert = Instruction::decode(0x0000_0000_0003_8306, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = 0xabcd_ffff;
            lane.execute_for_test(&convert, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[3], expected, "mode {mode:016x}");
        }
    });
}

#[test]
fn released_pstl_double_lt_or_then_geu_and_reuses_predicate() {
    with_memory(|memory| {
        // pstl_min_element: DSETP.LT.OR P1, PT, R6, R8, P1;
        // then DSETP.GEU.AND P1, PT, R8, R6, P1.
        let lt_or = Instruction::decode(0x0000_0008_0600_722a, 0x001e_2400_00f2_1400).unwrap();
        let geu_and = Instruction::decode(0x0000_0006_0800_722a, 0x001e_2400_00f2_e000).unwrap();
        for (left, right, incoming, after_or, after_and) in [
            (2.0f64, 3.0f64, false, true, true),
            (3.0, 2.0, true, true, false),
            (3.0, 2.0, false, false, false),
            (f64::NAN, 2.0, true, true, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 6, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 8, right.to_bits()).unwrap();
            lane.predicates[1] = incoming;
            lane.execute_for_test(&lt_or, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], after_or, "LT.OR {left}, {right}");
            lane.execute_for_test(&geu_and, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], after_and, "GEU.AND {left}, {right}");
        }
    });
}

#[test]
fn released_pstl_double_lt_or_then_geu_and_reuses_p0() {
    with_memory(|memory| {
        let lt_or = Instruction::decode(0x0000_0004_0200_722a, 0x004e_a400_0070_1400).unwrap();
        let geu_and = Instruction::decode(0x0000_0002_0400_722a, 0x004e_a400_0070_e000).unwrap();
        for (left, right, incoming, after_or, after_and) in [
            (2.0f64, 3.0f64, false, true, true),
            (3.0, 2.0, true, true, false),
            (3.0, 2.0, false, false, false),
            (f64::NAN, 2.0, true, true, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 4, right.to_bits()).unwrap();
            lane.predicates[0] = incoming;
            lane.execute_for_test(&lt_or, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], after_or, "LT.OR {left}, {right}");
            lane.execute_for_test(&geu_and, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], after_and, "GEU.AND {left}, {right}");
        }
    });
}

#[test]
fn released_pstl_float_leu_geu_use_the_prior_inverted_predicate() {
    with_memory(|memory| {
        for (low, high, left, right) in [
            // pstl_max_element: FSETP.LEU.AND P0, PT, R2, R9, !P0.
            (0x0000_0009_0200_620b, 0x000f_ca00_0470_b000, 2.0, 3.0),
            // pstl_min_element: FSETP.GEU.AND P0, PT, R2, R9, !P0.
            (0x0000_0009_0200_120b, 0x000f_ca00_0470_e000, 3.0, 2.0),
        ] {
            let compare = Instruction::decode(low, high).unwrap();
            for (incoming, lhs, rhs, expected) in [
                (false, left, right, true),
                (true, left, right, false),
                (false, right, left, false),
                (false, f32::NAN, right, true),
            ] {
                let mut lane = Lane::default();
                lane.registers[2] = lhs.to_bits();
                lane.registers[9] = rhs.to_bits();
                lane.predicates[0] = incoming;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[0], expected,
                    "word {low:016x}, {lhs}, {rhs}"
                );
            }
        }
    });
}

#[test]
fn released_pstl_double_leu_geu_use_the_prior_inverted_predicate() {
    with_memory(|memory| {
        for (low, high, right_register, left, right) in [
            // pstl_max_element: DSETP.LEU.AND P0, PT, R2, R10, !P0.
            (0x0000_000a_0200_622a, 0x000e_2400_0470_b000, 10, 2.0, 3.0),
            // pstl_min_element: DSETP.GEU.AND P0, PT, R2, R8, !P0.
            (0x0000_0008_0200_122a, 0x000e_2400_0470_e000, 8, 3.0, 2.0),
        ] {
            let compare = Instruction::decode(low, high).unwrap();
            for (incoming, lhs, rhs, expected) in [
                (false, left, right, true),
                (true, left, right, false),
                (false, right, left, false),
                (false, f64::NAN, right, true),
            ] {
                let mut lane = Lane::default();
                set_pair(&mut lane.registers, 2, lhs.to_bits()).unwrap();
                set_pair(&mut lane.registers, right_register, rhs.to_bits()).unwrap();
                lane.predicates[0] = incoming;
                lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(
                    lane.predicates[0], expected,
                    "word {low:016x}, {lhs}, {rhs}"
                );
            }
        }
    });
}

#[test]
fn released_pstl_packed_half_comparison_writes_both_predicates() {
    with_memory(|memory| {
        // HSETP2.NEU.AND P0, P2, R17, UR5.H0_H0, PT.
        for (mode, left, right, low_differs, high_differs) in [
            (0x001f_c600_0ba0_d000, 0x4000_3c00, 0x3c00, false, true),
            (0x001f_c600_0ba0_d000, 0x3c00_4000, 0x3c00, true, false),
            (0x001f_c600_0ba0_d002, 0x4000_3f80, 0x3f80, false, true),
            (0x001f_c600_0ba0_d002, 0x3f80_4000, 0x3f80, true, false),
        ] {
            let compare = Instruction::decode(0x2000_0005_1100_7e34, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[17] = left;
            lane.uniform[5] = right;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], low_differs, "mode {mode:016x}");
            assert_eq!(lane.predicates[2], high_differs, "mode {mode:016x}");
        }
    });
}

#[test]
fn released_pstl_packed_half_comparison_broadcasts_high_lane_half() {
    with_memory(|memory| {
        // HSETP2.NEU.AND P6, PT, R0.H1_H1, R5.H0_H0, PT.
        for (mode, left, right, expected) in [
            (0x001f_e200_03fc_dc00, 0x4000_3c00, 0x4000, false),
            (0x001f_e200_03fc_dc00, 0x4000_3c00, 0x3c00, true),
            (0x001f_e200_03fc_dc02, 0x4000_3f80, 0x3f80, true),
        ] {
            let compare = Instruction::decode(0x2000_0005_0000_9234, mode).unwrap();
            let mut lane = Lane::default();
            lane.registers[0] = left;
            lane.registers[5] = right;
            lane.execute_for_test(&compare, memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[6], expected, "mode {mode:016x}");
        }

        // The libcu++ SIMD reduction compares against RZ and compares a
        // BF16 low half against a broadcast high half of the same register.
        let compare_zero =
            Instruction::decode(0x2000_00ff_1700_7234, 0x000f_da00_03f0_d800).unwrap();
        let compare_bfloat_zeros =
            Instruction::decode(0x2000_00ff_ff00_7234, 0x000f_da00_03f0_d802).unwrap();
        let compare_low_high =
            Instruction::decode(0x3000_001a_1a00_7234, 0x000f_da00_03f0_d802).unwrap();
        let compare_high_high =
            Instruction::decode(0x3000_001a_1a00_7234, 0x000f_da00_03f0_dc02).unwrap();
        let mut lane = Lane::default();
        lane.registers[usize::from(ZERO_REGISTER)] = u32::MAX;
        lane.execute_for_test(&compare_zero, memory, &mut StagedWrites::default())
            .unwrap();
        assert!(!lane.predicates[0]);
        lane.registers[23] = 0x0000_3c00;
        lane.execute_for_test(&compare_zero, memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[0]);
        lane.execute_for_test(&compare_bfloat_zeros, memory, &mut StagedWrites::default())
            .unwrap();
        assert!(!lane.predicates[0]);
        lane.registers[26] = 0x4000_3f80;
        lane.execute_for_test(&compare_low_high, memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[0]);
        lane.execute_for_test(&compare_high_high, memory, &mut StagedWrites::default())
            .unwrap();
        assert!(!lane.predicates[0]);
    });
}

#[test]
fn cccl_narrow_truncates_and_saturates_at_the_encoded_width() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        for (mode, bits, expected) in [
            (0x0010_e100, 0xc180, (-2i32) as u32),
            (0x0010_e100, 0x5800, 127),
            (0x0040_e000, 0x4380, 255),
            (0x0040_e900, 0xc800, (-32768i32) as u32),
            (0x0040_e800, 0x4780, 65535),
            (0x0040_f000, 0xcf00, 0),
        ] {
            let convert = Instruction::decode(0x0000_001f_0010_7305, mode).unwrap();
            lane.registers[31] = 0xffff_0000 | bits;
            lane.execute_for_test(&convert, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[16], expected, "mode {mode:x}");
        }
        lane.uniform[36] = u32::MAX;
        lane.registers[36] = 123;
        let zero = Instruction::decode(0x0000_00ff_0024_725c, 0x0810_e100).unwrap();
        lane.execute_for_test(&zero, memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[36], 0);
        assert_eq!(lane.registers[36], 123);
        for (mode, bits, expected) in [
            (0x0010_d900, 0xc180, (-2i64) as u64),
            (0x0040_d800, 0x4f80, 1u64 << 32),
            (0x0040_d800, 0x7fc0, 1u64 << 63),
        ] {
            let wide = Instruction::decode(0x0000_001f_0010_7311, mode).unwrap();
            lane.registers[31] = bits;
            lane.execute_for_test(&wide, memory, &mut writes).unwrap();
            assert_eq!(pair(&lane.registers, 16).unwrap(), expected);
        }
        assert!(Instruction::decode(0x0000_001f_0011_7311, 0x0010_d900).is_err());
    });
}

#[test]
fn cccl_narrow_rounds_once_from_double_and_preserves_wide_signedness() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        // Just above halfway. Conversion through f32 would round down to one.
        for (mode, input, expected) in [
            (0x0030_0800, 1.0 + 1.0 / 2048.0 + f64::EPSILON, 0x3c01),
            (0x0030_2000, 1.0 + 1.0 / 256.0 + f64::EPSILON, 0x3f81),
        ] {
            set_pair(&mut lane.registers, 2, input.to_bits()).unwrap();
            let narrow = Instruction::decode(0x0000_0002_0002_7310, mode).unwrap();
            lane.execute_for_test(&narrow, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[2], expected);
        }
        set_pair(&mut lane.uniform, 4, u64::MAX).unwrap();
        for (mode, expected) in [
            (0x0830_2400, 0xbf80),
            (0x0830_2000, 0x5f80),
            (0x0830_0c00, 0xbc00),
            (0x0830_0800, 0x7c00),
        ] {
            let narrow = Instruction::decode(0x0000_0004_0012_7d12, mode).unwrap();
            lane.execute_for_test(&narrow, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[18], expected);
        }
    });
}

#[test]
fn packed_half_add_preserves_lane_selection_and_operand_signs() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        for (mode, source, expected) in [
            (0x0000_0800, 0x7fff_3c00, 0x4200_4000),
            (0x0020_0800, 0x7fff_3f80, 0x4040_3f81),
            (0x0000_0c00, 0x3c00_7fff, 0x4200_4000),
            (0x0020_0c00, 0x3f80_7fff, 0x4040_3f81),
            (0x0000_0000, 0x4000_3c00, 0x4400_4000),
            (0x0000_0900, 0x7fff_3c00, 0x3c00_0000),
        ] {
            lane.registers[16] = source;
            let add = Instruction::decode(0x4000_3c00_1000_7430, mode).unwrap();
            lane.execute_for_test(&add, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[0], expected);
        }

        lane.uniform[4] = 0x7e00_3c00;
        lane.registers[16] = 0x4200_4000;
        let subtract = Instruction::decode(0xa000_0004_1011_7e30, 0x0800_0000).unwrap();
        lane.execute_for_test(&subtract, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[17], 0x4000_3c00);

        // Conjugating a positive zero preserves the negative sign on both lanes.
        lane.registers[0] = 0x0000_3c00;
        lane.registers[ZERO_REGISTER as usize] = u32::MAX;
        for (low, high) in [
            (0xa000_00ff_0002_7230, 0x0000_0d00),
            (0x2000_00ff_ff02_7231, 0x0036_0900),
        ] {
            let op = Instruction::decode(low, high).unwrap();
            lane.execute_for_test(&op, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[2], 0x8000_8000);
        }
    });
}

#[test]
fn packed_half_equality_encodes_each_lane_as_mask_or_floating_one() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        for (mode, src, expected) in [
            (0x0380_2000, 0x7e00_0000, 0x0000_ffff),
            (0x0380_2082, 0x3f80_4000, 0x3f80_0000),
            (0x0380_2a80, 0x0000_bf80, 0x3c00_0000),
        ] {
            lane.registers[0] = src;
            let op = Instruction::decode(0x3f80_8000_0000_7433, mode).unwrap();
            lane.execute_for_test(&op, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[0], expected);
        }
        let positive = Instruction::decode(0x2000_00ff_0600_7234, 0x03f2_4a00).unwrap();
        for (src, nonzero) in [(0xbc00, true), (0x8000, false), (0xfe00, false)] {
            lane.registers[6] = 0x4000_0000 | src;
            lane.execute_for_test(&positive, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[1], nonzero);
        }

        // The negated high half must be compared before writing P6.
        let compare = Instruction::decode(0xc090_c090_1100_7434, 0x03fc_dd02).unwrap();
        for (high, different) in [(0x4090, false), (0x7fc0, true)] {
            lane.registers[17] = (high << 16) | 0x4000;
            lane.execute_for_test(&compare, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[6], different);
        }
    });
}

#[test]
fn isclose_combines_unordered_comparisons_with_the_original_predicate() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        let equal = Instruction::decode(0x7f80_0000_1f00_780b, 0x0470_a600).unwrap();
        let ordered = Instruction::decode(0x0000_0003_0000_720b, 0x03f2_3200).unwrap();
        for (input, prior, expected) in [
            (f32::NEG_INFINITY, true, true),
            (f32::NAN, true, true),
            (-1.0, true, false),
            (-1.0, false, true),
        ] {
            lane.registers[31] = input.to_bits();
            lane.predicates[0] = prior;
            lane.execute_for_test(&equal, memory, &mut writes).unwrap();
            assert_eq!(lane.predicates[0], expected);
            lane.registers[0] = input.to_bits();
            lane.registers[3] = 1f32.to_bits();
            lane.execute_for_test(&ordered, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.predicates[1], input.abs() <= 1.0);
        }
    });
}

#[test]
fn isclose_uniform_fma_and_ftz_multiply_use_the_encoded_banks() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        lane.uniform[4] = 2f32.to_bits();
        let square = Instruction::decode(0x3f80_0000_0404_7455, 0x0800_0004).unwrap();
        lane.execute_for_test(&square, memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[4], 5f32.to_bits());
        let subtract = Instruction::decode(0x0000_0004_0203_7e23, 0x0800_0102).unwrap();
        lane.registers[2] = 3f32.to_bits();
        lane.execute_for_test(&subtract, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[3], (-4f32).to_bits());
        let multiply = Instruction::decode(0x0000_0004_0002_7c20, 0x0841_0000).unwrap();
        for (left, right) in [(-f32::MIN_POSITIVE, 0.5), (-f32::MIN_POSITIVE / 2.0, 4.0)] {
            lane.registers[0] = left.to_bits();
            lane.uniform[4] = f32::to_bits(right);
            lane.execute_for_test(&multiply, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[2], (-0f32).to_bits());
        }
    });
}

#[test]
fn fused_modifiers_follow_the_encoded_slots_and_saturate_after_rounding() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        // The product alone rounds to 1.0. A fused subtraction must keep its residual.
        let delta = 2.0f32.powi(-13);
        lane.registers[2] = (-(1.0 + delta)).to_bits();
        lane.registers[3] = (1.0 - delta).to_bits();
        lane.registers[4] = 1.0f32.to_bits();
        let fused = Instruction::decode(0x0000_0003_0204_7223, 0x0000_0a04).unwrap();
        lane.execute_for_test(&fused, memory, &mut writes).unwrap();
        assert_eq!(lane.registers[4], (-(delta * delta)).to_bits());

        // Immediate addend, negated register multiplier and an aliased destination.
        let uniform = Instruction::decode(0x3f80_0000_0405_7455, 0x0800_0805).unwrap();
        lane.uniform[4] = 2f32.to_bits();
        lane.uniform[5] = 3f32.to_bits();
        lane.execute_for_test(&uniform, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[5], (-5.0f32).to_bits());

        let saturated = Instruction::decode(0x3f00_0000_1600_7423, 0x0000_2003).unwrap();
        lane.registers[3] = 1.0f32.to_bits();
        for (value, expected) in [
            (f32::NAN, 0f32),
            (f32::NEG_INFINITY, 0.0),
            (-0.25, 0.25),
            (f32::INFINITY, 1.0),
        ] {
            lane.registers[22] = value.to_bits();
            lane.execute_for_test(&saturated, memory, &mut writes)
                .unwrap();
            assert_eq!(lane.registers[0], expected.to_bits());
        }
        assert!(Instruction::decode(0x0000_0103_0204_7223, 0x0000_0a04).is_err());
        assert!(Instruction::decode(0x0000_0080_0405_7255, 0x0800_0805).is_err());
    });
}

#[test]
fn uniform_float_round_comparison_and_selection_obey_the_uniform_guard() {
    use super::control_flow::{execute, EXIT};
    let code = [
        (0x0000_0009_0007_725d, 0x0820_1000), // UFRND UR7, UR9
        (0x0000_0007_0700_7253, 0x0bf0_8000), // UFSETP.NAN.AND UP0, UPT, UR7, UR7, UPT
        (0x3f80_0000_0704_7851, 0x0c00_0000), // UFSEL UR4, UR7, 1, !UP0
        (0x4000_0000_0404_0856, 0x0840_0000), // @UP0 UFMUL UR4, UR4, 2
        (0x0000_0004_ff06_7c3e, 0x0800_00ff), // F2FP.F16.F32.PACK_AB R6, RZ, UR4
        EXIT,
    ];
    for (input, rounded, half) in [
        (2.5f32, 2.0f32, 0x4000),
        (3.5, 4., 0x4400),
        (-0.5, -0., 0x8000),
        (f32::NAN, 2., 0x4000),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[9] = input.to_bits();
            lane.predicates[0] = !input.is_nan();
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[0], input.is_nan());
        assert_eq!(lane.uniform[4], rounded.to_bits());
        assert_eq!(lane.registers[6], half);
    }
}

#[test]
fn single_arithmetic_canonicalizes_nan_while_selection_preserves_the_payload() {
    with_memory(|memory| {
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        // Payload-bearing quiet and signaling NaNs, then zero times infinity.
        for bits in [0x7fc0_1234, 0x7fa0_0000] {
            for (low, mode) in [
                (0x0000_0005_0408_7223, 0x0000_0a06), // FFMA
                (0x8000_0005_0408_7221, 0x0000_0100), // FADD
                (0x0000_0004_0008_7307, 0x0020_d000), // FRND.TRUNC
                (0x0000_0004_0008_7308, 0x0000_1000), // MUFU.RCP
            ] {
                lane.registers[4] = bits;
                lane.registers[5] = 1f32.to_bits();
                let instruction = Instruction::decode(low, mode).unwrap();
                lane.execute_for_test(&instruction, memory, &mut writes)
                    .unwrap();
                assert_eq!(lane.registers[8], 0x7fff_ffff);
            }
            lane.registers[4] = bits;
            let select = Instruction::decode(0x0000_0005_0408_7208, 0x0380_0000).unwrap();
            lane.execute_for_test(&select, memory, &mut writes).unwrap();
            assert_eq!(lane.registers[8], bits);
        }
        lane.uniform[4] = 0;
        let multiply = Instruction::decode(0x7f80_0000_0404_7856, 0x0840_0000).unwrap();
        lane.execute_for_test(&multiply, memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[4], 0x7fff_ffff);
    });
}
