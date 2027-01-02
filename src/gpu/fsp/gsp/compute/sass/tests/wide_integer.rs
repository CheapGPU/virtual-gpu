/* SPDX-License-Identifier: MIT */

use super::control_flow::{execute, EXIT};

fn words(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

#[test]
fn wide_immediate_reads_urz_and_only_writes_the_selected_carry() {
    for (instruction, carry) in [
        // isclose uses UIMAD.WIDE.U32 UR4, URZ, 0xa3d70a, URZ.
        ((0x00a3_d70a_ff04_78a5, 0x000f_c800_0f8e_00ff), true),
        // mul_hi uses UIMAD.WIDE.U32 UR4, UP0, URZ, -0x1, URZ.
        ((0xffff_ffff_ff04_78a5, 0x000f_c800_0f80_00ff), false),
    ] {
        let grid = execute(&[instruction, EXIT], 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4..6].fill(u32::MAX);
            lane.uniform[63] = 9;
            lane.uniform_predicates[0] = true;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4..6], [0, 0]);
        assert_eq!(lane.uniform[63], 9);
        assert_eq!(lane.uniform_predicates[0], carry);
    }
}

#[test]
fn high_multiply_carries_the_full_sum_into_an_in_place_wide_add() {
    let code = [
        (0x97f6_2c00_1614_78a6, 0x0f80_000c), // UIMAD.HI.U32 UR20, UP0, UR22, imm, UR12
        (0x0000_00ff_ff06_72a5, 0x0800_0406), // UIMAD.WIDE.U32.X UR6, UP0, URZ, URZ, UR6, UP0
        EXIT,
    ];
    let product = u64::from(u32::MAX) * 0x97f6_2c00;
    for (addend, pair, high, sum, carry) in [
        (!product, 7u64, u32::MAX, 7, false),
        (product.wrapping_neg(), 7, 0, 8, false),
        (product.wrapping_neg(), u64::MAX, 0, 0, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[22] = u32::MAX;
            lane.uniform[12..14].copy_from_slice(&words(addend));
            lane.uniform[6..8].copy_from_slice(&words(pair));
            lane.uniform_predicates[0] = addend == !product;
            lane.predicates[0] = !carry;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[20], high);
        assert_eq!(lane.uniform[6..8], words(sum));
        assert_eq!(lane.uniform_predicates[0], carry);
        assert_eq!(lane.predicates[0], !carry);
    }
}

#[test]
fn isclose_uniform_multiply_consumes_carry_before_shifting_the_high_word() {
    // Both the register and immediate UIMAD.X forms add UP0 to UR5.
    for low in [0x0000_00ff_ff04_72a4, 0xffff_ffff_ff04_78a4] {
        let code = [
            (low, 0x000f_c800_080e_0605),
            (0x0000_0003_ff05_7899, 0x000f_c600_0801_0e04),
            EXIT,
        ];
        for carry in [false, true] {
            let grid = execute(&code, 1, |grid| {
                let lane = &mut grid.ctas[0].lanes[0];
                lane.uniform[5] = u32::MAX;
                lane.uniform_predicates[0] = carry;
            });
            let value = u32::MAX.wrapping_add(u32::from(carry));
            assert_eq!(grid.ctas[0].lanes[0].uniform[4..6], [value, value << 3]);
        }
    }
}

#[test]
fn saturating_multiply_register_pair_reports_unsigned_carry() {
    // IMAD.WIDE.U32 R4, P0, R46, R25, R2 on SM120.
    let code = [
        (0x0000_0019_2e04_7225, 0x000f_e200_0780_0002),
        // IMAD.WIDE.U32.X R8, R47, R25, R4, P0 reads the previous carry.
        (0x0000_0019_2f08_7225, 0x000f_e200_000e_0404),
        EXIT,
    ];
    let product = u64::from(u32::MAX) * 2;
    for addend in [0, u64::MAX - product, u64::MAX - product + 1] {
        let (sum, carry) = product.overflowing_add(addend);
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2..4].copy_from_slice(&words(addend));
            lane.registers[46] = u32::MAX;
            lane.registers[47] = 1;
            lane.registers[25] = 2;
            lane.predicates[0] = !carry;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(
            lane.registers[8..10],
            words(sum.wrapping_add(2 + u64::from(carry)))
        );
        assert_eq!(lane.registers[4..6], words(sum));
        assert_eq!(lane.predicates[0], carry);
    }
}

#[test]
fn thrust_merge_by_key_wide_uniform_add_reads_zero_pair() {
    // UIADD3.64 UR4, UPT, UPT, -UR42, URZ, URZ from the released CTest.
    let code = [(0x0000_00ff_2a04_7297, 0x000f_c800_0fff_e1ff), EXIT];
    for source in [0u64, 1, 0x1_0000_0000, 0xfedc_ba98_7654_3210] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[42..44].copy_from_slice(&words(source));
        });
        assert_eq!(
            grid.ctas[0].lanes[0].uniform[4..6],
            words(source.wrapping_neg())
        );
    }
}

#[test]
fn cccl_partition_copy_wide_uniform_add_discards_urz_and_sets_carry() {
    for (instruction, left_register, predicate) in [
        // Released UIADD3.64 URZ, UP0, UPT, UR4, UR12, URZ.
        ((0x0000_000c_04ff_7297, 0x000f_e200_0ff1_e0ff), 4, 0),
        // Released UIADD3.64 URZ, UP1, UPT, UR10, UR12, URZ.
        ((0x0000_000c_0aff_7297, 0x010f_e200_0ff3_e0ff), 10, 1),
    ] {
        let code = [instruction, EXIT];
        for (left, right, carry) in [(1, 2, false), (u64::MAX, 1, true)] {
            let grid = execute(&code, 1, |grid| {
                let lane = &mut grid.ctas[0].lanes[0];
                lane.uniform[left_register..left_register + 2].copy_from_slice(&words(left));
                lane.uniform[12..14].copy_from_slice(&words(right));
                lane.uniform[64] = 0xdead_beef;
                lane.uniform_predicates[predicate] = !carry;
            });
            let lane = &grid.ctas[0].lanes[0];
            assert_eq!(lane.uniform_predicates[predicate], carry);
            assert_eq!(lane.uniform[64], 0xdead_beef);
        }
    }
}

#[test]
fn cccl_partition_copy_wide_uniform_add_consumes_carry_in() {
    for (instruction, destination, left, right, predicate) in [
        // Released UIADD3.64.X UR8, UPT, UPT, URZ, UR14, URZ, UP0, !UPT.
        (
            (0x0000_000e_ff08_7297, 0x000f_e200_087f_e4ff),
            8,
            0,
            u64::MAX,
            0,
        ),
        // Released UIADD3.64.X UR14, UPT, UPT, UR16, UR14, URZ, UP1, !UPT.
        (
            (0x0000_000e_100e_7297, 0x000f_e200_08ff_e4ff),
            14,
            7,
            u64::MAX - 7,
            1,
        ),
    ] {
        let code = [instruction, EXIT];
        for carry in [false, true] {
            let grid = execute(&code, 1, |grid| {
                let lane = &mut grid.ctas[0].lanes[0];
                lane.uniform[16..18].copy_from_slice(&words(left));
                lane.uniform[14..16].copy_from_slice(&words(right));
                lane.uniform_predicates[predicate] = carry;
            });
            let lane = &grid.ctas[0].lanes[0];
            assert_eq!(
                lane.uniform[destination..destination + 2],
                words(if carry { 0 } else { u64::MAX })
            );
        }
    }
}

#[test]
fn libcupp_wide_uniform_subtraction_keeps_the_carry_when_negating_zero() {
    let code = [
        // UIADD3.64 URZ, UP0, UPT, URZ, -UR4, URZ.
        (0x8000_0004_ffff_7297, 0x000f_c800_0ff1_e0ff),
        // UIADD3.64.X UR36, UPT, UPT, URZ, -0x1, URZ, UP0, !UPT.
        (0xffff_ffff_ff24_7897, 0x000f_e200_087f_e4ff),
        EXIT,
    ];
    for subtrahend in [0, 1, u64::MAX] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4..6].copy_from_slice(&words(subtrahend));
            lane.uniform_predicates[0] = subtrahend != 0;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[0], subtrahend == 0);
        assert_eq!(
            lane.uniform[36..38],
            words(if subtrahend == 0 { 0 } else { u64::MAX })
        );
    }
}

#[test]
fn libcupp_wide_uniform_add_updates_carry_when_discarding_immediate_and_extended_results() {
    for (instruction, source, incoming, expected) in [
        // UIADD3.64 URZ, UP0, UPT, UR4, 0x1, URZ.
        (
            (0x0000_0001_04ff_7897, 0x000f_c600_0ff1_e0ff),
            u64::MAX,
            false,
            true,
        ),
        (
            (0x0000_0001_04ff_7897, 0x000f_c600_0ff1_e0ff),
            0,
            true,
            false,
        ),
        // UIADD3.64.X URZ, UP0, UPT, URZ, URZ, URZ, UP0, !UPT.
        (
            (0x0000_00ff_ffff_7297, 0x000f_c800_0871_e4ff),
            0,
            true,
            false,
        ),
    ] {
        let code = [instruction, EXIT];
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4..6].copy_from_slice(&words(source));
            lane.uniform[64] = 0xdead_beef;
            lane.uniform_predicates[0] = incoming;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[0], expected);
        assert_eq!(lane.uniform[64], 0xdead_beef);
    }
}

#[test]
fn libcupp_wide_lane_subtraction_passes_carry_to_the_high_pair() {
    let code = [
        // IADD.64 RZ, P0, -R2, -0x80.
        (0xffff_ff80_02ff_7835, 0x000f_cc00_0780_0300),
        // IADD.64.X R26, P0, R26, -0x1, P0.
        (0xffff_ffff_1a1a_7835, 0x000f_ca00_0000_0600),
        // IADD.64.X R24, P0, RZ, UR4, P0.
        (0x0000_0004_ff18_7c35, 0x000f_cc00_0800_0600),
        EXIT,
    ];
    for (subtrahend, uniform_source) in [(0, 0), (1, u64::MAX), (u64::MAX, 0)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2..4].copy_from_slice(&words(subtrahend));
            lane.registers[26..28].copy_from_slice(&words(u64::MAX));
            lane.uniform[4..6].copy_from_slice(&words(uniform_source));
        });
        let lane = &grid.ctas[0].lanes[0];
        let (_, borrow) = (-128_i64 as u64).overflowing_sub(subtrahend);
        assert_eq!(lane.registers[26..28], words(u64::MAX - u64::from(borrow)));
        let (value, carry) = uniform_source.overflowing_add(1);
        assert_eq!(lane.registers[24..26], words(value));
        assert_eq!(lane.predicates[0], carry);
    }
}

#[test]
fn libcupp_mixed_uniform_subtraction_passes_carry_to_the_high_word() {
    let code = [
        // IADD RZ, P0, RZ, -UR4.
        (0x8000_0004_ffff_7c35, 0x000f_ca00_0f80_0000),
        // IADD.X R34, RZ, -0x1, P0.
        (0xffff_ffff_ff22_7835, 0x000f_ca00_000e_0400),
        EXIT,
    ];
    for subtrahend in [0, 1, u32::MAX] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[4] = subtrahend;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.predicates[0], subtrahend == 0);
        assert_eq!(
            lane.registers[34],
            if subtrahend == 0 { 0 } else { u32::MAX }
        );
    }
}

#[test]
fn libcupp_subtraction_ors_the_upper_word_with_the_incoming_predicate() {
    // ULOP3.LUT UP1, URZ, UR37, URZ, URZ, 0xfc, UP0.
    let code = [(0x0000_00ff_25ff_7292, 0x000f_c800_0802_fcff), EXIT];
    for (word, incoming) in [(0, false), (0, true), (1, false), (1, true)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[37] = word;
            lane.uniform_predicates[0] = incoming;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[1], word != 0 || incoming);
    }
}

#[test]
fn cccl_sort_masks_low_bits_with_uniform_width() {
    // Released BMSK R72, RZ, UR39.
    let code = [(0x0000_0027_ff48_7c1b, 0x000f_e200_0800_0000), EXIT];
    for (width, expected) in [(0, 0), (1, 1), (5, 31), (31, 0x7fff_ffff), (32, u32::MAX)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[39] = width;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[72], expected);
    }
}

#[test]
fn released_block_radix_sort_masks_uniform_low_bits_in_place() {
    // UBMSK UR4, URZ, UR4 (R580) and UBMSK UR5, URZ, UR4 (R620).
    for (dst, low) in [(4, 0x0000_0004_ff04_729b), (5, 0x0000_0004_ff05_729b)] {
        let code = [(low, 0x000f_e200_0800_0000), EXIT];
        for (width, expected) in [(0, 0), (1, 1), (5, 31), (31, 0x7fff_ffff), (32, u32::MAX)] {
            let grid = execute(&code, 1, |grid| {
                grid.ctas[0].lanes[0].uniform[4] = width;
            });
            assert_eq!(grid.ctas[0].lanes[0].uniform[dst], expected);
        }
    }
}

#[test]
fn cccl_sort_masks_low_bits_with_lane_width() {
    // Released BMSK R77, RZ, R81.
    let code = [(0x0000_0051_ff4d_721b, 0x000f_e400_0000_0000), EXIT];
    for (width, expected) in [(0, 0), (1, 1), (5, 31), (31, 0x7fff_ffff), (32, u32::MAX)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].registers[81] = width;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[77], expected);
    }
}

#[test]
fn cccl_sort_selects_signed_wide_immediate() {
    let left = 0x1234_5678_9abc_def0;
    for (instruction, destination, predicate) in [
        // Released SEL.64 R4, R38, -0x1, P1.
        ((0xffff_ffff_2604_7407, 0x000f_e400_0080_0001), 4, 1),
        // Released SEL.64 R2, R38, -0x1, P0.
        ((0xffff_ffff_2602_7407, 0x000f_c600_0000_0001), 2, 0),
    ] {
        let grid = execute(&[instruction, EXIT], 2, |grid| {
            for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.predicates[predicate] = index == 0;
                lane.registers[38..40].copy_from_slice(&words(left));
            }
        });
        assert_eq!(
            grid.ctas[0].lanes[0].registers[destination..destination + 2],
            words(left)
        );
        assert_eq!(
            grid.ctas[0].lanes[1].registers[destination..destination + 2],
            words(u64::MAX)
        );
    }
}

#[test]
fn thrust_merge_by_key_compares_signed_wide_uniform_registers() {
    // UISETP.GT.S64.AND UP0, UPT, UR36, UR6, UPT from the released CTest.
    let code = [(0x0000_0006_2400_728c, 0x000f_d200_0bf1_4270), EXIT];
    for (left, right, expected) in [
        (-1i64, -2i64, true),
        (-2, -1, false),
        (0, 1, false),
        (1, 0, true),
        (i64::MIN, 0, false),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[36..38].copy_from_slice(&words(left as u64));
            lane.uniform[6..8].copy_from_slice(&words(right as u64));
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
}

#[test]
fn gb202_align_uses_full_width_uniform_subtraction_comparison_and_selection() {
    let code = [
        // The subtraction and both selections are from the SM120 std::align kernel.
        (0x8000_0006_0404_7297, 0x000f_c800_0fff_e0ff), // UIADD3.64 UR4, UPT, UPT, UR4, -UR6, URZ.
        (0x0000_000a_0400_788c, 0x000f_e200_0bf1_4070), // UISETP.GT.U64.AND UP0, UPT, UR4, 10, UPT.
        (0x0000_0014_2424_7487, 0x000f_e200_0c00_0000), // USEL.64 UR36, UR36, 20, !UP0.
        (0x0000_00ff_0406_7c87, 0x000f_e200_0c00_0000), // USEL.64 UR6, UR4, URZ, !UP0.
        EXIT,
    ];
    let remaining = 0x0123_4567_89ab_cdef;
    for (left, right, difference, greater) in [
        (0x1_0000_0000, 0xffff_ffff, 1, false),
        (0x2_0000_0000, 0x1_ffff_fff6, 10, false),
        (0x2_0000_0000, 0x1_ffff_fff5, 11, true),
        (0, 1, u64::MAX, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4..6].copy_from_slice(&words(left));
            lane.uniform[6..8].copy_from_slice(&words(right));
            lane.uniform[36..38].copy_from_slice(&words(remaining));
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4..6], words(difference));
        assert_eq!(lane.uniform_predicates[0], greater);
        assert_eq!(
            lane.uniform[36..38],
            words(if greater { 20 } else { remaining })
        );
        assert_eq!(
            lane.uniform[6..8],
            words(if greater { 0 } else { difference })
        );
    }
}

#[test]
fn gb202_align_wrapper_uses_uniform_predicates_for_guarded_instructions() {
    let code = [
        (0x0000_0000_0008_789c, 0x000f_e200_03f2_f070), // UPLOP3.LUT sets UP1 to true.
        (0x0000_0003_2a2e_7892, 0x000f_c600_0f8e_fcff), // ULOP3.LUT UR46, UR42, 3, URZ, 0xfc, !UPT.
        (0x0000_00ff_0400_828c, 0x000f_e200_0bf3_2070), // @!UP0 UISETP.EQ.U64.AND UP1, UPT, UR4, URZ, UPT.
        (0x0000_0004_2c24_8297, 0x000f_c600_0fff_e0ff), // @!UP0 UIADD3.64 UR36, UPT, UPT, UR44, UR4, URZ.
        (0x0000_0024_0026_8c82, 0x000f_cc00_0801_0000), // @!UP0 UMOV.64 UR38, UR36.
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = thread == 0;
            lane.uniform_predicates[0] = thread != 0;
            lane.uniform[4] = 7;
            lane.uniform[36..40].copy_from_slice(&[41, 42, 43, 44]);
            lane.uniform[42] = 0x120;
            lane.uniform[44..46].copy_from_slice(&words(0x1_ffff_fffc));
        }
    });
    let [enabled, disabled] = grid.ctas[0].lanes.as_slice() else {
        unreachable!();
    };
    assert!(!enabled.uniform_predicates[1]);
    assert!(disabled.uniform_predicates[1]);
    assert_eq!(enabled.uniform[36..38], words(0x2_0000_0003));
    assert_eq!(enabled.uniform[38..40], words(0x2_0000_0003));
    assert_eq!(disabled.uniform[36..40], [41, 42, 43, 44]);
    assert_eq!(enabled.uniform[46], 0x123);
    assert_eq!(disabled.uniform[46], 0x123);
}

#[test]
fn uniform_move_64_from_urz_clears_both_destination_words() {
    let code = [
        (0x0000_00ff_0026_7c82, 0x000f_ce00_0801_0000), // UMOV.64 UR38, URZ.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].uniform[37..41].copy_from_slice(&[1, 2, 3, 4]);
    });

    assert_eq!(grid.ctas[0].lanes[0].uniform[37..41], [1, 0, 0, 4]);
}

#[test]
fn integer_adds_respect_operand_width_and_propagate_carry() {
    let code = [
        // CUB uses IMAD.WIDE.U32 R6, R3, 4, R6 to address a segment boundary.
        (0x0000_0004_0306_7825, 0x002f_ca00_078e_0006),
        (0x0000_0004_0208_7c25, 0x0f8e_0004), // R8:R9 = R2 * UR4 + R4:R5.
        (0x0000_0006_080a_7c35, 0x0f8e_0200), // R10:R11 = R8:R9 + UR6:UR7.
        (0x0000_0006_080c_7c35, 0x0f8e_0000), // R12 = R8 + UR6.
        (0x0000_000a_080e_7235, 0x078e_0200), // R14:R15 = R8:R9 + R10:R11.
        (0x0000_0006_0810_7c35, 0x0f8e_0300), // R16:R17 = UR6:UR7 - R8:R9.
        (0xffff_ffff_0e0e_0835, 0x078e_0200), // @P0 IADD.64 R14, R14, -1.
        EXIT,
    ];
    let inputs = [
        (u32::MAX, 2, 1, 1), // The addition carries from the low word into the high word.
        (2, 3, u64::MAX - 2, 0x1_0000_0000), // The multiply-add wraps past 64 bits.
        (0, 0, 0, 0),        // Predicated in-place decrement wraps to u64::MAX.
        (0, u32::MAX, 0x1234_5678_9abc_def0, 0x10),
    ];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(left, right, addend, offset)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.registers[2] = left;
            lane.registers[3] = left;
            lane.registers[4..6].copy_from_slice(&words(addend));
            lane.registers[6..8].copy_from_slice(&words(addend));
            lane.uniform[4] = right;
            lane.uniform[6..8].copy_from_slice(&words(offset));
            lane.predicates[0] = left == 0;
            lane.registers[13] = 0xa5a5_a5a5;
        }
    });

    for (lane, (left, right, addend, offset)) in grid.ctas[0].lanes.iter().zip(inputs) {
        assert_eq!(
            lane.registers[6..8],
            words(addend.wrapping_add(4 * u64::from(left)))
        );
        let multiplied = (u64::from(left) * u64::from(right)).wrapping_add(addend);
        assert_eq!(lane.registers[8..10], words(multiplied));
        let sum = multiplied.wrapping_add(offset);
        assert_eq!(lane.registers[10..12], words(sum));
        assert_eq!(lane.registers[12..14], [sum as u32, 0xa5a5_a5a5]);
        let total = multiplied.wrapping_add(sum);
        assert_eq!(
            lane.registers[14..16],
            words(total.wrapping_sub(u64::from(left == 0)))
        );
        assert_eq!(
            lane.registers[16..18],
            words(offset.wrapping_sub(multiplied))
        );
    }
}

#[test]
fn rubin_pair_operations_compare_and_select_full_width_values() {
    let code = [
        (0xffff_ffed_0400_780c, 0x03f1_6270), // P0 = R4:R5 >= -19, signed.
        (0x0000_0006_0400_720c, 0x03f3_4070), // P1 = R4:R5 > R6:R7, unsigned.
        (0x0000_0006_0412_7607, 0),           // R18:R19 = P0 ? R4:R5 : R6:R7.
        (0x0000_0012_0014_7202, 0x0001_0f00), // R20:R21 = R18:R19.
        (0xffff_ffed_1416_7835, 0x078e_0200), // R22:R23 = R20:R21 - 19.
        (0x0000_0006_0418_7217, 0x03ff_e600), // R24:R25 = min(R4:R5, R6:R7).
        (0x0000_0006_041a_7217, 0x07ff_e600), // R26:R27 = max(R4:R5, R6:R7).
        (0xffff_ffed_041c_7817, 0x03ff_e600), // R28:R29 = min(R4:R5, -19).
        (0xffff_ffff_041e_7817, 0x07ff_e400), // R30:R31 = max(R4:R5, 0xffffffff), unsigned.
        (0x67de_adbe_ef08_7402, 0x0001_2345), // MOV.64 R8, 0x01234567deadbeef.
        EXIT,
    ];
    let inputs = [(-3i64, 42i64), (i64::MIN, i64::MAX)];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(left, right)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.registers[4..6].copy_from_slice(&words(left as u64));
            lane.registers[6..8].copy_from_slice(&words(right as u64));
        }
    });
    for (lane, (left, right)) in grid.ctas[0].lanes.iter().zip(inputs) {
        let selected = if left >= -19 { left } else { right };
        assert_eq!(lane.predicates[0], left >= -19);
        assert_eq!(lane.predicates[1], left as u64 > right as u64);
        assert_eq!(lane.registers[18..20], words(selected as u64));
        assert_eq!(lane.registers[20..22], words(selected as u64));
        assert_eq!(
            lane.registers[22..24],
            words(selected.wrapping_sub(19) as u64)
        );
        assert_eq!(lane.registers[24..26], words(left.min(right) as u64));
        assert_eq!(lane.registers[26..28], words(left.max(right) as u64));
        assert_eq!(lane.registers[28..30], words(left.min(-19) as u64));
        assert_eq!(
            lane.registers[30..32],
            words((left as u64).max(u32::MAX.into()))
        );
        assert_eq!(lane.registers[8..10], words(0x0123_4567_dead_beef));
    }
}

#[test]
fn blackwell_uniform_minimum_preserves_both_words_in_place() {
    let code = [
        // Stock CUDA initialization compares two unsigned uniform register pairs.
        (0x0000_000c_0404_7285, 0x004f_cc00_0bff_e400),
        EXIT,
    ];
    let inputs = [(0x2_0000_0000, 0x1_ffff_ffff), (0x1_0000_0000, u64::MAX)];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(left, right)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.uniform[4..6].copy_from_slice(&words(left));
            lane.uniform[12..14].copy_from_slice(&words(right));
        }
    });
    for (lane, (left, right)) in grid.ctas[0].lanes.iter().zip(inputs) {
        assert_eq!(lane.uniform[4..6], words(left.min(right)));
        assert_eq!(lane.uniform[12..14], words(right));
    }
}

#[test]
fn uniform_funnel_shifts_move_bits_between_the_two_words() {
    let inputs = [0x8123_4567_89ab_cdef, 0xffff_ffff_0000_0001];
    for shift in [0u32, 1, 31] {
        let shift_field = u64::from(shift) << 32;
        let code = [
            (shift_field | 0x0208_7899, 0x0800_1203), // Low word of UR2:UR3 shifted right.
            (shift_field | 0x0209_7899, 0x0801_1603), // High word of the right shift.
            (shift_field | 0x020a_7899, 0x0800_0603), // Low word of UR2:UR3 shifted left.
            (shift_field | 0x020b_7899, 0x0801_0e03), // High word of the left shift.
            EXIT,
        ];
        let grid = execute(&code, inputs.len() as u32, |grid| {
            for (lane, &input) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
                lane.uniform[2..4].copy_from_slice(&words(input));
            }
        });

        for (lane, input) in grid.ctas[0].lanes.iter().zip(inputs) {
            assert_eq!(lane.uniform[8..10], words(input >> shift));
            assert_eq!(lane.uniform[10..12], words(input << shift));
        }
    }
}

#[test]
fn blackwell_uniform_left_shift_high_accepts_the_zero_word() {
    let code = [(0x0000_0008_0407_7899, 0x000f_c800_0801_02ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].uniform[4] = 0x89ab_cdef;
        grid.ctas[0].lanes[0].uniform[5] = u32::MAX;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[7], 0x89);
}

#[test]
fn tensor_address_instructions_use_uniform_inputs_and_word_arithmetic() {
    let code = [
        (0x0000_002c_1a05_7c11, 0x000f_e200_0f8f_e8ff), // LEA.HI R5, R26, UR44, RZ, 29.
        (0x0000_0003_2e04_78a4, 0x000f_cc00_0f8e_022d), // UIMAD UR4, UR46, 3, UR45.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[26] = 511;
        lane.registers[44] = 7;
        lane.uniform[44] = 27;
        lane.uniform[45] = u32::MAX - 2;
        lane.uniform[46] = 3;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[5], 90);
    assert_eq!(grid.ctas[0].lanes[0].uniform[4], 6);

    // DeviceScan subtracts a uniform tile bound from the shifted index.
    let subtract = [(0x8000_0016_0247_7c11, 0x000f_c600_0f8f_60ff), EXIT];
    for (index, bound, expected) in [(0x8000_0000, 0x20, 0x7e0), (0, 0x20, 0xffff_ffe0)] {
        let grid = execute(&subtract, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2] = index;
            lane.uniform[22] = bound;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[71], expected);
    }

    // DeviceScan combines a tile value with masked bits of a third operand.
    let masked_or = [(0x0000_000f_0e09_7892, 0x000f_c600_0f8e_f809), EXIT];
    let grid = execute(&masked_or, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[14] = 0x10000;
        lane.uniform[9] = 0x1234;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[9], 0x10004);
    let grid = execute(&masked_or, 1, |grid| {
        grid.ctas[0].lanes[0].uniform[9] = 0x0200_0400;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[9], 0);

    let and_predicate = [
        (0x0000_000f_100f_7892, 0x000f_e200_0f80_c0ff),
        (0x0000_000f_22ff_7892, 0x000f_e200_0f82_c0ff),
        EXIT,
    ];
    let grid = execute(&and_predicate, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[16] = 0x1234;
        lane.uniform[34] = 0x1000;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[15], 4);
    assert!(grid.ctas[0].lanes[0].uniform_predicates[0]);
    assert!(!grid.ctas[0].lanes[0].uniform_predicates[1]);

    let select_register = [(0x0000_00ff_091b_7287, 0x000f_e200_0880_0000), EXIT];
    for (predicate, expected) in [(false, 0), (true, 0x1234)] {
        let grid = execute(&select_register, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[9] = 0x1234;
            lane.uniform_predicates[1] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[27], expected);
    }
    let select_immediate = [(0x0000_0001_ff0e_7887, 0x000f_e200_0800_0000), EXIT];
    for (predicate, expected) in [(false, 1), (true, 0)] {
        let grid = execute(&select_immediate, 1, |grid| {
            grid.ctas[0].lanes[0].uniform_predicates[0] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[14], expected);
    }
    let equal_lane_mask = [(0x0000_0000_0019_7919, 0x000e_6200_0000_3800), EXIT];
    let grid = execute(&equal_lane_mask, 32, |_| {});
    assert_eq!(grid.ctas[0].lanes[0].registers[25], 1);
    assert_eq!(grid.ctas[0].lanes[31].registers[25], 0x8000_0000);

    // Released exclusive_scan: LEA.HI.SX32 R7, R7, 0x2a, 0x1f.
    let signed = [(0x0000_002a_0707_7811, 0x000f_ca00_078f_faff), EXIT];
    for (input, expected) in [(1u32, 42u32), (u32::MAX, 41u32)] {
        let grid = execute(&signed, 1, |grid| {
            grid.ctas[0].lanes[0].registers[7] = input;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[7], expected);
    }
}

#[test]
fn gb202_uniform_left_shift_accepts_the_zero_source() {
    let code = [
        // The two consecutive USHF.L.U32 instructions in the SM120 CCCL tensor-copy kernel.
        (0x0000_000b_0405_7899, 0x000f_e200_0800_06ff), // UR5 = UR4 << 11.
        (0x0000_0001_0404_7899, 0x000f_e200_0800_06ff), // UR4 = UR4 << 1.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].uniform[4] = 0x8123_4567;
    });

    assert_eq!(
        grid.ctas[0].lanes[0].uniform[4..6],
        [0x0246_8ace, 0x1a2b_3800]
    );
}

#[test]
fn saturating_division_high_product_includes_low_carry_and_sets_predicate() {
    // IMAD.HI.U32 R9, P1, R15, R10, R20 from the SM120 division sequence.
    let code = [(0x0000_000a_0f09_7227, 0x000f_c800_0782_0014), EXIT];
    for (addend, high, carry) in [
        (1, 0, false),
        (2, 1, false),
        (0xffff_ffff_0000_0001, u32::MAX, false),
        (0xffff_ffff_0000_0002, 0, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[15] = 0x7fff_ffff;
            lane.registers[10] = 2;
            lane.registers[20..22].copy_from_slice(&words(addend));
            lane.predicates[1] = !carry;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!((lane.registers[9], lane.predicates[1]), (high, carry));
    }
}

#[test]
fn saturating_division_shifts_and_permutes_immediate_high_words() {
    let code = [
        // SHF.L.W.U32.HI R10, R18, R9, 0xffffffff
        (0xffff_ffff_120a_7419, 0x0001_0e09),
        // PRMT R4, R0, R9, 0x3f
        (0x0000_003f_0004_7416, 0x0000_0009),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[0] = 0x8012_3456;
        lane.registers[9] = 0xb421;
        lane.registers[18] = 0;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.registers[10], 0xffff_fffe);
    assert_eq!(lane.registers[4], 0xff3f_1234);
}

#[test]
fn division_uses_the_new_uniform_carry_before_replacing_it() {
    let code = [
        // ULEA.HI UR4, UP0, UR6, 0xffffffff, URZ, 1
        (0xffff_ffff_0604_7891, 0x0f81_08ff),
        // UIADD3.X UR4, UP0, UPT, URZ, UR4, URZ, UP0, !UPT
        (0x0000_0004_ff04_7290, 0x0871_e4ff),
        EXIT,
    ];
    for (source, result) in [(0, u32::MAX), (0x8000_0000, 1)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[6] = source;
            lane.uniform_predicates[0] = source == 0;
            lane.predicates[0] = true;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4], result);
        assert!(!lane.uniform_predicates[0]);
        assert!(lane.predicates[0]);
    }
}

#[test]
fn mul_hi_uses_lane_carry_with_a_uniform_pair_and_both_uniform_carries() {
    let code = [
        // IMAD.WIDE.U32.X R18, RZ, RZ, UR6, P0
        (0x0000_0006_ff12_7e25, 0x000f_ca00_080e_04ff),
        // UIADD3.X UR5, UPT, UPT, URZ, URZ, UR5, UP1, UP0
        (0x0000_00ff_ff05_7290, 0x000f_e400_08fe_0405),
        EXIT,
    ];
    for (p0, up0, up1) in [
        (false, true, false),
        (true, false, true),
        (true, true, true),
        (false, false, false),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[5] = 10;
            lane.uniform[6..8].copy_from_slice(&[u32::MAX, 3]);
            lane.predicates[0] = p0;
            lane.uniform_predicates[..2].copy_from_slice(&[up0, up1]);
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.registers[18..20], words(0x3_ffff_ffff + u64::from(p0)));
        assert_eq!(lane.uniform[5], 10 + u32::from(up0) + u32::from(up1));
    }
}

#[test]
fn uniform_pair_add_reads_both_carries_before_overwriting_their_predicates() {
    // UIADD3.64.X UR70, UP0, UP1, UR72, UR74, UR76, UP0, UP1.
    let code = [(0x0000_004a_4846_7297, 0x0810_244c), EXIT];
    for (operands, incoming, expected, carries) in [
        ([u64::MAX; 3], [true, true], u64::MAX, [true, true]),
        ([u64::MAX, 0, 0], [false, true], 0, [true, false]),
        ([0, 0, 0], [true, false], 1, [false, false]),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            for (pair, input) in lane.uniform[72..78].chunks_exact_mut(2).zip(operands) {
                pair.copy_from_slice(&words(input));
            }
            lane.uniform_predicates[..2].copy_from_slice(&incoming);
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[70..72], words(expected));
        assert_eq!(lane.uniform_predicates[..2], carries);
    }
}

#[test]
fn signed_funnel_shift_and_wrapping_high_word_use_different_count_limits() {
    let code = [
        (0x0000_0009_050e_7219, 0x0000_1006), // SHF.R.S64 R14, R5, R9, R6
        (0x0000_0009_ff0f_7219, 0x0001_1406), // SHF.R.S32.HI R15, RZ, R9, R6
        (0x0000_0009_ff10_7219, 0x0001_1e06), // SHF.R.W.U32.HI R16, RZ, R9, R6
        (0xe000_0000_0511_7419, 0x0000_1009), // SHF.R.S64 R17, R5, R9, 0xe0000000
        EXIT,
    ];
    for value in [0x0123_4567_fedc_ba98_i64, -0x1234_5678_9876_5432_i64] {
        for shift in [0, 1, 31, 32, 33, 63, 64, u32::MAX] {
            let grid = execute(&code, 1, |grid| {
                let lane = &mut grid.ctas[0].lanes[0];
                lane.registers[5..7].copy_from_slice(&words(value as u64));
                lane.registers[9] = shift;
            });
            let r = &grid.ctas[0].lanes[0].registers;
            assert_eq!(r[14], (value >> shift.min(63)) as u32);
            assert_eq!(r[15], (value >> (32 + shift.min(31))) as u32);
            assert_eq!(r[16], r[6] >> (shift % 32));
            let immediate = (0xe000_0000_0000_0000u64 | u64::from(r[5])) as i64;
            assert_eq!(r[17], (immediate >> shift.min(63)) as u32);
        }
    }
}

#[test]
fn high_uniform_words_survive_spill_fill_and_extended_multiplication() {
    let code = [
        (0x0000_0047_0002_7c02, 0x0900_0f00), // MOV.SPILL R2, UR71
        (0x0000_0000_0249_72ca, 0x004e_0000), // R2UR.FILL UR73, R2
        (0xd2e7_470e_4946_78a5, 0x0a8e_0430), // UIMAD.WIDE.U32.X UR70, UR73, imm, UR48, UP5
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[71] = 0x8000_0000;
        lane.uniform[48..50].copy_from_slice(&words(0x1234_ffff_ffff));
        lane.uniform_predicates[5] = true;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.uniform[73], 0x8000_0000);
    assert_eq!(
        lane.uniform[70..72],
        words(0x8000_0000u64 * 0xd2e7_470e + 0x1235_0000_0000)
    );
}

#[test]
fn uniform_funnel_shifts_read_the_count_and_aliased_words_before_writing() {
    let code = [
        (0xffff_ffff_0509_7499, 0x0801_0204), // USHF.L.U64.HI UR9, UR5, UR4, -1
        (0x4344_8dce_050a_7499, 0x0800_1204), // USHF.R.U64 UR10, UR5, UR4, 0x43448dce
        (0x0000_0004_0506_7299, 0x0801_0206), // USHF.L.U64.HI UR6, UR5, UR4, UR6
        EXIT,
    ];
    for count in [0, 1, 31, 32, 33, 63, 64, 65] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[4..7].copy_from_slice(&[count, 0x7123_4567, 0x89ab_cdef]);
        });
        let ur = &grid.ctas[0].lanes[0].uniform;
        let high = |value: u64| (value.checked_shl(count).unwrap_or(0) >> 32) as u32;
        assert_eq!(ur[6], high(0x89ab_cdef_7123_4567));
        assert_eq!(ur[9], high(0xffff_ffff_7123_4567));
        assert_eq!(
            ur[10],
            0x4344_8dce_7123_4567u64.checked_shr(count).unwrap_or(0) as u32
        );
    }
}
