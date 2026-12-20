/* SPDX-License-Identifier: MIT */

use super::control_flow::{execute, EXIT};

fn words(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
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
        (0x0000_0004_0208_7c25, 0x0f8e_0004), // R8:R9 = R2 * UR4 + R4:R5.
        (0x0000_0006_080a_7c35, 0x0f8e_0200), // R10:R11 = R8:R9 + UR6:UR7.
        (0x0000_0006_080c_7c35, 0x0f8e_0000), // R12 = R8 + UR6.
        (0x0000_000a_080e_7235, 0x078e_0200), // R14:R15 = R8:R9 + R10:R11.
        (0x0000_0006_0810_7c35, 0x0f8e_0300), // R16:R17 = UR6:UR7 - R8:R9.
        EXIT,
    ];
    let inputs = [
        (u32::MAX, 2, 1, 1), // The addition carries from the low word into the high word.
        (2, 3, u64::MAX - 2, 0x1_0000_0000), // The multiply-add wraps past 64 bits.
        (0, u32::MAX, 0x1234_5678_9abc_def0, 0x10),
    ];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(left, right, addend, offset)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.registers[2] = left;
            lane.registers[4..6].copy_from_slice(&words(addend));
            lane.uniform[4] = right;
            lane.uniform[6..8].copy_from_slice(&words(offset));
            lane.registers[13] = 0xa5a5_a5a5;
        }
    });

    for (lane, (left, right, addend, offset)) in grid.ctas[0].lanes.iter().zip(inputs) {
        let multiplied = (u64::from(left) * u64::from(right)).wrapping_add(addend);
        assert_eq!(lane.registers[8..10], words(multiplied));
        let sum = multiplied.wrapping_add(offset);
        assert_eq!(lane.registers[10..12], words(sum));
        assert_eq!(lane.registers[12..14], [sum as u32, 0xa5a5_a5a5]);
        assert_eq!(lane.registers[14..16], words(multiplied.wrapping_add(sum)));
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
