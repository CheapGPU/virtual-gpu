/* SPDX-License-Identifier: MIT */

use super::control_flow::{execute, EXIT};

fn words(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

#[test]
fn uniform_wide_arithmetic_writes_both_words_and_propagates_carry() {
    let code = [
        (0x0000_0004_0208_7c25, 0x0f8e_0004), // R8:R9 = R2 * UR4 + R4:R5.
        (0x0000_0006_080a_7c35, 0x0f8e_0200), // R10:R11 = R8:R9 + UR6:UR7.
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
        }
    });

    for (lane, (left, right, addend, offset)) in grid.ctas[0].lanes.iter().zip(inputs) {
        let multiplied = (u64::from(left) * u64::from(right)).wrapping_add(addend);
        assert_eq!(lane.registers[8..10], words(multiplied));
        assert_eq!(
            lane.registers[10..12],
            words(multiplied.wrapping_add(offset))
        );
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
