/* SPDX-License-Identifier: MIT */

use super::control_flow::{execute, EXIT};

#[test]
fn tensor_copy_subtracts_a_uniform_register_from_an_immediate() {
    // UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ.
    let code = [(0x0010_0000_0404_7890, 0x000f_c800_0fff_e1ff), EXIT];
    for (input, expected) in [(0, 0x10_0000), (1, 0xf_ffff), (0x10_0001, u32::MAX)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = input;
            lane.uniform[5] = 0x1234_5678;
        });

        assert_eq!(grid.ctas[0].lanes[0].uniform[4..6], [expected, 0x1234_5678]);
    }
}

#[test]
fn lop3_combines_register_immediate_and_uniform_bits_per_lane() {
    let code = [
        (0x0000_0002_0108_7212, 0x0780_9603), // LOP3 P0, R8, R1, R2, R3, 0x96, !PT.
        (0xff00_ff00_0109_7812, 0x0002_ca03), // LOP3 P1, R9, R1, 0xff00ff00, R3, 0xca, P0.
        (0x0000_0004_010a_7c12, 0x0f84_9603), // LOP3 P2, R10, R1, UR4, R3, 0x96, !PT.
        EXIT,
    ];
    let inputs = [
        (0x55aa_aa55, 0x0f0f_f0f0, 0x3333_cccc, 0xaa55_55aa),
        (0, u32::MAX, 0, 0),
        (u32::MAX, u32::MAX, 0, 0),
        (0, 0, 0, 0),
    ];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(a, b, c, uniform)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.registers[1..4].copy_from_slice(&[a, b, c]);
            lane.uniform[4] = uniform;
        }
    });

    for (lane, (a, b, c, uniform)) in grid.ctas[0].lanes.iter().zip(inputs) {
        let parity = a ^ b ^ c;
        let selected = (a & 0xff00_ff00) | (!a & c);
        let uniform_parity = a ^ uniform ^ c;
        assert_eq!(lane.registers[8..11], [parity, selected, uniform_parity]);
        assert_eq!(
            lane.predicates[..3],
            [
                parity != 0,
                selected != 0 || parity != 0,
                uniform_parity != 0
            ]
        );
    }
}

#[test]
fn isetp_uses_signedness_and_combines_predicates_per_lane() {
    let code = [
        (0x0000_0001_0100_780c, 0x03f0_1200), // ISETP.LT.AND P0, R1, 1, PT (signed).
        (0x0000_0002_0100_720c, 0x03f2_1000), // ISETP.LT.U32.AND P1, R1, R2, PT.
        (0x0000_0003_0100_7c0c, 0x0874_2800), // ISETP.EQ.U32.XOR P2, R1, UR3, P0.
        (0x0000_0001_0008_2802, 0xf00),       // @P2 MOV R8, 1.
        EXIT,
    ];
    let inputs = [(u32::MAX, 1, u32::MAX), (0, 2, 1), (1, 1, 1), (2, 1, 1)];
    let grid = execute(&code, inputs.len() as u32, |grid| {
        for (lane, &(left, right, uniform)) in grid.ctas[0].lanes.iter_mut().zip(&inputs) {
            lane.registers[1] = left;
            lane.registers[2] = right;
            lane.uniform[3] = uniform;
        }
    });

    for (lane, (left, right, uniform)) in grid.ctas[0].lanes.iter().zip(inputs) {
        let signed_less = (left as i32) < 1;
        let unsigned_less = left < right;
        let selected = (left == uniform) ^ signed_less;
        assert_eq!(lane.predicates[..3], [signed_less, unsigned_less, selected]);
        assert_eq!(lane.registers[8], u32::from(selected));
    }
}
