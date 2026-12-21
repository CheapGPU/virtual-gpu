/* SPDX-License-Identifier: MIT */

use super::control_flow::{execute, EXIT};

#[test]
fn cccl_barrier_uniform_or_and_unsigned_warp_reduction() {
    let code = [
        (0x0000_0006_0406_7292, 0x000f_e200_0f8e_fcff), // ULOP3.LUT OR UR6, UR4, UR6.
        (0x0000_0000_0005_73c4, 0x000e_2400_0000_0000), // REDUX.AND UR5, R0.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.uniform[4] = 0x01;
            lane.uniform[6] = 0x20;
            lane.registers[0] = [0xffff, 0xff0f, 0x0fff, 0xffff][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[6], 0x21);
        assert_eq!(lane.uniform[5], 0x0f0f);
    }
}

#[test]
fn cccl_barrier_sleep_encodings_yield() {
    use super::super::instruction::Instruction;
    for (low, high) in [
        (0x0000_0002_0000_735d, 0x000f_ea00_0380_0000),
        (0x000f_4240_0000_795d, 0x000f_ea00_0380_0000),
    ] {
        assert!(matches!(
            Instruction::decode(low, high),
            Ok(super::super::instruction::Decoded {
                instruction: Instruction::Yield,
                ..
            })
        ));
    }
}

#[test]
fn cccl_reference_and_barrier_use_packed_minmax_uniform_shift_and_clock() {
    let code = [
        // VIMNMX.S16x2 and VIMNMX.U16x2 from reference_cuda.
        (0x0009_0009_0000_7848, 0x000f_ca00_07fe_0300),
        (0x0009_0009_0101_7848, 0x000f_ca00_07fe_0200),
        // SHF.L.U32 R2, R1, UR4, RZ from reference_std.
        (0x0000_0004_0102_7c19, 0x000f_c400_0800_06ff),
        // CS2UR UR38, SR_GLOBALTIMERLO from barrier.
        (0x0000_0000_0026_78cb, 0x000f_e200_0001_5200),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[0] = 0x8002_0003;
        lane.registers[1] = 0x8002_0003;
        lane.uniform[4] = 4;
        lane.uniform[38] = u32::MAX;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.registers[0], 0x0009_0009);
    assert_eq!(lane.registers[1], 0x8002_0009);
    assert_eq!(lane.registers[2], 0x0020_0090);
    assert_ne!(lane.uniform[38], u32::MAX);
}

#[test]
fn cccl_reference_uniform_register_shift_and_barrier_gt_compare() {
    let code = [
        // USHF.L.U32 UR39, UR39, UR38, URZ from reference_cuda.
        (0x0000_0026_2727_7299, 0x000f_e200_0800_06ff),
        // UISETP.GT.AND UP0, UPT, UR4, 0xf, UPT from barrier.
        (0x0000_000f_0400_788c, 0x000f_d600_0bf0_4270),
        EXIT,
    ];
    for (value, expected) in [(15, false), (16, true)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[39] = 3;
            lane.uniform[38] = 5;
            lane.uniform[4] = value;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[39], 96);
        assert_eq!(lane.uniform_predicates[0], expected);
    }
}

#[test]
fn cccl_reference_uniform_high_shift_and_barrier_signed_wide_compare() {
    let code = [
        // SHF.R.U32.HI R18, RZ, UR38, R5 from reference_cuda.
        (0x0000_0026_ff12_7c19, 0x000f_d800_0801_1605),
        // UISETP.GE.S64.AND UP0, UPT, UR6, 0x3d0900, UPT from barrier.
        (0x003d_0900_0600_788c, 0x000f_d200_0bf1_6270),
        EXIT,
    ];
    for (left, expected) in [
        (0x3d08ff_u64, false),
        (0x3d0900_u64, true),
        (0x1_00000000_u64, true),
        (u64::MAX, false),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[5] = 0x8000_0000;
            lane.uniform[38] = 4;
            lane.uniform[6] = left as u32;
            lane.uniform[7] = (left >> 32) as u32;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.registers[18], 0x0800_0000);
        assert_eq!(lane.uniform_predicates[0], expected);
    }
}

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
fn upstream_nccl_negates_a_uniform_register_with_two_zero_sources() {
    // UIADD3 UR6, UPT, UPT, -UR6, URZ, URZ from all_reduce_perf.
    let code = [(0x0000_00ff_0606_7290, 0x008f_d800_0fff_e1ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].uniform[6] = 123;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[6], 0u32.wrapping_sub(123));
}

#[test]
fn cccl_signed_atomic_subtracts_uniform_registers() {
    // UIADD3 UR4, UPT, UPT, UR9, -UR4, URZ from the SM120 signed atomic cubin.
    let code = [(0x8000_0004_0904_7290, 0x000f_e400_0fff_e0ff), EXIT];
    for (left, right, expected) in [(20, 7, 13), (0, 1, u32::MAX)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[9] = left;
            lane.uniform[4] = right;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected);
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
