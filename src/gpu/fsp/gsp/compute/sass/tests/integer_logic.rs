/* SPDX-License-Identifier: MIT */

use super::super::{pair, set_pair};
use super::control_flow::{execute, EXIT};
use crate::gpu::bar2::allocate_framebuffer;

use super::*;

#[test]
fn thrust_voronoi_absolute_reads_the_selected_register_bank() {
    use super::super::instruction::Instruction;

    let code = [
        (0x0000_0021_0000_7c13, 0x001f_e200_0800_0000), // IABS R0, UR33.
        (0x0000_001c_0008_7c13, 0x0800_0000),           // IABS R8, UR28.
        (0x0000_0010_000e_7213, 0),                     // IABS R14, R16.
        (0x0000_00ff_0009_7c13, 0x0800_0000),           // IABS R9, URZ.
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.uniform[33] = (-91i32) as u32;
            lane.uniform[28] = i32::MIN as u32;
            lane.registers[16] = (i as i32 - 3) as u32;
            lane.registers[9] = 1;
        }
    });
    for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[0], 91);
        assert_eq!(lane.registers[8], 0x8000_0000);
        assert_eq!(lane.registers[14], 3 - i as u32);
        assert_eq!(lane.registers[9], 0);
    }

    assert!(Instruction::decode(0x0000_0080_0000_7c13, 0x0800_0000).is_err());
    assert!(Instruction::decode(0x0000_0121_0000_7c13, 0x0800_0000).is_err());
}

#[test]
fn segmented_argmax_combines_register_halves_before_wrapping_the_index() {
    let code = [
        (0x0000_7610_0608_7816, 0x0000_0008), // PRMT R8, R6, 0x7610, R8.
        (0x0000_0008_0808_0824, 0x078e_0205), // @P0 IMAD R8, R8, 8, R5.
        (0xffff_ffff_0809_7824, 0x078e_0a05), // IMAD R9, R8, -1, -R5.
        (0x0000_7610_0606_7816, 0x0000_0009), // PRMT R6, R6, 0x7610, R9.
        EXIT,
    ];
    let grid = execute(&code, 33, |grid| {
        for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[5] = 0x8000_0000;
            lane.registers[6] = 0x1234_8000 + i as u32;
            lane.registers[8] = 0xfedc_5678;
            lane.predicates[0] = i % 2 == 0;
        }
    });
    for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
        let even = i % 2 == 0;
        let index = if even {
            0x76e4_0000 + 8 * i as u32
        } else {
            0xfedc_8000 + i as u32
        };
        assert_eq!(lane.registers[8], index);
        let negated = 0x8000_0000u32.wrapping_sub(index);
        assert_eq!(lane.registers[9], negated);
        assert_eq!(
            lane.registers[6],
            (negated & 0xffff_0000) | (0x8000 + i as u32)
        );
    }
}

#[test]
fn thrust_voronoi_imad_subtracts_the_lane_addend_after_multiplication() {
    let code = [
        (0x0000_0017_0f0f_7224, 0x000f_e200_078e_0a1a), // IMAD R15, R15, R23, -R26.
        (0x0000_0021_0808_7c24, 0x000f_c800_0f8e_0a09), // IMAD R8, R8, UR33, -R9.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[15] = 4;
        lane.registers[23] = 5;
        lane.registers[26] = 21;
        lane.registers[8] = 7;
        lane.uniform[33] = 3;
        lane.registers[9] = i32::MIN as u32;
    });
    let registers = &grid.ctas[0].lanes[0].registers;
    assert_eq!(registers[15], u32::MAX);
    assert_eq!(registers[8], 0x8000_0015);
}

#[test]
fn cccl_thrust_pair_scan_sign_extends_sgxt_byte() {
    // SGXT R4, R4, 0x8 from the released pair_scan CTest.
    for (input, expected_signed) in [(0x7fu32, 0x7f), (0x80, 0xffff_ff80), (0xff, 0xffff_ffff)] {
        for (mode, expected) in [(0x0200, expected_signed), (0, input)] {
            let code = [(0x0000_0008_0404_781a, 0x000f_e400_0000_0000 | mode), EXIT];
            let grid = execute(&code, 1, |grid| {
                grid.ctas[0].lanes[0].registers[4] = input;
            });
            assert_eq!(grid.ctas[0].lanes[0].registers[4], expected);
        }
    }
}

#[test]
fn r2ur_marks_unmatched_sources_even_when_the_uniform_result_is_discarded() {
    // Native SM120 sets the retry predicate only for participating lanes
    // whose source differs from the lowest participating lane's word.
    for dst in [4, ZERO_REGISTER] {
        let code = [
            (0x0000_0000_0700_02ca | (u64::from(dst) << 16), 0x0002_0000),
            EXIT,
        ];
        let grid = execute(&code, 5, |grid| {
            for (lane, value) in grid.ctas[0].lanes.iter_mut().zip([8, 9, 10, 9, 7]) {
                lane.predicates[0] = value != 8;
                lane.predicates[1] = true;
                lane.registers[7] = value;
            }
        });
        for (lane, pending) in grid.ctas[0]
            .lanes
            .iter()
            .zip([true, false, true, false, true])
        {
            assert_eq!(lane.predicates[1], pending);
            assert_eq!(lane.uniform[4], if dst == 4 { 9 } else { 0 });
        }
    }
    // R2UR P0, URZ, R15 in the device runtime has no unmatched peer.
    let code = [(0x0000_0000_0fff_72ca, 0x000f_e400_0000_0000), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.predicates[0] = true;
        lane.registers[15] = 1;
    });
    assert!(!grid.ctas[0].lanes[0].predicates[0]);
}

#[test]
fn released_block_radix_sort_shifts_two_words_by_uniform_count() {
    // SHF.R.U64 R17, R40, UR42, R41 from the released mem_1 radix-sort CTest.
    let code = [(0x0000_002a_2811_7c19, 0x020f_d000_0800_1229), EXIT];
    for shift in [4, 36] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[40] = 0x0123_4567;
            lane.registers[41] = 0x89ab_cdef;
            lane.uniform[42] = shift;
        });
        let expected = (0x89ab_cdef_0123_4567u64 >> shift) as u32;
        assert_eq!(grid.ctas[0].lanes[0].registers[17], expected);
    }
}

#[test]
fn released_warp_load_cache_forms_keep_their_element_width() {
    // All of these LD.E encodings occur in the released warp-load CTest.
    for (mode, expected_width) in [
        (0x0c00_1100u64, 1),
        (0x0c10_b100, 1),
        (0x0c10_f100, 1),
        (0x0c11_5100, 1),
        (0x0c00_1500, 2),
        (0x0c10_b500, 2),
        (0x0c10_f500, 2),
        (0x0c11_5500, 2),
        (0x0c00_1b00, 8),
        (0x0c10_bb00, 8),
        (0x0c00_1d00, 16),
    ] {
        let decoded = Instruction::decode(0x0000_0004_0202_7980, mode).unwrap();
        assert!(matches!(
            decoded.instruction,
            Instruction::LoadGlobal {
                width,
                kind: LoadKind::Generic,
                ..
            } if width == expected_width
        ));
    }

    // Released warp load uses aligned four-register destinations for LD.E.EF.128.
    for (low, high, dst) in [
        (0x0000_0004_0204_8980, 0x000e_a200_0c00_1d00, 4),
        (0x0000_0004_0208_8980, 0x000e_a800_0c00_1d00, 8),
    ] {
        let decoded = Instruction::decode(low, high).unwrap();
        assert!(matches!(
            decoded.instruction,
            Instruction::LoadGlobal {
                dst: destination,
                address: 2,
                descriptor: 4,
                width: 16,
                kind: LoadKind::Generic,
                ..
            } if destination == dst
        ));
    }

    // LDG.E.U8.STRONG.SYS has the same one-byte width as other U8 loads.
    let strong_system = Instruction::decode(0x0000_0004_0200_7981, 0x0c1f_5100).unwrap();
    assert!(matches!(
        strong_system.instruction,
        Instruction::LoadGlobal {
            width: 1,
            kind: LoadKind::Strong,
            ..
        }
    ));
}

#[test]
fn segmented_topk_flat_load_uses_signed_displacement_before_writing_the_address_pair() {
    let model = Model::RTX_5090;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let value = 0x0123_4567_89ab_cdef_u64;
    memory.write(0x4008, &value.to_le_bytes()).unwrap();
    // LD.E.64 R32, [R32+0x8] has no descriptor in UR8.
    for (low, address) in [
        (0x0000_0008_2020_7980, 0x4000),
        (0xffff_fff8_2020_7980, 0x4010),
    ] {
        let load = Instruction::decode(low, 0x000f_6200_0010_0b00).unwrap();
        let mut lane = Lane::default();
        lane.uniform[8] = u32::MAX;
        set_pair(&mut lane.registers, 32, address).unwrap();
        lane.execute_for_test(&load, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 32).unwrap(), value);
    }

    // A generic pointer can name a peer CTA or flat memory in the same warp.
    let mut grid = Grid::new(0, Default::default(), [2, 1, 1], [2, 1, 1], 16, [2, 1, 1]).unwrap();
    grid.entry_instructions[0] = Some(CachedInstruction::Encoded {
        low: 0x0000_0008_2020_7980,
        high: 0x000f_6200_0010_0b00,
    });
    let peer = 0xfedc_ba98_7654_3210u64;
    grid.ctas[0].shared[8..16].copy_from_slice(&peer.to_le_bytes());
    grid.ctas[1].shared[8..16].copy_from_slice(&(!peer).to_le_bytes());
    grid.ctas[1].lanes[0].registers[33] = SHARED_WINDOW_HIGH;
    grid.ctas[1].lanes[1].registers[32] = 0x4000;
    grid.ctas[0].lanes[0].registers[32..34].copy_from_slice(&[0x0100_0000, SHARED_WINDOW_HIGH]);
    grid.ctas[0].lanes[1].registers[32] = 0x4000;
    assert!(!grid.step(&memory, &mut 4).unwrap());
    assert_eq!(pair(&grid.ctas[0].lanes[0].registers, 32).unwrap(), !peer);
    assert_eq!(pair(&grid.ctas[1].lanes[0].registers, 32).unwrap(), peer);
    assert_eq!(pair(&grid.ctas[1].lanes[1].registers, 32).unwrap(), value);
}

#[test]
fn released_cub_ef_stores_write_mapped_global_bytes() {
    // The released warp-store CTests use ST.E.EF and ST.E.EF.U8.
    let model = Model::RTX_5090;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let mut lane = Lane::default();
    let mut writes = StagedWrites::default();
    let mut budget = 16;

    lane.registers[4] = 0x4000;
    lane.registers[7] = 0x1234_5678;
    let word = Instruction::decode(0x0000_0007_0400_7985, 0x001f_e200_0c00_1904).unwrap();
    lane.execute_for_test(&word, &memory, &mut writes).unwrap();
    assert!(writes.publish(&memory, &mut budget).unwrap());
    let mut bytes = [0; 4];
    memory.read(0x4000, &mut bytes).unwrap();
    assert_eq!(bytes, 0x1234_5678u32.to_le_bytes());

    lane.registers[4] = 0x4004;
    lane.registers[3] = 0xab;
    let byte = Instruction::decode(0x0000_0003_0400_8985, 0x0011_e200_0c00_1104).unwrap();
    lane.execute_for_test(&byte, &memory, &mut writes).unwrap();
    budget = 16;
    assert!(writes.publish(&memory, &mut budget).unwrap());
    let mut stored = [0; 1];
    memory.read(0x4004, &mut stored).unwrap();
    assert_eq!(stored, [0xab]);

    lane.registers[2] = 0x4008;
    lane.registers[3] = 0;
    lane.registers[5] = 0xcdef;
    let half = Instruction::decode(0x0000_0005_0200_7985, 0x001f_e800_0c00_1504).unwrap();
    lane.execute_for_test(&half, &memory, &mut writes).unwrap();
    budget = 16;
    assert!(writes.publish(&memory, &mut budget).unwrap());
    let mut stored = [0; 2];
    memory.read(0x4008, &mut stored).unwrap();
    assert_eq!(stored, 0xcdefu16.to_le_bytes());

    lane.registers[16] = 0x4010;
    lane.registers[17] = 0;
    lane.registers[2] = 0x89ab_cdef;
    lane.registers[3] = 0x0123_4567;
    let wide = Instruction::decode(0x0000_0002_1000_7985, 0x001f_e800_0c00_1b04).unwrap();
    lane.execute_for_test(&wide, &memory, &mut writes).unwrap();
    budget = 16;
    assert!(writes.publish(&memory, &mut budget).unwrap());
    let mut stored = [0; 8];
    memory.read(0x4010, &mut stored).unwrap();
    assert_eq!(stored, 0x0123_4567_89ab_cdefu64.to_le_bytes());

    // The same released executable uses a byte-wide SYS store. Treating it
    // as a word store rejects valid byte addresses as unaligned.
    lane.registers[2] = 0x4019;
    lane.registers[3] = 0;
    lane.registers[9] = 0x5a;
    let system_byte = Instruction::decode(0x0000_0009_0200_7985, 0x001f_e200_0c11_5104).unwrap();
    lane.execute_for_test(&system_byte, &memory, &mut writes)
        .unwrap();
    budget = 16;
    assert!(writes.publish(&memory, &mut budget).unwrap());
    let mut stored = [0; 1];
    memory.read(0x4019, &mut stored).unwrap();
    assert_eq!(stored, [0x5a]);
}

#[test]
fn released_cub_uniform_minmax_writes_value_result() {
    // UIMNMX.S64 UPT, UPT, UR4, UR4, 0x800, UPT, !UPT.
    let code = [(0x0000_0800_0404_7885, 0x000f_e200_0bff_e600), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[4] = 0x1000;
        lane.uniform[5] = 0;
        lane.uniform_predicates[0] = true;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.uniform[4..6], [0x800, 0]);
    assert!(lane.uniform_predicates[0]);

    // Device radix-sort histogram uses the unsigned value to bound a portion.
    let unsigned = [(0x4000_0000_080a_7885, 0x000f_c800_0bff_e400), EXIT];
    let grid = execute(&unsigned, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[8] = 9;
        lane.uniform[10] = 7;
        lane.uniform_predicates[0] = true;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.uniform[8], 9);
    assert_eq!(lane.uniform[10..12], [9, 0]);
    assert!(lane.uniform_predicates[0]);

    // Segmented Top-K uses !UPT to select the signed maximum.
    let maximum = [(0x0000_0001_0428_7885, 0x002f_e200_0fff_e600), EXIT];
    for (input, expected) in [(u64::MAX, 1), (1 << 32, 1 << 32)] {
        let grid = execute(&maximum, 1, |grid| {
            set_pair(&mut grid.ctas[0].lanes[0].uniform, 4, input).unwrap();
        });
        assert_eq!(pair(&grid.ctas[0].lanes[0].uniform, 40).unwrap(), expected);
    }
}

#[test]
fn cccl_pstl_selects_uniform_operand_with_lane_predicate() {
    // Released remove_copy_if includes both P1 and !P6 forms.
    for (instruction, p1, p6, expected) in [
        (
            (0x0000_0006_3a3a_7c07, 0x000f_e200_0880_0000),
            true,
            false,
            0x1111,
        ),
        (
            (0x0000_0006_3a3a_7c07, 0x000f_e200_0880_0000),
            false,
            false,
            0x2222,
        ),
        (
            (0x0000_0012_3a3a_7c07, 0x000f_e200_0f00_0000),
            false,
            false,
            0x1111,
        ),
        (
            (0x0000_0012_3a3a_7c07, 0x000f_e200_0f00_0000),
            false,
            true,
            0x3333,
        ),
    ] {
        let grid = execute(&[instruction, EXIT], 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[58] = 0x1111;
            lane.uniform[6] = 0x2222;
            lane.uniform[18] = 0x3333;
            lane.predicates[1] = p1;
            lane.predicates[6] = p6;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[58], expected);
    }
}

#[test]
fn released_block_topk_selects_negated_zero() {
    // FSEL R25, R9, -RZ, P0 preserves the sign bit of negative zero.
    let code = [(0x8000_00ff_0919_7208, 0x000f_e200_0000_0000), EXIT];
    for (predicate, expected) in [(false, 0x8000_0000), (true, 0x3f80_0000)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[9] = 0x3f80_0000;
            lane.predicates[0] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[25], expected);
    }
    // The sine and cosine kernels can negate the selected left source.
    let code = [(0x0000_0004_0406_7208, 0x001f_ce00_0480_0100), EXIT];
    for (predicate, expected) in [(false, 0x8000_0000), (true, 0)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].predicates[1] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[6], expected);
    }
}

#[test]
fn released_partial_thread_scan_selects_uniform_float_operand() {
    // FSEL R33, R24, UR6, P0 from the released partial thread scan.
    let code = [(0x0000_0006_1821_7c08, 0x001f_e400_0800_0000), EXIT];
    for (predicate, expected) in [(false, 0x4000_0000), (true, 0x3f80_0000)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[24] = 0x3f80_0000;
            lane.uniform[6] = 0x4000_0000;
            lane.predicates[0] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[33], expected);
    }
}

#[test]
fn cccl_pstl_wide_multiply_adds_uniform_register_pair() {
    // Released remove_copy_if: IMAD.WIDE.U32 R8, R4, R14, UR10.
    let code = [(0x0000_000a_0408_7e25, 0x008f_c800_0f8e_000e), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[4] = 3;
        lane.registers[14] = 5;
        lane.uniform[10] = 2;
        lane.uniform[11] = 1;
    });
    assert_eq!(
        pair(&grid.ctas[0].lanes[0].registers, 8).unwrap(),
        0x1_0000_0011
    );

    // Released transform_reduce_binary: IMAD.WIDE R2, R4, UR4, RZ.
    let signed = [(0x0000_0004_0402_7c25, 0x002f_ce00_0f8e_02ff), EXIT];
    let grid = execute(&signed, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[4] = (-3i32) as u32;
        lane.uniform[4] = 5;
    });
    assert_eq!(
        pair(&grid.ctas[0].lanes[0].registers, 2).unwrap(),
        (-15i64) as u64
    );
    // The same released reduction also accumulates into R2.
    let signed_accumulate = [(0x0000_0004_0b02_7c25, 0x004f_d400_0f8e_0202), EXIT];
    let grid = execute(&signed_accumulate, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[11] = (-3i32) as u32;
        lane.registers[2] = 7;
        lane.uniform[4] = 5;
    });
    assert_eq!(
        pair(&grid.ctas[0].lanes[0].registers, 2).unwrap(),
        (-8i64) as u64
    );
}

#[test]
fn cccl_pstl_uniform_multiply_accepts_urz_addend_encoding() {
    // Released replace_copy_if: UIMAD UR6, UR9, UR6, URZ.
    let code = [(0x0000_0006_0906_72a4, 0x000f_c800_0f8e_02ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[9] = 7;
        lane.uniform[6] = 3;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[6], 21);
}

#[test]
fn cccl_pstl_uniform_left_shift_reads_high_word() {
    // Released replace_copy_if: USHF.L.U64.HI UR4, UR4, 0x4, UR5.
    let code = [(0x0000_0004_0404_7899, 0x000f_e200_0801_0205), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[4] = 0x1234_5678;
        lane.uniform[5] = 0x9abc_def0;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[4], 0xabcd_ef01);
}

#[test]
fn cccl_barrier_uniform_or_and_unsigned_warp_reduction() {
    let code = [
        (0x0000_0006_0406_7292, 0x000f_e200_0f8e_fcff), // ULOP3.LUT OR UR6, UR4, UR6.
        (0x0000_0005_0606_7292, 0x000f_ca00_0f8e_fe07), // ULOP3.LUT OR UR6, UR6, UR5, UR7.
        (0x7fff_fffc_0604_7892, 0x000f_e200_0f8e_e2ff), // ULOP3.LUT UR4, UR6, mask, URZ, 0xe2.
        (0x0000_0000_0005_73c4, 0x000e_2400_0000_0000), // REDUX.AND UR5, R0.
        (0x0000_0000_0708_73c4, 0x000f_f000_0000_c200), // REDUX.SUM.S32 UR8, R7.
        (0x0000_0000_0709_73c4, 0x000e_2400_0000_c000), // REDUX.SUM UR9, R7.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.uniform[4] = 0x01;
            lane.uniform[6] = 0x20;
            lane.uniform[7] = 0x25;
            lane.registers[0] = [0xffff, 0xff0f, 0x0fff, 0xffff][index];
            lane.registers[7] = [1, u32::MAX - 1, 3, 4][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[6], 0x25);
        assert_eq!(lane.uniform[4], 0x24);
        assert_eq!(lane.uniform[5], 0x0f0f);
        assert_eq!(lane.uniform[8], 6);
        assert_eq!(lane.uniform[9], 6);
    }
}

#[test]
fn cccl_pstl_redux_sum_uses_predicated_lanes() {
    let code = [
        (0x0000_0000_0708_03c4, 0x000f_f000_0000_c200), // @P0 REDUX.SUM.S32 UR8, R7.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = index != 1;
            lane.registers[7] = [1, 10, 3, 4][index];
        }
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.uniform[8], if index == 1 { 0 } else { 8 });
    }
}

#[test]
fn cccl_cub_redux_min_uses_unsigned_active_lanes() {
    let code = [
        (0x0000_0000_0005_73c4, 0x000e_a600_0001_0000), // REDUX.MIN UR5, R0.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[0] = [u32::MAX, 9, 3, 7][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[5], 3);
    }
}

#[test]
fn cccl_cub_redux_max_uses_signed_active_lanes() {
    let code = [
        (0x0000_0000_0004_73c4, 0x004e_2400_0001_4200), // REDUX.MAX.S32 UR4, R0.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[0] = [u32::MAX, 3, 7, u32::MIN][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[4], 7);
    }
}

#[test]
fn cccl_cub_redux_signed_min_and_unsigned_max() {
    let code = [
        (0x0000_0000_0704_73c4, 0x000e_6200_0001_0200), // REDUX.MIN.S32 UR4, R7.
        (0x0000_0000_0005_73c4, 0x002e_6200_0001_4000), // REDUX.MAX UR5, R0.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[7] = [u32::MAX, 3, 7, i32::MIN as u32][index];
            lane.registers[0] = [1, 3, u32::MAX, 7][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[4], i32::MIN as u32);
        assert_eq!(lane.uniform[5], u32::MAX);
    }
}

#[test]
fn cccl_block_radix_sort_reduces_warp_or() {
    let code = [
        (0x0000_0000_0f04_73c4, 0x000e_6200_0000_4000), // REDUX.OR UR4, R15.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[15] = [1, 2, 4, 8][index];
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[4], 15);
    }
}

#[test]
fn cccl_block_radix_sort_match_any_returns_equal_lane_masks() {
    let code = [
        (0x0000_0000_0f0c_73a1, 0x000e_3000_000e_8000), // MATCH.ANY R12, R15.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[15] = [7, 2, 7, 2][index];
        }
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[12], [0b0101, 0b1010, 0b0101, 0b1010][index]);
    }

    // @P0 MATCH.ANY.U64 R12, R12 with aliased low word. The low
    // words alone match every lane, but lane 3 does not participate.
    let wide = [(0x0000_0000_0c0c_03a1, 0x0008_6400_000e_8200), EXIT];
    let grid = execute(&wide, 5, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[12] = 99;
            lane.registers[13] = [2, 3, 2, 2, 3][index];
            lane.predicates[0] = index != 3;
        }
    });
    for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[12], [5, 18, 5, 99, 18][i]);
    }
    assert!(Instruction::decode(0x0000_0000_0d0e_73a1, 0x000e_8200).is_err());
}

#[test]
fn match_all_compares_only_participating_lanes_before_writing_mask_and_predicate() {
    // @P0 MATCH.ALL P6, R13, R13. Also exercise the predicate-only form.
    for (last, expected) in [(7, 0b1011), (9, 0)] {
        for dst in [13, 255] {
            let op = (0x0000_0000_0d00_03a1 | (dst << 16), 0x000c_0000);
            let grid = execute(&[op, EXIT], 4, |grid| {
                for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                    lane.registers[13] = [7, 7, 42, last][i];
                    lane.predicates[0] = i != 2;
                    lane.predicates[6] = expected == 0;
                }
            });
            for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let original = [7, 7, 42, last][i];
                assert_eq!(
                    lane.registers[13],
                    if i == 2 || dst == 255 {
                        original
                    } else {
                        expected
                    }
                );
                assert_eq!(lane.predicates[6], (i != 2) == (expected != 0));
            }
        }
    }
}

#[test]
fn bit_compression_uses_complemented_search_and_clamped_left_funnel() {
    let code = [
        (0x8000_0006_0008_7300, 0x000e_0400), // FLO.U32.SH R8, ~R6
        (0x8000_0006_0009_7300, 0x000e_0000), // FLO.U32 R9, ~R6
        (0x0000_0008_0502_7219, 0x0001_0602), // SHF.L.U32.HI R2, R5, R8, R2
        EXIT,
    ];
    for (source, count, bit, result) in [
        (0, 0, 31, 0x0123_4567),
        (0xc000_0000, 2, 29, 0x048d_159e),
        (u32::MAX, u32::MAX, u32::MAX, 0x89ab_cdef),
    ] {
        let grid = execute(&code, 1, |grid| {
            let r = &mut grid.ctas[0].lanes[0].registers;
            r[6] = source;
            r[2] = 0x0123_4567;
            r[5] = 0x89ab_cdef;
        });
        let r = &grid.ctas[0].lanes[0].registers;
        assert_eq!((r[8], r[9], r[2]), (count, bit, result));
    }
}

#[test]
fn cccl_block_radix_sort_shuffle_up_respects_two_lane_segments() {
    let code = [
        (0x043e_0000_1e0d_7f89, 0x000e_a200_0000_0000), // SHFL.UP P0, R13, R30, 1, 0x1e00.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[30] = [10, 20, 30, 40][index];
        }
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[13], [10, 10, 30, 30][index]);
        assert_eq!(lane.predicates[0], index % 2 == 1);
    }
}

#[test]
fn cccl_warp_shuffle_uses_each_lanes_delta_and_immediate_segment_bound() {
    let code = [
        (0x0810_0f11_0200_7589, 0x0000_0000), // SHFL.DOWN P0, R0, R2, R17, 0x100f
        (0x0410_0011_0201_7589, 0x0002_0000), // SHFL.UP P1, R1, R2, R17, 0x1000
        (0x0c10_1f11_0203_7589, 0x0004_0000), // SHFL.BFLY P2, R3, R2, R17, 0x101f
        (0x0010_0f11_0204_7589, 0x0006_0000), // SHFL.IDX P3, R4, R2, R17, 0x100f
        EXIT,
    ];
    let grid = execute(&code, 32, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[2] = index as u32 + 1;
            lane.registers[17] = match index {
                0 | 16 => 16,
                1 => 33,
                _ => 1,
            };
        }
    });
    // SM120 butterfly reads can reach an earlier segment within the upper bound.
    for (index, values, valid) in [
        (0, [1, 1, 1, 1], [false, false, false, true]),
        (1, [3, 1, 1, 2], [true, true, true, true]),
        (15, [16, 15, 15, 2], [false, true, true, true]),
        (16, [17, 17, 1, 17], [false, false, true, true]),
        (17, [19, 17, 17, 18], [true, true, true, true]),
        (31, [32, 31, 31, 18], [false, true, true, true]),
    ] {
        let lane = &grid.ctas[0].lanes[index];
        assert_eq!([0, 1, 3, 4].map(|r| lane.registers[r]), values);
        assert_eq!(lane.predicates[..4], valid);
    }
}

#[test]
fn released_warp_reduce_butterfly_exchanges_neighboring_lanes() {
    // SHFL.BFLY PT, R14, R2, 1, 0x1f.
    let code = [
        (0x0c20_1f00_020e_7f89, 0x000e_a200_000e_0000),
        (0x0c00_000c_0d0f_7389, 0x000c_000b), // SHFL.BFLY P6, R15, R13, R12, R11
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[2] = [10, 20, 30, 40][index];
            lane.registers[13] = lane.registers[2];
            lane.registers[12] = 2;
            lane.registers[11] = 2;
        }
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[14], [20, 10, 40, 30][index]);
        assert_eq!(lane.registers[15], [30, 20, 10, 20][index]);
        assert_eq!(lane.predicates[6], index != 1);
    }
}

#[test]
fn saturating_narrow_extends_the_clipped_value_and_honors_the_guard() {
    // @P0 I2I.{S8,U8,S16,U16}.S32.SAT R2, R2
    for (mode, input, expected) in [
        (0x1000, -129i32, -128i32),
        (0x1000, -127, -127),
        (0x1000, 126, 126),
        (0x1000, 128, 127),
        (0x0000, -1, 0),
        (0x0000, 256, 255),
        (0x3000, i32::MIN, -32768),
        (0x3000, 32768, 32767),
        (0x2000, -32768, 0),
        (0x2000, 65536, 65535),
    ] {
        let grid = execute(&[(0x0000_0002_0002_0238, mode), EXIT], 2, |grid| {
            for lane in &mut grid.ctas[0].lanes {
                lane.registers[2] = input as u32;
            }
            grid.ctas[0].lanes[0].predicates[0] = true;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[2], expected as u32);
        assert_eq!(grid.ctas[0].lanes[1].registers[2], input as u32);
    }
    assert!(Instruction::decode(0x0000_0100_0002_7238, 0x1000).is_err());
}

#[test]
fn signed_saturating_add_does_not_wrap_a_negated_minimum() {
    let code = [
        (0x0000_0001_0002_7236, 0x0001_0400), // R0 + R1
        (0x8000_0001_0003_7236, 0x0001_0400), // R0 - R1
        (0x0000_0001_0000_7236, 0x0001_0500), // -R0 + R1
        EXIT,
    ];
    for (a, b, sum, difference, reversed) in [
        (i32::MIN, i32::MIN, i32::MIN, 0, 0),
        (0, i32::MIN, i32::MIN, i32::MAX, i32::MIN),
        (i32::MIN, -1, i32::MIN, i32::MIN + 1, i32::MAX),
        (i32::MAX, 1, i32::MAX, i32::MAX - 1, 1 - i32::MAX),
    ] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].registers[..2].copy_from_slice(&[a as u32, b as u32]);
        });
        let r = &grid.ctas[0].lanes[0].registers;
        assert_eq!(
            [r[2] as i32, r[3] as i32, r[0] as i32],
            [sum, difference, reversed]
        );
    }
}

#[test]
fn simd_arithmetic_keeps_fields_independent_and_selects_before_relu() {
    let code = [
        (0x0000_0001_0002_7236, 0x200),       // VIADD.16x2
        (0x8000_0001_0003_7236, 0x200),       // VIADD.16x2 with negated R1
        (0x8000_0001_0004_7236, 0xa00),       // VIADD.S8x4 with negated R1
        (0x0000_0001_0005_7248, 0x007e_0500), // VIMNMX.S8x4 with P0
        (0x807f_0101_0006_7848, 0x047e_0400), // VIMNMX.U8x4 with !P0
        (0x0000_0001_0007_7248, 0x007e_1300), // VIMNMX.S16x2.RELU
        (0x0000_0001_0008_7248, 0x007e_1100), // VIMNMX.S32.RELU
        (0xffff_fffe_0000_7836, 0x200),       // immediate, in place
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        for lane in &mut grid.ctas[0].lanes {
            lane.registers[..2].copy_from_slice(&[0x7f80_ff00, 0x807f_0101]);
        }
        grid.ctas[0].lanes[0].predicates[0] = true;
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(
            &lane.registers[2..5],
            &[0xffff_0001, 0xff01_fdff, 0xff01_feff]
        );
        assert_eq!(lane.registers[0], 0x7f7f_fefe);
    }
    assert_eq!(
        &grid.ctas[0].lanes[0].registers[5..9],
        &[0x8080_ff00, 0x8080_ff01, 0, 0]
    );
    assert_eq!(
        &grid.ctas[0].lanes[1].registers[5..9],
        &[0x7f7f_0101, 0x7f7f_0100, 0x7f80_0101, 0x7f80_ff00]
    );
    assert!(Instruction::decode(0x0000_0001_0002_7248, 0x03fe_0600).is_err());
}

#[test]
fn signed_uniform_minmax_observes_the_uniform_selector_and_literal_sign() {
    let code = [
        (0x0000_0006_2627_784a, 0x000f_e200_0bfe_0100), // UVIMNMX.S32 UR39, UR38, 6, UPT.
        (0x0000_0400_0609_784a, 0x000f_e400_0bfe_0100), // UVIMNMX.S32 UR9, UR6, 0x400, UPT.
        EXIT,
    ];
    for (left, second, expected_first, expected_second) in
        [(-3i32, 0x500i32, -3i32, 0x400i32), (9, -1, 6, -1)]
    {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[38] = left as u32;
            lane.uniform[6] = second as u32;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[39], expected_first as u32);
        assert_eq!(lane.uniform[9], expected_second as u32);
    }
    // UVIMNMX.S32 UR4, UR4, -126, UP0, with P0 set oppositely.
    for (left, minimum, expected) in [(7i32, true, -126i32), (-127, false, -126), (7, false, 7)] {
        let grid = execute(&[(0xffff_ff82_0404_784a, 0x087e_0100), EXIT], 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = left as u32;
            lane.uniform_predicates[0] = minimum;
            lane.predicates[0] = !minimum;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected as u32);
    }
    for (minimum, expected) in [(true, 0), (false, 7)] {
        let grid = execute(&[(0x0000_0005_0404_724a, 0x087e_1100), EXIT], 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = (-5i32) as u32;
            lane.uniform[5] = 7;
            lane.uniform_predicates[0] = minimum;
            lane.predicates[0] = !minimum;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected);
    }
}

#[test]
fn cccl_reduce_mixed_uniform_adds_use_released_carry_forms() {
    let code = [
        (0x0000_0004_0707_7c10, 0x007f_ca00_0bfe_e4ff), // IADD3.X R7, PT, PT, R7, UR4, RZ, PT, PT.
        (0x0000_0005_0004_7c35, 0x001f_c800_0b8e_0400), // IADD.X R4, R0, UR5, PT.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[7] = 5;
        lane.uniform[4] = 7;
        lane.registers[0] = u32::MAX;
        lane.uniform[5] = 1;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.registers[7], 14);
    assert_eq!(lane.registers[4], 1);
}

#[test]
fn cccl_pstl_barrier_or_reduces_predicates_across_warps() {
    for (target, mode) in [(0, 0x4000), (1, 0x2_4000)] {
        let code = [
            (0x0000_0000_0000_7b1d, 0x000f_ec00_0001_4800), // BAR.RED.OR 0, P0.
            (0x0000_0000_00ff_731c, 0x000e_2200_0000_0000 | mode), // B2R.RESULT RZ, P0/P1.
            EXIT,
        ];
        for contributing in [None, Some(35usize)] {
            let grid = execute(&code, 64, |grid| {
                for lane in &mut grid.ctas[0].lanes {
                    lane.predicates[1] = !contributing.is_some();
                }
                if let Some(index) = contributing {
                    grid.ctas[0].lanes[index].predicates[0] = true;
                }
            });
            for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
                assert_eq!(lane.predicates[target], contributing.is_some());
                if target == 1 {
                    assert_eq!(lane.predicates[0], Some(index) == contributing);
                }
            }
        }
    }
}

#[test]
fn cccl_pstl_barrier_or_reuse_clears_previous_result() {
    let code = [
        (0x0000_0000_0000_7b1d, 0x000f_ec00_0001_4800), // BAR.RED.OR 0, P0.
        (0x0000_0000_00ff_731c, 0x000e_2200_0000_4000), // B2R.RESULT RZ, P0.
        (0xffff_fffb_0400_780c, 0x000f_e400_03f1_5070), // ISETP.NE.U64 P0, R4, -5, PT.
        (0x0000_0000_0000_7b1d, 0x000f_ec00_0001_4800),
        (0x0000_0000_00ff_731c, 0x000e_2200_0000_4000),
        EXIT,
    ];
    let grid = execute(&code, 64, |grid| {
        for lane in &mut grid.ctas[0].lanes {
            set_pair(&mut lane.registers, 4, (-5i64) as u64).unwrap();
        }
        grid.ctas[0].lanes[35].predicates[0] = true;
    });
    for lane in &grid.ctas[0].lanes {
        assert!(!lane.predicates[0]);
    }
}

#[test]
fn cccl_cub_wide_multiply_add_reports_carry() {
    let code = [
        (0x0410_4104_0304_7825, 0x000f_c800_0780_0004), // IMAD.WIDE.U32 R4, P0, R3, immediate, R4.
        EXIT,
    ];
    for (addend, expected_carry) in [(0u64, false), (u64::MAX, true)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[3] = 3;
            set_pair(&mut lane.registers, 4, addend).unwrap();
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(
            pair(&lane.registers, 4).unwrap(),
            (3u64 * 0x0410_4104).wrapping_add(addend)
        );
        assert_eq!(lane.predicates[0], expected_carry);
    }
}

#[test]
fn cccl_cub_wide_multiply_add_consumes_carry() {
    let code = [
        (0x0410_4104_0906_7825, 0x000f_e200_000e_0406), // IMAD.WIDE.U32.X R6, R9, immediate, R6, P0.
        EXIT,
    ];
    for carry in [false, true] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[9] = 3;
            set_pair(&mut lane.registers, 6, 5).unwrap();
            lane.predicates[0] = carry;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(
            pair(&lane.registers, 6).unwrap(),
            3u64 * 0x0410_4104 + 5 + u64::from(carry)
        );
    }
}

#[test]
fn cccl_mdspan_selects_uniform_or_all_ones() {
    let code = [
        (0xffff_ffff_0404_7887, 0x000f_e200_0800_0000), // USEL UR4, UR4, -1, UP0.
        EXIT,
    ];
    for (condition, expected) in [(true, 17), (false, u32::MAX)] {
        let grid = execute(&code, 2, |grid| {
            for lane in &mut grid.ctas[0].lanes {
                lane.uniform[4] = 17;
                lane.uniform_predicates[0] = condition;
            }
        });
        for lane in &grid.ctas[0].lanes {
            assert_eq!(lane.uniform[4], expected);
        }
    }
}

#[test]
fn cccl_barrier_sleep_encodings_read_the_delay_in_nanoseconds() {
    use super::super::instruction::Instruction;
    for (low, high, expected) in [
        (0x0000_0002_0000_735d, 0x000f_ea00_0380_0000, 91),
        (0x000f_4240_0000_795d, 0x000f_ea00_0380_0000, 1_000_000),
        // The libcu++ phase-check loop uses predicated NANOSLEEP.SYNCS.
        (0x0000_0001_0000_895d, 0x004f_ea00_0390_0000, 1),
        (0xffff_ffff_0000_995d, 0x001f_ea00_0390_0000, u32::MAX),
    ] {
        let decoded = Instruction::decode(low, high).unwrap();
        let Instruction::NanoSleep(delay) = decoded.instruction else {
            panic!("expected NANOSLEEP");
        };
        assert_eq!(delay.value(&[0, 0, 91]), expected);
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
        // CS2UR UR6, SR_CLOCKLO from released CUB examples.
        (0x0000_0000_0006_78cb, 0x000f_e200_0001_5000),
        // CS2R R6, SR_CLOCKLO from the same examples.
        (0x0000_0000_0006_7805, 0x000f_e200_0001_5000),
        (0x0000_0000_0008_78cb, 0x0000_5000), // CS2UR.32 UR8, SR_CLOCKLO
        (0x0000_0000_0008_7805, 0x0000_5000), // CS2R.32 R8, SR_CLOCKLO
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[0] = 0x8002_0003;
        lane.registers[1] = 0x8002_0003;
        lane.uniform[4] = 4;
        lane.uniform[38..40].fill(u32::MAX);
        lane.uniform[6..10].fill(u32::MAX);
        lane.registers[6..10].fill(u32::MAX);
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.registers[0], 0x0009_0009);
    assert_eq!(lane.registers[1], 0x8002_0009);
    assert_eq!(lane.registers[2], 0x0020_0090);
    assert_ne!(lane.uniform[39], u32::MAX);
    let peer = &grid.ctas[0].lanes[1];
    assert_eq!(lane.uniform[38..40], peer.uniform[38..40]);
    assert_eq!(lane.uniform[6..9], peer.uniform[6..9]);
    for bank in [lane.uniform.as_slice(), lane.registers.as_slice()] {
        assert_ne!(bank[7], u32::MAX);
        assert_eq!(bank[9], u32::MAX);
    }
}

#[test]
fn cccl_sort_and_thread_reduce_use_lane_packed_minimum() {
    let code = [
        // Released VIMNMX.U16x2 R3, R36, R14, PT.
        (0x0000_000e_2403_7248, 0x018f_e200_03fe_0200),
        // Released VIMNMX.S16x2 R0, R0, R4, PT.
        (0x0000_0004_0000_7248, 0x004f_c400_03fe_0300),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[36] = 0xffff_0002;
        lane.registers[14] = 0x0001_0003;
        lane.registers[0] = 0x8001_0003;
        lane.registers[4] = 0x7fff_ffff;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[3], 0x0001_0002);
    assert_eq!(grid.ctas[0].lanes[0].registers[0], 0x8001_ffff);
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
fn cccl_warp_scan_partial_selects_uniform_immediate() {
    // USEL UR4, UR4, 0x8, UP0 from the released CTest.
    let code = [(0x0000_0008_0404_7887, 0x000f_e400_0800_0000), EXIT];
    for (predicate, expected) in [(false, 8), (true, 23)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = 23;
            lane.uniform_predicates[0] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected);
    }
}

#[test]
fn cccl_radix_sort_compares_signed_uniform_registers() {
    // UISETP.GT.AND UP0, UPT, UR5, UR4, UPT from the released SM120 radix sort.
    let code = [(0x0000_0004_0500_728c, 0x002f_d200_0bf0_4270), EXIT];
    for (left, right, expected) in [
        (-1i32, -2i32, true),
        (-2, -1, false),
        (0, 0, false),
        (3, 2, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[5] = left as u32;
            lane.uniform[4] = right as u32;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
}

#[test]
fn cccl_radix_sort_moves_register_bits_to_lane_predicates() {
    // R2P PR, R36/R67, 0x7f from the released SM120 radix sort.
    for (instruction, source) in [
        ((0x0000_007f_2400_7804, 0x000f_ca00_0000_0000), 36),
        ((0x0000_007f_4300_7804, 0x000f_da00_0000_0000), 67),
    ] {
        let code = [instruction, EXIT];
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[source] = 0b101_0101;
            lane.predicates[..7].fill(true);
        });
        let predicates = &grid.ctas[0].lanes[0].predicates;
        for (index, &predicate) in predicates[..7].iter().enumerate() {
            assert_eq!(predicate, index.is_multiple_of(2));
        }
        assert!(predicates[7]);
    }
}

#[test]
fn cccl_radix_sort_reads_lane_mask_including_the_current_lane() {
    // S2R R32, SR_LEMASK from the released SM120 radix sort.
    let code = [(0x0000_0000_0020_7919, 0x000e_a400_0000_3a00), EXIT];
    let grid = execute(&code, 32, |_| {});
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[32], ((1u64 << (index + 1)) - 1) as u32);
    }
}

#[test]
fn cccl_warp_segmented_reduce_reads_lanes_above_current_lane() {
    // S2R R15, SR_GTMASK from the released warp segmented-reduce CTest.
    let code = [(0x0000_0000_000f_7919, 0x000e_2200_0000_3b00), EXIT];
    let grid = execute(&code, 32, |_| {});
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(
            lane.registers[15],
            u32::MAX.checked_shl(index as u32 + 1).unwrap_or(0)
        );
    }
}

#[test]
fn cccl_mdspan_uniform_equality_ands_an_inverted_predicate() {
    // UISETP.EQ.U32.AND UP1, UPT, UR4, 0x1, !UP0 from the released SM120 case.
    let code = [(0x0000_0001_0400_788c, 0x002f_c800_0c72_2070), EXIT];
    for (value, input, expected) in [
        (0, false, false),
        (1, false, true),
        (1, true, false),
        (2, false, false),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = value;
            lane.uniform_predicates[0] = input;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[1], expected);
    }
}

#[test]
fn cccl_mdspan_uniform_mask_sets_a_predicate_without_writing_urz() {
    // ULOP3.LUT UP0, URZ, UR6, 0xf, URZ, 0xc0, !UPT from the released SM120 case.
    let code = [
        (0x0000_000f_06ff_7892, 0x010f_e200_0f80_c0ff),
        (0x0000_0000_0000_782e, 0x000f_e200_0000_0000), // ACQBULK.
        EXIT,
    ];
    for (value, expected) in [(0, false), (0x10, false), (1, true), (0x1f, true)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[6] = value;
            grid.ctas[0].lanes[0].uniform[63] = 123;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[0], expected);
        assert_eq!(lane.uniform[63], 123);
        assert_eq!(lane.uniform[UNIFORM_ZERO_REGISTER], 0);
    }
}

#[test]
fn cccl_mdspan_uniform_unsigned_maximum_clamps_to_one() {
    // UVIMNMX.U32 UR4, UR6, 0x1, !UPT from the released SM120 case.
    let code = [(0x0000_0001_0604_784a, 0x001f_e400_0ffe_0000), EXIT];
    for (value, expected) in [(0, 1), (1, 1), (2, 2), (u32::MAX, u32::MAX)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[6] = value;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4], expected);
        assert_eq!(lane.uniform[6], value);
    }
}

#[test]
fn cccl_mdspan_multiply_high_reads_the_uniform_factor() {
    // IMAD.HI.U32 R0, R0, UR5, RZ from the released SM120 case.
    let code = [(0x0000_0005_0000_7c27, 0x000f_c800_0f8e_00ff), EXIT];
    for (left, factor, expected) in [
        (0x8000_0000, 2, 1),
        (u32::MAX, u32::MAX, 0xffff_fffe),
        (0x1234_5678, 0, 0),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[0] = left;
            lane.uniform[5] = factor;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[0], expected);
    }
}

#[test]
fn cccl_mdspan_uniform_address_add_uses_an_immediate_base() {
    for (mode, shift) in [
        (0x020f_e200_0f8e_40ff, 8),
        (0x020f_e200_0f8e_48ff, 9),
        (0x020f_e200_0f8e_50ff, 10),
    ] {
        // ULEA UR7, UR10, 0x10, shift from the released SM120 case.
        let code = [(0x0000_0010_0a07_7891, mode), EXIT];
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[10] = 3;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[7], (3 << shift) + 0x10);
    }

    // ULEA UR4, UP0, UR6, 0x1ff, 8 from the CUB scan environment.
    let code = [
        (0x0000_01ff_0604_7891, 0x000f_c800_0f80_40ff),
        // ULEA.HI.X UR5, UR6, URZ, UR7, 8, UP0 consumes that carry.
        (0x0000_00ff_0605_7291, 0x000f_cc00_080f_4407),
        EXIT,
    ];
    for (input, expected, carry) in [(0x00ff_ffff, 0xff, true), (0x0100_0000, 0x1ff, false)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[6] = input;
            lane.uniform[7] = 3;
            lane.uniform_predicates[0] = !carry;
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4], expected);
        assert_eq!(lane.uniform[5], 0x301);
        assert_eq!(lane.uniform_predicates[0], carry);
    }
}

#[test]
fn thrust_merge_by_key_uniform_address_high_reads_zero_register() {
    // The released SM120 merge_by_key case reaches ULEA.HI with encoded URZ.
    let code = [(0x0000_0003_0201_7291, 0x000f_e200_080f_04ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[2] = 0x1234_5678;
        lane.uniform[3] = 42;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[1], 42);
}

#[test]
fn cccl_uniform_address_high_adds_immediate_after_shift() {
    // ULEA.HI UR4, UR4, 0x1, URZ, 0x13 from the released SM120 CTest.
    let code = [(0x0000_0001_0404_7891, 0x000f_e200_0f8f_98ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[4] = 0x1000_0000;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[4], 0x8001);

    // CUB top-k uses the same form to calculate the number of 1024-item tiles.
    let code = [(0x0000_0001_0505_7891, 0x000f_c800_0f8f_b0ff), EXIT];
    for (items_minus_one, expected_tiles) in [(9, 1), (1023, 1), (1024, 2)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[5] = items_minus_one;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[5], expected_tiles);
    }
}

#[test]
fn cccl_radix_sort_uniform_address_high_omits_carry_input() {
    // ULEA.HI UR5, UR5, UR4, URZ, 0x3 from the released SM120 radix sort.
    let code = [(0x0000_0004_0505_7291, 0x000f_e200_0f8f_18ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[5] = 0x4000_0000;
        lane.uniform[4] = 10;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[5], 12);

    let discard = (0x0000_0008_0aff_7291, 0x0f83_f8ff);
    for (base, carry) in [(u32::MAX, true), (1, false)] {
        let grid = execute(&[discard, EXIT], 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[10] = 2;
            lane.uniform[8] = base;
            lane.uniform_predicates[1] = !carry;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[1], carry);
    }
}

#[test]
fn cccl_device_copy_uniform_integer_minimum_reads_register_operands() {
    // UVIMNMX.U32 UR38, UR4, UR39, UPT from the released SM120 CTest.
    let code = [(0x0000_0027_0426_724a, 0x000f_e200_0bfe_0000), EXIT];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.uniform[4] = 7;
        lane.uniform[39] = 3;
    });
    assert_eq!(grid.ctas[0].lanes[0].uniform[38], 3);
}

#[test]
fn thrust_merge_by_key_wide_uniform_compare_ors_inverted_predicate() {
    // UISETP.NE.U64.OR UP0, UPT, UR4, URZ, !UP0 from the released CTest.
    let code = [(0x0000_00ff_0400_728c, 0x002f_d200_0c71_5470), EXIT];
    for (value, input, expected) in [
        (0u64, true, false),
        (0, false, true),
        (0x1_0000_0000, true, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = value as u32;
            lane.uniform[5] = (value >> 32) as u32;
            lane.uniform_predicates[0] = input;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
}

#[test]
fn thrust_merge_by_key_adds_with_negated_uniform_and_lane_sources() {
    // IADD3 R45, PT, PT, R40, -UR46, -R45 from the released R580 CTest.
    let code = [(0x8000_002e_282d_7c10, 0x000f_e200_0fff_e82d), EXIT];
    for (left, uniform, third) in [(100u32, 30u32, 20u32), (0, 1, 2)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[40] = left;
            lane.uniform[46] = uniform;
            lane.registers[45] = third;
        });
        assert_eq!(
            grid.ctas[0].lanes[0].registers[45],
            left.wrapping_sub(uniform).wrapping_sub(third)
        );
    }
}

#[test]
fn thrust_merge_by_key_uniform_add_reads_urz_under_inverted_guard() {
    // @!UP0 UIADD3 UR5, UPT, UPT, UR4, URZ, URZ from the released R620 CTest.
    let code = [(0x0000_00ff_0405_8290, 0x000f_c800_0fff_e0ff), EXIT];
    for (predicate, expected) in [(false, 42u32), (true, 7)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = 42;
            lane.uniform[5] = 7;
            lane.uniform_predicates[0] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[5], expected);
    }
}

#[test]
fn cccl_mdspan_address_high_adds_the_immediate_after_shifting() {
    // LEA.HI R4, R5, 0x1, RZ, 0x19 from the released SM120 case.
    let code = [(0x0000_0001_0504_7811, 0x040f_e200_078f_c8ff), EXIT];
    for (input, expected) in [(0, 1), (0x80, 2), (0x100, 3), (u32::MAX, 0x0200_0000)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].registers[5] = input;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[4], expected);
    }
}

#[test]
fn cccl_mdspan_unsigned_minimum_reads_a_uniform_register() {
    // VIMNMX.U32 R10, R10, UR4, PT from the released SM120 case.
    let code = [(0x0000_0004_0a0a_7c48, 0x000f_ca00_0bfe_0000), EXIT];
    for (left, right, expected) in [(2, 4, 2), (7, 4, 4), (u32::MAX, 1, 1)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[10] = left;
            lane.uniform[4] = right;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[10], expected);
    }
}

#[test]
fn cccl_warp_minmax_selects_each_uniform_halfword() {
    // Released warp merge sort and scan use VIMNMX.U16x2 with a uniform source.
    for (low, high, left, right, expected) in [
        (
            0x0000_0004_060c_7c48,
            0x001f_ca00_0ffe_0200,
            0x0003_0002,
            0x0001_0004,
            0x0003_0004,
        ),
        (
            0x0000_0006_0000_7c48,
            0x001f_e200_0bfe_0200,
            0x0003_0002,
            0x0001_0004,
            0x0001_0002,
        ),
    ] {
        let code = [(low, high), EXIT];
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].registers[if low == 0x0000_0004_060c_7c48 { 6 } else { 0 }] =
                left;
            grid.ctas[0].lanes[0].uniform[if low == 0x0000_0004_060c_7c48 { 4 } else { 6 }] = right;
        });
        assert_eq!(
            grid.ctas[0].lanes[0].registers[if low == 0x0000_0004_060c_7c48 { 12 } else { 0 }],
            expected
        );
    }
}

#[test]
fn cccl_warp_reduce_shifts_with_zero_high_word() {
    // SHF.R.U32 R7, R16, R5, RZ from the released warp reduce CTest.
    let code = [(0x0000_0005_1007_7219, 0x080f_e400_0000_16ff), EXIT];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].registers[16] = 0x8000_0001;
        grid.ctas[0].lanes[0].registers[5] = 4;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[7], 0x0800_0000);
}

#[test]
fn cccl_warp_reduce_xors_participating_lanes() {
    // REDUX.XOR UR6, R4 from the released warp reduce CTest.
    let code = [(0x0000_0000_0406_73c4, 0x000e_2200_0000_8000), EXIT];
    let grid = execute(&code, 32, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[4] = 1u32 << index;
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[6], u32::MAX);
    }
}

#[test]
fn cccl_warp_scan_partial_selects_uniform_unsigned_minimum() {
    // UVIMNMX.U32 UR4, UR5, 9, UPT from the released CTest.
    let code = [(0x0000_0009_0504_784a, 0x000f_c800_0bfe_0000), EXIT];
    for (left, expected) in [(4, 4), (12, 9)] {
        let grid = execute(&code, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[5] = left;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], expected);
    }
}

#[test]
fn warp_writes_discard_zero_register_words() {
    let code = [
        (0x0000_0042_00ff_7802, 0x0000_0f00), // MOV RZ, 0x42.
        (0x0000_00ff_0012_7202, 0x0000_0f00), // MOV R18, RZ.
        (0x4200_0000_55fe_7402, 0),           // MOV.64 R254, 0x4200000055.
        (0x0000_00ff_0013_7202, 0x0000_0f00), // MOV R19, RZ.
        (0x0000_0000_00ff_7919, 0x0000_2100), // S2R RZ, SR_TID.X.
        (0x0000_00ff_0014_7202, 0x0000_0f00), // MOV R20, RZ.
        EXIT,
    ];
    let grid = execute(&code, 33, |_| {});
    for lane in &grid.ctas[0].lanes {
        assert_eq!(&lane.registers[18..21], &[0; 3]);
        assert_eq!(lane.registers[254], 0x55);
    }
}

#[test]
fn cccl_uniform_byte_extracts_and_moves_preserve_lane_values() {
    let code = [
        // UPRMT from mdspan and the four byte extracts in segmented Min.
        (0x0000_5410_0608_7896, 0x0800_00ff),
        (0x0000_7770_0607_7896, 0x0800_00ff),
        (0x0000_7771_060a_7896, 0x0800_00ff),
        (0x0000_7772_060b_7896, 0x0800_00ff),
        (0x0000_7773_0606_7896, 0x0800_00ff),
        // The same selectors must retain a nonzero high source.
        (0x0000_7770_0609_7896, 0x0800_0004),
        (0x0000_0007_0011_7c02, 0x0800_0f00), // MOV R17, UR7.
        (0x0000_000a_0018_7c02, 0x0801_0f00), // MOV.64 R24, UR10.
        (0x0000_000a_00fe_7c02, 0x0801_0f00), // MOV.64 R254, UR10. The upper word targets RZ.
        (0x0000_00ff_0012_7202, 0x0000_0f00), // MOV R18, RZ.
        (0x0000_0011_0010_0202, 0x0000_0f00), // @P0 MOV R16, R17.
        EXIT,
    ];
    let grid = execute(&code, 33, |grid| {
        for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.uniform[4] = 0x9a00_0000;
            lane.uniform[6] = 0xf1c2_b380 + i as u32;
            lane.predicates[0] = i % 2 == 0;
        }
    });
    for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
        let low = 0x80 + i as u32;
        assert_eq!(lane.uniform[8], 0xb300 + low);
        assert_eq!(lane.uniform[6], 0xf1);
        assert_eq!(lane.uniform[9], 0x9a9a_9af1);
        assert_eq!(lane.registers[17], low);
        assert_eq!(&lane.registers[24..26], &[0xb3, 0xc2]);
        assert_eq!(lane.registers[254], 0xb3);
        assert_eq!(lane.registers[18], 0);
        assert_eq!(lane.registers[16], if i % 2 == 0 { low } else { 0 });
    }
}

#[test]
fn cccl_mdspan_bulk_copy_moves_global_bytes_into_cta_shared_memory() {
    // UBLKCP.S.G [UR8], [UR4], UR6 from the released SM120 case.
    let instruction = (0x0000_0008_0400_73ba, 0x0085_ea00_0800_0206);
    let code = [instruction, EXIT];
    let mut expected = [0; 32];
    expected[..8].copy_from_slice(&instruction.0.to_le_bytes());
    expected[8..16].copy_from_slice(&instruction.1.to_le_bytes());
    expected[16..24].copy_from_slice(&EXIT.0.to_le_bytes());
    expected[24..].copy_from_slice(&EXIT.1.to_le_bytes());
    for (units, destination, size) in [(1, 16, 16), (2, 0, 32)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = 0x3000;
            lane.uniform[6] = units;
            lane.uniform[8] = destination;
        });
        assert_eq!(
            &grid.ctas[0].shared[destination as usize..destination as usize + size],
            &expected[..size]
        );
    }
}

#[test]
fn cccl_mdspan_256_bit_global_transfer_round_trips_eight_words() {
    let expected: [u32; 8] = std::array::from_fn(|index| 0x1234_0000 + index as u32);
    // STG.E.ENL2.256 desc[UR36][R2.64], R4, R8.
    // LDG.E.ENL2.256 R12, R8, desc[UR4][R2.64], and the official mdspan
    // copy's LDG.E.ENL2.256 R8, R4, desc[UR36][R42.64+0x20].
    for (load_low, load_high, destination) in [
        (0xfe00_0004_0208_797e, 0x004e_a200_0812_190c, 8),
        (0xfe00_0124_2a04_797e, 0x000e_e800_0812_1908, 4),
    ] {
        let code = [
            (0xf800_0004_0208_797f, 0x0041_e200_0f12_1824),
            (load_low, load_high),
            EXIT,
        ];
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2] = 0x4000;
            lane.registers[42] = 0x3fe0;
            lane.registers[4..12].copy_from_slice(&expected);
        });
        assert_eq!(
            grid.ctas[0].lanes[0].registers[destination..destination + 8],
            expected
        );
    }

    // The same 256-bit load can name separate four-register destinations.
    // The gap between R12..R15 and R20..R23 must retain its prior values.
    let code = [
        (0xf800_0004_0208_797f, 0x0041_e200_0f12_1824),
        (0xfe00_0024_2a0c_797e, 0x000f_2800_0812_1914),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[2] = 0x4000;
        lane.registers[42] = 0x4000;
        lane.registers[4..12].copy_from_slice(&expected);
        lane.registers[16..20].fill(0xaabb_ccdd);
    });
    let registers = &grid.ctas[0].lanes[0].registers;
    assert_eq!(registers[12..16], expected[..4]);
    assert_eq!(registers[16..20], [0xaabb_ccdd; 4]);
    assert_eq!(registers[20..24], expected[4..]);

    // The same official mdspan executable emits ENL2 stores at signed
    // displacements, including -0x2020. Read back from the effective address.
    let code = [
        (0xfffe_ff10_1a14_797f, 0x0001_e200_0f12_1804),
        (0xfe00_0004_2808_797e, 0x004e_a200_0812_190c),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[26] = 0x6020;
        lane.registers[40] = 0x4000;
        lane.registers[16..24].copy_from_slice(&expected);
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[8..16], expected);
}

#[test]
fn cccl_pstl_256_bit_store_uses_independent_register_halves() {
    // Released remove_copy_if: STG.E.ENL2.256 desc[UR4][R2.64], R4, R12.
    let code = [
        (0xf800_0004_020c_797f, 0x002f_e200_0f12_1804),
        (0xfe00_0004_0214_797e, 0x004e_a200_0812_1918),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[2] = 0x4000;
        for index in 0..4 {
            lane.registers[4 + index] = 0x1234_0000 + index as u32;
            lane.registers[12 + index] = 0x5678_0000 + index as u32;
        }
    });
    assert_eq!(
        grid.ctas[0].lanes[0].registers[20..28],
        [
            0x1234_0000,
            0x1234_0001,
            0x1234_0002,
            0x1234_0003,
            0x5678_0000,
            0x5678_0001,
            0x5678_0002,
            0x5678_0003,
        ]
    );
}

#[test]
fn cccl_mdspan_bulk_copy_arrival_completes_the_uniform_barrier() {
    // The released kernel uses SYNCS.EXCH.64, UBLKCP.S.G, then
    // SYNCS.ARRIVE.TRANS64 RZ, [UR4], R17 and a phase check.
    for (wait, vector_address, predicate) in [
        ((0x0000_0000_ff00_75a7, 0x000e_e400_0802_1104), false, 1),
        ((0x0000_0003_0000_75a7, 0x000e_e400_0802_11ff), true, 1),
        // libcu++ shared_memory_barrier checks P0 using [UR4] and R0 without TRYWAIT.
        ((0x0000_0000_ff00_75a7, 0x0000_6200_0800_1004), false, 0),
    ] {
        let mut code = vec![
            (0x0000_0004_06ff_75b2, 0x0044_e200_0800_0100),
            (0x0000_3000_0004_7882, 0x000f_e200_0000_0000),
            (0x0000_0000_0005_7882, 0x000f_e200_0000_0000),
            (0x0000_0001_0006_7882, 0x000f_e200_0000_0000),
            (0x0000_0008_0400_73ba, 0x0085_ea00_0800_0206),
            (0x0000_0010_0004_7882, 0x000f_e200_0000_0000),
            (0x0000_0011_ffff_79a7, 0x0005_e600_0800_0004),
        ];
        if vector_address {
            code.push((0x0000_0010_0000_7802, 0x000f_e200_0000_0f00));
        }
        code.extend([wait, EXIT]);
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            let initial = (1u64 << 20) - 1;
            let state = (initial << 43) | (initial << 1);
            lane.uniform[4] = state as u32;
            lane.uniform[5] = (state >> 32) as u32;
            lane.uniform[6] = 16;
            lane.uniform[8] = 0;
            lane.registers[17] = 16;
        });
        assert!(grid.ctas[0].lanes[0].predicates[predicate]);
        assert_ne!(&grid.ctas[0].shared[..16], &[0; 16]);
    }
}

#[test]
fn thrust_merge_by_key_bulk_copies_accumulate_before_barrier_arrival() {
    // The released kernel issues two 16-byte UBLKCPs and a zero-byte copy
    // before a SYNCS.ARRIVE that expects 32 completed bytes.
    let code = [
        (0x0000_0004_06ff_75b2, 0x0044_e200_0800_0100),
        (0x0000_000a_0800_73ba, 0x0085_ea00_0800_020c),
        (0x0000_000a_0800_73ba, 0x0085_ea00_0800_020d),
        (0x0000_000a_0800_73ba, 0x0085_ea00_0800_020e),
        (0x0000_0011_00ff_79a7, 0x0005_e600_0800_00ff),
        (0x0000_0003_0000_75a7, 0x000e_e400_0802_11ff),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        lane.uniform[4] = state as u32;
        lane.uniform[5] = (state >> 32) as u32;
        lane.uniform[6] = 16;
        lane.uniform[8] = 0x3000;
        lane.uniform[10] = 0;
        lane.uniform[12] = 1;
        lane.uniform[13] = 1;
        lane.uniform[14] = 0;
        lane.registers[0] = 16;
        lane.registers[3] = 0;
        lane.registers[17] = 32;
    });
    assert!(grid.ctas[0].lanes[0].predicates[1]);
    assert!(grid.ctas[0].tensor_barriers.contains_key(&16));
}

#[test]
fn cccl_cub_shared_store_initializes_tensor_barrier_before_wait() {
    // The released CUB kernel stores this encoded 32-arrival state with STS.64,
    // then waits on the same shared-memory address with SYNCS.PHASECHK.
    let code = [
        (0x0000_0002_0500_7988, 0x0023_e400_0800_0aff), // STS.64 [R5+URZ], R2.
        (0x0000_0002_0500_75a7, 0x000e_a400_0800_11ff), // SYNCS.PHASECHK P0, [R5], R2.
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[5] = 0x10;
        lane.registers[2] = 0x001f_ffc0;
        lane.registers[3] = 0x7fff_0000;
    });
    assert!(grid.ctas[0].tensor_barriers.contains_key(&0x10));
    // The barrier still has 32 pending arrivals, so phase zero is not complete.
    assert!(!grid.ctas[0].lanes[0].predicates[0]);

    // Another released CUB wait writes P3, encoded in mode bits 17..19.
    let grid = execute(
        &[(0x0000_0003_0200_75a7, 0x000f_2200_0806_11ff), EXIT],
        1,
        |grid| {
            grid.ctas[0].shared[0x10..0x18]
                .copy_from_slice(&0x7fff_0000_001f_ffc0u64.to_le_bytes());
            let lane = &mut grid.ctas[0].lanes[0];
            lane.registers[2] = 0x10;
            lane.registers[3] = 0x001f_ffc0;
        },
    );
    assert!(!grid.ctas[0].lanes[0].predicates[3]);
}

#[test]
fn cccl_cub_predicated_r2ur_broadcast_reaches_the_whole_warp() {
    let code = [
        (0x0000_0000_0509_02ca, 0x000f_e200_008e_0000), // @P0 R2UR.BROADCAST UR9, R5.
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = index % 2 == 1;
            lane.registers[5] = 10 + index as u32;
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[9], 11);
    }

    // SM120 mdspan copy moves R46 to UR74, then uses the uniform pair as a
    // global-store descriptor. Its flat descriptor is zero in this replay.
    let code = [
        (0x0000_0000_2e4a_72ca, 0x000f_e400_000e_0000),
        (0x0000_0000_2f4b_72ca, 0x000f_e200_000e_0000),
        (0x0000_001f_0400_7986, 0x000f_e200_0c10_194a),
        (0x0000_0004_0206_7980, 0x0c10_1900),
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[2] = 0x4000;
        lane.registers[4] = 0x4000;
        lane.registers[31] = 0x1234_5678;
        lane.uniform[74] = 0xdead_beef;
        lane.uniform[75] = 0xdead_beef;
    });
    let lane = &grid.ctas[0].lanes[0];
    assert_eq!(lane.uniform[74], 0);
    assert_eq!(lane.uniform[75], 0);
    assert_eq!(lane.registers[6], 0x1234_5678);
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
fn released_cub_load_to_shared_compares_both_uniform_words_with_urz() {
    // UISETP.NE.U64.AND UP0, UPT, UR4, URZ, UP0.
    let code = [(0x0000_00ff_0400_728c, 0x000f_c800_0871_5070), EXIT];
    for (value, expected) in [(0u64, false), (1u64 << 32, true)] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            set_pair(&mut lane.uniform, 4, value).unwrap();
            lane.uniform_predicates[0] = true;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
    // The device runtime uses the signed 64-bit encoding of the same NE check.
    let signed = [(0x0000_00ff_0400_728c, 0x001f_d200_0bf1_5270), EXIT];
    for (value, expected) in [(0u64, false), (u64::MAX, true)] {
        let grid = execute(&signed, 1, |grid| {
            set_pair(&mut grid.ctas[0].lanes[0].uniform, 4, value).unwrap();
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
    // UISETP.EQ.U32.OR UP0, UPT, UR7, URZ, UP0.
    let equal = [(0x0000_00ff_0700_728c, 0x004f_d200_0870_2470), EXIT];
    for (value, expected) in [(0u32, true), (5, false)] {
        let grid = execute(&equal, 1, |grid| {
            grid.ctas[0].lanes[0].uniform[7] = value;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
    }
}

#[test]
fn released_partial_thread_scan_ors_uniform_inequality() {
    // UISETP.NE.U32.OR UP0, UPT, UR6, UR7, UP0.
    let code = [(0x0000_0007_0600_728c, 0x001f_e200_0870_5470), EXIT];
    for (left, right, input, expected) in [
        (3u32, 3u32, false, false),
        (3, 4, false, true),
        (3, 3, true, true),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[6] = left;
            lane.uniform[7] = right;
            lane.uniform_predicates[0] = input;
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], expected);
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
fn lop3_evaluates_every_truth_table() {
    // Each byte of the three inputs enumerates all eight (A, B, C) rows.
    for truth in 0..=u8::MAX {
        let mode = 0x0780_0003 | (u64::from(truth) << 8);
        let grid = execute(&[(0x0000_0002_0101_7212, mode), EXIT], 2, |grid| {
            grid.ctas[0].lanes[0].registers[1..4].copy_from_slice(&[
                0xf0f0_f0f0,
                0xcccc_cccc,
                0xaaaa_aaaa,
            ]);
        });
        let lanes = &grid.ctas[0].lanes;
        assert_eq!(lanes[0].registers[1], u32::from_le_bytes([truth; 4]));
        assert_eq!(lanes[0].predicates[0], truth != 0);
        assert_eq!(
            lanes[1].registers[1],
            if truth & 1 != 0 { u32::MAX } else { 0 }
        );
        assert_eq!(lanes[1].predicates[0], truth & 1 != 0);
    }
}

#[test]
fn isetp_uses_signedness_and_combines_predicates_per_lane() {
    let code = [
        (0x0000_0001_0100_780c, 0x03f0_1200), // ISETP.LT.AND P0, R1, 1, PT (signed).
        (0x0000_0002_0100_720c, 0x03f2_1000), // ISETP.LT.U32.AND P1, R1, R2, PT.
        (0x0000_0003_0100_7c0c, 0x0874_2800), // ISETP.EQ.U32.XOR P2, R1, UR3, P0.
        (0x0000_0001_0008_2802, 0xf00),       // @P2 MOV R8, 1.
        (0x0000_0002_0100_720c, 0x03f6_5000), // ISETP.NE.U32.AND P3, R1, R2, PT.
        (0x0000_0002_0100_720c, 0x03f8_6000), // ISETP.GE.U32.AND P4, R1, R2, PT.
        (0x0000_0002_0100_720c, 0x03fa_6200), // ISETP.GE.AND P5, R1, R2, PT (signed).
        (0x0000_0003_0100_7c0c, 0x0bfc_3000), // ISETP.LE.U32.AND P6, R1, UR3, PT.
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
        assert_eq!(
            lane.predicates,
            [
                signed_less,
                unsigned_less,
                selected,
                left != right,
                left >= right,
                (left as i32) >= (right as i32),
                left <= uniform,
                true,
            ]
        );
        assert_eq!(lane.registers[8], u32::from(selected));
    }
}

#[test]
fn uniform_logic_compare_and_select_read_the_original_predicate() {
    let code = [
        (0x0000_0007_04ff_7292, 0x0800_fcff), // ULOP3.LUT UP0, URZ, UR4, UR7, URZ, 0xfc, UP0
        (0x0000_0001_ff04_7887, 0x0c00_0000), // USEL UR4, URZ, 1, !UP0
        (0xfc2f_6fff_0800_788c, 0x0c71_4470), // UISETP.GT.U64.OR UP0, UPT, UR8, -0x3d09001, !UP0
        (0x0000_0001_ff48_7487, 0x0800_0001), // USEL.64 UR72, URZ, -0xffffffff, UP0
        (0x8000_0001_ff4a_7487, 0x0800_0000), // USEL.64 UR74, URZ, 0x80000001, UP0
        EXIT,
    ];
    for (initial, word, pair_value, selected, compared) in [
        (true, 0, 0, true, false),
        (false, 0, 0, false, true),
        (false, 1, u64::MAX, true, true),
        (false, 1, 0xffff_ffff_fc2f_6fff, true, false),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform_predicates[0] = initial;
            lane.predicates[0] = !initial;
            lane.uniform[7] = word;
            set_pair(&mut lane.uniform, 8, pair_value).unwrap();
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform[4], u32::from(selected));
        assert_eq!(lane.uniform_predicates[0], compared);
        assert_eq!(
            pair(&lane.uniform, 72).unwrap(),
            if compared { 0 } else { 0xffff_ffff_0000_0001 }
        );
        assert_eq!(
            pair(&lane.uniform, 74).unwrap(),
            if compared { 0 } else { 0x8000_0001 }
        );
        assert_eq!(lane.predicates[0], !initial);
    }
}

#[test]
fn uniform_predicate_controls_both_words_of_immediates_across_the_register_bank() {
    let code = [
        (0x0000_000a_0400_728c, 0x0ff5_4470), // UISETP.GT.U64.OR UP2, UPT, UR4, UR10, !UPT
        (0x0000_0000_0204_2482, 0x0880_0000), // @UP2 UMOV.64 UR4, 0x8000000000000002
        (0x5555_5502_a140_2482, 0x083f_a555), // @UP2 UMOV.64 UR64, 0x3fa55555555502a1
        (0xffac_c000_184e_2482, 0x08ff_00ff), // @UP2 UMOV.64 UR78, 0xff00ffffacc00018
        EXIT,
    ];
    let divisor = 0x7fff_ffff_ffff_fffe;
    for (input, expected) in [
        (1, 1),
        (divisor, divisor),
        (divisor + 1, 0x8000_0000_0000_0002),
    ] {
        let grid = execute(&code, 1, |grid| {
            let lane = &mut grid.ctas[0].lanes[0];
            lane.predicates[2] = input <= divisor;
            set_pair(&mut lane.uniform, 4, input).unwrap();
            set_pair(&mut lane.uniform, 10, divisor).unwrap();
        });
        let lane = &grid.ctas[0].lanes[0];
        assert_eq!(lane.uniform_predicates[2], input > divisor);
        assert_eq!(pair(&lane.uniform, 4).unwrap(), expected);
        for (dst, literal) in [(64, 0x3fa5_5555_5555_02a1), (78, 0xff00_ffff_acc0_0018)] {
            assert_eq!(
                pair(&lane.uniform, dst).unwrap(),
                if input > divisor { literal } else { 0 }
            );
        }
    }
    for dst in [65u64, 80] {
        assert!(Instruction::decode(0x5555_5502_a100_7482 | (dst << 16), 0x083f_a555).is_err());
    }
}
