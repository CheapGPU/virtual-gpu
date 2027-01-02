/* SPDX-License-Identifier: MIT */

use crate::gpu::bar2::allocate_framebuffer;

use super::*;

pub(super) const EXIT: (u64, u64) = (0x794d, 0x0380_0000);

pub(super) fn execute(code: &[(u64, u64)], threads: u32, setup: impl FnOnce(&mut Grid)) -> Grid {
    execute_on(Model::RTX_5090, code, threads, setup)
}

fn execute_on(
    model: Model,
    code: &[(u64, u64)],
    threads: u32,
    setup: impl FnOnce(&mut Grid),
) -> Grid {
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let program = 0x3000;
    let mut bytes = Vec::new();
    for (low, high) in code {
        bytes.extend_from_slice(&low.to_le_bytes());
        bytes.extend_from_slice(&high.to_le_bytes());
    }
    memory.write(program, &bytes).unwrap();

    let mut grid = Grid::new(
        program,
        Default::default(),
        [1; 3],
        [threads, 1, 1],
        32,
        [1; 3],
    )
    .unwrap();
    setup(&mut grid);
    let mut budget = code.len() * threads as usize;
    assert!(grid.step(&memory, &mut budget).unwrap());
    grid
}

#[test]
fn reused_cta_clears_lane_and_uniform_destinations() {
    let model = Model::RTX_5090;
    let bar = Bar2::new(
        allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
        model,
    );
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

    // Exercise the last low pair and each bank independently above it.
    // R2UR broadcasts before the per-lane instruction becomes a NOP.
    for (dst, uniform) in [(46, 46), (48, 46), (46, 48), (46, 74)] {
        let mut grid = Grid::new(0, Default::default(), [3, 1, 1], [33, 1, 1], 0, [1; 3]).unwrap();
        let write = if uniform == 74 {
            Instruction::MoveToUniform {
                dst: uniform,
                src: dst,
                unmatched: TRUE_PREDICATE,
            }
        } else {
            Instruction::MoveUniformImmediatePair(uniform, [1, 2])
        };
        for (slot, instruction) in grid.entry_instructions.iter_mut().zip([
            Instruction::MoveImmediatePair(dst, [1, 2]),
            write,
            Instruction::Exit(TRUE_PREDICATE as u8),
        ]) {
            *slot = Some(CachedInstruction::Decoded(Decoded {
                instruction,
                predicate: TRUE_PREDICATE,
                inverted: false,
                uniform_predicate: false,
            }));
        }
        for block in 0..3 {
            assert_eq!(grid.block, block);
            for lane in &grid.ctas[0].lanes {
                assert_eq!(lane.registers, [0; 256]);
                assert_eq!(lane.uniform, [0; UNIFORM_SLOTS]);
            }
            // Split the first warp and reuse the cached instructions.
            assert!(!grid.step(&memory, &mut 17).unwrap());
            assert_eq!(grid.step(&memory, &mut (3 * 33 - 17)).unwrap(), block == 2);
        }
        for lane in &grid.ctas[0].lanes {
            assert_eq!(pair(&lane.registers, dst).unwrap(), 0x2_0000_0001);
            assert_eq!(lane.uniform[usize::from(uniform)], 1);
        }
    }
}

#[test]
fn cccl_warp_bitonic_sort_breaks_reconvergence() {
    // @P0 BREAK B0 from the released warp bitonic-sort CTest.
    let decoded = Instruction::decode(0x0000_0000_0000_0942, 0x000f_ea00_0380_0000).unwrap();
    assert!(matches!(
        decoded.instruction,
        Instruction::BreakReconvergence {
            id: 0,
            condition: 7
        }
    ));
    assert_eq!(decoded.predicate, 0);
    assert!(!decoded.inverted);

    // All four predicate combinations leave B1 exactly once. If the
    // first BREAK ignores either predicate a later BREAK leaves twice.
    for reliable in [0, 0x100] {
        let code = [
            (0x0000_0040_0001_7945, 0x0380_0000 | reliable), // BSSY B1
            (0x0000_0000_0001_0942, 0x0080_0000 | reliable), // @P0 BREAK P1, B1
            (0x0000_0000_0001_8942, 0x0380_0000 | reliable), // @!P0 BREAK B1
            (0x0000_0000_0001_0942, 0x0480_0000 | reliable), // @P0 BREAK !P1, B1
            (0x0000_0000_0001_7941, 0x0380_0000 | reliable),
            EXIT,
        ];
        execute(&code, 4, |grid| {
            for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.predicates[0] = i & 1 != 0;
                lane.predicates[1] = i & 2 != 0;
            }
        });
    }
}

#[test]
fn cccl_launch_bra_conv_branches_only_for_converged_lanes() {
    let mut code = vec![(0x7918, 0); 16];
    code[0] = (0x0000_0000_0034_7947, 0); // @P0 BRA to instruction 14.
    code[1] = (0x0000_0003_0430_7947, 0x000f_ea00_0b80_0000); // BRA.CONV UR4, +12.
    code[2] = (0x0000_0007_0008_7802, 0xf00); // MOV R8, 7.
    code[3] = EXIT;
    code[14] = (0x0000_002a_0008_7802, 0xf00); // MOV R8, 42.
    code[15] = EXIT;

    // Include an active caller outside the requested mask, as in the
    // partial-mask loop of libcu++ warp_match. Exited lanes are ignored.
    for mask in [u32::MAX, 0b01] {
        let converged = execute(&code, 2, |grid| {
            for lane in &mut grid.ctas[0].lanes {
                lane.uniform[4] = mask;
            }
        });
        for lane in &converged.ctas[0].lanes {
            assert_eq!(lane.registers[8], 42);
        }
    }

    let divergent = execute(&code, 2, |grid| {
        for lane in &mut grid.ctas[0].lanes {
            lane.uniform[4] = u32::MAX;
        }
        grid.ctas[0].lanes[0].predicates[0] = true;
    });
    assert_eq!(divergent.ctas[0].lanes[0].registers[8], 42);
    assert_eq!(divergent.ctas[0].lanes[1].registers[8], 7);
}

#[test]
fn cccl_block_radix_sort_predicates_divergent_branch() {
    let mut code = vec![(0x7918, 0); 16];
    code[0] = (0x0000_0000_0034_7947, 0); // Branch on P0 to instruction 14.
    code[1] = (0x0000_0002_0430_a947, 0x000f_ea00_0b80_0000); // @!P2 BRA.DIV UR4, +12.
    code[2] = (0x0000_0007_0008_7802, 0xf00); // MOV R8, 7.
    code[3] = EXIT;
    code[14] = (0x0000_002a_0008_7802, 0xf00); // MOV R8, 42.
    code[15] = EXIT;

    for (predicate, expected) in [(false, 42), (true, 7)] {
        let grid = execute(&code, 2, |grid| {
            for lane in &mut grid.ctas[0].lanes {
                lane.uniform[4] = u32::MAX;
            }
            grid.ctas[0].lanes[0].predicates[0] = true;
            grid.ctas[0].lanes[1].predicates[2] = predicate;
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[8], 42);
        assert_eq!(grid.ctas[0].lanes[1].registers[8], expected);
    }
}

#[test]
fn cccl_block_scan_uniform_address_reaches_inactive_lanes() {
    let code = [
        (0x0000_0000_0004_7947, 0),                     // @P0 BRA past UMOV.
        (0x0000_0400_0004_7882, 0),                     // UMOV UR4, 0x400.
        (0x0000_0004_0504_7291, 0x000f_e200_0f8e_c0ff), // ULEA UR4, UR5, UR4, 0x18.
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        grid.ctas[0].lanes[0].predicates[0] = true;
        grid.ctas[0].lanes[0].uniform[4] = 0x1fff_ffff;
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.uniform[4], 0x400);
    }
}

#[test]
fn uniform_address_add_broadcasts_the_sum_and_preserves_unwritten_carries() {
    let plain = (0x0000_0004_0504_7291, 0x0f8e_c0ff); // ULEA UR4, UR5, UR4, 0x18
    let read = (0x0000_0004_ff04_7291, 0x080e_0cff); // ULEA.X UR4, URZ, UR4, 1, UP0
    let replace = (0x0000_0004_0504_7291, 0x0800_0cff); // ULEA.X UR4, UP0, UR5, UR4, 1, UP0
    for (op, base, carry, expected, next_carry) in [
        (plain, 1, false, 0x0100_0001, false),
        (read, u32::MAX, true, 0, true),
        (read, u32::MAX, false, u32::MAX, false),
        (read, 0, true, 1, true),
        (replace, u32::MAX, false, 1, true),
        (replace, 1, true, 4, false),
    ] {
        let code = [(0x0000_0000_0004_7947, 0), op, EXIT]; // @P0 BRA past ULEA
        let grid = execute(&code, 2, |grid| {
            let lanes = &mut grid.ctas[0].lanes;
            lanes[0].predicates[0] = true;
            for lane in lanes {
                lane.uniform[4] = base;
                lane.uniform[5] = 1;
                lane.uniform_predicates[0] = carry;
            }
        });
        for lane in &grid.ctas[0].lanes {
            assert_eq!(lane.uniform[4], expected);
            assert_eq!(lane.uniform_predicates[0], next_carry);
        }
    }
}

#[test]
fn uniform_pair_writes_distinguish_hopper_urz_from_blackwell_ur63() {
    let code = [
        (0x4200_0000_553e_7482, 0x0800_0000), // UMOV.64 UR62, 0x4200000055.
        (0x0000_003f_0012_7c02, 0x0800_0f00), // MOV R18, UR63.
        (0x0000_003e_0013_7c02, 0x0800_0f00), // MOV R19, UR62.
        (0xffff_ffff_ff3e_7897, 0x0ffe_e0ff), // UIADD3.64 UR62, URZ, -1, URZ.
        (0x0000_003f_0014_7c02, 0x0800_0f00), // MOV R20, UR63.
        (0x0000_003e_0015_7c02, 0x0800_0f00), // MOV R21, UR62.
        EXIT,
    ];
    for (model, moved, added) in [(Model::RTX_5090, 0x42, u32::MAX), (Model::H100_SXM, 0, 0)] {
        let grid = execute_on(model, &code, 33, |_| {});
        for lane in &grid.ctas[0].lanes {
            assert_eq!(&lane.registers[18..22], &[moved, 0x55, added, u32::MAX]);
        }
    }
}

#[test]
fn divergent_uniform_paths_do_not_interleave_a_shared_address_sequence() {
    let mut code = vec![
        (0x0000_0000_0054_7947, 0),                     // @P0 BRA to R2UR.
        (0x0100_0004_0004_7482, 0x0800_0000),           // UMOV.64 UR4, 0x100000400.
        (0x7918, 0),                                    // NOP between the uniform write and read.
        (0x0000_0004_0504_7291, 0x000f_e200_0f8e_c0ff), // ULEA UR4, UR5, UR4, 0x18.
        (0x0000_0004_0008_7c02, 0x0800_0f00),           // MOV R8, UR4.
        EXIT,
        (0x0000_0000_1605_72ca, 0x000e_0000), // R2UR UR5, R22.
        EXIT,
    ];
    // A competing R2UR must not overwrite half of a pipeline barrier
    // increment. Semaphore release also has a long gap before the read.
    code.splice(3..3, [(0x7918, 0); 16]);
    let grid = execute(&code, 2, |grid| {
        let lanes = &mut grid.ctas[0].lanes;
        lanes[0].predicates[0] = true;
        lanes[0].registers[22] = 0x1fff_ffff;
    });
    assert_eq!(grid.ctas[0].lanes[1].registers[8], 0x0100_0400);
}

#[test]
fn cccl_prefetch_hints_preserve_data_and_allow_following_instructions() {
    let code = [
        (0x0000_0000_0600_798f, 0x0001_e800_0080_0100), // CCTL.E.PF2 [R6]
        (0x0000_0080_1800_098f, 0x0001_e800_0080_0100), // @P0 CCTL.E.PF2 [R24+0x80]
        (0x0000_0180_1a00_098f, 0x0041_e400_0480_0100), // @P0 CCTL.E.PML2 [R26+0x180]
        (0x0000_0000_0604_7980, 0x0c10_1900),           // LDG.E R4, [R6.64]
        EXIT,
    ];
    let grid = execute(&code, 1, |grid| {
        let lane = &mut grid.ctas[0].lanes[0];
        lane.predicates[0] = true;
        lane.registers[6] = 0x3000;
        lane.registers[24] = 0x3000 - 0x80;
        lane.registers[26] = 0x3000 - 0x180;
    });
    // Each hint targets the first word of the program.
    assert_eq!(grid.ctas[0].lanes[0].registers[4], code[0].0 as u32);
}

#[test]
fn exit_requires_both_the_instruction_and_source_predicate() {
    let code = [
        (0x094d, 0x000f_ea00_0080_0000), // @P0 EXIT P1 from SM120 std::align.
        (0x0000_0022_0008_7802, 0x0f00), // MOV R8, 0x22.
        EXIT,
    ];
    let predicates = [(false, false), (false, true), (true, false), (true, true)];
    let grid = execute(&code, predicates.len() as u32, |grid| {
        for (lane, (p0, p1)) in grid.ctas[0].lanes.iter_mut().zip(predicates) {
            lane.predicates[0] = p0;
            lane.predicates[1] = p1;
        }
    });
    for (lane, (p0, p1)) in grid.ctas[0].lanes.iter().zip(predicates) {
        assert_eq!(lane.registers[8], if p0 && p1 { 0 } else { 0x22 });
    }
}

#[test]
fn instructions_at_colliding_external_addresses_keep_distinct_guards_and_values() {
    let mut code = vec![(0x7918, 0); ENTRY_CACHE_INSTRUCTIONS + EXTERNAL_CACHE_INSTRUCTIONS];
    // Both MOVs map to the same cache slot. The disabled instruction in
    // the adjacent slot must not hide the later EXIT, either.
    code[ENTRY_CACHE_INSTRUCTIONS] = (0x0000_0011_0009_7802, 0x0f00);
    code[ENTRY_CACHE_INSTRUCTIONS + 1] = (0x0000_00ff_0009_0802, 0x0f00); // @P0 MOV R9, 0xff
    code.push((0x0000_0022_0008_7802, 0x0f00)); // MOV R8, 0x22.
    code.push(EXIT);

    let grid = execute(&code, 1, |_| {});
    assert_eq!(grid.ctas[0].lanes[0].registers[8..10], [0x22, 0x11]);
}

#[test]
fn wide_unsigned_comparison_sign_extends_its_immediate() {
    let code = [
        (0xffff_fffb_0400_780c, 0x000f_e400_03f1_5070), // ISETP.NE.U64.AND P0, PT, R4, -5, PT.
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        set_pair(&mut grid.ctas[0].lanes[0].registers, 4, -5i64 as u64).unwrap();
        set_pair(
            &mut grid.ctas[0].lanes[1].registers,
            4,
            u64::from(-5i32 as u32),
        )
        .unwrap();
    });
    assert!(!grid.ctas[0].lanes[0].predicates[0]);
    assert!(grid.ctas[0].lanes[1].predicates[0]);
}

#[test]
fn cccl_warp_scan_partial_checks_64_bit_pointer_overflow() {
    let code = [
        // UISETP.GE.U64.AND UP0, UPT, UR4, -0x18, UPT from the released CTest.
        (0xffff_ffe8_0400_788c, 0x000f_e200_0bf1_6070),
        EXIT,
    ];
    let grid = execute(&code, 3, |grid| {
        for (lane, address) in [0x1_0000_0000, u64::MAX - 8, u64::from(u32::MAX - 23)]
            .into_iter()
            .enumerate()
        {
            set_pair(&mut grid.ctas[0].lanes[lane].uniform, 4, address).unwrap();
        }
    });
    assert!(!grid.ctas[0].lanes[0].uniform_predicates[0]);
    assert!(grid.ctas[0].lanes[1].uniform_predicates[0]);
    assert!(!grid.ctas[0].lanes[2].uniform_predicates[0]);
}

#[test]
fn memory_fences_order_prior_stores_at_their_scope() {
    for (fence, visible_to_other_workers) in [
        (0x000f_ec00_0000_8000, 0),  // MEMBAR.ALL.CTA from CCCL.
        (0x000f_ec00_0000_2000, 17), // MEMBAR.SC.GPU from CCCL.
    ] {
        check_fence_store_order(fence, visible_to_other_workers);
    }
}

fn check_fence_store_order(fence: u64, visible_to_other_workers: u32) {
    let model = Model::RTX_5090;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let program = 0x3000;
    let address = 0x4000;
    let code = [
        (0x0000_0004_0200_7986u64, 0x0c10_1900u64), // STG.E [R2.64], R4.
        (0x0000_0000_0000_7992, fence),
        (0x0000_0000_0206_7980, 0x0c10_1900), // LDG.E R6, [R2.64].
        (0x0000_0005_0200_7986, 0x0c10_1900), // STG.E [R2.64], R5.
        EXIT,
    ];
    let code: Vec<_> = code
        .into_iter()
        .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
        .collect();
    memory.write(program, &code).unwrap();

    let mut grid = Grid::new(program, Default::default(), [1; 3], [1; 3], 0, [1; 3]).unwrap();
    let lane = &mut grid.ctas[0].lanes[0];
    set_pair(&mut lane.registers, 2, address).unwrap();
    lane.registers[4..6].copy_from_slice(&[17, 29]);

    let mut value = [0; 4];
    assert!(!grid.step(&memory, &mut 1).unwrap());
    memory.read(address, &mut value).unwrap();
    assert_eq!(u32::from_le_bytes(value), 0);

    assert!(!grid.step(&memory, &mut 1).unwrap());
    assert!(grid.step(&memory, &mut 16).unwrap());
    assert_eq!(grid.ctas[0].lanes[0].registers[6], 17);
    memory.read(address, &mut value).unwrap();
    assert_eq!(u32::from_le_bytes(value), visible_to_other_workers);

    let mut budget = 16;
    assert!(grid.validate_writes(&memory, &mut budget).unwrap());
    assert!(grid.publish(&memory, &mut budget).unwrap());
    memory.read(address, &mut value).unwrap();
    assert_eq!(u32::from_le_bytes(value), 29);
}

#[test]
fn uniform_votes_use_each_warps_participating_predicates() {
    let code = [
        (0x0000_0000_00ff_7886, 0x000f_e200_0000_0000), // VOTEU.ALL UP0, P0 from CCCL.
        (0x0000_0000_00ff_1886, 0x000f_e200_0404_0000), // @P1 VOTEU.ALL UP2, !P0.
        (0x0000_0000_0005_1886, 0x000f_e200_000e_0100), // @P1 VOTEU.ANY UR5, UPT, P0.
        (0x0000_0005_000f_7d00, 0x000e_6800_080e_0000), // FLO.U32 R15, UR5.
        (0x0000_0005_0005_7d09, 0x000e_a800_0800_0000), // POPC R5, UR5.
        (0x0000_0000_00ff_7806, 0x0406_0100),           // VOTE.ANY P3, !P0.
        EXIT,
    ];
    let grid = execute(&code, 64, |grid| {
        for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = thread != 1;
            lane.predicates[1] = thread % 32 == 1;
            lane.uniform_predicates[2] = true;
        }
    });
    for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.uniform_predicates[0], thread >= 32);
        assert_eq!(lane.uniform_predicates[2], thread != 33);
        let voted = thread == 33;
        assert_eq!(lane.uniform[5], if voted { 2 } else { 0 });
        assert_eq!(lane.registers[15], if voted { 1 } else { u32::MAX });
        assert_eq!(lane.registers[5], u32::from(voted));
        assert_eq!(lane.predicates[3], thread < 32);
    }
}

#[test]
fn effective_pc_supplies_an_absolute_return_address() {
    let code = [
        (0x0000_0000_1014_794e, 0x000f_ce00_0000_0000), // LEPC R20, +0x20.
        (0x0000_0000_0200_7343, 0x00ff_ea00_03c0_0000), // CALL.ABS.NOINC R2.
        (0x0000_0022_0008_7802, 0xf00),                 // MOV R8, 0x22.
        EXIT,
        (0x0000_0000_1400_7950, 0x03e0_0000), // RET.ABS.NODEC R20.
    ];
    let grid = execute(&code, 1, |grid| {
        grid.ctas[0].lanes[0].registers[2] = 0x3040;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[8], 0x22);
}

#[test]
fn relative_return_requires_both_the_instruction_and_return_predicates() {
    let code = [
        (0xffff_fffc_02fc_0950, 0x00c3_ffff), // @P0 RET.REL.NODEC P1, R2, -0x10
        (0x0000_0011_0008_7802, 0xf00),
        EXIT,
        (0x0000_0022_0008_7802, 0xf00),
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        for (i, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = i & 1 != 0;
            lane.predicates[1] = i & 2 != 0;
            lane.registers[2] = if i == 3 {
                3 * INSTRUCTION_BYTES as u32
            } else {
                1
            };
        }
    });
    for (i, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[8], if i == 3 { 0x22 } else { 0x11 });
    }
}

#[test]
fn register_relative_branches_use_the_displaced_successor_and_signed_lane_offsets() {
    for branch in [
        (0xffff_fffc_02fc_7344, 0x03c3_ffff), // CALL.REL.NOINC R2, -0x10
        (0xffff_fffc_02fc_7950, 0x03c3_ffff), // RET.REL R2, -0x10
        (0xffff_fffc_02fc_7949, 0x0383_ffff), // BRX R2, -0x10
    ] {
        let code = [
            (0x0000_0000_0008_7947, 0), // BRA P0, +2 instructions from the successor.
            (0x0000_0011_0008_7802, 0xf00), // MOV R8, 0x11.
            EXIT,
            branch,
            EXIT,
            EXIT,
            (0x0000_0022_0008_7802, 0xf00), // MOV R8, 0x22.
            EXIT,
        ];
        let grid = execute(&code, 3, |grid| {
            grid.ctas[0].lanes[1].predicates[0] = true;
            // The branch adds the byte offset from R2:R3, equivalent to three instructions.
            grid.ctas[0].lanes[1].registers[2] = (3 * INSTRUCTION_BYTES) as u32;
            let backward = &mut grid.ctas[0].lanes[2];
            backward.predicates[0] = true;
            set_pair(
                &mut backward.registers,
                2,
                (2 * INSTRUCTION_BYTES).wrapping_neg(),
            )
            .unwrap();
        });
        assert_eq!(grid.ctas[0].lanes[0].registers[8], 0x11);
        assert_eq!(grid.ctas[0].lanes[1].registers[8], 0x22);
        assert_eq!(grid.ctas[0].lanes[2].registers[8], 0x11);
    }
}

#[test]
fn blackwell_elect_and_any_branch_share_the_active_warp_result() {
    let code = [
        (0x0000_0000_00ff_082f, 0x000f_e200_0382_0000), // @P0 ELECT P1, URZ, PT.
        (0x0000_0000_0008_1947, 0x0390_0000),           // @P1 BRA.U.ANY to the second MOV.
        (0x0000_0011_0008_7802, 0xf00),
        EXIT,
        (0x0000_0022_0008_7802, 0xf00),
        EXIT,
    ];
    let grid = execute(&code, 4, |grid| {
        grid.ctas[0].lanes[1].predicates[0] = true;
        grid.ctas[0].lanes[2].predicates[0] = true;
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.predicates[1], index == 1);
        assert_eq!(lane.registers[8], 0x22);
    }
}

#[test]
fn block_barriers_make_the_writer_warps_shared_store_visible() {
    const VALUE: u32 = 0xa1b2_c3d4;
    for barrier in [
        0x0040_0000_0000_7b1du64, // BAR.SYNC 1, whole CTA.
        0x0040_0006_0000_791d,    // BAR.SYNC 1, R6 participants.
        0x0000_0011_0000_731d,    // BAR.SYNC R17, R17 in scan_env.
    ] {
        let code = [
            (0x0000_0000_000c_7947, 0),     // BRA P0 to the barrier.
            (0x0000_0001_0009_7802, 0xf00), // Work on the writer warp before its store.
            (0x0000_0002_0009_7802, 0xf00),
            (0x0000_1004_0200_1388, 0x800), // @P1 STS [R2+0x10], R4.
            (barrier, 0x10000),
            (0x0000_1000_0308_7984, 0x800), // LDS R8, [R3+0x10].
            (0x7948, 0x0380_0000),          // WARPSYNC.
            EXIT,
        ];
        let grid = execute(&code, 64, |grid| {
            for lane in &mut grid.ctas[0].lanes {
                lane.registers[6] = 64;
                lane.registers[17] = (64 << 16) | 1;
            }
            grid.ctas[0].lanes[0].predicates[1] = true;
            grid.ctas[0].lanes[0].registers[4] = VALUE;
            for lane in &mut grid.ctas[0].lanes[WARP_THREADS..] {
                lane.predicates[0] = true;
            }
        });
        for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
            assert_eq!(
                lane.registers[8], VALUE,
                "barrier {barrier:#x}, thread {thread}"
            );
        }
    }
}

#[test]
fn cccl_radix_sort_exclusive_warp_sync_releases_masked_lanes() {
    // WARPSYNC.EXCLUSIVE R4 from the released SM120 radix sort.
    let code = [
        (0x0000_0000_0400_7348, 0x000f_ea00_03a0_0000),
        (0x0000_002a_0005_7802, 0xf00), // MOV R5, 42.
        EXIT,
    ];
    let grid = execute(&code, 2, |grid| {
        for lane in &mut grid.ctas[0].lanes {
            lane.registers[4] = 0b11;
        }
    });
    for lane in &grid.ctas[0].lanes {
        assert_eq!(lane.registers[5], 42);
    }
}

#[test]
fn cccl_warp_reduce_votes_within_exclusive_logical_warps() {
    // The released 16-lane bool reduction synchronizes each half-warp before VOTE.ALL.
    let code = [
        (0x0000_0000_0400_7348, 0x000f_ea00_03a0_0000), // WARPSYNC.EXCLUSIVE R4.
        (0x0000_0000_00ff_7806, 0x000f_da00_0002_0000), // VOTE.ALL P1, P0.
        EXIT,
    ];
    let grid = execute(&code, 32, |grid| {
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.registers[4] = if index < 16 { 0xffff } else { 0xffff_0000 };
            lane.predicates[0] = index < 16;
        }
    });
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.predicates[1], index < 16, "lane {index}");
    }
}

#[test]
fn global_async_proxy_fence_publishes_generic_stores() {
    let model = Model::RTX_5090;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 0, [1; 3]).unwrap();
    let address = 0x4000;
    let mut value = [0; 4];
    grid.writes.stage(address, &[29]).unwrap();
    grid.entry_instructions[0] = Some(CachedInstruction::Encoded {
        low: 0x73c6,
        high: 0x000e_6200_0000_0100,
    });
    grid.entry_instructions[1] = Some(CachedInstruction::Encoded {
        low: EXIT.0,
        high: EXIT.1,
    });

    assert!(!grid.step(&memory, &mut 1).unwrap());
    memory.read(address, &mut value).unwrap();
    assert_eq!(u32::from_le_bytes(value), 0);
    assert!(grid.step(&memory, &mut 16).unwrap());
    memory.read(address, &mut value).unwrap();
    assert_eq!(u32::from_le_bytes(value), 29);
}
