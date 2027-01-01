/* SPDX-License-Identifier: MIT */

use crate::gpu::bar2::allocate_framebuffer;

use super::*;

#[test]
fn cccl_histogram_adds_to_shared_memory_with_discarded_old_value() {
    let code = [
        (0x0000_000a_09ff_738c, 0x0001_e400_0000_0000), // ATOMS.ADD RZ, [R9], R10.
        control_flow::EXIT,
    ];
    let grid = control_flow::execute(&code, 4, |grid| {
        grid.ctas[0].shared.resize(4, 0);
        for lane in &mut grid.ctas[0].lanes {
            lane.registers[9] = 0;
            lane.registers[10] = 1;
        }
    });
    assert_eq!(&grid.ctas[0].shared[..4], &4u32.to_le_bytes());
    assert!(grid.ctas[0]
        .lanes
        .iter()
        .all(|lane| lane.registers[ZERO_REGISTER as usize] == 0));
}

#[test]
fn cccl_fabric_reads_the_configured_shared_memory_size() {
    // S2UR UR4, SR_SMEMSZ from the released SM120 fabric.atomic_block case.
    let code = [
        (0x0000_0000_0004_79c3, 0x000e_6200_0000_3200),
        control_flow::EXIT,
    ];
    for size in [32usize, 128] {
        let grid = control_flow::execute(&code, 1, |grid| {
            grid.ctas[0].shared.resize(size, 0);
        });
        assert_eq!(grid.ctas[0].lanes[0].uniform[4], size as u32);
    }
}

#[test]
fn cccl_shared_memory_distinguishes_blackwell_ur63_from_the_zero_base() {
    let code = [
        // The SM120 block copy uses UR63 for the base and URZ as the third addend.
        (0x0000_0400_003f_7882, 0x000f_e200_0000_0000), // UMOV UR63, 0x400.
        (0x0000_2cd8_3f3f_7890, 0x000f_e200_0fff_e0ff), // UIADD3 UR63, UR63, 0x2cd8, URZ.
        (0x0000_003f_043f_7291, 0x004f_c800_0f8e_c0ff), // ULEA UR63, UR4, UR63, 0x18.
        (0x0000_083f_1700_7984, 0x000f_2200_0800_0800), // LDS R0, [R23+UR63+0x8].
        (0x0000_08ff_1700_7988, 0x0003_e200_0800_083f), // STS [R23+UR63+0x8], RZ.
        // The zero base and omitted base must still address the start of shared memory.
        (0x0000_0002_0500_7988, 0x0023_e400_0800_0aff), // STS.64 [R5+URZ], R2.
        (0x0000_0000_0508_7984, 0x0000_0000_0000_0a00), // LDS.64 R8, [R5].
        control_flow::EXIT,
    ];
    let grid = control_flow::execute(&code, 1, |grid| {
        grid.ctas[0].shared.resize(0x30e4, 0);
        grid.ctas[0].shared[0x30e0..].copy_from_slice(&12u32.to_le_bytes());
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[2] = 0x1122_3344;
        lane.registers[3] = 0x5566_7788;
        lane.registers[5] = 8;
    });
    assert_eq!(grid.ctas[0].lanes[0].registers[0], 12);
    assert_eq!(&grid.ctas[0].shared[0x30e0..], &[0; 4]);
    assert_eq!(grid.ctas[0].lanes[0].registers[8], 0x1122_3344);
    assert_eq!(grid.ctas[0].lanes[0].registers[9], 0x5566_7788);
}

#[test]
fn cccl_merge_by_key_extends_narrow_shared_loads_by_signedness() {
    let code = [
        (0x0000_0000_0407_7984, 0x0000),                // LDS.U8 R7, [R4].
        (0x0000_0000_0508_7984, 0x0400),                // LDS.U16 R8, [R5].
        (0x0000_0000_0404_7984, 0x000f_e800_0000_0200), // LDS.S8 R4, [R4].
        (0x0000_0000_0506_7984, 0x000f_e800_0000_0600), // LDS.S16 R6, [R5].
        control_flow::EXIT,
    ];
    let grid = control_flow::execute(&code, 1, |grid| {
        grid.ctas[0].shared.resize(32, 0);
        grid.ctas[0].shared[0] = 0x80;
        grid.ctas[0].shared[2..4].copy_from_slice(&0x8001u16.to_le_bytes());
        let lane = &mut grid.ctas[0].lanes[0];
        lane.registers[4] = 0;
        lane.registers[5] = 2;
    });
    let registers = &grid.ctas[0].lanes[0].registers;
    assert_eq!(registers[4], 0xffff_ff80);
    assert_eq!(registers[6], 0xffff_8001);
    assert_eq!(registers[7], 0x80);
    assert_eq!(registers[8], 0x8001);
}

#[test]
fn generic_memory_instructions_alias_cta_shared_memory() {
    let code = [
        (0x0000_04ff_ffff_79aa, 0x0804_0100), // QSPC.E.G P2, RZ, [RZ.U32+URZ+0x4]
        (0x0000_0828_ffff_79aa, 0x0802_0500), // QSPC.E.S P1, RZ, [RZ.U32+UR40+0x8]
        (0x0000_0000_02ff_73aa, 0x0500),      // QSPC.E.S P0, RZ, [R2]
        (0x0000_0004_0200_0985, 0x0c10_bd3f), // @P0 ST.E.128.STRONG.SM desc[URZ][R2.64], R4
        (0x0000_0000_0208_7984, 0x0c00),      // LDS.128 R8, [R2]
        (0x0000_003f_020c_7980, 0x0c10_bd00), // LD.E.128.STRONG.SM R12, desc[URZ][R2.64]
        control_flow::EXIT,
    ];
    let inputs = [
        [0x0123_4567, 0x89ab_cdef, 0x0000_ffff, 0xffff_0000],
        [0x7654_3210, 0xfedc_ba98, 0xffff_0000, 0x0000_ffff],
    ];
    let grid = control_flow::execute(&code, inputs.len() as u32, |grid| {
        for (thread, (lane, input)) in grid.ctas[0].lanes.iter_mut().zip(inputs).enumerate() {
            lane.uniform[41] = SHARED_WINDOW_HIGH;
            lane.registers[2] = (thread * 16) as u32;
            lane.registers[3] = SHARED_WINDOW_HIGH;
            lane.registers[4..8].copy_from_slice(&input);
        }
    });
    for (lane, input) in grid.ctas[0].lanes.iter().zip(inputs) {
        assert!(lane.predicates[1]);
        assert!(lane.predicates[2]);
        assert_eq!(lane.registers[8..12], input);
        assert_eq!(lane.registers[12..16], input);
    }
}

#[test]
fn shared_memory_instructions_preserve_width_and_addressing() {
    let model = Model::Gb110;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let program = 0x3000;
    let values = [
        [0x89ab_cdefu32, 0x1234_5678, 0x7654_3210, 0xfedc_ba98],
        [0x0123_4567u32, 0x89ab_cdef, 0xa5b6_c7d8, 0xf102_0304],
    ];
    let targets = [32, 64];
    let sentinel_byte = 0x5a;
    let sentinel_register = 0xdead_beef;

    // Both programs store from R4 and load into R8, using different address
    // registers for the store and load. UR5 contributes 0x30 when selected.
    let addressing = [
        // STS [R2+0x10], R4; LDS R8, [R3+UR5-0x10].
        (
            (0x0000_1004_0200_7388u64, 0, 0x10),
            (0xffff_f005_0308_7984u64, 0x0800_0000, 0x20),
        ),
        // STS [R2+UR5-0x10], R4; LDS R8, [R3+0x10].
        (
            (0xffff_f004_0200_7988, 0x0800_0005, 0x20),
            (0x0000_1000_0308_7984, 0, 0x10),
        ),
    ];
    for (form, ((store_low, store_mode, store_bias), (load_low, load_mode, load_bias))) in
        addressing.into_iter().enumerate()
    {
        for (width, width_mode, first_word_mask) in [
            (1usize, 0u64, 0xffu32),
            (2, 0x400, 0xffff),
            (4, 0x800, u32::MAX),
            (8, 0xa00, u32::MAX),
            (16, 0xc00, u32::MAX),
        ] {
            let mut code = Vec::new();
            for (low, high) in [
                (store_low, store_mode | width_mode),
                (load_low, load_mode | width_mode),
                // RZ supplies zero to every word of a wide store.
                (store_low | 0x0000_00ff_0000_0000, store_mode | width_mode),
                (0x794d, 0x0380_0000), // EXIT.
            ] {
                code.extend_from_slice(&low.to_le_bytes());
                code.extend_from_slice(&high.to_le_bytes());
            }
            memory.write(program, &code).unwrap();

            let mut grid =
                Grid::new(program, Default::default(), [1; 3], [2, 1, 1], 96, [1; 3]).unwrap();
            grid.ctas[0].shared.fill(sentinel_byte);
            let mut expected_shared = [sentinel_byte; 96];
            for ((lane, target), registers) in
                grid.ctas[0].lanes.iter_mut().zip(targets).zip(values)
            {
                lane.registers[2] = (target - store_bias) as u32;
                lane.registers[3] = (target - load_bias) as u32;
                lane.registers[4..8].copy_from_slice(&registers);
                lane.registers[8..13].fill(sentinel_register);
                lane.uniform[5] = 0x30;
                let bytes: Vec<_> = registers.into_iter().flat_map(u32::to_le_bytes).collect();
                expected_shared[target..target + width].copy_from_slice(&bytes[..width]);
            }

            // Pause after the store so a matching read with the wrong address
            // or width cannot hide an incorrect write.
            assert!(!grid.step(&memory, &mut 2).unwrap());
            assert_eq!(
                grid.ctas[0].shared, expected_shared,
                "store form {form}, width {width}"
            );

            assert!(!grid.step(&memory, &mut 2).unwrap());
            let words = width.div_ceil(size_of::<u32>());
            for (thread, (lane, stored)) in grid.ctas[0].lanes.iter().zip(values).enumerate() {
                let mut expected = [sentinel_register; 5];
                expected[..words].copy_from_slice(&stored[..words]);
                expected[0] &= first_word_mask;
                assert_eq!(
                    &lane.registers[8..13],
                    &expected,
                    "load form {form}, width {width}, lane {thread}"
                );
            }
            assert!(!grid.step(&memory, &mut 2).unwrap());
            for target in targets {
                expected_shared[target..target + width].fill(0);
            }
            assert_eq!(grid.ctas[0].shared, expected_shared);
            assert!(grid.step(&memory, &mut 2).unwrap());
        }
    }
}
