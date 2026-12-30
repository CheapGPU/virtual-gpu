/* SPDX-License-Identifier: MIT */

use crate::gpu::bar2::allocate_framebuffer;

use super::*;

#[test]
fn local_spills_use_each_threads_qmd_allocation() {
    let model = Model::RTX_5090;
    let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
    let bar = Bar2::new(framebuffer, model);
    bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
        .unwrap();
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let program = 0x3000;
    let instructions: [(u64, u64); 19] = [
        (0x0000_1802_0100_7387, 0x0003_e800_0010_0a00), // STL.64 [R1+0x18], R2
        (0x0000_0004_ff00_7387, 0x0010_0400),           // STL.U16 [RZ], R4
        (0x0000_0423_ff00_7987, 0x0005_e800_0810_0804), // STL [UR4+0x4], R35 from CCCL warp scan.
        (0x0000_1423_ff00_7987, 0x0005_e800_0810_0804), // STL [UR4+0x14], R35.
        (0x0000_14ff_ff00_7987, 0x000f_e200_0810_0804), // STL [UR4+0x14], RZ from CCCL warp scan.
        (0x0000_1800_011a_7983, 0x0005_6200_0010_0a00), // LDL.64 R26, [R1+0x18]
        (0xffff_d800_ff1c_7983, 0x0010_0a00),           // LDL.64 R28, [RZ-0x28]
        (0x0000_0000_ff06_7983, 0x0010_0600),           // LDL.S16 R6, [RZ]
        (0x0000_0000_08ff_73aa, 0x0000_0300),           // QSPC.E.L P0, RZ, [R8]
        (0x0000_003f_080c_0980, 0x0c10_1b00),           // @P0 LD.E.64 R12, desc[URZ][R8.64]
        (0x0000_0002_0a00_7985, 0x0c10_1b3f),           // ST.E.64 desc[URZ][R10.64], R2
        (0x0000_0800_ff0e_7983, 0x0010_0a00),           // LDL.64 R14, [RZ+0x8]
        (0x0000_2400_0128_7983, 0x0010_0800),           // LDL R40, [R1+0x24]
        (0x0000_3400_0129_7983, 0x0010_0800),           // LDL R41, [R1+0x34]
        (0x0000_00f4_ff00_7987, 0x0810_0c09),           // STL.128 [UR9], R244
        (0x0000_0000_012c_7983, 0x0010_0c00),           // LDL.128 R44, [R1]
        (0x0000_0805_ff10_7983, 0x0810_0a00),           // LDL.64 R16, [UR5+0x8]
        (0x0000_0024_0313_7983, 0x0810_0800),           // LDL R19, [R3+UR36]
        (0x794d, 0x0380_0000),                          // EXIT
    ];
    let code: Vec<_> = instructions
        .into_iter()
        .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
        .collect();
    memory.write(program, &code).unwrap();

    let stack = (THREAD_LOCAL_WINDOW_END - 0x40) as u32;
    let window = 0x0000_5075_8500_0000;
    let mut grid = Grid::new(
        program,
        ConstantBanks::default(),
        [1; 3],
        [2, 1, 1],
        0,
        [1; 3],
    )
    .unwrap()
    .with_thread_local_memory([16, 64], Some(window))
    .unwrap();
    let values = [
        (0x0123_4567, 0x89ab_cdef, 0x8001),
        (0x7654_3210, 0xfedc_ba98, 0x0014),
    ];
    for (lane, (low, high, signed)) in grid.ctas[0].lanes.iter_mut().zip(values) {
        lane.registers[1] = stack;
        lane.registers[2] = low;
        lane.registers[3] = high;
        lane.registers[4] = signed;
        lane.registers[35] = low;
        lane.uniform[4] = stack + 0x20;
        lane.uniform[5] = stack + 0x10;
        lane.uniform[36] = (stack + 0x24).wrapping_sub(high);
        lane.uniform[9] = stack;
        lane.registers[244..248].copy_from_slice(&[low, high, signed, !high]);
        set_pair(&mut lane.registers, 8, window + u64::from(stack) + 0x18).unwrap();
        set_pair(&mut lane.registers, 10, window + 8).unwrap();
    }
    assert!(grid
        .step(&memory, &mut (instructions.len() * values.len()))
        .unwrap());
    for (lane, (low, high, signed)) in grid.ctas[0].lanes.iter().zip(values) {
        assert_eq!(lane.registers[26..28], [low, high]);
        assert_eq!(lane.registers[28..30], [low, high]);
        assert_eq!(lane.registers[6], signed as i16 as i32 as u32);
        assert_eq!(lane.registers[12..14], [low, high]);
        assert_eq!(lane.registers[14..16], [low, high]);
        assert_eq!(lane.registers[16..18], [low, high]);
        assert_eq!(lane.registers[19], low);
        assert_eq!(lane.registers[40], low);
        assert_eq!(lane.registers[41], 0);
        assert_eq!(lane.registers[44..48], [low, high, signed, !high]);
    }

    for (local, base) in [
        ([16, 64], stack - 0x20), // Between the low and high allocations.
        ([16, 64], stack + 1),    // A misaligned wide spill.
        ([16, 64], stack + 0x28), // Beyond the end of the window.
        ([16, 0], stack),         // No high allocation.
    ] {
        let mut grid = Grid::new(program, ConstantBanks::default(), [1; 3], [1; 3], 0, [1; 3])
            .unwrap()
            .with_thread_local_memory(local, None)
            .unwrap();
        grid.ctas[0].lanes[0].registers[1] = base;
        assert!(grid.step(&memory, &mut 1).is_err());
    }
}
