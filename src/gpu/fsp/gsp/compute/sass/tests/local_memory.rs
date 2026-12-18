/* SPDX-License-Identifier: MIT */

use super::*;

#[test]
fn thread_local_and_generic_addresses_read_the_calling_lanes_stack() {
    let model = Model::RTX_5090;
    let framebuffer = File::from(memfd_create("gpu-local-memory", MemfdFlags::CLOEXEC).unwrap());
    let bar = Bar2::new(framebuffer, model);
    let dma = DmaMappings::default();
    let memory = Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
    let window = 0x1000_0000u64;
    let mut constants = vec![0; 0x300];
    constants[0x2f8..0x300].copy_from_slice(&window.to_le_bytes());
    let mut grid = Grid::new(0, constants, [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
    grid.set_local_memory(0, 0x800);

    let stack_pointer = LOCAL_WINDOW_BYTES - 0x400;
    for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
        lane.registers[1] = stack_pointer as u32;
        lane.registers[2] = 0x1234_5678 + index as u32;
        set_pair(
            &mut lane.registers,
            4,
            window + (stack_pointer + 0x58) as u64,
        )
        .unwrap();
    }
    for (slot, (low, high)) in grid.entry_instructions.iter_mut().zip([
        (0x0000_5802_0100_7387, 0x0001_e800_0010_0800), // STL [R1+0x58], R2
        (0x0000_0004_0400_7980, 0x0010_2600_0c10_1900), // LD.E R0, desc[UR4][R4.64]
        (0x0000_5800_0107_7983, 0x000f_6200_0010_0800), // LDL R7, [R1+0x58]
    ]) {
        *slot = Some(CachedInstruction::Encoded { low, high });
    }
    let mut budget = 6;
    assert!(!grid.step(&memory, &mut budget).unwrap());
    assert_eq!(budget, 0);
    for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
        assert_eq!(lane.registers[0], 0x1234_5678 + index as u32);
        assert_eq!(lane.registers[7], lane.registers[0]);
    }
    assert!(grid
        .local_memory
        .bytes(&mut Vec::new(), stack_pointer - 0x404, 4)
        .is_err());
}
