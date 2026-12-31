/* SPDX-License-Identifier: MIT */

use std::{collections::BTreeMap, io};

use super::{
    cluster::local_shared_range, cta::Cta, invalid, pair, read_staged_global_bytes, set_pair,
    Memory, StagedWrites, ZERO_REGISTER,
};

const AXES: usize = 5;
const WORD_BYTES: usize = size_of::<u32>();

// Blackwell tiled INT32 descriptor emitted by cuTensorMapEncodeTiled for
// no interleave, no swizzle, zero fill, no L2 promotion, and unit element strides.
struct TensorMap {
    dimensions: [u64; AXES],
    strides: [u64; AXES],
    shape: [usize; AXES],
    base: u64,
    tile_bytes: usize,
}

impl TensorMap {
    fn decode(data: &[u8; 128], rank: usize) -> io::Result<Self> {
        let word = |offset| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
        if !(1..=AXES).contains(&rank) || data[52..55] != [0; 3] {
            return Err(invalid("Unsupported Blackwell tensor map format"));
        }
        let format = 0x180 | ((rank - 1) as u32) << 4;
        // The stock encoder sets bit 21 for the rank-two contiguous row layout.
        let packed_rows = rank == 2 && word(8) == (format | 1 << 21);
        if word(8) != format && !packed_rows {
            return Err(invalid("Unsupported Blackwell tensor map format"));
        }

        let base = u64::from_le_bytes(data[..8].try_into().unwrap());
        let high_strides = u16::from_le_bytes(data[28..30].try_into().unwrap());
        let mut dimensions = [1; AXES];
        let mut strides = [WORD_BYTES as u64; AXES];
        let mut shape = [1; AXES];
        for axis in 0..rank {
            dimensions[axis] = u64::from(word(32 + 4 * axis)) + 1;
            shape[axis] = usize::from(data[55 + axis]) + 1;
            if axis > 0 {
                let high = u64::from((high_strides >> (4 * (axis - 1))) & 15);
                let low = u64::from(word(12 + 4 * (axis - 1)));
                strides[axis] = ((high << 32) | low) * 16;
            }
        }
        let tile_bytes = shape
            .iter()
            .copied()
            .try_fold(WORD_BYTES, usize::checked_mul)
            .filter(|&bytes| bytes == word(64) as usize)
            .ok_or_else(|| invalid("Invalid Blackwell tensor tile size"))?;
        if !base.is_multiple_of(16) || strides[..rank].contains(&0) {
            return Err(invalid("Invalid Blackwell tensor map address or stride"));
        }
        if packed_rows && strides[1] != dimensions[0] * WORD_BYTES as u64 {
            return Err(invalid("Invalid packed Blackwell tensor row stride"));
        }
        Ok(Self {
            dimensions,
            strides,
            shape,
            base,
            tile_bytes,
        })
    }

    fn element_address(&self, origin: [i32; AXES], mut index: usize) -> io::Result<Option<u64>> {
        let mut address = self.base;
        for (axis, origin) in origin.into_iter().enumerate() {
            let position = i64::from(origin) + (index % self.shape[axis]) as i64;
            index /= self.shape[axis];
            if position < 0 || position as u64 >= self.dimensions[axis] {
                return Ok(None);
            }
            address = (position as u64)
                .checked_mul(self.strides[axis])
                .and_then(|offset| address.checked_add(offset))
                .ok_or_else(|| invalid("Blackwell tensor map address wraps"))?;
        }
        Ok(Some(address))
    }
}

#[derive(Clone, Copy)]
pub(super) enum BarrierArrival {
    One,
    Drop,
    Expect(u8),
    Count(u8),
}

#[derive(Clone, Copy)]
pub(super) enum BarrierReduction {
    Count,
    ArriveExpect,
    Expect,
    Complete,
}

#[derive(Clone, Copy)]
pub(super) enum TensorInstruction {
    InitializeBarrier {
        address: u8,
        offset: i32,
        state: u8,
    },
    Arrive {
        dst: u8,
        address: u8,
        offset: i32,
        arrival: BarrierArrival,
        uniform_address: bool,
    },
    CompleteAsyncCopy {
        address: u8,
        offset: i32,
    },
    TryWait {
        dst: usize,
        address: u8,
        offset: i32,
        token: u8,
        uniform_address: bool,
    },
    Copy {
        rank: usize,
        shared: u8,
        descriptor: u8,
        load: bool,
    },
}

pub(super) struct TransactionBarrier {
    cluster: bool,
    arrivals: u32,
    pending_arrivals: u32,
    pending_bytes: i64,
    phase: u32,
}

impl TransactionBarrier {
    fn initialize(state: u64) -> io::Result<Self> {
        const FIELD_BITS: u32 = 20;
        const RANGE: u32 = 1 << FIELD_BITS;
        let initial = (state as u32 >> 1) & (RANGE - 1);
        // SM120 cluster barriers set bit zero. Both copies of the encoded
        // arrival count must still agree and all reserved bits must be clear.
        if state & !1 != (u64::from(initial) << 43) | (u64::from(initial) << 1) || initial == 0 {
            return Err(invalid("Unsupported Blackwell barrier initialization"));
        }
        let arrivals = RANGE - initial;
        Ok(Self {
            cluster: state & 1 != 0,
            arrivals,
            pending_arrivals: arrivals,
            pending_bytes: 0,
            phase: 0,
        })
    }

    fn arrive(&mut self, count: u32, bytes: u32) -> io::Result<u32> {
        if count == 0 {
            return Err(invalid("Blackwell barrier arrival count must be positive"));
        }
        let phase = self.phase;
        self.pending_arrivals = self
            .pending_arrivals
            .checked_sub(count)
            .ok_or_else(|| invalid("Blackwell tensor barrier has too many arrivals"))?;
        self.update_transactions(i64::from(bytes))?;
        Ok(phase)
    }

    fn arrive_and_drop(&mut self) -> io::Result<u32> {
        // OPTOUT counts as one arrival now and reduces the expected
        // participant count before the next phase can start.
        if self.pending_arrivals == 0 || self.arrivals == 0 {
            return Err(invalid("Blackwell tensor barrier has too many arrivals"));
        }
        self.arrivals -= 1;
        self.arrive(1, 0)
    }

    fn update_transactions(&mut self, bytes: i64) -> io::Result<()> {
        self.pending_bytes += bytes;
        // A synchronous tensor load can complete before the issuing thread
        // contributes its expected transaction count to the current phase.
        if !(-(1 << 20) + 1..1 << 20).contains(&self.pending_bytes) {
            return Err(invalid(
                "Blackwell tensor barrier transaction count exceeds its range",
            ));
        }
        if self.pending_arrivals == 0 && self.pending_bytes == 0 {
            self.phase = self.phase.wrapping_add(1);
            self.pending_arrivals = self.arrivals;
        }
        Ok(())
    }
}

fn ensure_transaction_barrier(
    barriers: &mut BTreeMap<usize, TransactionBarrier>,
    shared: &[u8],
    offset: usize,
) -> io::Result<()> {
    if barriers.contains_key(&offset) {
        return Ok(());
    }
    // CUB initializes a SYNCS barrier with STS.64 in shared memory.
    let state = shared
        .get(offset..offset + 8)
        .ok_or_else(|| invalid("Blackwell tensor barrier exceeds shared memory"))?;
    let state = u64::from_le_bytes(state.try_into().unwrap());
    barriers.insert(offset, TransactionBarrier::initialize(state)?);
    Ok(())
}

impl Cta {
    pub(super) fn reduce_barrier(
        &mut self,
        offset: usize,
        remote: bool,
        operation: BarrierReduction,
        argument: u32,
    ) -> io::Result<()> {
        ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, offset)?;
        let barrier = self.tensor_barriers.get_mut(&offset).unwrap();
        if remote && !barrier.cluster {
            return Err(invalid("Remote arrival requires a cluster barrier"));
        }
        match operation {
            BarrierReduction::Count => barrier.arrive(argument, 0).map(drop),
            BarrierReduction::ArriveExpect => barrier.arrive(1, argument).map(drop),
            BarrierReduction::Expect => barrier.update_transactions(i64::from(argument)),
            BarrierReduction::Complete => barrier.update_transactions(-i64::from(argument)),
        }
    }

    pub(super) fn complete_cluster_launch_control(
        &mut self,
        result_address: u32,
        barrier_address: u32,
        response: [u32; 4],
        rank: u32,
    ) -> io::Result<()> {
        let result = local_shared_range(result_address, 0, 0, 16, rank)?;
        let barrier = local_shared_range(barrier_address, 0, 0, 8, rank)?;
        if result.end > self.shared.len() || barrier.end > self.shared.len() {
            return Err(invalid("Cluster launch control exceeds shared memory"));
        }
        if result.start < barrier.end && barrier.start < result.end {
            return Err(invalid(
                "Cluster launch control result overlaps its barrier",
            ));
        }
        ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, barrier.start)?;
        for (word, value) in self.shared[result].chunks_exact_mut(4).zip(response) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        self.tensor_barriers
            .get_mut(&barrier.start)
            .unwrap()
            .update_transactions(-16)
    }

    pub(super) fn execute_tensor(
        &mut self,
        instruction: TensorInstruction,
        thread: usize,
        first_lane: bool,
        rank: u32,
        memory: &Memory<'_>,
        writes: &mut StagedWrites,
    ) -> io::Result<()> {
        let lane = &mut self.lanes[thread];
        match instruction {
            TensorInstruction::InitializeBarrier {
                address,
                offset,
                state,
            } if first_lane => {
                let address = lane.uniform[usize::from(address)];
                let offset = local_shared_range(address, 0, offset, 8, rank)?;
                if offset.end > self.shared.len() {
                    return Err(invalid("Blackwell tensor barrier exceeds shared memory"));
                }
                let state = pair(&lane.uniform, state)?;
                self.tensor_barriers
                    .insert(offset.start, TransactionBarrier::initialize(state)?);
            }
            TensorInstruction::Arrive {
                dst,
                address,
                offset,
                arrival,
                uniform_address,
            } => {
                let address = if uniform_address {
                    lane.uniform[usize::from(address)]
                } else {
                    lane.registers[usize::from(address)]
                };
                // ART0 can read the same register pair that receives the token.
                let (count, bytes) = match arrival {
                    BarrierArrival::One | BarrierArrival::Drop => (1, 0),
                    BarrierArrival::Expect(reg) => (1, lane.registers[usize::from(reg)]),
                    BarrierArrival::Count(reg) => (lane.registers[usize::from(reg)], 0),
                };
                let offset = local_shared_range(address, 0, offset, 8, rank)?.start;
                ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, offset)?;
                let barrier = self
                    .tensor_barriers
                    .get_mut(&offset)
                    .ok_or_else(|| invalid("Blackwell tensor barrier was not initialized"))?;
                // PHASECHK reads the returned phase parity from bit 31 of
                // the high result register, including after a phase rollover.
                let phase = if matches!(arrival, BarrierArrival::Drop) {
                    barrier.arrive_and_drop()?
                } else {
                    barrier.arrive(count, bytes)?
                };
                let token = u64::from(phase & 1) << 63;
                if bytes != 0 && lane.completed_bulk_copy_bytes == bytes as usize {
                    // The SASS bulk copy is synchronous in this interpreter.
                    // Retire its expected transaction bytes at this arrival.
                    barrier.update_transactions(-i64::from(bytes))?;
                    lane.completed_bulk_copy_bytes = 0;
                }
                if dst != ZERO_REGISTER {
                    set_pair(&mut lane.registers, dst, token)?;
                }
            }
            TensorInstruction::CompleteAsyncCopy { address, offset } => {
                let address = lane.uniform[usize::from(address)];
                let offset = local_shared_range(address, 0, offset, 8, rank)?.start;
                ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, offset)?;
                // The LDGSTS completion signal retires one transaction.
                self.tensor_barriers
                    .get_mut(&offset)
                    .unwrap()
                    .update_transactions(-1)?;
            }
            TensorInstruction::TryWait {
                dst,
                address,
                offset,
                token,
                uniform_address,
            } => {
                let address = if uniform_address {
                    lane.uniform[usize::from(address)]
                } else {
                    lane.registers[usize::from(address)]
                };
                let offset = local_shared_range(address, 0, offset, 8, rank)?.start;
                ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, offset)?;
                let barrier = self
                    .tensor_barriers
                    .get(&offset)
                    .ok_or_else(|| invalid("Blackwell tensor barrier was not initialized"))?;
                let token_value = lane.registers[usize::from(token)];
                // PHASECHK encodes the parity operand in bit 31 of the source register.
                lane.predicates[dst] = token_value >> 31 != (barrier.phase & 1);
            }
            TensorInstruction::Copy {
                rank: dimensions,
                shared,
                descriptor,
                load,
            } if first_lane => {
                let address = pair(&lane.uniform, descriptor)?;
                if !address.is_multiple_of(64) {
                    return Err(invalid("Unaligned Blackwell tensor map address"));
                }
                let mut data = [0; 128];
                read_staged_global_bytes(memory, writes, address, &mut data)?;
                let map = TensorMap::decode(&data, dimensions)?;
                // Coordinates follow the shared address and, for loads, its barrier address.
                let first_coordinate = usize::from(shared) + if load { 2 } else { 1 };
                let coordinates = lane
                    .uniform
                    .get(first_coordinate..first_coordinate + dimensions)
                    .ok_or_else(|| invalid("Invalid Blackwell tensor coordinate registers"))?;
                let mut origin = [0; AXES];
                for (dst, &src) in origin.iter_mut().zip(coordinates) {
                    *dst = src as i32;
                }
                let shared_address = lane.uniform[usize::from(shared)];
                let start = local_shared_range(shared_address, 0, 0, 16, rank)?.start;
                let end = start
                    .checked_add(map.tile_bytes)
                    .ok_or_else(|| invalid("Blackwell tensor tile address wraps"))?;
                let barrier_offset = if load {
                    let barrier_address = *lane
                        .uniform
                        .get(usize::from(shared) + 1)
                        .ok_or_else(|| invalid("Invalid Blackwell tensor barrier register"))?;
                    let offset = local_shared_range(barrier_address, 0, 0, 8, rank)?.start;
                    ensure_transaction_barrier(&mut self.tensor_barriers, &self.shared, offset)?;
                    Some(offset)
                } else {
                    None
                };
                let tile = self
                    .shared
                    .get_mut(start..end)
                    .ok_or_else(|| invalid("Blackwell tensor tile exceeds shared memory"))?;

                if load {
                    let offset = barrier_offset.unwrap();
                    let barrier = self
                        .tensor_barriers
                        .get_mut(&offset)
                        .ok_or_else(|| invalid("Blackwell tensor barrier was not initialized"))?;
                    for (index, word) in tile.chunks_exact_mut(WORD_BYTES).enumerate() {
                        if let Some(address) = map.element_address(origin, index)? {
                            read_staged_global_bytes(memory, writes, address, word)?;
                        } else {
                            word.fill(0);
                        }
                    }
                    barrier.update_transactions(-(map.tile_bytes as i64))?;
                } else {
                    for (index, word) in tile.chunks_exact(WORD_BYTES).enumerate() {
                        if let Some(address) = map.element_address(origin, index)? {
                            let value = u32::from_le_bytes(word.try_into().unwrap());
                            writes.stage(address, &[value])?;
                        }
                    }
                }
            }
            TensorInstruction::InitializeBarrier { .. } | TensorInstruction::Copy { .. } => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Grid, Instruction, Lane};
    use super::*;

    use crate::dma::DmaMappings;
    use crate::gpu::bar2::allocate_framebuffer;
    use crate::gpu::{
        bar2::{Bar2, VirtualDirectory},
        Model,
    };

    #[test]
    fn released_merge_uniform_setup_reads_up0_instead_of_p0() {
        for (low, high) in [
            (0x0000_0000_0007_09c3, 0x000e_6200_0000_8800), // @UP0 S2UR UR7
            (0x0000_0400_0006_0882, 0x000f_e200_0000_0000), // @UP0 UMOV UR6, 0x400
            (0x0000_000b_0405_0899, 0x000f_e200_0800_06ff), // @UP0 USHF.L.U32 UR5
            (0x0000_0006_0706_0291, 0x002f_e200_0f8e_c0ff), // @UP0 ULEA UR6
            (0x0078_4004_06ff_05b2, 0x0022_a200_0800_0100), // @UP0 SYNCS.EXCH.64
            (0x0000_0000_0400_03ca, 0x004f_d800_0800_0000), // @UP0 UGETNEXTWORKID.SELFCAST
        ] {
            let decoded = Instruction::decode(low, high).unwrap();
            assert!(decoded.uniform_predicate, "opcode {:#x}", low as u16);
            let mut lane = Lane::default();
            lane.predicates[0] = false;
            lane.uniform_predicates[0] = true;
            assert!(lane.enabled(decoded), "opcode {:#x}", low as u16);
            lane.predicates[0] = true;
            lane.uniform_predicates[0] = false;
            assert!(!lane.enabled(decoded), "opcode {:#x}", low as u16);
        }
    }

    #[test]
    fn tensor_transactions_hold_and_reset_the_barrier_phase() {
        let encoded = 0x7fff_f000_001f_fffc;
        for invalid in [
            0,
            1,
            encoded ^ 2,
            encoded | (1 << 28) | 1,
            encoded | (1 << 63),
        ] {
            assert!(TransactionBarrier::initialize(invalid).is_err());
        }
        let mut barrier = TransactionBarrier::initialize(encoded).unwrap();
        barrier.update_transactions(-128).unwrap();
        assert_eq!(barrier.arrive(1, 128).unwrap(), 0);
        assert_eq!(barrier.phase, 0);
        assert_eq!(barrier.arrive(1, 0).unwrap(), 0);
        assert_eq!(barrier.phase, 1);
        assert_eq!(barrier.arrive(1, 128).unwrap(), 1);
        assert_eq!(barrier.arrive(1, 0).unwrap(), 1);
        assert_eq!(barrier.phase, 1);
        barrier.update_transactions(-128).unwrap();
        assert_eq!(barrier.phase, 2);
        assert!(barrier.arrive(0, 0).is_err());
        assert!(barrier.arrive(3, 0).is_err());
        assert_eq!(barrier.arrive(2, 0).unwrap(), 2);
        assert_eq!(barrier.phase, 3);
        assert_eq!(barrier.arrive(1, 128).unwrap(), 3);
        assert_eq!(barrier.arrive_and_drop().unwrap(), 3);
        assert!(barrier.arrive_and_drop().is_err());
        barrier.update_transactions(-128).unwrap();
        assert_eq!(barrier.arrive(1, 0).unwrap(), 4);
        assert_eq!(barrier.phase, 5);
    }

    fn execute_barrier(grid: &mut Grid, memory: &Memory, low: u64, high: u64) -> io::Result<()> {
        let instruction = Instruction::decode(low, high)?.instruction;
        match instruction {
            Instruction::Tensor(op) => grid.ctas[grid.rank].execute_tensor(
                op,
                0,
                true,
                grid.rank as u32,
                memory,
                &mut grid.writes,
            ),
            _ => grid.execute_cluster_instruction(instruction, 0, 1),
        }
    }

    #[test]
    fn remote_arrivals_and_transactions_advance_only_the_owning_barrier() {
        let model = Model::RTX_5090;
        let bar = Bar2::new(
            allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
            model,
        );
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 32, [2, 1, 1]).unwrap();
        // Exercise both directions, including a remote address whose rank bits are zero.
        for owner in [0, 1] {
            let sender = 1 - owner;
            let address = (owner as u32) << 24 | 16;
            let lane = &mut grid.ctas[owner].lanes[0];
            lane.uniform[6] = address;
            set_pair(&mut lane.uniform, 4, 0x7fff_e800_001f_fffb).unwrap();
            grid.rank = owner;
            execute_barrier(&mut grid, &memory, 0x0000_0004_06ff_75b2, 0x0800_0100).unwrap();
            grid.rank = sender;
            let lane = &mut grid.ctas[sender].lanes[0];
            // Publish the value through the mapped shared pointer before signaling.
            set_pair(
                &mut lane.uniform,
                4,
                0xffff_ffff_0000_0000 | u64::from(address + 8),
            )
            .unwrap();
            lane.registers[0] = 42;
            execute_barrier(&mut grid, &memory, 0x0000_0000_ff00_7985, 0x0810_0904).unwrap();
            let lane = &mut grid.ctas[sender].lanes[0];
            lane.registers[19] = address;
            lane.registers[0] = 16;
            lane.registers[2] = 3;
            // A0TR announces 16 bytes, ART0 supplies all three arrivals.
            execute_barrier(&mut grid, &memory, 0x0000_0000_13ff_79a7, 0x0830_04ff).unwrap();
            execute_barrier(&mut grid, &memory, 0x0000_0002_13ff_79a7, 0x0850_04ff).unwrap();
            let barrier = &grid.ctas[owner].tensor_barriers[&16];
            assert_eq!(barrier.pending_arrivals, 0);
            assert_eq!(barrier.pending_bytes, 16);
            assert_eq!(barrier.phase, 0);
            // A0TX completes the bytes. Phase one must reload the original count.
            execute_barrier(&mut grid, &memory, 0x0000_0000_13ff_79a7, 0x0840_04ff).unwrap();
            let barrier = &grid.ctas[owner].tensor_barriers[&16];
            assert_eq!(barrier.pending_arrivals, 3);
            assert_eq!(barrier.pending_bytes, 0);
            assert_eq!(barrier.phase, 1);
            assert_eq!(grid.ctas[owner].shared[24..28], 42u32.to_le_bytes());
            // Combine a uniform single arrival with a register arrival and expected bytes.
            grid.ctas[sender].lanes[0].uniform[4] = address;
            execute_barrier(&mut grid, &memory, 0x0000_00ff_ffff_79a7, 0x0810_0404).unwrap();
            execute_barrier(&mut grid, &memory, 0x0000_00ff_13ff_79a7, 0x0810_04ff).unwrap();
            execute_barrier(&mut grid, &memory, 0x0000_0000_13ff_79a7, 0x0800_04ff).unwrap();
            assert_eq!(grid.ctas[owner].tensor_barriers[&16].phase, 1);
            execute_barrier(&mut grid, &memory, 0x0000_0000_13ff_79a7, 0x0840_04ff).unwrap();
            assert_eq!(grid.ctas[owner].tensor_barriers[&16].phase, 2);
            assert!(grid.ctas[sender].tensor_barriers.is_empty());
            grid.ctas[owner].tensor_barriers.clear();
        }
    }

    #[test]
    fn cluster_reductions_reject_invalid_targets_and_local_only_barriers() {
        let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 32, [2, 1, 1]).unwrap();
        grid.rank = 1;
        let op = Instruction::decode(0x0000_00ff_13ff_79a7, 0x0810_04ff)
            .unwrap()
            .instruction;
        let local = TransactionBarrier::initialize(0x7fff_f800_001f_fffe).unwrap();
        grid.ctas[0].tensor_barriers.insert(16, local);
        for invalid in [16, 17, 32, 2 << 24 | 16] {
            grid.ctas[1].lanes[0].registers[19] = invalid;
            assert!(grid.execute_cluster_instruction(op, 0, 1).is_err());
        }
        assert_eq!(grid.ctas[0].tensor_barriers[&16].phase, 0);
        let cluster = TransactionBarrier::initialize(0x7fff_f800_001f_ffff).unwrap();
        grid.ctas[0].tensor_barriers.insert(16, cluster);
        grid.ctas[0].exit(0, 1).unwrap();
        grid.ctas[1].lanes[0].registers[19] = 16;
        assert!(grid.execute_cluster_instruction(op, 0, 1).is_err());
    }

    #[test]
    fn counted_arrivals_and_completions_return_the_previous_phase() {
        let model = Model::RTX_5090;
        let bar = Bar2::new(
            allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
            model,
        );
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 32, [1; 3]).unwrap();
        let state = 0x7fff_f000_001f_fffcu64; // Two arrivals per phase.
        grid.ctas[0].shared[16..24].copy_from_slice(&state.to_le_bytes());
        grid.ctas[0].lanes[0].uniform[6] = 16;
        grid.ctas[0].lanes[0].registers[0] = 17;
        grid.ctas[0].lanes[0].registers[2] = 2;
        // ART0 consumes R2 before writing the token back into R2:R3.
        execute_barrier(
            &mut grid,
            &memory,
            0x0000_0002_ff02_79a7,
            0x000e_a200_0850_0006,
        )
        .unwrap();
        assert_eq!(pair(&grid.ctas[0].lanes[0].registers, 2).unwrap(), 0);
        assert_eq!(grid.ctas[0].tensor_barriers[&16].phase, 1);
        execute_barrier(
            &mut grid,
            &memory,
            0x0000_0000_ff02_79a7,
            0x000e_6200_0800_0006,
        )
        .unwrap();
        assert_eq!(pair(&grid.ctas[0].lanes[0].registers, 2).unwrap(), 1 << 63);
        execute_barrier(
            &mut grid,
            &memory,
            0x0000_00ff_ffff_79a7,
            0x000f_e200_0810_0406,
        )
        .unwrap();
        assert_eq!(grid.ctas[0].tensor_barriers[&16].pending_arrivals, 0);
        assert_eq!(grid.ctas[0].tensor_barriers[&16].pending_bytes, 17);
        execute_barrier(
            &mut grid,
            &memory,
            0x0000_0000_ffff_79a7,
            0x0001_e200_0840_0406,
        )
        .unwrap();
        assert_eq!(grid.ctas[0].tensor_barriers[&16].phase, 2);
        assert_eq!(grid.ctas[0].tensor_barriers[&16].pending_arrivals, 2);
    }

    #[test]
    fn async_copy_transaction_counts_without_a_thread_arrival() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 64, [1; 3]).unwrap();
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        grid.ctas[0].shared[8..16].copy_from_slice(&state.to_le_bytes());
        grid.ctas[0].shared[16..24].copy_from_slice(&state.to_le_bytes());
        grid.ctas[0].lanes[0].uniform[6] = 32;
        grid.ctas[0].lanes[0].registers[0] = 8;
        // Both uniform operations address the same barrier as [R0+URZ+8].
        for (low, high, pending) in [
            (0xffff_f0ff_ffff_79a7, 0x000f_e200_0820_0406, 1),
            (0xffff_f000_ff00_79b0, 0x000f_e200_0800_2a06, 0),
        ] {
            execute_barrier(&mut grid, &memory, low, high).unwrap();
            assert_eq!(grid.ctas[0].tensor_barriers[&0x10].pending_bytes, pending);
            assert_eq!(grid.ctas[0].tensor_barriers[&0x10].pending_arrivals, 1);
        }
        // SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R0+URZ+8], RZ.
        for (base, valid) in [(8, true), (9, false), (56, false)] {
            grid.ctas[0].lanes[0].registers[0] = base;
            let result = execute_barrier(
                &mut grid,
                &memory,
                0x0000_08ff_00ff_79a7,
                0x0003_e200_0810_00ff,
            );
            assert_eq!(result.is_ok(), valid);
            assert_eq!(grid.ctas[0].tensor_barriers[&16].phase, 1);
            assert_eq!(grid.ctas[0].tensor_barriers.len(), 1);
        }
    }

    #[test]
    fn cluster_response_and_uniform_arrival_complete_one_transaction() {
        // UGETNEXTWORKID writes 16 bytes before the elected lane announces
        // that transaction with SYNCS.ARRIVE.TRANS64 [UR4], R0.
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut cta = Cta::new(1, 64, 0);
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        cta.shared[0x10..0x18].copy_from_slice(&state.to_le_bytes());
        cta.complete_cluster_launch_control(0x20, 0x10, [1, 0, 1, 0], 0)
            .unwrap();
        assert_eq!(cta.tensor_barriers[&0x10].pending_bytes, -16);

        let decoded = Instruction::decode(0x0000_0000_ffff_79a7, 0x0005_e200_0800_0004).unwrap();
        let Instruction::Tensor(arrive) = decoded.instruction else {
            panic!("uniform transaction arrival did not decode");
        };
        cta.lanes[0].uniform[4] = 0x10;
        cta.lanes[0].registers[0] = 16;
        cta.execute_tensor(arrive, 0, true, 0, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(cta.tensor_barriers[&0x10].phase, 1);
        assert_eq!(cta.tensor_barriers[&0x10].pending_bytes, 0);
    }

    #[test]
    fn released_merge_by_key_initializes_the_offset_uniform_barrier() {
        // @UP0 SYNCS.EXCH.64 URZ, [UR6+0x1e40], UR4.
        let decoded = Instruction::decode(0x001e_4004_06ff_05b2, 0x0022_a400_0800_0100).unwrap();
        let Instruction::Tensor(instruction) = decoded.instruction else {
            panic!("SYNCS.EXCH.64 did not decode as a tensor instruction");
        };
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut cta = Cta::new(1, 0x2000, 0);
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        set_pair(&mut cta.lanes[0].uniform, 4, state).unwrap();
        cta.lanes[0].uniform[6] = 0x10;
        cta.execute_tensor(
            instruction,
            0,
            true,
            0,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert!(cta.tensor_barriers.contains_key(&0x1e50));
        assert!(!cta.tensor_barriers.contains_key(&0x10));
    }

    #[test]
    fn released_merge_by_key_arrives_at_the_offset_barrier() {
        // @P0 SYNCS.ARRIVE.TRANS64 RZ, [R9+URZ+0x1e40], R42.
        let decoded = Instruction::decode(0x001e_402a_09ff_09a7, 0x0003_e200_0800_00ff).unwrap();
        let Instruction::Tensor(instruction) = decoded.instruction else {
            panic!("SYNCS.ARRIVE.TRANS64 did not decode as a tensor instruction");
        };
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut cta = Cta::new(1, 0x2000, 0);
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        cta.shared[0x1e50..0x1e58].copy_from_slice(&state.to_le_bytes());
        cta.lanes[0].registers[9] = 0x10;
        cta.lanes[0].registers[42] = 160;
        cta.lanes[0].completed_bulk_copy_bytes = 160;
        cta.execute_tensor(
            instruction,
            0,
            true,
            0,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert_eq!(cta.tensor_barriers[&0x1e50].phase, 1);
        assert_eq!(cta.tensor_barriers[&0x1e50].pending_bytes, 0);
        assert!(!cta.tensor_barriers.contains_key(&0x10));
    }

    #[test]
    fn released_merge_by_key_checks_the_offset_barrier_phase() {
        // R580 uses R0/R7 and R620 uses R9/R2 for the same phase check.
        let encodings = [
            (0x001e_4007_0000_75a7, 0usize, 7usize),
            (0x001e_4002_0900_75a7, 9, 2),
        ];
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let initial = (1u64 << 20) - 1;
        let state = (initial << 43) | (initial << 1);
        for (low, address, token) in encodings {
            let decoded = Instruction::decode(low, 0x000e_2400_0804_11ff).unwrap();
            let Instruction::Tensor(instruction) = decoded.instruction else {
                panic!("SYNCS.PHASECHK.TRANS64.TRYWAIT did not decode");
            };
            let mut cta = Cta::new(1, 0x2000, 0);
            cta.lanes[0].registers[address] = 0x10;
            let barrier = TransactionBarrier::initialize(state).unwrap();
            cta.tensor_barriers.insert(0x1e50, barrier);
            for (phase, parity, ready) in [
                (0, 0, false),
                (0, 0x8000_0000, true),
                (1, 0, true),
                (1, 0x8000_0000, false),
                (2, 0, false),
                (2, 0x8000_0000, true),
                (3, 0, true),
                (3, 0x8000_0000, false),
            ] {
                while cta.tensor_barriers[&0x1e50].phase < phase {
                    cta.tensor_barriers
                        .get_mut(&0x1e50)
                        .unwrap()
                        .arrive(1, 0)
                        .unwrap();
                }
                cta.lanes[0].registers[token] = parity;
                cta.execute_tensor(
                    instruction,
                    0,
                    true,
                    0,
                    &memory,
                    &mut StagedWrites::default(),
                )
                .unwrap();
                assert_eq!(
                    cta.lanes[0].predicates[2], ready,
                    "phase {phase}, parity {parity:#x}"
                );
            }
            assert!(!cta.tensor_barriers.contains_key(&0x10));
        }
    }

    #[test]
    fn synchronous_bulk_copy_retires_expected_barrier_bytes() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut cta = Cta::new(1, 32, 0);
        let initial = (1u64 << 20) - 1;
        let encoded = (initial << 43) | (initial << 1);
        cta.shared[16..24].copy_from_slice(&encoded.to_le_bytes());
        cta.lanes[0].registers[0] = 16;
        cta.lanes[0].registers[2] = 160;
        cta.lanes[0].completed_bulk_copy_bytes = 160;
        let mut writes = StagedWrites::default();

        cta.execute_tensor(
            TensorInstruction::Arrive {
                dst: ZERO_REGISTER,
                address: 0,
                offset: 0,
                arrival: BarrierArrival::Expect(2),
                uniform_address: false,
            },
            0,
            true,
            0,
            &memory,
            &mut writes,
        )
        .unwrap();

        assert_eq!(cta.tensor_barriers[&16].phase, 1);
        assert_eq!(cta.tensor_barriers[&16].pending_bytes, 0);
        assert_eq!(cta.lanes[0].completed_bulk_copy_bytes, 0);

        let returned = Instruction::decode(0x0000_00ff_0304_79a7, 0x000e_6400_0810_00ff)
            .unwrap()
            .instruction;
        let Instruction::Tensor(returned) = returned else {
            panic!("Returned barrier arrival did not decode");
        };
        cta.lanes[0].registers[3] = 16;
        cta.execute_tensor(returned, 0, true, 0, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&cta.lanes[0].registers, 4).unwrap(), 1u64 << 63);
        assert_eq!(cta.tensor_barriers[&16].phase, 2);
        cta.lanes[0].uniform[4] = 16;
        let completed = Instruction::decode(0x0000_0000_ff00_79b0, 0x000f_e200_0800_2a04)
            .unwrap()
            .instruction;
        let Instruction::Tensor(completed) = completed else {
            panic!("LDGSTS barrier completion did not decode");
        };
        cta.execute_tensor(completed, 0, true, 0, &memory, &mut writes)
            .unwrap();
        assert_eq!(cta.tensor_barriers[&16].phase, 2);
        cta.execute_tensor(
            TensorInstruction::TryWait {
                dst: 0,
                address: 3,
                offset: 0,
                token: 5,
                uniform_address: false,
            },
            0,
            true,
            0,
            &memory,
            &mut writes,
        )
        .unwrap();
        assert!(cta.lanes[0].predicates[0]);
    }

    #[test]
    fn stock_rank_two_tensor_maps_use_the_encoded_row_stride() {
        for (format, stride_units) in [(0x0020_0190u32, 0x100u32), (0x0000_0190, 0x110)] {
            let words = [
                0x10000,
                0,
                format,
                stride_units,
                0,
                0,
                0,
                0,
                0x3ff,
                0x3ff,
                0,
                0,
                0,
                0x1f00_0000,
                7,
                0,
                0x400,
                0,
                0x10,
            ];
            let mut descriptor = [0; 128];
            for (bytes, word) in descriptor.chunks_exact_mut(4).zip(words) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            let map = TensorMap::decode(&descriptor, 2).unwrap();
            assert_eq!(map.tile_bytes, 32 * 8 * WORD_BYTES);
            assert_eq!(
                map.element_address([4, 4, 0, 0, 0], 32).unwrap(),
                Some(0x10010 + 5 * u64::from(stride_units) * 16)
            );
            assert_eq!(map.element_address([1020, 4, 0, 0, 0], 4).unwrap(), None);
        }
    }

    #[test]
    fn stock_tensor_maps_copy_tiles_and_complete_the_barrier() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x10000;
        let descriptor = 0x4000;
        let contents: Vec<_> = (0..3 * 3 * 13 * 11 * 8u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        for rank in [1, 3, 4, 5] {
            memory.write(address, &contents).unwrap();
            // Tensor map words for the CCCL fixtures, with a test allocation address.
            let mut words = [0u32; 20];
            words[0] = address as u32;
            words[2] = 0x180 | ((rank - 1) as u32) << 4;
            words[16] = 128;
            words[18] = 16;
            let mut expected = Vec::new();
            let origin = if rank == 1 {
                words[8] = 255;
                words[13] = 0x1f00_0000;
                // Half the tile extends past the allocation described by the map.
                expected.extend((240..272).map(|x| (x < 256).then_some(x)));
                [240, 0, 0, 0, 0]
            } else {
                words[3..2 + rank].copy_from_slice(&[2, 22, 286, 858][..rank - 1]);
                words[8..8 + rank].copy_from_slice(&[7, 10, 12, 2, 2][..rank]);
                words[13] = 0x0300_0000;
                words[14] = 0x0301;
                let w = u32::from(rank >= 4);
                let v = if rank == 5 { 2 } else { 0 };
                for z in 1..5 {
                    for y in 5..7 {
                        for x in 4..8 {
                            expected.push(Some((((v * 3 + w) * 13 + z) * 11 + y) * 8 + x));
                        }
                    }
                }
                [4, 5, 1, w, v]
            };
            let mut raw = [0; 128];
            for (target, word) in raw.chunks_exact_mut(4).zip(words) {
                target.copy_from_slice(&word.to_le_bytes());
            }
            memory.write(descriptor, &raw).unwrap();
            let mut cta = Cta::new(1, 256, 0);
            let lane = &mut cta.lanes[0];
            set_pair(&mut lane.uniform, 4, 0x7fff_f800_001f_fffe).unwrap();
            lane.uniform[6] = 128;
            set_pair(&mut lane.uniform, 8, descriptor).unwrap();
            lane.uniform[42..47].copy_from_slice(&origin);
            lane.uniform[41] = 128;
            lane.registers[27] = 128;
            lane.registers[2] = 128;
            let mut writes = StagedWrites::default();

            let init = TensorInstruction::InitializeBarrier {
                address: 6,
                offset: 0,
                state: 4,
            };
            let mode = 0x0800_0000 | ((rank - 1) as u64) << 15;
            let Instruction::Tensor(load) = Instruction::decode(0x0000_0028_0800_75b4, mode)
                .unwrap()
                .instruction
            else {
                panic!("UTMALDG did not decode as a tensor instruction");
            };
            let arrive = TensorInstruction::Arrive {
                dst: 2,
                address: 27,
                offset: 0,
                arrival: BarrierArrival::Expect(2),
                uniform_address: false,
            };
            let wait = TensorInstruction::TryWait {
                dst: 0,
                address: 27,
                offset: 0,
                token: 3,
                uniform_address: false,
            };
            for instruction in [init, load, wait] {
                cta.execute_tensor(instruction, 0, true, 0, &memory, &mut writes)
                    .unwrap();
            }
            assert!(!cta.lanes[0].predicates[0]);
            for instruction in [arrive, wait] {
                cta.execute_tensor(instruction, 0, true, 0, &memory, &mut writes)
                    .unwrap();
            }
            assert!(cta.lanes[0].predicates[0]);
            let mut output = contents.clone();
            for (word, &index) in cta.shared.chunks_exact_mut(4).zip(&expected) {
                assert_eq!(
                    u32::from_le_bytes(word.try_into().unwrap()),
                    index.unwrap_or(0)
                );
                word.copy_from_slice(&(2 * index.unwrap_or(0) + 1).to_le_bytes());
                if let Some(index) = index {
                    let offset = index as usize * WORD_BYTES;
                    output[offset..offset + WORD_BYTES].copy_from_slice(word);
                }
            }
            set_pair(&mut cta.lanes[0].uniform, 6, descriptor).unwrap();
            cta.lanes[0].uniform[8] = 0;
            cta.lanes[0].uniform[9..14].copy_from_slice(&origin);
            let Instruction::Tensor(store) = Instruction::decode(0x0000_0008_0600_73b5, mode)
                .unwrap()
                .instruction
            else {
                panic!("UTMASTG did not decode as a tensor instruction");
            };
            cta.execute_tensor(store, 0, true, 0, &memory, &mut writes)
                .unwrap();
            let mut budget = usize::MAX;
            assert!(writes.validate(&memory, &mut budget).unwrap());
            assert!(writes.publish(&memory, &mut budget).unwrap());
            let mut actual = vec![0; contents.len()];
            memory.read(address, &mut actual).unwrap();
            assert!(actual == output, "unexpected rank {rank} store");
        }
    }
}
