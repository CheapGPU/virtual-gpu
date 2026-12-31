/* SPDX-License-Identifier: MIT */

use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{
    coordinates, invalid, pair, shared_range, Cta, Dispatch, Grid, Instruction, WARP_THREADS,
    ZERO_REGISTER,
};

// Bound the live CTA allocation to the non-portable cluster size of Hopper.
pub(super) const MAX_CTAS_PER_CLUSTER: u32 = 16;
// Generic addresses formed with SR_SWINHI use a window outside GPU virtual memory.
pub(super) const SHARED_WINDOW_HIGH: u32 = u32::MAX;
const SHARED_RANK_SHIFT: u32 = 24;
const SHARED_OFFSET_MASK: u32 = (1 << SHARED_RANK_SHIFT) - 1;

pub(super) fn is_cluster_shared_address(address: u64, ctas: u32) -> bool {
    (address >> 32) as u32 == SHARED_WINDOW_HIGH && (address as u32 >> SHARED_RANK_SHIFT) < ctas
}

impl Grid {
    pub(super) fn finish_cluster(&mut self) {
        let next = if let Some(shared) = &self.next_parallel_cluster {
            claim_cluster(shared, self.blocks, self.ctas.len() as u32).unwrap_or(self.blocks)
        } else {
            let next = self.next_unlaunched;
            self.next_unlaunched = self.next_unlaunched.saturating_add(self.ctas.len() as u32);
            next
        };
        self.activate_cluster(next);
    }

    pub(super) fn activate_cluster(&mut self, block: u32) {
        self.block = block.min(self.blocks);
        if self.block < self.blocks {
            let cluster = coordinates(self.block / self.ctas.len() as u32, self.grid_dimensions);
            let origin: [u32; 3] =
                std::array::from_fn(|axis| cluster[axis] * self.cluster_dimensions[axis]);
            for (rank, cta) in self.ctas.iter_mut().enumerate() {
                cta.reset(self.entry);
                let relative = coordinates(rank as u32, self.cluster_dimensions);
                cta.coordinates = std::array::from_fn(|axis| origin[axis] + relative[axis]);
            }
            self.cluster_phase = 0;
            self.cluster_arrived = 0;
            self.cluster_live = (self.ctas.len() * self.ctas[0].lanes.len()) as u32;
        }
    }

    pub(super) fn cancel_next_cluster(
        &mut self,
        result_address: u32,
        barrier_address: u32,
    ) -> std::io::Result<()> {
        // SELFCAST completes one CTA's barrier. Multi-CTA cancellation
        // would need to coordinate the responses across the cluster.
        if self.ctas.len() != 1 {
            return Err(invalid("Unsupported cluster launch control grid"));
        }
        let next = if let Some(shared) = &self.next_parallel_cluster {
            claim_cluster(shared, self.blocks, 1)
        } else {
            (self.next_unlaunched < self.blocks).then_some(self.next_unlaunched)
        };
        // The query returns X in word zero and the two 16-bit grid
        // coordinates Y and Z in the low and high halves of word one.
        let response = next.map_or([0; 4], |block| {
            let [x, y, z] = coordinates(block, self.grid_dimensions);
            [x, y | (z << 16), 1, 0]
        });
        self.ctas[self.rank].complete_cluster_launch_control(
            result_address,
            barrier_address,
            response,
            self.rank as u32,
        )?;
        if next.is_some() && self.next_parallel_cluster.is_none() {
            self.next_unlaunched += 1;
        }
        Ok(())
    }

    pub(super) fn next_dispatch(&mut self) -> io::Result<Dispatch> {
        if self.ctas.len() == 1 {
            return self.ctas[0].dispatch();
        }
        for _ in 0..self.ctas.len() {
            self.rank = (self.rank + 1) % self.ctas.len();
            if let Some(dispatch) = self.ctas[self.rank].try_dispatch(super::gpu_time_ns) {
                return Ok(dispatch);
            }
        }
        if self.ctas.iter().any(|cta| cta.has_sleeping_lanes()) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Err(invalid("Cluster has no runnable lanes"))
    }

    fn complete_cluster_barrier(&mut self) {
        if self.cluster_arrived != 0 && self.cluster_arrived == self.cluster_live {
            self.cluster_phase += 1;
            self.cluster_arrived = 0;
            for cta in &mut self.ctas {
                cta.complete_cluster_barrier();
            }
        }
    }

    pub(super) fn exit_cluster_lane(&mut self, warp: usize, bit: u32) -> io::Result<()> {
        let thread = warp * WARP_THREADS + bit.trailing_zeros() as usize;
        let cta = &mut self.ctas[self.rank];
        let arrived = cta.lanes[thread].cluster_arrival == Some(self.cluster_phase);
        cta.exit(warp, bit)?;
        self.cluster_arrived -= u32::from(arrived);
        self.cluster_live -= 1;
        self.complete_cluster_barrier();
        Ok(())
    }

    pub(super) fn execute_cluster_instruction(
        &mut self,
        instruction: Instruction,
        warp: usize,
        bit: u32,
    ) -> io::Result<()> {
        let thread = warp * WARP_THREADS + bit.trailing_zeros() as usize;
        let cta = &mut self.ctas[self.rank];
        let lane = &mut cta.lanes[thread];
        match instruction {
            Instruction::ClusterArrive => {
                if lane.cluster_arrival.replace(self.cluster_phase).is_some() {
                    return Err(invalid("Cluster barrier arrival without a previous wait"));
                }
                cta.arrive_cluster(warp, bit);
                self.cluster_arrived += 1;
                self.complete_cluster_barrier();
            }
            Instruction::ClusterWait => {
                let arrival = lane
                    .cluster_arrival
                    .take()
                    .ok_or_else(|| invalid("Cluster barrier wait without an arrival"))?;
                cta.wait_cluster(warp, bit, arrival != self.cluster_phase);
            }
            Instruction::LoadClusterShared { dst, address } => {
                let address = pair(&lane.registers, address)?;
                let value = u32::from_le_bytes(*self.cluster_shared_word(address)?);
                if dst != ZERO_REGISTER {
                    self.ctas[self.rank].lanes[thread].registers[usize::from(dst)] = value;
                }
            }
            Instruction::StoreClusterShared {
                src,
                address,
                uniform_address,
            } => {
                let address = if uniform_address {
                    pair(&lane.uniform, address)?
                } else {
                    pair(&lane.registers, address)?
                };
                let value = lane.registers[usize::from(src)];
                *self.cluster_shared_word(address)? = value.to_le_bytes();
            }
            Instruction::ReduceBarrier {
                address,
                uniform,
                offset,
                operation,
                argument,
            } => {
                let address = lane.registers[usize::from(address)]
                    .wrapping_add(lane.uniform[usize::from(uniform)])
                    .wrapping_add_signed(offset);
                let argument = argument.value(&lane.registers);
                // In a cluster address, a zero rank always names CTA 0, even
                // when the sender is running on a different CTA.
                let remote = (address >> SHARED_RANK_SHIFT) as usize != self.rank;
                let (owner, range) = self.cluster_shared_range(address, 8)?;
                owner.reduce_barrier(range.start, remote, operation, argument)?;
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn cluster_shared_word(&mut self, address: u64) -> io::Result<&mut [u8; 4]> {
        if (address >> 32) as u32 != SHARED_WINDOW_HIGH {
            return Err(invalid("Generic access outside the shared memory window"));
        }
        let (cta, range) = self.cluster_shared_range(address as u32, 4)?;
        Ok((&mut cta.shared[range]).try_into().unwrap())
    }

    fn cluster_shared_range(
        &mut self,
        address: u32,
        width: usize,
    ) -> io::Result<(&mut Cta, Range<usize>)> {
        let rank = (address >> SHARED_RANK_SHIFT) as usize;
        let cta = self
            .ctas
            .get_mut(rank)
            .filter(|cta| !cta.is_done())
            .ok_or_else(|| invalid("Shared memory references an inactive cluster CTA"))?;
        let range = shared_range(address & SHARED_OFFSET_MASK, width)?;
        if range.end > cta.shared.len() {
            return Err(invalid("Cluster shared address exceeds allocation"));
        }
        Ok((cta, range))
    }
}

fn claim_cluster(next: &AtomicU32, limit: u32, stride: u32) -> Option<u32> {
    let mut current = next.load(Ordering::SeqCst);
    loop {
        if current >= limit {
            return None;
        }
        let after = current.saturating_add(stride);
        match next.compare_exchange_weak(current, after, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return Some(current),
            Err(actual) => current = actual,
        }
    }
}

pub(super) fn local_shared_range(
    address: u32,
    uniform: u32,
    offset: i32,
    width: usize,
    rank: u32,
) -> io::Result<Range<usize>> {
    let address = address.wrapping_add(uniform).wrapping_add_signed(offset);
    let tagged_rank = address >> SHARED_RANK_SHIFT;
    if tagged_rank != 0 && tagged_rank != rank {
        return Err(invalid("Local shared access names a different cluster CTA"));
    }
    shared_range(address & SHARED_OFFSET_MASK, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn initial_barrier() -> [u8; 8] {
        let initial = (1u64 << 20) - 1;
        ((initial << 43) | (initial << 1)).to_le_bytes()
    }

    #[test]
    fn a_sleeping_cta_only_blocks_the_grid_when_no_peer_can_run() {
        let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 0, [2, 1, 1]).unwrap();
        // Keep the wake time beyond this test regardless of host scheduling.
        let future = u64::MAX / 2;
        grid.ctas[1].sleep_lane(0, 1, future, 1);
        assert_eq!(grid.next_dispatch().unwrap().lanes, 1);
        assert_eq!(grid.rank, 0);
        grid.ctas[0].sleep_lane(0, 1, future, 1);
        assert_eq!(
            grid.next_dispatch().err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn released_cluster_cancel_claims_each_future_block_once() {
        assert!(matches!(
            Instruction::decode(0x0000_0000_0400_73ca, 0x000f_ec00_0800_0000)
                .unwrap()
                .instruction,
            Instruction::CancelClusterLaunchControl {
                result: 4,
                barrier: 5
            }
        ));
        assert!(Instruction::decode(0x0000_0000_0400_73ca, 0x000f_ec00_0000_0000).is_err());

        let mut grid = Grid::new(0, Default::default(), [2, 2, 2], [1; 3], 128, [1; 3]).unwrap();
        for (index, expected) in [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [1, 1, 1, 0],
            [0, 0x1_0000, 1, 0],
            [1, 0x1_0000, 1, 0],
            [0, 0x1_0001, 1, 0],
            [1, 0x1_0001, 1, 0],
            [0, 0, 0, 0],
        ]
        .into_iter()
        .enumerate()
        {
            let barrier = 0x40 + index * 8;
            grid.ctas[0].shared[barrier..barrier + 8].copy_from_slice(&initial_barrier());
            grid.cancel_next_cluster(0x10, barrier as u32).unwrap();
            let actual: Vec<u32> = grid.ctas[0].shared[0x10..0x20]
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            assert_eq!(actual, expected);
        }
        grid.finish_cluster();
        assert_eq!(grid.block, grid.blocks);
    }

    #[test]
    fn invalid_cluster_cancel_result_does_not_claim_work() {
        let mut grid =
            Grid::new(0, Default::default(), [2, 1, 1], [1, 1, 1], 128, [1, 1, 1]).unwrap();
        grid.ctas[0].shared[0x40..0x48].copy_from_slice(&initial_barrier());
        assert!(grid.cancel_next_cluster(120, 0x40).is_err());
        assert_eq!(grid.next_unlaunched, 1);
    }

    #[test]
    fn parallel_cluster_cancellation_claims_distinct_unlaunched_blocks() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let mut grid =
                Grid::new(0, Default::default(), [128, 1, 1], [1; 3], 128, [1; 3]).unwrap();
            grid.start_parallel_workers().unwrap();
            let workers = grid.parallel_workers.as_mut().unwrap();
            assert_eq!(workers.len(), 2);
            let mut claimed = std::thread::scope(|scope| {
                workers
                    .iter_mut()
                    .map(|worker| {
                        scope.spawn(|| {
                            worker.ctas[0].shared[0x40..0x48].copy_from_slice(&initial_barrier());
                            worker.cancel_next_cluster(0x10, 0x40).unwrap();
                            u32::from_le_bytes(
                                worker.ctas[0].shared[0x10..0x14].try_into().unwrap(),
                            )
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|worker| worker.join().unwrap())
                    .collect::<Vec<_>>()
            });
            claimed.sort_unstable();
            assert_eq!(claimed, [2, 3]);
        });
    }
}
