/* SPDX-License-Identifier: MIT */

use std::io;
use std::ops::Range;

use super::{
    coordinates, invalid, pair, shared_range, Dispatch, Grid, Instruction, WARP_THREADS,
    ZERO_REGISTER,
};

// Bound the live CTA allocation to the non-portable cluster size of Hopper.
pub(super) const MAX_CTAS_PER_CLUSTER: u32 = 16;
// Generic addresses formed with SR_SWINHI use a window outside GPU virtual memory.
pub(super) const SHARED_WINDOW_HIGH: u32 = u32::MAX;
const SHARED_RANK_SHIFT: u32 = 24;
const SHARED_OFFSET_MASK: u32 = (1 << SHARED_RANK_SHIFT) - 1;

impl Grid {
    pub(super) fn finish_cluster(&mut self) {
        self.block += self.ctas.len() as u32;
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

    pub(super) fn next_dispatch(&mut self) -> io::Result<Dispatch> {
        if self.ctas.len() == 1 {
            return self.ctas[0].dispatch();
        }
        for _ in 0..self.ctas.len() {
            self.rank = (self.rank + 1) % self.ctas.len();
            if self.ctas[self.rank].has_runnable_lanes() {
                return self.ctas[self.rank].dispatch();
            }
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
            Instruction::StoreClusterShared { src, address } => {
                let address = pair(&lane.registers, address)?;
                let value = lane.registers[usize::from(src)];
                *self.cluster_shared_word(address)? = value.to_le_bytes();
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn cluster_shared_word(&mut self, address: u64) -> io::Result<&mut [u8; 4]> {
        if (address >> 32) as u32 != SHARED_WINDOW_HIGH {
            return Err(invalid("Generic access outside the shared memory window"));
        }
        let address = address as u32;
        let rank = (address >> SHARED_RANK_SHIFT) as usize;
        let cta = self
            .ctas
            .get_mut(rank)
            .filter(|cta| !cta.is_done())
            .ok_or_else(|| invalid("Shared memory references an inactive cluster CTA"))?;
        let range = shared_range(address & SHARED_OFFSET_MASK, 4)?;
        let bytes = cta
            .shared
            .get_mut(range)
            .ok_or_else(|| invalid("Cluster shared address exceeds allocation"))?;
        Ok(bytes.try_into().unwrap())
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
