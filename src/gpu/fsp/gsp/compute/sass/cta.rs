/* SPDX-License-Identifier: MIT */

use std::io;

use super::{invalid, Decoded, Instruction, Lane};

pub(super) const WARP_THREADS: usize = 32;
const BARRIERS: usize = 16;
const ALL_WARP_LANES: usize = BARRIERS;

#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub warp: usize,
    pub pc: usize,
    pub lanes: u32,
}

#[derive(Default)]
struct Reconvergence {
    target: usize,
    participating: u32,
    arrived: u32,
}

#[derive(Default)]
struct Warp {
    ready: u32,
    live: u32,
    next_lane: u32,
    active_reconvergence: u32,
    reconvergence: [Reconvergence; BARRIERS + 1],
}

#[derive(Default)]
struct Barrier {
    count: Option<u32>,
    arrived: u32,
    waiting: [u32; WARP_THREADS],
}

pub(super) struct Cta {
    pub lanes: Vec<Lane>,
    pub shared: Vec<u8>,
    warps: Vec<Warp>,
    barriers: [Barrier; BARRIERS],
    live: u32,
    next_warp: usize,
    active_barriers: u16,
}

impl Cta {
    pub fn new(threads: u32, shared_bytes: usize) -> Self {
        let mut cta = Self {
            lanes: std::iter::repeat_with(Lane::default)
                .take(threads as usize)
                .collect(),
            shared: vec![0; shared_bytes],
            warps: (0..threads.div_ceil(WARP_THREADS as u32))
                .map(|index| {
                    let count = (threads - index * WARP_THREADS as u32).min(WARP_THREADS as u32);
                    let mask = u32::MAX >> (WARP_THREADS as u32 - count);
                    Warp {
                        ready: mask,
                        live: mask,
                        ..Warp::default()
                    }
                })
                .collect(),
            barriers: Default::default(),
            live: threads,
            next_warp: 0,
            active_barriers: 0,
        };
        cta.next_warp = cta.warps.len() - 1;
        cta
    }

    pub fn reset(&mut self) {
        for lane in &mut self.lanes {
            *lane = Lane::default();
        }
        self.shared.fill(0);
        self.live = self.lanes.len() as u32;
        let mut remaining = self.live;
        for warp in &mut self.warps {
            let count = remaining.min(WARP_THREADS as u32);
            let mask = u32::MAX >> (WARP_THREADS as u32 - count);
            *warp = Warp {
                ready: mask,
                live: mask,
                ..Warp::default()
            };
            remaining -= count;
        }
        self.barriers = Default::default();
        self.active_barriers = 0;
        self.next_warp = self.warps.len() - 1;
    }

    pub fn is_done(&self) -> bool {
        self.live == 0
    }

    pub fn dispatch(&mut self) -> io::Result<Dispatch> {
        for _ in 0..self.warps.len() {
            self.next_warp = (self.next_warp + 1) % self.warps.len();
            let warp = &mut self.warps[self.next_warp];
            if warp.ready == 0 {
                continue;
            }
            // Rotate between divergent paths so one polling path cannot prevent
            // another path in the same warp from reaching its synchronization.
            let first = (warp.ready.rotate_right(warp.next_lane).trailing_zeros() + warp.next_lane)
                % WARP_THREADS as u32;
            warp.next_lane = (first + 1) % WARP_THREADS as u32;
            let lanes = &self.lanes[self.next_warp * WARP_THREADS..];
            let pc = lanes[first as usize].pc;
            let mut ready = warp.ready;
            let mut selected = 0;
            while ready != 0 {
                let bit = 1 << ready.trailing_zeros();
                ready ^= bit;
                if lanes[bit.trailing_zeros() as usize].pc == pc {
                    selected |= bit;
                }
            }
            return Ok(Dispatch {
                warp: self.next_warp,
                pc,
                lanes: selected,
            });
        }
        Err(invalid("thread block has no runnable lanes"))
    }

    pub fn is_divergent(&self, dispatch: Dispatch, mask: u8) -> io::Result<bool> {
        let lanes = &self.lanes[dispatch.warp * WARP_THREADS..];
        let first = dispatch.lanes.trailing_zeros() as usize;
        let expected = lanes[first].uniform[usize::from(mask)];
        let mut active = dispatch.lanes;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if lanes[lane].uniform[usize::from(mask)] != expected {
                return Err(invalid("warp branch mask is not uniform"));
            }
        }
        Ok(dispatch.lanes != expected & self.warps[dispatch.warp].live)
    }

    pub fn predicated_lanes(&self, dispatch: Dispatch, predicate: usize, inverted: bool) -> u32 {
        let lanes = &self.lanes[dispatch.warp * WARP_THREADS..];
        let mut selected = dispatch.lanes;
        let mut enabled = 0;
        while selected != 0 {
            let lane = selected.trailing_zeros() as usize;
            let bit = 1 << lane;
            selected ^= bit;
            if lanes[lane].predicates[predicate] != inverted {
                enabled |= bit;
            }
        }
        enabled
    }

    pub fn open_reconvergence(&mut self, dispatch: Dispatch, decoded: Decoded) -> io::Result<()> {
        let Instruction::BeginReconvergence { id, offset } = decoded.instruction else {
            return Ok(());
        };
        let participating = self.predicated_lanes(dispatch, decoded.predicate, decoded.inverted);
        if participating == 0 {
            return Ok(());
        }
        let target = (dispatch.pc + 1)
            .checked_add_signed(offset)
            .ok_or_else(|| invalid("warp reconvergence target underflows"))?;
        let warp = &mut self.warps[dispatch.warp];
        let point = &mut warp.reconvergence[id];
        if point.participating != 0 {
            return Err(invalid("warp reconvergence point is already active"));
        }
        warp.active_reconvergence |= 1 << id;
        *point = Reconvergence {
            target,
            participating,
            arrived: 0,
        };
        Ok(())
    }

    pub fn wait_for_warp(&mut self, warp_index: usize, lane: u32, pc: usize) -> io::Result<()> {
        let warp = &mut self.warps[warp_index];
        let point = &mut warp.reconvergence[ALL_WARP_LANES];
        if point.participating == 0 {
            *point = Reconvergence {
                target: pc,
                participating: warp.live,
                arrived: 0,
            };
            warp.active_reconvergence |= 1 << ALL_WARP_LANES;
        }
        self.synchronize_warp(warp_index, lane, ALL_WARP_LANES, pc)
    }

    pub fn synchronize_warp(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        pc: usize,
    ) -> io::Result<()> {
        let warp = &mut self.warps[warp];
        let point = &mut warp.reconvergence[id];
        if point.target != pc || point.participating & bit == 0 || point.arrived & bit != 0 {
            return Err(invalid("lane reached an invalid warp reconvergence point"));
        }
        warp.ready &= !bit;
        point.arrived |= bit;
        Self::release_warp(warp, id);
        Ok(())
    }

    fn release_warp(warp: &mut Warp, id: usize) {
        let point = &mut warp.reconvergence[id];
        if point.participating == point.arrived {
            warp.ready |= point.arrived;
            warp.active_reconvergence &= !(1 << id);
            *point = Reconvergence::default();
        }
    }

    pub fn synchronize_block(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        count: Option<u32>,
    ) -> io::Result<()> {
        let barrier = &mut self.barriers[id];
        if let Some(count) = count {
            if count == 0 || !count.is_multiple_of(WARP_THREADS as u32) || count > self.live {
                return Err(invalid("invalid thread block barrier count"));
            }
        }
        if barrier.arrived != 0 && barrier.count != count {
            return Err(invalid("thread block barrier has inconsistent counts"));
        }
        self.active_barriers |= 1 << id;
        barrier.count = count;
        barrier.arrived += 1;
        barrier.waiting[warp] |= bit;
        self.warps[warp].ready &= !bit;
        self.release_barrier(id);
        Ok(())
    }

    pub fn exit(&mut self, warp: usize, bit: u32) {
        let warp = &mut self.warps[warp];
        warp.ready &= !bit;
        warp.live &= !bit;
        let mut reconvergence = warp.active_reconvergence;
        while reconvergence != 0 {
            let id = reconvergence.trailing_zeros() as usize;
            reconvergence &= reconvergence - 1;
            warp.reconvergence[id].participating &= !bit;
            Self::release_warp(warp, id);
        }
        self.live -= 1;
        let mut barriers = self.active_barriers;
        while barriers != 0 {
            let id = barriers.trailing_zeros() as usize;
            barriers &= barriers - 1;
            self.release_barrier(id);
        }
    }

    fn release_barrier(&mut self, id: usize) {
        let barrier = &mut self.barriers[id];
        if barrier.arrived != 0 && barrier.arrived == barrier.count.unwrap_or(self.live) {
            for (warp, waiting) in self.warps.iter_mut().zip(barrier.waiting) {
                warp.ready |= waiting;
            }
            *barrier = Barrier::default();
            self.active_barriers &= !(1 << id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_barrier_holds_lanes_until_the_other_warp_arrives() {
        let mut block = Cta::new(33, 16);
        for index in 0..32 {
            block.synchronize_block(0, 1 << index, 0, None).unwrap();
        }
        assert_eq!(block.dispatch().unwrap().warp, 1);

        block.synchronize_block(1, 1, 0, None).unwrap();
        let next = block.dispatch().unwrap();
        assert_eq!(next.warp, 0);
        assert_eq!(next.lanes, u32::MAX);
        assert_eq!(block.dispatch().unwrap().lanes, 1);
    }

    #[test]
    fn divergent_warp_waits_for_every_participating_lane() {
        let mut block = Cta::new(3, 0);
        let dispatch = block.dispatch().unwrap();
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence { id: 0, offset: 3 },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
        };
        block.open_reconvergence(dispatch, begin).unwrap();
        block.lanes[0].pc = 4;
        block.lanes[2].pc = 4;
        block.synchronize_warp(0, 1, 0, 4).unwrap();
        assert_ne!(block.dispatch().unwrap().lanes & 1, 1);

        block.exit(0, 2);
        assert_eq!(block.dispatch().unwrap().lanes, 4);
        block.synchronize_warp(0, 4, 0, 4).unwrap();
        let resumed = block.dispatch().unwrap();
        assert_eq!(resumed.pc, 4);
        assert_eq!(resumed.lanes, 5);
    }
}
