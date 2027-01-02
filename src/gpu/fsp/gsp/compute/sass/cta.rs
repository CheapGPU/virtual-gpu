/* SPDX-License-Identifier: MIT */

use std::{collections::BTreeMap, io};

use super::{invalid, Decoded, Instruction, Lane, UNIFORM_ZERO_REGISTER};

pub(super) const WARP_THREADS: usize = 32;
const BARRIERS: usize = 16;
// SM120 segmented reductions use registers through R36 on short paths.
// Round up to 48 words so clearing each bank covers three 64-byte ranges.
// A single bound per CTA avoids tracking each lane or instrumenting stores.
const LOW_REGISTERS: usize = 48;

#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub warp: usize,
    pub pc: usize,
    pub lanes: u32,
    pub first_lane: u32,
}

#[derive(Clone, Copy, Default)]
struct Reconvergence {
    source: usize,
    target: usize,
    participating: u32,
    arrived: u32,
    reconvergent: bool,
    // A divergent path may spill Bn while its peers still own it. The
    // barrier still counts all participants, but a spilled lane can use
    // the same register for a nested scope until its BMOV restore.
    spilled: u32,
    spill_token: u32,
}

impl Reconvergence {
    fn active(&self) -> u32 {
        self.participating & !self.spilled
    }
}

struct SavedReconvergence {
    token: u32,
    point: Reconvergence,
    restored: bool,
}

struct WarpCollective {
    participants: u32,
    arrived: u32,
    resume: [usize; WARP_THREADS],
    body: (usize, usize),
    executing: bool,
}

#[derive(Default)]
struct Warp {
    ready: u32,
    sleeping: u32,
    wake_ns: u64,
    live: u32,
    next_lane: u32,
    sequential_path: Option<(u32, usize)>,
    // Ready members of this mask are known to have the same PC.
    shared_pc_lanes: u32,
    exclusive_groups: [u32; WARP_THREADS],
    active_reconvergence: u32,
    reconvergence: [Vec<Reconvergence>; BARRIERS],
    warp_synchronizations: Vec<Reconvergence>,
    saved_reconvergence: Vec<SavedReconvergence>,
    next_reconvergence_token: u32,
    collective: Option<Box<WarpCollective>>,
    cluster_arriving: u32,
    cluster_waiting: u32,
    cluster_wait_ready: u32,
}

impl Warp {
    fn release_cluster_lanes(&mut self) {
        if self.cluster_arriving != 0 && self.cluster_arriving == self.live {
            self.ready |= std::mem::take(&mut self.cluster_arriving);
            self.shared_pc_lanes = 0;
        }
        if self.cluster_waiting != 0 && self.cluster_wait_ready == self.live {
            self.ready |= std::mem::take(&mut self.cluster_waiting);
            self.cluster_wait_ready = 0;
            self.shared_pc_lanes = 0;
        }
    }
}

#[derive(Default)]
struct Barrier {
    count: Option<u32>,
    arrived: u32,
    waiting: [u32; WARP_THREADS],
    reduction: Option<BarrierReduction>,
}

#[derive(Clone, Copy, Debug)]
enum BarrierReduction {
    Or(bool),
    And(bool),
}

pub(super) struct Cta {
    pub lanes: Vec<Lane>,
    lane_limit: usize,
    full_register_reset: bool,
    pub shared: Vec<u8>,
    pub coordinates: [u32; 3],
    pub tensor_barriers: BTreeMap<usize, super::tensor::TransactionBarrier>,
    warps: Vec<Warp>,
    barriers: [Barrier; BARRIERS],
    live: u32,
    next_warp: usize,
    active_barriers: u16,
}

impl Cta {
    #[cfg(test)]
    pub fn new(threads: u32, shared_bytes: usize, entry: usize) -> Self {
        Self::for_grid(
            threads,
            shared_bytes,
            entry,
            super::MAX_INSTRUCTIONS_PER_THREAD,
        )
    }

    pub fn for_grid(threads: u32, shared_bytes: usize, entry: usize, lane_limit: usize) -> Self {
        let mut cta = Self {
            lane_limit,
            full_register_reset: false,
            lanes: std::iter::repeat_with(|| Lane {
                pc: entry,
                remaining: lane_limit,
                ..Lane::default()
            })
            .take(threads as usize)
            .collect(),
            shared: vec![0; shared_bytes],
            coordinates: [0; 3],
            tensor_barriers: BTreeMap::new(),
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

    pub fn record_register_writes(&mut self, instruction: &Instruction) {
        if self.full_register_reset {
            return;
        }
        // Only narrow the reset for operations with known destinations.
        // A split load or any unclassified operation requires both full banks.
        self.full_register_reset = match *instruction {
            Instruction::ReadThreadId { dst, .. }
            | Instruction::ReadBlockId { dst, .. }
            | Instruction::MoveFromUniform(dst, _)
            | Instruction::MoveImmediate(dst, _)
            | Instruction::MoveUniformImmediate(dst, _)
            | Instruction::FunnelShift { dst, .. }
            | Instruction::Permute { dst, .. } => usize::from(dst) >= LOW_REGISTERS,
            Instruction::Logic(op) => usize::from(op.dst) >= LOW_REGISTERS,
            Instruction::MoveUniformToPair(dst, _)
            | Instruction::MoveImmediatePair(dst, _)
            | Instruction::MoveUniformImmediatePair(dst, _)
            | Instruction::MultiplyAddWide { dst, .. }
            | Instruction::AddUniformPair { dst, .. } => usize::from(dst) + 2 > LOW_REGISTERS,
            Instruction::LoadGlobal {
                dst,
                second_destination: None,
                width,
                ..
            } => usize::from(dst) + width.div_ceil(size_of::<u32>()) > LOW_REGISTERS,
            Instruction::BranchUniform(..)
            | Instruction::Branch(..)
            | Instruction::Compare(_)
            | Instruction::Nop
            | Instruction::Exit(_)
            | Instruction::StoreGlobal { .. } => false,
            _ => true,
        };
    }

    pub fn reset(&mut self, entry: usize) {
        let full = std::mem::take(&mut self.full_register_reset);
        for lane in &mut self.lanes {
            if full {
                *lane = Lane::default();
            } else {
                debug_assert!(lane.registers[LOW_REGISTERS..].iter().all(|&v| v == 0));
                debug_assert!(lane.uniform[LOW_REGISTERS..].iter().all(|&v| v == 0));
                // Drop the local allocation first so replacing the lane can
                // preserve both register banks in place across the assignment.
                lane.local_memory = Default::default();
                lane.registers[..LOW_REGISTERS].fill(0);
                lane.uniform[..LOW_REGISTERS].fill(0);
                *lane = Lane {
                    registers: lane.registers,
                    uniform: lane.uniform,
                    ..Lane::default()
                };
            }
            lane.pc = entry;
            lane.remaining = self.lane_limit;
        }
        self.shared.fill(0);
        self.tensor_barriers.clear();
        self.live = self.lanes.len() as u32;
        let mut remaining = self.live;
        for warp in &mut self.warps {
            let count = remaining.min(WARP_THREADS as u32);
            let mask = u32::MAX >> (WARP_THREADS as u32 - count);
            *warp = Warp {
                ready: mask,
                live: mask,
                // All lanes were just reset to the same entry PC.
                shared_pc_lanes: mask,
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

    pub fn has_sleeping_lanes(&self) -> bool {
        self.warps.iter().any(|warp| warp.sleeping != 0)
    }

    pub fn sleep_lane(&mut self, warp: usize, bit: u32, now: u64, ns: u32) {
        let warp = &mut self.warps[warp];
        warp.sequential_path = None;
        // PTX nanosleep caps the delay at 1 ms and allows sleeping lanes
        // in a warp to wake together at the earliest requested deadline.
        let deadline = now + u64::from(ns.min(1_000_000));
        if warp.sleeping == 0 || deadline < warp.wake_ns {
            warp.wake_ns = deadline;
        }
        warp.ready &= !bit;
        warp.sleeping |= bit;
    }

    pub fn arrive_cluster(&mut self, warp: usize, bit: u32) {
        let warp = &mut self.warps[warp];
        warp.ready &= !bit;
        warp.cluster_arriving |= bit;
        warp.release_cluster_lanes();
    }

    pub fn wait_cluster(&mut self, warp: usize, bit: u32, complete: bool) {
        let warp = &mut self.warps[warp];
        warp.ready &= !bit;
        warp.cluster_waiting |= bit;
        if complete {
            warp.cluster_wait_ready |= bit;
        }
        warp.release_cluster_lanes();
    }

    pub fn complete_cluster_barrier(&mut self) {
        for warp in &mut self.warps {
            warp.cluster_wait_ready = warp.cluster_waiting;
            warp.release_cluster_lanes();
        }
    }

    pub fn dispatch(&mut self) -> io::Result<Dispatch> {
        self.try_dispatch(super::gpu_time_ns).ok_or_else(|| {
            if self.has_sleeping_lanes() {
                io::ErrorKind::WouldBlock.into()
            } else {
                invalid("thread block has no runnable lanes")
            }
        })
    }

    // Keep the ready mask and selected PC in the caller on the hot path
    // through next_dispatch. The default build outlined this per-warp call.
    #[inline]
    pub fn try_dispatch(&mut self, now: impl Fn() -> u64) -> Option<Dispatch> {
        for _ in 0..self.warps.len() {
            self.next_warp += 1;
            if self.next_warp == self.warps.len() {
                self.next_warp = 0;
            }
            let warp = &mut self.warps[self.next_warp];
            if warp.sleeping != 0 && now() >= warp.wake_ns {
                warp.ready |= std::mem::take(&mut warp.sleeping);
                warp.shared_pc_lanes = 0;
            }
            if warp.ready == 0 {
                continue;
            }
            let lanes = &self.lanes[self.next_warp * WARP_THREADS..];
            // Preserve a straight-line sequence consuming a warp-wide
            // value. A back edge, jump or parked lane returns control to
            // round-robin scheduling even for a loop that writes every turn.
            let first = if let Some((lane, _)) =
                warp.sequential_path.take().filter(|&(lane, pc)| {
                    warp.ready & (1 << lane) != 0 && lanes[lane as usize].pc == pc
                }) {
                lane
            } else {
                let lane = (warp.ready.rotate_right(warp.next_lane).trailing_zeros()
                    + warp.next_lane)
                    % WARP_THREADS as u32;
                warp.next_lane = (lane + 1) % WARP_THREADS as u32;
                lane
            };
            let pc = lanes[first as usize].pc;
            let mut selected = warp.ready;
            if warp.shared_pc_lanes != warp.ready {
                // Only the previous dispatch advanced together. Other ready
                // lanes can join it as soon as it reaches their PC.
                let first_bit = 1 << first;
                selected = if warp.shared_pc_lanes & first_bit != 0 {
                    warp.ready & warp.shared_pc_lanes
                } else {
                    first_bit
                };
                let mut ready = warp.ready & !selected;
                while ready != 0 {
                    let lane = ready.trailing_zeros();
                    ready &= ready - 1;
                    if lanes[lane as usize].pc == pc {
                        selected |= 1 << lane;
                    }
                }
            }
            let exclusive = warp.exclusive_groups[first as usize];
            if exclusive != 0 {
                selected &= exclusive;
            }
            warp.shared_pc_lanes = selected;
            if selected != warp.ready {
                warp.sequential_path = Some((first, pc + 1));
            }
            // A branch directly to a BSSY target bypasses the preceding
            // BSYNC. Release only those lanes that actually skipped it.
            let mut active = warp.active_reconvergence;
            while active != 0 {
                let id = active.trailing_zeros() as usize;
                active &= active - 1;
                for index in (0..warp.reconvergence[id].len()).rev() {
                    let point = &mut warp.reconvergence[id][index];
                    if point.target == pc && point.active() & selected != 0 {
                        point.participating &= !(selected & !point.spilled);
                        Self::release_warp(warp, id, index);
                    }
                }
            }
            return Some(Dispatch {
                warp: self.next_warp,
                pc,
                lanes: selected,
                first_lane: selected.trailing_zeros(),
            });
        }
        None
    }

    // Only continue a batch when normal round-robin selection would pick
    // this entire warp. Reconvergence and divergent paths need dispatch.
    #[inline]
    pub(super) fn advance_full_warp(&mut self, dispatch: &mut Dispatch) -> bool {
        debug_assert_eq!(dispatch.warp, self.next_warp);
        debug_assert_eq!(dispatch.first_lane, 0);
        let index = self.next_warp + 1;
        let Some(warp) = self.warps.get_mut(index) else {
            return false;
        };
        if warp.sleeping != 0
            || warp.ready != u32::MAX
            || warp.shared_pc_lanes != u32::MAX
            || warp.active_reconvergence != 0
            || warp.sequential_path.is_some()
            || warp.exclusive_groups[warp.next_lane as usize] != 0
            || self.lanes[index * WARP_THREADS].pc != dispatch.pc
        {
            return false;
        }
        self.next_warp = index;
        warp.next_lane = (warp.next_lane + 1) % WARP_THREADS as u32;
        dispatch.warp = index;
        dispatch.lanes = u32::MAX;
        true
    }

    // Sequential execution preserves a common PC within the selected group.
    // Invalidate it when control flow changes or when parked lanes resume.
    pub fn invalidate_shared_pc(&mut self, warp: usize) {
        self.warps[warp].shared_pc_lanes = 0;
    }

    pub fn yield_path(&mut self, warp: usize) {
        self.warps[warp].sequential_path = None;
    }

    pub fn exited_lanes(&self, warp: usize) -> u32 {
        !self.warps[warp].live
    }

    pub fn save_reconvergence(&mut self, warp: usize, id: usize, lanes: u32) -> io::Result<u32> {
        let warp = &mut self.warps[warp];
        let mut selected = None;
        for (index, point) in warp.reconvergence[id].iter().enumerate() {
            if point.active() & lanes != 0 && selected.replace(index).is_some() {
                return Err(invalid(
                    "warp convergence register has multiple lane groups",
                ));
            }
        }
        let Some(index) = selected else {
            return Ok(0);
        };
        let active = &mut warp.reconvergence[id][index];
        if active.spilled != 0 {
            active.spilled |= lanes & active.participating;
            return Ok(active.spill_token);
        }
        // BMOV can spill through local memory and restore into a different
        // register. The token identifies the saved software reconvergence point.
        let token = warp
            .next_reconvergence_token
            .checked_add(1)
            .ok_or_else(|| invalid("warp convergence token space exhausted"))?;
        warp.saved_reconvergence
            .try_reserve(1)
            .map_err(io::Error::other)?;
        let point = *active;
        if point.participating & !(lanes | point.arrived) == 0 {
            warp.reconvergence[id].remove(index);
            if warp.reconvergence[id].is_empty() {
                warp.active_reconvergence &= !(1 << id);
            }
        } else {
            active.spilled = lanes & active.participating;
            active.spill_token = token;
        }
        warp.next_reconvergence_token = token;
        warp.saved_reconvergence.push(SavedReconvergence {
            token,
            point,
            restored: false,
        });
        Ok(token)
    }

    pub fn clear_reconvergence(&mut self, warp: usize, id: usize, lanes: u32) {
        let warp = &mut self.warps[warp];
        for index in (0..warp.reconvergence[id].len()).rev() {
            let point = &mut warp.reconvergence[id][index];
            point.participating &= !(lanes & !point.spilled);
            point.arrived &= !lanes;
            Self::release_warp(warp, id, index);
        }
    }

    pub fn restore_reconvergence_from_register(
        &mut self,
        warp: usize,
        id: usize,
        src: u8,
        enabled: u32,
    ) -> io::Result<()> {
        let mut pending = enabled;
        while pending != 0 {
            let first = pending.trailing_zeros() as usize;
            let token = self.lanes[warp * WARP_THREADS + first].registers[usize::from(src)];
            let mut group = 0;
            let mut lanes = pending;
            while lanes != 0 {
                let lane = lanes.trailing_zeros() as usize;
                let bit = 1 << lane;
                lanes &= !bit;
                if self.lanes[warp * WARP_THREADS + lane].registers[usize::from(src)] == token {
                    group |= bit;
                }
            }
            self.restore_reconvergence(warp, id, token, group)?;
            pending &= !group;
        }
        Ok(())
    }

    pub fn restore_reconvergence(
        &mut self,
        warp: usize,
        id: usize,
        token: u32,
        lanes: u32,
    ) -> io::Result<()> {
        let warp = &mut self.warps[warp];
        if warp.reconvergence[id]
            .iter()
            .any(|point| point.active() & lanes != 0)
        {
            return Err(invalid("warp convergence register is still active"));
        }
        if token != 0 {
            // BMOV writes a per-lane B register from a normal register. The
            // source can be reused after an earlier restore, so retain the
            // snapshot for the lifetime of this CTA. Tokens are sequential.
            let saved = warp
                .saved_reconvergence
                .get(token as usize - 1)
                .filter(|saved| saved.token == token)
                .ok_or_else(|| invalid("warp convergence register has no saved state"))?;
            if saved.point.participating & lanes != lanes {
                return Err(invalid("warp convergence token does not include lanes"));
            }
            // A split spill shares one barrier across independently
            // scheduled paths. Restore only this path's register ownership.
            // Already waiting lanes and other outstanding saves stay attached.
            if let Some((origin, index)) =
                warp.reconvergence
                    .iter()
                    .enumerate()
                    .find_map(|(slot, points)| {
                        points
                            .iter()
                            .position(|p| p.spill_token == token)
                            .map(|index| (slot, index))
                    })
            {
                let mut point = warp.reconvergence[origin][index];
                if point.spilled & lanes != lanes {
                    return Err(invalid(
                        "warp convergence register was not spilled by these lanes",
                    ));
                }
                point.spilled &= !lanes;
                if point.spilled == 0 {
                    point.spill_token = 0;
                }
                if origin == id {
                    warp.reconvergence[id][index] = point;
                } else {
                    if warp.reconvergence[id]
                        .iter()
                        .any(|other| other.active() & point.active() != 0)
                    {
                        return Err(invalid(
                            "restored warp convergence point overlaps active lanes",
                        ));
                    }
                    warp.reconvergence[id]
                        .try_reserve(1)
                        .map_err(io::Error::other)?;
                    warp.reconvergence[origin].remove(index);
                    if warp.reconvergence[origin].is_empty() {
                        warp.active_reconvergence &= !(1 << origin);
                    }
                    warp.reconvergence[id].push(point);
                    warp.active_reconvergence |= 1 << id;
                }
                warp.saved_reconvergence[token as usize - 1].restored = true;
                return Ok(());
            }
            // The first BMOV restores the saved warp barrier, including lanes
            // already waiting at BSYNC. A later use of the same source register
            // copies that snapshot only to the lanes executing this BMOV.
            let participating = if saved.restored {
                lanes
            } else {
                saved.point.participating & warp.live
            };
            let arrived = if saved.restored {
                0
            } else {
                saved.point.arrived & participating
            };
            let point = Reconvergence {
                participating,
                arrived,
                ..saved.point
            };
            if warp.reconvergence[id]
                .iter()
                .any(|existing| existing.active() & point.participating != 0)
            {
                return Err(invalid(
                    "restored warp convergence point overlaps active lanes",
                ));
            }
            let index = if let Some(index) = warp.reconvergence[id].iter().position(|existing| {
                existing.source == point.source && existing.target == point.target
            }) {
                let existing = &mut warp.reconvergence[id][index];
                existing.participating |= point.participating;
                existing.arrived |= point.arrived;
                index
            } else {
                warp.reconvergence[id]
                    .try_reserve(1)
                    .map_err(io::Error::other)?;
                warp.reconvergence[id].push(point);
                warp.reconvergence[id].len() - 1
            };
            warp.active_reconvergence |= 1 << id;
            Self::release_warp(warp, id, index);
            warp.saved_reconvergence[token as usize - 1].restored = true;
        }
        Ok(())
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
        // BRA.DIV tests whether a requested live lane is absent. Extra
        // callers outside the mask do not require the collective slow path.
        let required = expected & self.warps[dispatch.warp].live;
        Ok(required & !dispatch.lanes != 0)
    }

    pub fn predicated_lanes(
        &self,
        dispatch: Dispatch,
        predicate: usize,
        inverted: bool,
        uniform: bool,
    ) -> u32 {
        if predicate == super::TRUE_PREDICATE {
            return if inverted { 0 } else { dispatch.lanes };
        }
        let lanes = &self.lanes[dispatch.warp * WARP_THREADS..];
        let mut selected = dispatch.lanes;
        let mut enabled = 0;
        while selected != 0 {
            let lane = selected.trailing_zeros() as usize;
            let bit = 1 << lane;
            selected ^= bit;
            if lanes[lane].predicate_enabled(predicate, inverted, uniform) {
                enabled |= bit;
            }
        }
        enabled
    }

    pub fn broadcast_uniform(&mut self, warp: usize, dst: u8, value: u32, hopper: bool) {
        let start = warp * WARP_THREADS;
        let end = (start + WARP_THREADS).min(self.lanes.len());
        let value = if usize::from(dst) == UNIFORM_ZERO_REGISTER
            || (hopper && usize::from(dst) == super::HOPPER_URZ)
        {
            0
        } else {
            value
        };
        for lane in &mut self.lanes[start..end] {
            lane.uniform[usize::from(dst)] = value;
        }
    }

    pub fn broadcast_uniform_predicate(&mut self, warp: usize, dst: usize, value: bool) {
        let start = warp * WARP_THREADS;
        let end = (start + WARP_THREADS).min(self.lanes.len());
        for lane in &mut self.lanes[start..end] {
            lane.uniform_predicates[dst] = if dst == 7 { true } else { value };
        }
    }

    pub fn open_reconvergence(&mut self, dispatch: Dispatch, decoded: Decoded) -> io::Result<()> {
        let Instruction::BeginReconvergence {
            id,
            offset,
            reconvergent,
        } = decoded.instruction
        else {
            return Ok(());
        };
        let participating = self.predicated_lanes(
            dispatch,
            decoded.predicate,
            decoded.inverted,
            decoded.uniform_predicate,
        );
        if participating == 0 {
            return Ok(());
        }
        let target = (dispatch.pc + 1)
            .checked_add_signed(offset)
            .ok_or_else(|| invalid("warp reconvergence target underflows"))?;
        let warp = &mut self.warps[dispatch.warp];
        // RECONVERGENT scopes may be left by a branch that skips their BSYNC.
        // Once every participant reaches a later BSSY, the old scope no longer
        // owns the convergence register. A partial group cannot retire it.
        warp.reconvergence[id].retain(|point| {
            !(point.reconvergent
                && point.spilled == 0
                && point.target <= dispatch.pc
                && point.arrived == 0
                && point.participating & participating == point.participating)
        });
        if warp.reconvergence[id].is_empty() {
            warp.active_reconvergence &= !(1 << id);
        }
        if warp.reconvergence[id]
            .iter()
            .any(|point| point.active() & participating != 0)
        {
            return Err(invalid("warp reconvergence point is already active"));
        }
        if let Some(point) = warp.reconvergence[id].iter_mut().find(|point| {
            point.source == dispatch.pc
                && point.target == target
                && point.spilled & participating == 0
        }) {
            // Independently scheduled paths can enter one BSSY in separate
            // dispatches. Different BSSY sites may also use the same B
            // register while their lane groups are disjoint.
            point.participating |= participating;
            return Ok(());
        }
        warp.reconvergence[id]
            .try_reserve(1)
            .map_err(io::Error::other)?;
        warp.active_reconvergence |= 1 << id;
        warp.reconvergence[id].push(Reconvergence {
            source: dispatch.pc,
            target,
            participating,
            arrived: 0,
            reconvergent,
            ..Reconvergence::default()
        });
        Ok(())
    }

    pub fn wait_for_warp(
        &mut self,
        warp_index: usize,
        lane: u32,
        pc: usize,
        requested: u32,
        exclusive: bool,
    ) -> io::Result<()> {
        let warp = &mut self.warps[warp_index];
        let participating = warp.live & requested;
        if participating & lane == 0 {
            return Err(invalid("warp synchronization omits the executing lane"));
        }
        // Disjoint lane groups can reach masked synchronization independently.
        // Each pending group parks at least one lane in this warp.
        if let Some(index) = warp
            .warp_synchronizations
            .iter()
            .position(|point| point.target == pc && point.participating == participating)
        {
            let point = &mut warp.warp_synchronizations[index];
            point.arrived |= lane;
            warp.ready &= !lane;
            if point.arrived == participating {
                warp.ready |= participating;
                warp.shared_pc_lanes = 0;
                warp.warp_synchronizations.swap_remove(index);
                if exclusive {
                    let mut lanes = participating;
                    while lanes != 0 {
                        let index = lanes.trailing_zeros() as usize;
                        lanes &= lanes - 1;
                        warp.exclusive_groups[index] = participating;
                    }
                }
            }
        } else if participating != lane {
            warp.warp_synchronizations
                .try_reserve(1)
                .map_err(io::Error::other)?;
            warp.warp_synchronizations.push(Reconvergence {
                source: pc,
                target: pc,
                participating,
                arrived: lane,
                ..Reconvergence::default()
            });
            warp.ready &= !lane;
        } else if exclusive {
            warp.exclusive_groups[lane.trailing_zeros() as usize] = participating;
        }
        // A successful semaphore operation can branch over BSYNC and
        // join its peers at WARPSYNC.ALL. Only retire a skipped point once
        // every owner has reached that join, with no saved or waiting lanes.
        if participating == warp.live && warp.ready == warp.live {
            let mut active = warp.active_reconvergence;
            while active != 0 {
                let id = active.trailing_zeros() as usize;
                active &= active - 1;
                warp.reconvergence[id]
                    .retain(|point| point.spilled != 0 || point.arrived != 0 || point.target >= pc);
                if warp.reconvergence[id].is_empty() {
                    warp.active_reconvergence &= !(1 << id);
                }
            }
        }
        Ok(())
    }

    pub fn begin_collective(
        &mut self,
        warp_index: usize,
        lane: u32,
        mask: u32,
        end: isize,
    ) -> io::Result<()> {
        let warp = &mut self.warps[warp_index];
        let lane_index = lane.trailing_zeros() as usize;
        let pc = self.lanes[warp_index * WARP_THREADS + lane_index].pc;
        let after = pc
            .checked_add_signed(end)
            .filter(|&target| target > pc)
            .ok_or_else(|| invalid("Invalid warp collective continuation"))?;
        let participants = warp.live & mask;
        if participants & lane == 0 {
            warp.shared_pc_lanes = 0;
            self.lanes[warp_index * WARP_THREADS + lane_index].pc = after;
            return Ok(());
        }

        let collective = warp.collective.get_or_insert_with(|| {
            Box::new(WarpCollective {
                participants,
                arrived: 0,
                resume: [0; WARP_THREADS],
                body: (pc, after),
                executing: false,
            })
        });
        if collective.executing
            || collective.participants != participants
            || collective.arrived & lane != 0
        {
            return Err(invalid("Inconsistent warp collective participants"));
        }
        // Divergent paths may reach different copies of the collective.
        // The last arrival supplies the body, while each lane keeps the
        // continuation of the path it originally followed.
        collective.body = (pc, after);
        collective.resume[lane_index] = after;
        collective.arrived |= lane;
        warp.ready &= !lane;
        self.resume_collective(warp_index);
        Ok(())
    }

    fn resume_collective(&mut self, warp_index: usize) {
        let warp = &mut self.warps[warp_index];
        let Some(collective) = &mut warp.collective else {
            return;
        };
        if !collective.executing && collective.arrived == collective.participants {
            if collective.participants == 0 {
                warp.collective = None;
                return;
            }
            collective.executing = true;
            collective.arrived = 0;
            let mut lanes = collective.participants;
            while lanes != 0 {
                let lane = lanes.trailing_zeros() as usize;
                lanes &= lanes - 1;
                self.lanes[warp_index * WARP_THREADS + lane].pc = collective.body.0;
            }
            warp.ready |= collective.participants;
            warp.shared_pc_lanes = 0;
        }
    }

    pub fn end_collective(&mut self, warp_index: usize, lane: u32, pc: usize) -> io::Result<()> {
        let warp = &mut self.warps[warp_index];
        let collective = warp
            .collective
            .as_mut()
            .ok_or_else(|| invalid("Warp collective has no entry"))?;
        if !collective.executing || collective.body.1 != pc || collective.participants & lane == 0 {
            return Err(invalid("Invalid warp collective exit"));
        }
        let lane_index = lane.trailing_zeros() as usize;
        self.lanes[warp_index * WARP_THREADS + lane_index].pc = collective.resume[lane_index];
        warp.ready &= !lane;
        collective.arrived |= lane;
        if collective.arrived == collective.participants {
            warp.ready |= collective.participants;
            warp.shared_pc_lanes = 0;
            warp.collective = None;
        }
        Ok(())
    }

    pub fn synchronize_warp(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        pc: usize,
    ) -> io::Result<()> {
        let warp = &mut self.warps[warp];
        let Some(index) = warp.reconvergence[id]
            .iter()
            .position(|point| point.active() & bit != 0)
        else {
            // The barrier register is per lane. A lane absent from its saved
            // mask passes BSYNC even if other lanes have already released it.
            return Ok(());
        };
        let point = &mut warp.reconvergence[id][index];
        if point.target != pc || point.participating & bit == 0 || point.arrived & bit != 0 {
            return Err(invalid("lane reached an invalid warp reconvergence point"));
        }
        warp.ready &= !bit;
        warp.exclusive_groups[bit.trailing_zeros() as usize] = 0;
        point.arrived |= bit;
        Self::release_warp(warp, id, index);
        Ok(())
    }

    pub fn break_reconvergence(&mut self, warp: usize, lane: u32, id: usize) -> io::Result<()> {
        let warp = &mut self.warps[warp];
        let index = warp.reconvergence[id]
            .iter()
            .position(|point| point.active() & lane != 0)
            .ok_or_else(|| invalid("lane left an invalid warp reconvergence point"))?;
        let point = &mut warp.reconvergence[id][index];
        if point.participating & lane == 0 || point.arrived & lane != 0 {
            return Err(invalid("lane left an invalid warp reconvergence point"));
        }
        point.participating &= !lane;
        Self::release_warp(warp, id, index);
        Ok(())
    }

    fn release_warp(warp: &mut Warp, id: usize, index: usize) {
        let point = &warp.reconvergence[id][index];
        if point.participating == point.arrived {
            warp.ready |= point.arrived;
            warp.shared_pc_lanes = 0;
            warp.reconvergence[id].remove(index);
            if warp.reconvergence[id].is_empty() {
                warp.active_reconvergence &= !(1 << id);
            }
        }
    }

    pub fn synchronize_block(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        count: Option<u32>,
    ) -> io::Result<()> {
        self.synchronize_block_inner(warp, bit, id, count, None)
    }

    pub fn reduce_block_or(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        value: bool,
    ) -> io::Result<()> {
        self.synchronize_block_inner(warp, bit, id, None, Some(BarrierReduction::Or(value)))
    }

    pub fn reduce_block_and(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        value: bool,
    ) -> io::Result<()> {
        self.synchronize_block_inner(warp, bit, id, None, Some(BarrierReduction::And(value)))
    }

    fn synchronize_block_inner(
        &mut self,
        warp: usize,
        bit: u32,
        id: usize,
        count: Option<u32>,
        reduction: Option<BarrierReduction>,
    ) -> io::Result<()> {
        let barrier = &mut self.barriers[id];
        if let Some(count) = count {
            if count == 0 || !count.is_multiple_of(WARP_THREADS as u32) || count > self.live {
                return Err(invalid("invalid thread block barrier count"));
            }
        }
        let same_reduction = matches!(
            (barrier.reduction, reduction),
            (None, None)
                | (Some(BarrierReduction::Or(_)), Some(BarrierReduction::Or(_)))
                | (
                    Some(BarrierReduction::And(_)),
                    Some(BarrierReduction::And(_))
                )
        );
        if barrier.arrived != 0 && (barrier.count != count || !same_reduction) {
            return Err(invalid("thread block barrier has inconsistent arrivals"));
        }
        self.active_barriers |= 1 << id;
        barrier.count = count;
        barrier.reduction = match (barrier.reduction, reduction) {
            (Some(BarrierReduction::Or(previous)), Some(BarrierReduction::Or(value))) => {
                Some(BarrierReduction::Or(previous || value))
            }
            (Some(BarrierReduction::And(previous)), Some(BarrierReduction::And(value))) => {
                Some(BarrierReduction::And(previous && value))
            }
            (_, reduction) => reduction,
        };
        barrier.arrived += 1;
        barrier.waiting[warp] |= bit;
        self.warps[warp].ready &= !bit;
        self.release_barrier(id);
        Ok(())
    }

    pub fn exit(&mut self, warp_index: usize, bit: u32) -> io::Result<()> {
        let warp = &mut self.warps[warp_index];
        if let Some(collective) = &mut warp.collective {
            if collective.executing && collective.participants & bit != 0 {
                return Err(invalid("Lane exited during a warp collective"));
            }
            collective.participants &= !bit;
        }
        warp.ready &= !bit;
        warp.live &= !bit;
        let mut released = 0;
        warp.warp_synchronizations.retain_mut(|point| {
            point.participating &= !bit;
            point.arrived &= !bit;
            if point.arrived == point.participating {
                released |= point.arrived;
                false
            } else {
                true
            }
        });
        if released != 0 {
            warp.ready |= released;
            warp.shared_pc_lanes = 0;
        }
        warp.release_cluster_lanes();
        let mut reconvergence = warp.active_reconvergence;
        while reconvergence != 0 {
            let id = reconvergence.trailing_zeros() as usize;
            reconvergence &= reconvergence - 1;
            for index in (0..warp.reconvergence[id].len()).rev() {
                let point = &mut warp.reconvergence[id][index];
                if point.participating & bit != 0 {
                    point.participating &= !bit;
                    point.arrived &= !bit;
                    point.spilled &= !bit;
                    if point.spilled == 0 {
                        point.spill_token = 0;
                    }
                    Self::release_warp(warp, id, index);
                }
            }
        }
        self.resume_collective(warp_index);
        self.live -= 1;
        let mut barriers = self.active_barriers;
        while barriers != 0 {
            let id = barriers.trailing_zeros() as usize;
            barriers &= barriers - 1;
            self.release_barrier(id);
        }
        Ok(())
    }

    fn release_barrier(&mut self, id: usize) {
        let barrier = &mut self.barriers[id];
        if barrier.arrived != 0 && barrier.arrived == barrier.count.unwrap_or(self.live) {
            for (index, (warp, waiting)) in self.warps.iter_mut().zip(barrier.waiting).enumerate() {
                if waiting != 0 {
                    warp.ready |= waiting;
                    warp.shared_pc_lanes = 0;
                    if let Some(reduction) = barrier.reduction {
                        let result = match reduction {
                            BarrierReduction::Or(value) | BarrierReduction::And(value) => value,
                        };
                        let mut lanes = waiting;
                        while lanes != 0 {
                            let lane = lanes.trailing_zeros() as usize;
                            lanes &= lanes - 1;
                            self.lanes[index * WARP_THREADS + lane].barrier_result = Some(result);
                        }
                    }
                }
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
    fn sleeping_lanes_leave_peers_runnable_and_wake_at_the_first_deadline() {
        let mut block = Cta::new(3, 0, 0);
        block.sleep_lane(0, 1, 10, u32::MAX);
        block.sleep_lane(0, 2, 20, 40);
        block.lanes[2].pc = 1;
        assert_eq!(block.try_dispatch(|| 59).unwrap().lanes, 4);
        block.sleep_lane(0, 4, 59, 100);
        assert!(block.try_dispatch(|| 59).is_none());
        assert_eq!(block.try_dispatch(|| 60).unwrap().lanes, 3);
        block.lanes[0].pc += 1;
        block.lanes[1].pc += 1;
        assert_eq!(block.try_dispatch(|| 60).unwrap().lanes, 7);

        let mut single = Cta::new(1, 0, 0);
        single.sleep_lane(0, 1, 10, u32::MAX);
        assert!(single.try_dispatch(|| 1_000_009).is_none());
        assert_eq!(single.try_dispatch(|| 1_000_010).unwrap().lanes, 1);
    }

    #[test]
    fn divergent_polling_path_does_not_starve_another_ready_path() {
        let mut block = Cta::new(5, 0, 0);
        block.lanes[1].pc = 1;
        block.lanes[3].pc = 1;
        block.lanes[4].pc = 3;
        assert_eq!(block.dispatch().unwrap().lanes, 0b00101);
        // A polling back edge returns to the same PC.
        assert_eq!(block.dispatch().unwrap().lanes, 0b01010);
        // The second path runs together and picks up lane 4 at its PC.
        for (pc, expected) in [(2, 0b01010), (3, 0b11010)] {
            block.lanes[1].pc = pc;
            block.lanes[3].pc = pc;
            assert_eq!(block.dispatch().unwrap().lanes, expected);
        }
    }

    #[test]
    fn reconvergent_scope_skipped_by_every_lane_releases_its_register() {
        let mut block = Cta::new(2, 0, 0);
        let first = block.dispatch().unwrap();
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 1,
                reconvergent: true,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        block.open_reconvergence(first, begin).unwrap();
        for lane in &mut block.lanes {
            lane.pc = 4;
        }
        let next = block.dispatch().unwrap();
        block.open_reconvergence(next, begin).unwrap();
        assert_eq!(block.warps[0].reconvergence[0].len(), 1);
        assert_eq!(block.warps[0].reconvergence[0][0].source, 4);
    }

    #[test]
    fn reconvergent_scope_waits_for_every_lane_before_reuse() {
        let mut block = Cta::new(2, 0, 0);
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 1,
                reconvergent: true,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        let first = block.dispatch().unwrap();
        block.open_reconvergence(first, begin).unwrap();
        block.lanes[1].pc = 4;
        block.invalidate_shared_pc(0);
        let next = block.dispatch().unwrap();
        assert_eq!(next.lanes, 2);
        assert!(block.open_reconvergence(next, begin).is_err());
    }

    #[test]
    fn block_barrier_holds_lanes_until_the_other_warp_arrives() {
        let mut block = Cta::new(33, 16, 0);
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
    fn block_barrier_reductions_combine_all_arriving_lanes() {
        let mut block = Cta::new(2, 0, 0);
        block.reduce_block_or(0, 1, 0, false).unwrap();
        assert_eq!(block.lanes[0].barrier_result, None);
        assert!(block.reduce_block_and(0, 2, 0, true).is_err());
        block.reduce_block_or(0, 2, 0, true).unwrap();
        assert_eq!(block.lanes[0].barrier_result, Some(true));
        assert_eq!(block.lanes[1].barrier_result, Some(true));

        block.reduce_block_and(0, 1, 0, true).unwrap();
        block.reduce_block_and(0, 2, 0, false).unwrap();
        assert_eq!(block.lanes[0].barrier_result, Some(false));
        assert_eq!(block.lanes[1].barrier_result, Some(false));

        block.reduce_block_and(0, 1, 0, true).unwrap();
        block.reduce_block_and(0, 2, 0, true).unwrap();
        assert_eq!(block.lanes[0].barrier_result, Some(true));
        assert_eq!(block.lanes[1].barrier_result, Some(true));
    }

    #[test]
    fn partial_block_barrier_releases_only_after_its_declared_count() {
        let mut block = Cta::new(160, 0, 0);
        for warp in 0..4 {
            for lane in 0..32 {
                if warp == 3 && lane == 31 {
                    continue;
                }
                block
                    .synchronize_block(warp, 1 << lane, 1, Some(128))
                    .unwrap();
            }
        }
        let pending = block.dispatch().unwrap();
        assert_eq!(pending.warp, 3);
        assert_eq!(pending.lanes, 1 << 31);
        block.synchronize_block(3, 1 << 31, 1, Some(128)).unwrap();
        assert_eq!(block.dispatch().unwrap().warp, 4);
        let released = block.dispatch().unwrap();
        assert_eq!(released.warp, 0);
        assert_eq!(released.lanes, u32::MAX);
    }

    #[test]
    fn divergent_warp_restores_saved_waiters_and_releases_surviving_lanes() {
        let mut block = Cta::new(3, 0, 0);
        let dispatch = block.dispatch().unwrap();
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 3,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        block.open_reconvergence(dispatch, begin).unwrap();
        block.invalidate_shared_pc(0);
        block.lanes[0].pc = 4;
        block.lanes[2].pc = 4;
        block.synchronize_warp(0, 1, 0, 4).unwrap();
        let inner_dispatch = block.dispatch().unwrap();
        assert_eq!(inner_dispatch.lanes, 2);
        let saved = block
            .save_reconvergence(0, 0, inner_dispatch.lanes)
            .unwrap();
        let inner = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 0,
                reconvergent: false,
            },
            ..begin
        };
        let lane = inner_dispatch.lanes.trailing_zeros() as usize;
        block.open_reconvergence(inner_dispatch, inner).unwrap();
        block.lanes[lane].pc += 1;
        block
            .synchronize_warp(0, inner_dispatch.lanes, 0, 1)
            .unwrap();
        block
            .restore_reconvergence(0, 1, saved, inner_dispatch.lanes)
            .unwrap();

        block.exit(0, 2).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 4);
        block.synchronize_warp(0, 4, 1, 4).unwrap();
        let resumed = block.dispatch().unwrap();
        assert_eq!(resumed.pc, 4);
        assert_eq!(resumed.lanes, 5);
    }

    #[test]
    fn independent_spills_keep_the_outer_waiters_until_both_paths_return() {
        let mut cta = Cta::new(2, 0, 0);
        let both = cta.dispatch().unwrap();
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 6,
                offset: 3,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        cta.open_reconvergence(both, begin).unwrap();
        let mut tokens = [0; 2];
        for (lane, token) in tokens.iter_mut().enumerate() {
            let bit = 1 << lane;
            *token = cta.save_reconvergence(0, 6, bit).unwrap();
            cta.open_reconvergence(
                Dispatch {
                    pc: 10 + lane,
                    lanes: bit,
                    ..both
                },
                begin,
            )
            .unwrap();
        }
        assert!(cta.restore_reconvergence(0, 6, tokens[0], 1).is_err());
        for (lane, token) in tokens.into_iter().enumerate() {
            let bit = 1 << lane;
            cta.synchronize_warp(0, bit, 6, 14 + lane).unwrap();
            cta.restore_reconvergence(0, 6, token, bit).unwrap();
            cta.synchronize_warp(0, bit, 6, 4).unwrap();
            if lane == 0 {
                assert_eq!(cta.dispatch().unwrap().lanes, 2);
            }
        }
        assert_eq!(cta.dispatch().unwrap().lanes, 3);
    }

    #[test]
    fn a_later_full_warp_join_releases_only_skipped_barriers() {
        let mut cta = Cta::new(2, 0, 0);
        let both = cta.dispatch().unwrap();
        let begin = |id, offset| Decoded {
            instruction: Instruction::BeginReconvergence {
                id,
                offset,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        cta.open_reconvergence(both, begin(0, 3)).unwrap();
        cta.open_reconvergence(both, begin(1, 10)).unwrap();
        cta.wait_for_warp(0, 1, 7, u32::MAX, false).unwrap();
        let pending = cta.dispatch().unwrap();
        assert!(cta.open_reconvergence(pending, begin(0, 4)).is_err());
        cta.wait_for_warp(0, 2, 7, u32::MAX, false).unwrap();
        assert_eq!(cta.dispatch().unwrap().lanes, 3);
        cta.open_reconvergence(Dispatch { pc: 7, ..both }, begin(0, 4))
            .unwrap();
        assert!(cta
            .open_reconvergence(Dispatch { pc: 7, ..both }, begin(1, 4))
            .is_err());
    }

    #[test]
    fn masked_warp_waits_release_independent_lane_groups() {
        let mut block = Cta::new(4, 0, 0);
        block.wait_for_warp(0, 1, 5, 0b0011, false).unwrap();
        block.wait_for_warp(0, 4, 5, 0b1100, false).unwrap();
        assert_eq!(block.warps[0].ready, 0b1010);

        block.wait_for_warp(0, 2, 5, 0b0011, false).unwrap();
        assert_eq!(block.warps[0].ready, 0b1011);
        block.exit(0, 8).unwrap();
        assert_eq!(block.warps[0].ready, 0b0111);
    }

    #[test]
    fn breaking_a_reliable_barrier_releases_waiting_lanes() {
        // The released warp-exchange kernel uses this reliable BREAK encoding.
        let released = Instruction::decode(0x0000_0000_0002_1942, 0x000f_ea00_0180_0100).unwrap();
        assert!(matches!(
            released.instruction,
            Instruction::BreakReconvergence {
                id: 2,
                condition: 3
            }
        ));
        assert_eq!(released.predicate, 1);

        let mut block = Cta::new(2, 0, 0);
        // BSSY.RELIABLE B1, four instructions past the current PC.
        let begin = Instruction::decode(0x0000_0030_0001_7945, 0x0380_0100).unwrap();
        let dispatch = block.dispatch().unwrap();
        block.open_reconvergence(dispatch, begin).unwrap();
        block.invalidate_shared_pc(0);
        block.lanes[0].pc = 4;
        block.lanes[1].pc = 6;

        let Instruction::Reconverge(id) = Instruction::decode(0x0001_7941, 0x0380_0100)
            .unwrap()
            .instruction
        else {
            panic!("expected BSYNC.RELIABLE");
        };
        block.synchronize_warp(0, 1, id, 4).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 2);

        let Instruction::BreakReconvergence { id, condition: 7 } =
            Instruction::decode(0x0001_8942, 0x0380_0100)
                .unwrap()
                .instruction
        else {
            panic!("expected BREAK.RELIABLE");
        };
        block.break_reconvergence(0, 2, id).unwrap();
        assert_eq!(block.warps[0].ready, 3);
        assert_eq!(block.lanes[1].pc, 6);
    }

    #[test]
    fn divergent_dispatches_can_enter_the_same_reconvergence_point() {
        let mut block = Cta::new(2, 0, 0);
        let first = Dispatch {
            warp: 0,
            pc: 0,
            lanes: 1,
            first_lane: 0,
        };
        let second = Dispatch {
            lanes: 2,
            first_lane: 1,
            ..first
        };
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 3,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        block.open_reconvergence(first, begin).unwrap();
        assert!(block.open_reconvergence(first, begin).is_err());
        block.open_reconvergence(second, begin).unwrap();
        block.lanes[0].pc = 4;
        block.lanes[1].pc = 4;
        block.synchronize_warp(0, 1, 0, 4).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 2);
        block.synchronize_warp(0, 2, 0, 4).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 3);

        // The released CCCL batch kernel enters different BSSY sites with
        // disjoint lanes while both sites use the same B register.
        let mut split = Cta::new(2, 0, 0);
        split.open_reconvergence(first, begin).unwrap();
        split
            .open_reconvergence(Dispatch { pc: 1, ..second }, begin)
            .unwrap();
        assert_eq!(split.warps[0].reconvergence[0].len(), 2);
        split.synchronize_warp(0, 1, 0, 4).unwrap();
        assert_eq!(split.warps[0].reconvergence[0].len(), 1);
        split.synchronize_warp(0, 2, 0, 5).unwrap();
        assert!(split.warps[0].reconvergence[0].is_empty());

        let mut spilled = Cta::new(2, 0, 0);
        spilled.open_reconvergence(first, begin).unwrap();
        spilled
            .open_reconvergence(Dispatch { pc: 1, ..second }, begin)
            .unwrap();
        let token = spilled.save_reconvergence(0, 0, 1).unwrap();
        assert_eq!(spilled.warps[0].reconvergence[0].len(), 1);
        spilled.restore_reconvergence(0, 1, token, 1).unwrap();
        spilled.synchronize_warp(0, 1, 1, 4).unwrap();
        spilled.synchronize_warp(0, 2, 0, 5).unwrap();
        assert!(spilled.warps[0].reconvergence[0].is_empty());
        assert!(spilled.warps[0].reconvergence[1].is_empty());
    }

    #[test]
    fn restored_token_can_be_reused_for_one_lane_beside_a_newer_lane_group() {
        let mut block = Cta::new(2, 0, 0);
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 3,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        let dispatch = block.dispatch().unwrap();
        block.open_reconvergence(dispatch, begin).unwrap();
        let old = block.save_reconvergence(0, 0, 0b11).unwrap();
        block.restore_reconvergence(0, 1, old, 0b01).unwrap();
        assert_eq!(block.warps[0].reconvergence[1][0].participating, 0b11);
        block.synchronize_warp(0, 1, 1, 4).unwrap();
        block.synchronize_warp(0, 2, 1, 4).unwrap();
        assert!(block.warps[0].reconvergence[1].is_empty());

        block
            .open_reconvergence(
                Dispatch {
                    lanes: 0b10,
                    first_lane: 1,
                    ..dispatch
                },
                begin,
            )
            .unwrap();
        let new = block.save_reconvergence(0, 0, 0b10).unwrap();
        assert!(block.restore_reconvergence(0, 1, new, 0b01).is_err());
        assert!(block.restore_reconvergence(0, 1, new + 1, 0b01).is_err());
        block.lanes[0].registers[5] = old;
        block.lanes[1].registers[5] = new;
        block
            .restore_reconvergence_from_register(0, 1, 5, 0b11)
            .unwrap();
        assert_eq!(block.warps[0].reconvergence[1][0].participating, 0b11);
        block.synchronize_warp(0, 1, 1, 4).unwrap();
        block.synchronize_warp(0, 2, 1, 4).unwrap();
        assert!(block.warps[0].reconvergence[1].is_empty());
    }

    #[test]
    fn bsync_does_not_park_lane_outside_matching_barrier_mask() {
        let mut block = Cta::new(2, 0, 0);
        let begin = Decoded {
            instruction: Instruction::BeginReconvergence {
                id: 0,
                offset: 3,
                reconvergent: false,
            },
            predicate: super::super::TRUE_PREDICATE,
            inverted: false,
            uniform_predicate: false,
        };
        let first = Dispatch {
            warp: 0,
            pc: 0,
            lanes: 1,
            first_lane: 0,
        };
        block.open_reconvergence(first, begin).unwrap();
        block.lanes[0].pc = 4;
        block.lanes[1].pc = 4;
        block.synchronize_warp(0, 2, 0, 4).unwrap();
        assert_eq!(block.warps[0].ready, 3);
        block.synchronize_warp(0, 1, 0, 4).unwrap();
        assert_eq!(block.warps[0].ready, 3);
        assert!(block.warps[0].reconvergence[0].is_empty());
        block.synchronize_warp(0, 2, 0, 4).unwrap();
        assert_eq!(block.warps[0].ready, 3);
    }

    #[test]
    fn warp_collective_uses_one_body_and_restores_each_paths_pc() {
        let mut block = Cta::new(2, 0, 0);
        block.lanes[0].pc = 10;
        block.lanes[1].pc = 20;
        block.begin_collective(0, 1, 3, 3).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 2);
        block.begin_collective(0, 2, 3, 4).unwrap();
        let body = block.dispatch().unwrap();
        assert_eq!(body.pc, 20);
        assert_eq!(body.lanes, 3);

        block.end_collective(0, 1, 24).unwrap();
        assert_eq!(block.dispatch().unwrap().lanes, 2);
        block.end_collective(0, 2, 24).unwrap();
        assert_eq!(block.lanes[0].pc, 13);
        assert_eq!(block.lanes[1].pc, 24);
        let resumed = block.dispatch().unwrap();
        assert_eq!(resumed.pc, 13);
        assert_eq!(resumed.lanes, 1);
    }
}
