/* SPDX-License-Identifier: MIT */

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::ops::Bound::{Excluded, Unbounded};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use rustc_apfloat::{
    ieee::{BFloat, Double, Float8E4M3FN, Float8E5M2, Half, Single},
    Float, FloatConvert, Round,
};

use crate::atomic_memory::AtomicOperation;

use super::super::{gpu_time_ns, invalid};
use super::{ConstantBanks, Memory, TexturePool, WorkSlice};

mod cluster;
mod cta;
mod instruction;
mod mufu;
mod parallel;
mod tensor;

use cluster::{
    is_cluster_shared_address, local_shared_range, MAX_CTAS_PER_CLUSTER, SHARED_WINDOW_HIGH,
};
use cta::{Cta, Dispatch, WARP_THREADS};
use instruction::{
    AtomicOperands, ComparePrecision, ConvergenceRegister, Decoded, DoubleOperation,
    FloatComparison, FloatFormat, FloatInput, FloatOperation, Fp8Format, FunnelShiftKind,
    HalfInput, HalfLanes, HalfOperation, HalfSource, Instruction, IntToFloatFormat, IntegerLanes,
    LoadKind, OperandSource, PredicateCombination, QueriedAddressSpace, ScalarOperand,
    SharedAtomicOperation, UniformAddress,
};

const INSTRUCTION_BYTES: u64 = 16;
const MAX_CTA_THREADS: u32 = 1024;
// Multi-block, single-thread grids can poll an independently scheduled
// peer. Keep their polling bound separate from multi-lane CTA work.
const MAX_POLL_INSTRUCTIONS_PER_THREAD: usize = 1 << 21;
// The SM120 deterministic reduction (#832) divides 2^31 items across
// 400 CTAs of 128 lanes. A lane takes about 8,389 x 396 instructions
// before the final reduction. Bound even a lane that never exits.
const MAX_INSTRUCTIONS_PER_THREAD: usize = 1 << 22;
// The SM120 segmented-sort checker (#841) uses one CTA for 1,024
// segments. Its half_t inner loop takes up to 8 * 32,768 * 56 slots per
// lane. Share this larger allowance across small multi-lane grids.
const MAX_SINGLE_CTA_INSTRUCTIONS_PER_THREAD: usize = 1 << 24;
// A one-thread grid runs the entire serial workload on one lane. The SM120
// shuffle_iterator uniformity kernel passes after more than 3.22 billion
// instructions. Bound this case independently of multi-thread kernels.
const MAX_SERIAL_INSTRUCTIONS: usize = 1 << 32;
// Each launched thread needs at least one instruction. Keep the launch
// limit independent of any work earned by completed clusters.
const GRID_INSTRUCTION_WINDOW: usize = 1 << 36;
// The 599,187-block SM120 run-length grid (#851) had issued over
// 455,000 blocks at 2^36 slots and finished in 90.49 billion slots.
// The deterministic reduction (#832) needs about 170 billion. Permit
// one window per quarter of the grid, at most 2^38 slots in total.
const GRID_WINDOWS: u32 = 4;
// Most instructions are near the entry point. Cache called code by GPU
// virtual address and bound it independently of the execution budget.
const ENTRY_CACHE_INSTRUCTIONS: usize = 4096;
const EXTERNAL_CACHE_INSTRUCTIONS: usize = 4096;
const STAGING_PAGE_BYTES: usize = 4096;
const WORDS_PER_PAGE: usize = STAGING_PAGE_BYTES / size_of::<u32>();
const DIRTY_MASK_BITS: usize = u64::BITS as usize;
// Released CCCL v3.6.1 mdspan copy fills 1,441,398,784 bytes in one grid.
// Permit that validated uniform fill while bounding staged pages to 2 GiB.
// Nvmath transpose staged 80.7 MiB of mixed pages before its 12,504-block
// grid finished; its largest declared allocation is 300,060,003 bytes.
// Keep a separate finite mixed-page bound that admits that allocation.
const MAX_STAGED_PAGES: usize = (2 * 1024 * 1024 * 1024) / STAGING_PAGE_BYTES;
const MAX_MIXED_PAGES: usize = (512 * 1024 * 1024) / STAGING_PAGE_BYTES;
const MAX_GLOBAL_LOAD_BYTES: usize = 32;
// CUDA compute capabilities supported by the emulator allow 512 KiB per thread.
const MAX_THREAD_LOCAL_BYTES: usize = 512 * 1024;
const THREAD_LOCAL_WINDOW_END: usize = 1 << 24;
const ZERO_REGISTER: u8 = 255;
// The released SM120 mdspan copy writes UR74 and uses UR74/UR75 as a
// global-store descriptor. Keep that pair in the warp-uniform register bank.
const UNIFORM_REGISTERS: usize = 128;
// Blackwell uses UR63 as an address register and encodes URZ as 0xff.
// Give the zero operand its own slot outside the addressable register bank.
const UNIFORM_ZERO_REGISTER: usize = UNIFORM_REGISTERS;
const UNIFORM_SLOTS: usize = UNIFORM_REGISTERS + 1;
const HOPPER_URZ: usize = 63;

fn uniform_register(encoded: u8) -> u8 {
    if encoded == ZERO_REGISTER {
        UNIFORM_ZERO_REGISTER as u8
    } else {
        encoded
    }
}

// A pair always starts at an even index. The six-bit zero descriptor
// used by Hopper cannot designate a pair beginning at UR63.
fn zero_uniform_pair(index: usize) -> bool {
    matches!(index, HOPPER_URZ | UNIFORM_ZERO_REGISTER)
}
const TRUE_PREDICATE: usize = 7;

#[derive(Clone, Copy)]
struct DeviceLaunchPool {
    base: u64,
    end: u64,
    stride: u64,
    queue: u64,
}

impl DeviceLaunchPool {
    fn from_constants(constants: &ConstantBanks) -> Option<Self> {
        // The released CUDA device runtime passes its launch-slot pool and
        // queue QMD through constant bank one. R580 and R620 place the same
        // fields eight bytes apart; accept only one validated layout.
        let bank = &constants[1];
        let word = |offset: usize| {
            bank.get(offset..offset + 4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        };
        let pointer = |offset: usize| {
            bank.get(offset..offset + 8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
        };
        let mut selected = None;
        for offset in [0x138, 0x140] {
            let (Some(base), Some(slots), Some(stride), Some(queue)) = (
                pointer(offset),
                word(offset + 0x18).map(u64::from),
                word(offset + 0x1c).map(u64::from),
                pointer(offset + 0x80),
            ) else {
                continue;
            };
            if base == 0
                || queue == 0
                || slots == 0
                || slots > 4096
                || !(0x400..=0x10000).contains(&stride)
                || !stride.is_power_of_two()
                || !base.is_multiple_of(stride)
                || !queue.is_multiple_of(256)
            {
                continue;
            }
            let Some(end) = slots
                .checked_mul(stride)
                .and_then(|size| base.checked_add(size))
            else {
                continue;
            };
            if selected
                .replace(Self {
                    base,
                    end,
                    stride,
                    queue,
                })
                .is_some()
            {
                return None;
            }
        }
        selected
    }

    fn range(self) -> Range<u64> {
        self.base..self.end
    }

    fn slot(self, address: u64) -> Option<u64> {
        self.range()
            .contains(&address)
            .then(|| self.base + (address - self.base) / self.stride * self.stride)
    }
}

enum StorePublication {
    Validate,
    Publish,
}

#[derive(Clone, Copy)]
enum CachedInstruction {
    Encoded { low: u64, high: u64 },
    Decoded(Decoded),
}

impl CachedInstruction {
    fn lookup<'a>(
        pc: usize,
        entry: usize,
        local: &'a [Option<Self>],
        external: &'a [Option<(usize, Self)>],
    ) -> Option<&'a Self> {
        if let Some(slot) = local.get(pc.wrapping_sub(entry)) {
            return slot.as_ref();
        }
        // Large kernels revisit loops far beyond the entry window. Tag each
        // external slot with its full PC so later loops can replace cold code
        // without growing the cache or reusing a colliding instruction.
        let (address, instruction) = external.get(pc % EXTERNAL_CACHE_INSTRUCTIONS)?.as_ref()?;
        (*address == pc).then_some(instruction)
    }
}

impl Dispatch {
    // Snapshot inputs for the same lanes that issue will execute. Defer an
    // address error until its lane is issued. An earlier lane can still fault
    // while reading bytes that were missing from the snapshot.
    fn prepare<T>(
        &self,
        lanes: &[Lane],
        count: usize,
        decoded: &Decoded,
        mut read: impl FnMut(&Lane) -> io::Result<T>,
    ) -> [Option<io::Result<T>>; WARP_THREADS] {
        let mut inputs = [const { None }; WARP_THREADS];
        let mut selected = self.lanes;
        for _ in 0..count {
            let index = selected.trailing_zeros() as usize;
            selected &= selected - 1;
            let lane = &lanes[index];
            if lane.remaining == 0 {
                break;
            }
            if lane.enabled(*decoded) {
                let result = read(lane);
                let failed = result.is_err();
                inputs[index] = Some(result);
                if failed {
                    break;
                }
            }
        }
        inputs
    }

    // Commit only the lanes that finished. An interrupted warp retains
    // the failing lane and its successors for the next service slice.
    fn issue(
        &mut self,
        lanes: &mut [Lane],
        count: usize,
        decoded: &Decoded,
        block: u32,
        entry: usize,
        mut execute: impl FnMut(&mut Lane, u32) -> io::Result<()>,
    ) -> io::Result<()> {
        let first = self.warp * WARP_THREADS;
        let pc = self.pc;
        let unconditional = decoded.predicate == TRUE_PREDICATE && !decoded.inverted;
        let mut selected = self.lanes;
        for ordinal in 0..count {
            // A full slice issues every lane in order, even when predicated
            // off. Keep the pending mask for faults and partial slices.
            let index = if count == WARP_THREADS {
                ordinal
            } else {
                selected.trailing_zeros() as usize
            };
            let lane = &mut lanes[index];
            let thread = first + index;
            if lane.remaining == 0 {
                self.lanes = selected;
                return Err(Grid::lane_budget_error(thread, block, pc, entry));
            }
            lane.pc = pc + 1;
            if unconditional || lane.enabled(*decoded) {
                if let Err(error) = execute(lane, thread as u32) {
                    self.lanes = selected;
                    lane.pc = pc;
                    let offset = (pc as i128 - entry as i128) * i128::from(INSTRUCTION_BYTES);
                    log::error!("Shader block {block} thread {thread} at offset {offset:#x} failed: {error}");
                    return Err(error);
                }
            }
            lane.remaining -= 1;
            selected &= selected - 1;
        }
        self.lanes = selected;
        Ok(())
    }
}

struct LocalLoad {
    address: u64,
    length: usize,
    width: usize,
    signed: bool,
    destination: usize,
    issued: u32,
    enabled: u32,
}

// Only an exhausted quota may be replenished in the current dispatch.
// A cooperative YIELD can use the very last slot and must still stop.
enum SerialStop {
    Complete,
    Paused,
    QuotaExhausted,
}

pub(super) struct Grid {
    entry: usize,
    entry_instructions: Vec<Option<CachedInstruction>>,
    external_instructions: Vec<Option<(usize, CachedInstruction)>>,
    constants: ConstantBanks,
    blocks: u32,
    grid_dimensions: [u32; 3],
    block_dimensions: [u32; 3],
    thread_local_memory: ThreadLocalLayout,
    texture_headers: TexturePool,
    texture_header_version: u8,
    block: u32,
    next_unlaunched: u32,
    retired_blocks: u32,
    extensions: u32,
    cluster_dimensions: [u32; 3],
    ctas: Vec<Cta>,
    rank: usize,
    cluster_phase: u32,
    cluster_arrived: u32,
    cluster_live: u32,
    dispatch: Option<(Dispatch, Decoded)>,
    shuffle_sources: [u32; WARP_THREADS],
    store_publication: Option<StorePublication>,
    remaining: usize,
    writes: StagedWrites,
    parallel_workers: Option<Vec<Grid>>,
    parallel_worker: bool,
    parallel_publication: Option<StorePublication>,
    next_parallel_cluster: Option<Arc<AtomicU32>>,
}

impl Grid {
    pub(super) fn new(
        program: u64,
        constants: ConstantBanks,
        grid_dimensions: [u32; 3],
        block_dimensions: [u32; 3],
        shared: usize,
        cluster_dimensions: [u32; 3],
    ) -> io::Result<Self> {
        let threads = block_dimensions
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .filter(|threads| (1..=MAX_CTA_THREADS).contains(threads))
            .ok_or_else(|| invalid("Unsupported QMD block dimensions"))?;
        if grid_dimensions.contains(&0) {
            return Err(invalid("Unsupported QMD grid dimensions"));
        }
        let cluster_size = cluster_dimensions
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .filter(|size| (1..=MAX_CTAS_PER_CLUSTER).contains(size))
            .ok_or_else(|| invalid("Unsupported QMD cluster dimensions"))?;
        let blocks = grid_dimensions
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .and_then(|clusters| clusters.checked_mul(cluster_size))
            .filter(|&blocks| {
                u64::from(blocks) * u64::from(threads) <= GRID_INSTRUCTION_WINDOW as u64
            })
            .ok_or_else(|| invalid("grid exceeds the software execution budget"))?;
        let entry = usize::try_from(program / INSTRUCTION_BYTES)
            .map_err(|_| invalid("Shader entry point exceeds the execution address space"))?;
        let launch_pool = DeviceLaunchPool::from_constants(&constants);
        let lane_limit = match (blocks, threads) {
            (1, 1) => MAX_SERIAL_INSTRUCTIONS,
            (_, 1) => MAX_POLL_INSTRUCTIONS_PER_THREAD,
            _ => (MAX_SINGLE_CTA_INSTRUCTIONS_PER_THREAD / blocks as usize)
                .max(MAX_INSTRUCTIONS_PER_THREAD),
        };
        Ok(Self {
            entry,
            entry_instructions: vec![None; ENTRY_CACHE_INSTRUCTIONS],
            external_instructions: Vec::new(),
            constants,
            blocks,
            grid_dimensions,
            block_dimensions,
            thread_local_memory: ThreadLocalLayout::default(),
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_dimensions,
            block: 0,
            next_unlaunched: cluster_size,
            retired_blocks: 0,
            extensions: 0,
            ctas: (0..cluster_size)
                .map(|rank| {
                    let mut cta = Cta::for_grid(threads, shared, entry, lane_limit);
                    cta.coordinates = coordinates(rank, cluster_dimensions);
                    cta
                })
                .collect(),
            rank: 0,
            cluster_phase: 0,
            cluster_arrived: 0,
            cluster_live: threads * cluster_size,
            dispatch: None,
            shuffle_sources: [0; WARP_THREADS],
            store_publication: None,
            remaining: GRID_INSTRUCTION_WINDOW,
            writes: StagedWrites::Local(StagedWriteBuffer {
                launches: launch_pool.map(|pool| Box::new(DeviceLaunchTracking::new(pool))),
                ..StagedWriteBuffer::default()
            }),
            parallel_workers: None,
            parallel_worker: false,
            parallel_publication: None,
            next_parallel_cluster: None,
        })
    }

    pub(super) fn with_thread_local_memory(
        mut self,
        [low, high]: [usize; 2],
        window: Option<u64>,
    ) -> io::Result<Self> {
        if low + high > MAX_THREAD_LOCAL_BYTES {
            return Err(invalid("QMD exceeds the thread-local memory limit"));
        }
        self.thread_local_memory = ThreadLocalLayout { low, high, window };
        Ok(self)
    }

    pub(super) fn with_texture_headers(mut self, headers: TexturePool, version: u8) -> Self {
        self.texture_headers = headers;
        self.texture_header_version = version;
        self
    }

    pub(super) fn service(
        &mut self,
        memory: &Memory,
        slice: &mut WorkSlice<'_>,
    ) -> io::Result<bool> {
        if !self.parallel_worker && self.parallel_workers.is_none() {
            self.start_parallel_workers()?;
        }
        if self.parallel_workers.is_some() {
            self.step_parallel(memory, slice)
        } else {
            self.step_serial(memory, &mut slice.remaining, None)
                .map(|stop| matches!(stop, SerialStop::Complete))
        }
    }

    // Called only after a window is exhausted. A claim, cancellation, or
    // partially executed cluster does not prove that its CTAs have retired.
    #[cold]
    fn extend_grid_budget(&mut self) -> io::Result<()> {
        let retired = match &self.parallel_workers {
            Some(workers) => workers.iter().map(|worker| worker.retired_blocks).sum(),
            None => self.retired_blocks,
        };
        let next = self.extensions + 1;
        log::debug!(
            "Shader exhausted grid window {next} with {retired}/{} blocks retired",
            self.blocks
        );
        if self.parallel_worker
            || next >= GRID_WINDOWS
            || u64::from(retired) * u64::from(GRID_WINDOWS)
                < u64::from(self.blocks) * u64::from(next)
        {
            return Err(invalid("shader exceeds the per-grid execution budget"));
        }
        self.extensions = next;
        self.remaining = GRID_INSTRUCTION_WINDOW;
        Ok(())
    }

    fn step_serial(
        &mut self,
        memory: &Memory,
        budget: &mut usize,
        request_pending: Option<&AtomicBool>,
    ) -> io::Result<SerialStop> {
        while self.block < self.blocks && *budget != 0 {
            // Yield at a warp boundary so a VFIO request need not wait
            // for the entire parallel batch to finish.
            if request_pending.is_some_and(|pending| pending.load(Ordering::Acquire)) {
                return Ok(SerialStop::Paused);
            }
            if self.writes.has_sked_qmd() {
                return Ok(SerialStop::Paused);
            }
            // Shared stores can be validated and published only after every
            // parallel cluster has stopped at a service-slice boundary.
            if self.parallel_worker && self.store_publication.is_some() {
                return Ok(SerialStop::Paused);
            }
            if self.dispatch.is_none()
                || self.dispatch.is_some_and(|(_, decoded)| {
                    matches!(
                        decoded.instruction,
                        Instruction::ReduceAdd64 { .. } | Instruction::Atomic { .. }
                    )
                })
            {
                if let Some(publication) = &self.store_publication {
                    if matches!(publication, StorePublication::Validate)
                        && !self.writes.validate(memory, budget)?
                    {
                        return Ok(SerialStop::Paused);
                    }
                    self.store_publication = Some(StorePublication::Publish);
                    if !self.writes.publish(memory, budget)? {
                        return Ok(SerialStop::Paused);
                    }
                    self.store_publication = None;
                    if *budget == 0 {
                        return Ok(SerialStop::Paused);
                    }
                }
            }
            let mut original_immediate = false;
            if self.remaining == 0 {
                self.extend_grid_budget()?;
            }
            let (mut dispatch, decoded) = match self.dispatch.take() {
                Some(current) => current,
                None => {
                    let dispatch = self.next_dispatch()?;
                    let mut decoded = self.instruction(memory, dispatch)?;
                    // Record the original operation before warp broadcasts can
                    // replace it with a NOP. Resumed slices keep the same CTA.
                    self.ctas[self.rank].record_register_writes(&decoded.instruction);
                    // Clock and convergence reads can become moves containing
                    // a value sampled for this warp alone.
                    original_immediate = matches!(
                        decoded.instruction,
                        Instruction::MoveImmediate(..) | Instruction::MoveImmediatePair(..)
                    );
                    match decoded.instruction {
                        Instruction::BeginReconvergence { .. } => {
                            self.ctas[self.rank].open_reconvergence(dispatch, decoded)?;
                        }
                        Instruction::ReadClock { dst, uniform, wide } => {
                            // Take one sample for the dispatch, including when the
                            // service slice ends partway through the warp.
                            let time = gpu_time_ns();
                            let words = [time as u32, (time >> 32) as u32];
                            decoded.instruction = if uniform {
                                let cta = &mut self.ctas[self.rank];
                                if usize::from(dst) != UNIFORM_ZERO_REGISTER
                                    && cta.predicated_lanes(
                                        dispatch,
                                        decoded.predicate,
                                        decoded.inverted,
                                        decoded.uniform_predicate,
                                    ) != 0
                                {
                                    let hopper = memory.model.is_gh100();
                                    cta.broadcast_uniform(dispatch.warp, dst, words[0], hopper);
                                    if wide {
                                        cta.broadcast_uniform(
                                            dispatch.warp,
                                            dst + 1,
                                            words[1],
                                            hopper,
                                        );
                                    }
                                }
                                Instruction::Nop
                            } else if dst == ZERO_REGISTER {
                                Instruction::Nop
                            } else if wide {
                                Instruction::MoveImmediatePair(dst, words)
                            } else {
                                Instruction::MoveImmediate(dst, words[0])
                            };
                        }
                        Instruction::Elect { target, .. } => {
                            let elected = self.ctas[self.rank].predicated_lanes(
                                dispatch,
                                decoded.predicate,
                                decoded.inverted,
                                decoded.uniform_predicate,
                            );
                            decoded.instruction = Instruction::Elect {
                                target,
                                leader: elected.trailing_zeros(),
                            };
                        }
                        Instruction::BranchWarpAny(offset) => {
                            let taken = self.ctas[self.rank].predicated_lanes(
                                dispatch,
                                decoded.predicate,
                                decoded.inverted,
                                decoded.uniform_predicate,
                            );
                            decoded.instruction = if taken == 0 {
                                Instruction::Nop
                            } else {
                                Instruction::Branch(offset, TRUE_PREDICATE as u8)
                            };
                            decoded.predicate = TRUE_PREDICATE;
                            decoded.inverted = false;
                        }
                        Instruction::ReadConvergenceRegister(dst, ConvergenceRegister::Active) => {
                            decoded.instruction = Instruction::MoveImmediate(dst, dispatch.lanes);
                        }
                        Instruction::WriteActiveMask(src) => {
                            let cta = &self.ctas[self.rank];
                            let enabled = cta.predicated_lanes(
                                dispatch,
                                decoded.predicate,
                                decoded.inverted,
                                decoded.uniform_predicate,
                            );
                            if enabled != dispatch.lanes
                                || (0..WARP_THREADS).any(|lane| {
                                    dispatch.lanes & (1u32 << lane) != 0
                                        && cta.lanes[dispatch.warp * WARP_THREADS + lane].registers
                                            [usize::from(src)]
                                            != dispatch.lanes
                                })
                            {
                                return Err(invalid("Unsupported active-mask write"));
                            }
                            // The released runtime restores the current mask
                            // with both PQUAD and plain BMOV writes.
                            decoded.instruction = Instruction::Nop;
                        }
                        Instruction::SaveReconvergence { dst, id } => {
                            let cta = &mut self.ctas[self.rank];
                            if dst == ZERO_REGISTER {
                                let enabled = cta.predicated_lanes(
                                    dispatch,
                                    decoded.predicate,
                                    decoded.inverted,
                                    decoded.uniform_predicate,
                                );
                                cta.clear_reconvergence(dispatch.warp, id, enabled);
                                decoded.instruction = Instruction::Nop;
                            } else {
                                let enabled = cta.predicated_lanes(
                                    dispatch,
                                    decoded.predicate,
                                    decoded.inverted,
                                    decoded.uniform_predicate,
                                );
                                let token = cta.save_reconvergence(dispatch.warp, id, enabled)?;
                                decoded.instruction = Instruction::MoveImmediate(dst, token);
                            }
                        }
                        Instruction::RestoreReconvergence { id, src } => {
                            let cta = &mut self.ctas[self.rank];
                            let enabled = cta.predicated_lanes(
                                dispatch,
                                decoded.predicate,
                                decoded.inverted,
                                decoded.uniform_predicate,
                            );
                            cta.restore_reconvergence_from_register(
                                dispatch.warp,
                                id,
                                src,
                                enabled,
                            )?;
                            decoded.instruction = Instruction::Nop;
                        }
                        _ => {}
                    }
                    if let Instruction::BranchIfDivergent { mask, offset }
                    | Instruction::BranchIfConverged { mask, offset } = decoded.instruction
                    {
                        let divergent = self.ctas[self.rank].is_divergent(dispatch, mask)?;
                        decoded.instruction = if divergent
                            == matches!(decoded.instruction, Instruction::BranchIfDivergent { .. })
                        {
                            Instruction::Branch(offset, TRUE_PREDICATE as u8)
                        } else {
                            Instruction::Nop
                        };
                    }
                    if let Instruction::MoveToUniform {
                        dst,
                        src,
                        unmatched,
                    } = decoded.instruction
                    {
                        let enabled = self.ctas[self.rank].predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        if enabled != 0 {
                            let thread =
                                dispatch.warp * WARP_THREADS + enabled.trailing_zeros() as usize;
                            let cta = &mut self.ctas[self.rank];
                            let value = cta.lanes[thread].registers[usize::from(src)];
                            // R2UR returns a retry mask. Only participating lanes
                            // with a different source need another transfer.
                            if unmatched != TRUE_PREDICATE {
                                let mut pending = enabled;
                                while pending != 0 {
                                    let index = pending.trailing_zeros() as usize;
                                    pending &= pending - 1;
                                    let lane = &mut cta.lanes[dispatch.warp * WARP_THREADS + index];
                                    lane.predicates[unmatched] =
                                        lane.registers[usize::from(src)] != value;
                                }
                            }
                            if dst != ZERO_REGISTER {
                                // Predication controls the source and the per-lane
                                // retry result, not visibility of the uniform write.
                                cta.broadcast_uniform(
                                    dispatch.warp,
                                    dst,
                                    value,
                                    memory.model.is_gh100(),
                                );
                            }
                        }
                        decoded.instruction = Instruction::Nop;
                    }
                    let uniform_write = match decoded.instruction {
                        Instruction::MoveUniformImmediate(dst, value) => Some((dst, value, None)),
                        Instruction::ReadClusterBlock { dst, uniform: true } => {
                            Some((dst, self.rank as u32, None))
                        }
                        Instruction::UniformAddressAdd(dst, address) => {
                            let cta = &self.ctas[self.rank];
                            let enabled = cta.predicated_lanes(
                                dispatch,
                                decoded.predicate,
                                decoded.inverted,
                                decoded.uniform_predicate,
                            );
                            if enabled == 0 {
                                None
                            } else {
                                let thread = dispatch.warp * WARP_THREADS
                                    + enabled.trailing_zeros() as usize;
                                let lane = &cta.lanes[thread];
                                let (value, carry) =
                                    address.sum(&lane.uniform, &lane.uniform_predicates);
                                Some((dst, value, carry))
                            }
                        }
                        _ => None,
                    };
                    if let Some((dst, value, carry)) = uniform_write {
                        let cta = &mut self.ctas[self.rank];
                        let enabled = cta.predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        if enabled != 0 {
                            cta.broadcast_uniform(
                                dispatch.warp,
                                dst,
                                value,
                                memory.model.is_gh100(),
                            );
                            if let Some((carry, overflow)) = carry {
                                cta.broadcast_uniform_predicate(dispatch.warp, carry, overflow);
                            }
                        }
                        decoded.instruction = Instruction::Nop;
                    }
                    if let Instruction::CancelClusterLaunchControl { result, barrier } =
                        decoded.instruction
                    {
                        let enabled = self.ctas[self.rank].predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        if enabled != 0 {
                            let thread =
                                dispatch.warp * WARP_THREADS + enabled.trailing_zeros() as usize;
                            let lane = &self.ctas[self.rank].lanes[thread];
                            let result_address = lane.uniform[usize::from(result)];
                            let barrier_address = lane.uniform[usize::from(barrier)];
                            self.cancel_next_cluster(result_address, barrier_address)?;
                        }
                        decoded.instruction = Instruction::Nop;
                    }
                    let reduction = match decoded.instruction {
                        Instruction::ReduceWarpAnd(dst, src) => Some((dst, src, 0)),
                        Instruction::ReduceWarpMin(dst, src) => Some((dst, src, 1)),
                        Instruction::ReduceWarpSum(dst, src) => Some((dst, src, 2)),
                        Instruction::ReduceWarpMaxSigned(dst, src) => Some((dst, src, 3)),
                        Instruction::ReduceWarpMinSigned(dst, src) => Some((dst, src, 4)),
                        Instruction::ReduceWarpMax(dst, src) => Some((dst, src, 5)),
                        Instruction::ReduceWarpOr(dst, src) => Some((dst, src, 6)),
                        Instruction::ReduceWarpXor(dst, src) => Some((dst, src, 7)),
                        _ => None,
                    };
                    if let Some((dst, src, operation)) = reduction {
                        let cta = &self.ctas[self.rank];
                        let mut participants = cta.predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        let mut value = match operation {
                            2 => 0u32,
                            3 => i32::MIN as u32,
                            4 => i32::MAX as u32,
                            5 => 0u32,
                            6 => 0u32,
                            7 => 0u32,
                            _ => u32::MAX,
                        };
                        while participants != 0 {
                            let lane = participants.trailing_zeros() as usize;
                            let operand = cta.lanes[dispatch.warp * WARP_THREADS + lane].registers
                                [usize::from(src)];
                            value = match operation {
                                0 => value & operand,
                                1 => value.min(operand),
                                2 => value.wrapping_add(operand),
                                3 => (value as i32).max(operand as i32) as u32,
                                4 => (value as i32).min(operand as i32) as u32,
                                5 => value.max(operand),
                                7 => value ^ operand,
                                _ => value | operand,
                            };
                            participants &= participants - 1;
                        }
                        decoded.instruction = Instruction::MoveUniformImmediate(dst, value);
                    }
                    let vote_predicate = match decoded.instruction {
                        Instruction::VoteUniformAll { predicate, .. }
                        | Instruction::VoteUniformAny { predicate, .. }
                        | Instruction::VoteUniformMask(_, predicate)
                        | Instruction::VoteAny { predicate, .. }
                        | Instruction::VoteAll { predicate, .. } => Some(predicate),
                        _ => None,
                    };
                    if let Some(predicate) = vote_predicate {
                        let cta = &self.ctas[self.rank];
                        let participants = cta.predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        let votes = cta.predicated_lanes(
                            dispatch,
                            usize::from(predicate & 7),
                            predicate & 8 != 0,
                            false,
                        );
                        // Capture the whole warp's vote before work slicing.
                        let mask = participants & votes;
                        decoded.instruction = match decoded.instruction {
                            Instruction::VoteUniformAll { dst, .. } => {
                                Instruction::SetUniformPredicate(dst, mask == participants)
                            }
                            Instruction::VoteUniformAny { dst, .. } => {
                                Instruction::SetUniformPredicate(dst, mask != 0)
                            }
                            Instruction::VoteUniformMask(dst, _) => {
                                Instruction::MoveUniformImmediate(dst, mask)
                            }
                            Instruction::VoteAny { dst, target, .. } => Instruction::WriteVote {
                                dst,
                                target,
                                mask,
                                value: mask != 0,
                            },
                            Instruction::VoteAll { dst, target, .. } => Instruction::WriteVote {
                                dst,
                                target,
                                mask,
                                value: mask == participants,
                            },
                            _ => unreachable!("not a vote instruction"),
                        };
                    }
                    if let Instruction::Shuffle { src, .. } = decoded.instruction {
                        // Snapshot inputs once, including across service slices, so an in-place
                        // warp operation can never read a register it has already written.
                        let start = dispatch.warp * WARP_THREADS;
                        let count = (self.ctas[self.rank].lanes.len() - start).min(WARP_THREADS);
                        self.shuffle_sources[count..].fill(0);
                        for (value, lane) in self
                            .shuffle_sources
                            .iter_mut()
                            .zip(&self.ctas[self.rank].lanes[start..])
                        {
                            *value = lane.registers[usize::from(src)];
                        }
                    }
                    if let Instruction::Match {
                        src,
                        wide,
                        all_predicate,
                        ..
                    } = decoded.instruction
                    {
                        let participants = self.ctas[self.rank].predicated_lanes(
                            dispatch,
                            decoded.predicate,
                            decoded.inverted,
                            decoded.uniform_predicate,
                        );
                        // Compute all masks before writing any destinations. A
                        // matching lane can overwrite either word of its source.
                        let start = dispatch.warp * WARP_THREADS;
                        let lanes = &self.ctas[self.rank].lanes[start..];
                        let mut keys = [0u64; WARP_THREADS];
                        for (key, lane) in keys.iter_mut().zip(lanes) {
                            *key = if wide {
                                pair(&lane.registers, src)?
                            } else {
                                u64::from(lane.registers[usize::from(src)])
                            };
                        }
                        let mut pending = participants;
                        while pending != 0 {
                            let key = keys[pending.trailing_zeros() as usize];
                            let mask = keys
                                .iter()
                                .enumerate()
                                .filter(|&(_, &other)| other == key)
                                .fold(0u32, |mask, (i, _)| mask | (1 << i))
                                & pending;
                            pending &= !mask;
                            // MATCH.ALL needs just one comparison group. Any
                            // disagreement clears the result for the whole warp.
                            if all_predicate.is_some() && mask != participants {
                                self.shuffle_sources.fill(0);
                                break;
                            }
                            let mut members = mask;
                            while members != 0 {
                                self.shuffle_sources[members.trailing_zeros() as usize] = mask;
                                members &= members - 1;
                            }
                        }
                    }
                    if matches!(
                        decoded.instruction,
                        Instruction::BranchUniform(..)
                            | Instruction::Branch(..)
                            | Instruction::JumpImmediate(_)
                            | Instruction::JumpRegister(_)
                            | Instruction::JumpUniformRegister(_)
                            | Instruction::BranchRelativeRegister(..)
                    ) {
                        self.ctas[self.rank].invalidate_shared_pc(dispatch.warp);
                    }
                    (dispatch, decoded)
                }
            };
            let atomic = matches!(
                decoded.instruction,
                Instruction::ReduceAdd64 { .. } | Instruction::Atomic { .. }
            );
            if atomic
                && !self.writes.is_empty()
                && self.ctas[self.rank].predicated_lanes(
                    dispatch,
                    decoded.predicate,
                    decoded.inverted,
                    decoded.uniform_predicate,
                ) != 0
            {
                // An atomic must observe earlier writes to its
                // destination, even when the prior dispatch staged them.
                self.store_publication = Some(StorePublication::Validate);
                self.dispatch = Some((dispatch, decoded));
                continue;
            }
            // A dispatch already selects lanes at one PC. Keep that instruction
            // in the local loop until the slice runs out or the lanes finish.
            // Revisit the store-ordering check before each atomic lane.
            let count = if atomic {
                1
            } else {
                dispatch.lanes.count_ones() as usize
            };
            let count = count.min(*budget).min(self.remaining);
            *budget -= count;
            self.remaining -= count;
            if count == WARP_THREADS
                && matches!(
                    decoded.instruction,
                    Instruction::StoreGlobal {
                        width: 4 | 8 | 16,
                        system: false,
                        ..
                    }
                )
                && self.try_uniform_warp_store(dispatch.warp, &decoded)
            {
                continue;
            }
            if matches!(decoded.instruction, Instruction::LoadGlobal { .. }) {
                match self.try_local_load(memory, &mut dispatch, &decoded, count) {
                    Ok(true) => {
                        if dispatch.lanes != 0 {
                            self.dispatch = Some((dispatch, decoded));
                        }
                        continue;
                    }
                    Ok(false) => {}
                    Err(error) => {
                        *budget += count;
                        self.remaining += count;
                        self.dispatch = Some((dispatch, decoded));
                        return Err(error);
                    }
                }
            }
            let mut yielded = false;
            if matches!(
                decoded.instruction,
                Instruction::Tensor(_)
                    | Instruction::Yield
                    | Instruction::NanoSleep(_)
                    | Instruction::Exit(_)
                    | Instruction::BlockBarrier { .. }
                    | Instruction::PackedBlockBarrier(_)
                    | Instruction::BlockBarrierRedOr { .. }
                    | Instruction::BlockBarrierRedAnd { .. }
                    | Instruction::ClusterArrive
                    | Instruction::ClusterWait
                    | Instruction::MemoryFence
                    | Instruction::LoadClusterShared { .. }
                    | Instruction::StoreClusterShared { .. }
                    | Instruction::AddClusterShared { .. }
                    | Instruction::ReduceBarrier { .. }
                    | Instruction::Reconverge(_)
                    | Instruction::BreakReconvergence { .. }
                    | Instruction::BeginCollective { .. }
                    | Instruction::EndCollective
                    | Instruction::SynchronizeWarp(..)
                    | Instruction::Shuffle { .. }
                    | Instruction::Match { .. }
                    | Instruction::StoreGlobal { system: true, .. }
            ) || (self.ctas.len() > 1
                && matches!(
                    decoded.instruction,
                    Instruction::LoadGlobal {
                        kind: LoadKind::Generic,
                        ..
                    }
                ))
            {
                yielded = self.execute_warp_instruction(memory, &mut dispatch, decoded, count)?;
            } else {
                let inputs = DispatchInputs {
                    instruction: &decoded.instruction,
                    constants: &self.constants,
                    memory,
                    block_coordinates: self.ctas[self.rank].coordinates,
                    block_dimensions: self.block_dimensions,
                    thread_local_memory: self.thread_local_memory,
                    texture_headers: self.texture_headers,
                    texture_header_version: self.texture_header_version,
                    cluster_rank: self.rank as u32,
                    cluster_ctas: self.ctas.len() as u32,
                    exited_lanes: self.ctas[self.rank].exited_lanes(dispatch.warp),
                };
                let block = self.block;
                let cta = &mut self.ctas[self.rank];
                let first_thread = dispatch.warp * WARP_THREADS;
                let lanes = &mut cta.lanes[first_thread..];
                let pending = dispatch.lanes;
                let hopper = memory.model.is_gh100();
                // Register operations may reuse their decoded operands across
                // adjacent warps. Charge each full warp before issuing it so
                // the usual fault path can refund just its unfinished lanes.
                macro_rules! issue_register {
                    ($op:expr) => {
                        issue_register!($op, true)
                    };
                    ($op:expr, $share:expr $(,)?) => {{
                        loop {
                            let result = dispatch.issue(
                                &mut cta.lanes[dispatch.warp * WARP_THREADS..],
                                count,
                                &decoded,
                                block,
                                self.entry,
                                $op,
                            );
                            if result.is_err()
                                || count != WARP_THREADS
                                || inputs.cluster_ctas != 1
                                || !$share
                                || *budget < WARP_THREADS
                                || self.remaining < WARP_THREADS
                                || request_pending
                                    .is_some_and(|pending| pending.load(Ordering::Acquire))
                                || self.writes.has_sked_qmd()
                                || !cta.advance_full_warp(&mut dispatch)
                            {
                                break result;
                            }
                            *budget -= WARP_THREADS;
                            self.remaining -= WARP_THREADS;
                        }
                    }};
                }
                // Each lane reads its own operands and pays its instruction budget.
                let result = match (&mut self.writes, decoded.instruction) {
                    (_, Instruction::Nop | Instruction::BeginReconvergence { .. }) => {
                        // Reconvergence was opened once for the dispatch. Only
                        // per-thread PC advancement and accounting remain.
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |_, _| Ok(()))
                    }
                    // Constant loads decoded to immediates still honor each lane's predicate.
                    (_, Instruction::MoveUniformImmediatePair(dst, values)) => {
                        let value = u64::from(values[0]) | u64::from(values[1]) << 32;
                        issue_register!(|lane, _| lane.write_uniform_pair(dst, value, hopper))
                    }
                    (_, Instruction::MoveImmediatePair(dst, values)) => {
                        issue_register!(
                            |lane, _| {
                                write_pair_words(&mut lane.registers, usize::from(dst), values);
                                Ok(())
                            },
                            original_immediate
                        )
                    }
                    (_, Instruction::MoveImmediate(dst, value)) => {
                        issue_register!(
                            |lane, _| {
                                lane.write_word(dst, value, false, hopper);
                                Ok(())
                            },
                            original_immediate
                        )
                    }
                    (_, Instruction::Move(dst, src)) => {
                        issue_register!(|lane, _| {
                            let value = lane.registers[usize::from(src)];
                            lane.write_word(dst, value, false, hopper);
                            Ok(())
                        })
                    }
                    (_, Instruction::MoveFromUniform(dst, src)) => {
                        issue_register!(|lane, _| {
                            let value = lane.uniform[usize::from(src)];
                            lane.write_word(dst, value, false, hopper);
                            Ok(())
                        })
                    }
                    (_, Instruction::MoveUniformToPair(dst, src)) => {
                        issue_register!(|lane, _| {
                            set_pair(&mut lane.registers, dst, pair(&lane.uniform, src)?)
                        })
                    }
                    (
                        _,
                        Instruction::Permute {
                            dst,
                            low,
                            high: ScalarOperand::Register(high),
                            selectors: ScalarOperand::Immediate(selectors @ 0x7770..=0x7773),
                            uniform: true,
                        },
                    ) if usize::from(high) == UNIFORM_ZERO_REGISTER => {
                        // Bytes 1 through 3 select URZ. Only the low selector
                        // chooses a byte from the source register.
                        let shift = 8 * (selectors & 3);
                        issue_register!(|lane, _| {
                            let value = (lane.uniform[usize::from(low)] >> shift) & 0xff;
                            lane.write_word(dst, value, true, hopper);
                            Ok(())
                        })
                    }
                    (_, Instruction::BranchUniform(delta, condition)) => {
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |lane, _| {
                            branch_if(&mut lane.pc, delta, &lane.uniform_predicates, condition)
                        })
                    }
                    (
                        _,
                        Instruction::Permute {
                            dst,
                            low,
                            high: ScalarOperand::Register(high),
                            selectors: ScalarOperand::Immediate(0x7610),
                            uniform: false,
                        },
                    ) => {
                        // PRMT 0x7610 keeps bytes 0 and 1 of the low source
                        // and bytes 2 and 3 of the high source.
                        issue_register!(|lane, _| {
                            let low = lane.registers[usize::from(low)];
                            let high = lane.registers[usize::from(high)];
                            let value = (low & 0xffff) | (high & 0xffff_0000);
                            lane.write_word(dst, value, false, hopper);
                            Ok(())
                        })
                    }
                    (
                        _,
                        Instruction::MultiplyAdd {
                            dst,
                            multiplicand,
                            immediate,
                            addend,
                            negate_addend,
                        },
                    ) => issue_register!(|lane, _| {
                        let value = multiply_add_immediate(
                            &lane.registers,
                            multiplicand,
                            immediate,
                            addend,
                            negate_addend,
                        );
                        lane.write_word(dst, value, false, hopper);
                        Ok(())
                    }),
                    (
                        _,
                        Instruction::MultiplyAddWide {
                            dst,
                            multiplicand,
                            immediate,
                            addend,
                            signed: false,
                            carry_in: None,
                            carry_out: None,
                        },
                    ) => {
                        issue_register!(|lane, _| {
                            // Only the low 64 bits of the address are observable.
                            let registers = &mut lane.registers;
                            let product = u64::from(registers[usize::from(multiplicand)])
                                * u64::from(immediate);
                            let sum = product.wrapping_add(pair(registers, addend)?);
                            set_pair(registers, dst, sum)
                        })
                    }
                    (_, Instruction::ReadThreadId { dst, axis: 0 })
                        if inputs.block_dimensions[1..] == [1, 1] =>
                    {
                        issue_register!(|lane, thread| {
                            lane.write_word(dst, thread, false, hopper);
                            Ok(())
                        })
                    }
                    (_, Instruction::ReadBlockId { dst, axis }) => {
                        let value = inputs.block_coordinates[usize::from(axis)];
                        issue_register!(|lane, _| {
                            lane.write_word(dst, value, false, hopper);
                            Ok(())
                        })
                    }
                    (_, Instruction::Branch(delta, condition)) => {
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |lane, _| {
                            branch_if(&mut lane.pc, delta, &lane.predicates, condition)
                        })
                    }
                    (
                        _,
                        Instruction::Add3 {
                            dst,
                            left,
                            right,
                            third,
                            carry_in: [15, 15], // !PT, !PT
                            carry_out: [TRUE_PREDICATE, TRUE_PREDICATE],
                            negated: 0,
                            extended: false,
                            uniform: false,
                            uniform_right: false,
                        },
                    ) => {
                        // Without carry inputs or outputs only the low word matters.
                        issue_register!(|lane, _| {
                            let values = &lane.registers;
                            let sum = values[usize::from(left)]
                                .wrapping_add(right.value(values))
                                .wrapping_add(values[usize::from(third)]);
                            lane.write_word(dst, sum, false, hopper);
                            Ok(())
                        })
                    }
                    (
                        _,
                        Instruction::AddWide {
                            dst,
                            left,
                            right,
                            uniform_right: false,
                            negate_left: false,
                            negate_right: false,
                            carry_in: None,
                            carry_out: None,
                        },
                    ) => {
                        // With no carry or negation, only the wrapping sum is observable.
                        issue_register!(|lane, _| {
                            let registers = &mut lane.registers;
                            let a = pair(registers, left)?;
                            let b = right.wide_value(registers, true)?;
                            set_pair(registers, dst, a.wrapping_add(b))
                        })
                    }
                    (
                        _,
                        Instruction::AddUniformPair {
                            dst,
                            left,
                            right: ScalarOperand::Immediate(immediate),
                            third,
                            negated: 0,
                            carry_in: None,
                            carry_out: [TRUE_PREDICATE, TRUE_PREDICATE],
                        },
                    ) if zero_uniform_pair(usize::from(third)) => {
                        // With URZ and no carries, only the low 64 bits are observed.
                        let addend = i64::from(immediate as i32) as u64;
                        issue_register!(|lane, _| {
                            let value = pair(&lane.uniform, left)?;
                            lane.write_uniform_pair(dst, value.wrapping_add(addend), hopper)
                        })
                    }
                    (_, Instruction::Compare(op)) => {
                        // AND with PT leaves the comparison unchanged.
                        let plain = op.extended.is_none()
                            && op.target != TRUE_PREDICATE
                            && op.input == TRUE_PREDICATE as u8
                            && matches!(op.combination, PredicateCombination::And);
                        let plain_32 = plain && !op.uniform && !op.wide;
                        macro_rules! issue_compare {
                            ($test:expr) => {
                                issue_register!(|lane, _| {
                                    let left = lane.registers[usize::from(op.left)];
                                    let right = lane.operand(op.source, op.right);
                                    lane.predicates[op.target] = $test(left, right);
                                    Ok(())
                                })
                            };
                        }
                        match (plain_32, op.kind, op.signed) {
                            (_, 6, false)
                                if plain
                                    && op.uniform
                                    && op.wide
                                    && matches!(op.source, OperandSource::Immediate) =>
                            {
                                // Wide immediates are sign-extended even for unsigned ordering.
                                let right = i64::from(op.right as i32) as u64;
                                issue_register!(|lane, _| {
                                    lane.uniform_predicates[op.target] =
                                        pair(&lane.uniform, op.left)? >= right;
                                    Ok(())
                                })
                            }
                            (true, 5, _) => issue_compare!(|a, b| a != b),
                            (true, 6, false) => issue_compare!(|a, b| a >= b),
                            (true, 4, false) => issue_compare!(|a, b| a > b),
                            (true, 3, false) => issue_compare!(|a, b| a <= b),
                            (true, 6, true) => issue_compare!(|a, b| (a as i32) >= (b as i32)),
                            (true, 4, true) => issue_compare!(|a, b| (a as i32) > (b as i32)),
                            _ => issue_register!(|lane, _| lane.compare(op)),
                        }
                    }
                    (_, Instruction::Logic(op)) => {
                        // Use a separate issue loop for each common table so the
                        // lane loop can inline the operation and skip unused inputs.
                        macro_rules! issue_logic {
                            ($combine:expr) => {
                                issue_register!(|lane, _| {
                                    lane.logic(op, hopper, $combine);
                                    Ok(())
                                })
                            };
                        }
                        match op.truth {
                            0xc0 => issue_logic!(|a, b, _| a & b),
                            0x3c => issue_logic!(|a, b, _| a ^ b),
                            0x96 => issue_logic!(|a, b, c| a ^ b ^ c),
                            0xfc => issue_logic!(|a, b, _| a | b),
                            0x0c => issue_logic!(|a, b, _| !a & b),
                            0xf8 => issue_logic!(|a, b, c| a | (b & c)),
                            0xec => issue_logic!(|a, b, c| b | (a & c)),
                            _ => issue_logic!(|a, b, c| logic_table(op.truth, a, b, c)),
                        }
                    }
                    (_, Instruction::Select(op)) => {
                        issue_register!(|lane, _| {
                            lane.select(op, hopper);
                            Ok(())
                        })
                    }
                    // Take a fresh snapshot per plain LDG slice, so resumed
                    // lanes see intervening writes from other CTAs.
                    (
                        StagedWrites::Shared(writes),
                        Instruction::LoadGlobal {
                            dst,
                            second_destination: None,
                            address,
                            descriptor,
                            offset,
                            width: width @ (1 | 2),
                            kind: LoadKind::Global,
                            signed,
                        },
                    ) => {
                        let mut reads = {
                            let buffer = writes.buffer.read().unwrap();
                            dispatch.prepare(lanes, count, &decoded, |lane| {
                                let address = global_address(
                                    &lane.registers,
                                    &lane.uniform,
                                    address,
                                    descriptor,
                                    offset,
                                    width,
                                )?;
                                Ok((address, buffer.read(address)))
                            })
                        };
                        // Release the guard before reading any missing bytes
                        // from a DMA mapping or a peer framebuffer.
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |lane, thread| {
                            let (address, staged) = reads[thread as usize % WARP_THREADS]
                                .take()
                                .expect("enabled lane prepared for this slice")?;
                            let value =
                                read_global_subword(memory, address, width, signed, staged)?;
                            if dst != ZERO_REGISTER {
                                lane.registers[usize::from(dst)] = value;
                            }
                            Ok(())
                        })
                    }
                    // Parallel CTAs contend on the same staging buffer. Hold its
                    // lock from the first enabled lane through this slice of a
                    // plain store. Each lane still checks and stages in order.
                    (
                        StagedWrites::Shared(writes),
                        Instruction::StoreGlobal {
                            src,
                            address,
                            descriptor,
                            offset,
                            width: width @ (1 | 2 | 4 | 8 | 16),
                            generic: false,
                            system: false,
                            word_mask: 0xff,
                            second_source: None,
                        },
                    ) => {
                        let mut buffer = None;
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |lane, _| {
                            let address = global_address(
                                &lane.registers,
                                &lane.uniform,
                                address,
                                descriptor,
                                offset,
                                width,
                            )?;
                            let buffer =
                                buffer.get_or_insert_with(|| writes.buffer.write().unwrap());
                            buffer.record_launch_slot(address);
                            if width < size_of::<u32>() {
                                buffer.stage_subword(
                                    address,
                                    &lane.registers[usize::from(src)].to_le_bytes()[..width],
                                )
                            } else {
                                buffer.stage(
                                    address,
                                    global_store_words(&lane.registers, src, width)?,
                                )
                            }
                        })
                    }
                    (writes, _) => {
                        dispatch.issue(lanes, count, &decoded, block, self.entry, |lane, thread| {
                            lane.execute(&inputs, thread, writes, &mut cta.shared)
                        })
                    }
                };
                if let Err(error) = result {
                    let completed = (pending ^ dispatch.lanes).count_ones() as usize;
                    *budget += count - completed;
                    self.remaining += count - completed;
                    self.dispatch = Some((dispatch, decoded));
                    return Err(error);
                }
                // With exactly one thread in the grid there is no other
                // lane to schedule between consecutive register operations.
                // Keep memory, control flow and warp operations on the normal
                // dispatch path, including pending child launches.
                if self.blocks == 1
                    && first_thread == 0
                    && cta.lanes.len() == 1
                    && decoded.instruction.is_register_arithmetic()
                {
                    let lane = &mut cta.lanes[0];
                    let count = (*budget).min(self.remaining).min(lane.remaining);
                    for _ in 0..count {
                        let Some(CachedInstruction::Decoded(next)) = CachedInstruction::lookup(
                            lane.pc,
                            self.entry,
                            &self.entry_instructions,
                            &self.external_instructions,
                        ) else {
                            break;
                        };
                        if !next.instruction.is_register_arithmetic() {
                            break;
                        }
                        if lane.enabled(*next) {
                            let inputs = DispatchInputs {
                                instruction: &next.instruction,
                                ..inputs
                            };
                            lane.execute(&inputs, 0, &mut self.writes, &mut cta.shared)
                                    .inspect_err(|error| {
                                        let offset = (lane.pc as i128 - self.entry as i128) * i128::from(INSTRUCTION_BYTES);
                                        log::error!("Shader block {block} thread 0 at offset {offset:#x} failed: {error}");
                                    })?;
                        }
                        lane.pc += 1;
                        lane.remaining -= 1;
                        self.remaining -= 1;
                        *budget -= 1;
                    }
                }
            }
            if dispatch.lanes != 0 {
                self.dispatch = Some((dispatch, decoded));
            }
            if self.writes.has_sked_qmd() {
                // Let the compute scheduler publish the child QMD and execute
                // it before this parent grid resumes.
                return Ok(SerialStop::Paused);
            }
            if yielded {
                // Requeue a cooperative YIELD like the end of a work slice.
                // Other channels and pending VFIO requests can run before it resumes.
                return Ok(SerialStop::Paused);
            }
            if self.ctas[self.rank].is_done() && self.ctas.iter().all(Cta::is_done) {
                self.retired_blocks += self.ctas.len() as u32;
                self.finish_cluster();
            }
        }
        Ok(if self.block == self.blocks {
            SerialStop::Complete
        } else {
            SerialStop::QuotaExhausted
        })
    }

    fn execute_warp_instruction(
        &mut self,
        memory: &Memory,
        dispatch: &mut Dispatch,
        decoded: Decoded,
        count: usize,
    ) -> io::Result<bool> {
        let mut yielded = false;
        let cluster_ctas = self.ctas.len() as u32;
        for _ in 0..count {
            let lane_index = dispatch.lanes.trailing_zeros();
            let bit = 1 << lane_index;
            dispatch.lanes ^= bit;
            let thread = dispatch.warp * WARP_THREADS + lane_index as usize;
            let cta = &mut self.ctas[self.rank];
            let lane = &mut cta.lanes[thread];
            if lane.remaining == 0 {
                return Err(Self::lane_budget_error(
                    thread, self.block, lane.pc, self.entry,
                ));
            }
            lane.remaining -= 1;
            lane.pc += 1;

            if lane.enabled(decoded) {
                match decoded.instruction {
                    Instruction::NanoSleep(delay) => {
                        let ns = delay.value(&lane.registers);
                        cta.sleep_lane(dispatch.warp, bit, gpu_time_ns(), ns);
                    }
                    Instruction::Yield => {
                        cta.yield_path(dispatch.warp);
                        yielded = true;
                    }
                    Instruction::Exit(condition) => {
                        if predicate_value(&lane.predicates, condition) {
                            self.exit_cluster_lane(dispatch.warp, bit)?;
                        }
                    }
                    Instruction::ClusterArrive
                    | Instruction::ClusterWait
                    | Instruction::LoadClusterShared { .. }
                    | Instruction::StoreClusterShared { .. }
                    | Instruction::AddClusterShared { .. }
                    | Instruction::ReduceBarrier { .. } => {
                        self.execute_cluster_instruction(decoded.instruction, dispatch.warp, bit)?;
                    }
                    Instruction::MemoryFence => {
                        if !self.writes.is_empty() {
                            self.store_publication = Some(StorePublication::Validate);
                        }
                    }
                    Instruction::Tensor(instruction) => {
                        let first_lane = lane_index == dispatch.first_lane;
                        self.ctas[self.rank].execute_tensor(
                            instruction,
                            thread,
                            first_lane,
                            self.rank as u32,
                            memory,
                            &mut self.writes,
                        )?;
                    }
                    Instruction::BlockBarrier { id, count } => {
                        let count = count.map(|operand| operand.value(&lane.registers));
                        self.ctas[self.rank].synchronize_block(dispatch.warp, bit, id, count)?;
                    }
                    Instruction::PackedBlockBarrier(reg) => {
                        // BAR.SYNC Rn, Rn packs the id in the low nibble and
                        // the participant count in the high half of one word.
                        let packed = lane.registers[usize::from(reg)];
                        let id = (packed & 0xf) as usize;
                        self.ctas[self.rank].synchronize_block(
                            dispatch.warp,
                            bit,
                            id,
                            Some(packed >> 16),
                        )?;
                    }
                    Instruction::BlockBarrierRedOr { id, input } => {
                        let value = predicate_value(&lane.predicates, input);
                        self.ctas[self.rank].reduce_block_or(dispatch.warp, bit, id, value)?;
                    }
                    Instruction::BlockBarrierRedAnd { id, input } => {
                        let value = predicate_value(&lane.predicates, input);
                        self.ctas[self.rank].reduce_block_and(dispatch.warp, bit, id, value)?;
                    }
                    Instruction::Reconverge(id) => {
                        self.ctas[self.rank].synchronize_warp(
                            dispatch.warp,
                            bit,
                            id,
                            dispatch.pc + 1,
                        )?;
                    }
                    Instruction::BreakReconvergence { id, condition } => {
                        if predicate_value(&lane.predicates, condition) {
                            cta.break_reconvergence(dispatch.warp, bit, id)?;
                        }
                    }
                    Instruction::BeginCollective { mask, end } => {
                        let mask = lane.registers[usize::from(mask)];
                        self.ctas[self.rank].begin_collective(dispatch.warp, bit, mask, end)?;
                    }
                    Instruction::EndCollective => {
                        self.ctas[self.rank].end_collective(dispatch.warp, bit, dispatch.pc + 1)?;
                    }
                    Instruction::SynchronizeWarp(mask, exclusive) => {
                        let requested =
                            mask.map_or(u32::MAX, |src| lane.registers[usize::from(src)]);
                        let requested = requested & !lane.exited_mask;
                        cta.wait_for_warp(
                            dispatch.warp,
                            bit,
                            dispatch.pc + 1,
                            requested,
                            exclusive,
                        )?;
                    }
                    Instruction::Match {
                        dst, all_predicate, ..
                    } => {
                        let mask = self.shuffle_sources[lane_index as usize];
                        if dst != ZERO_REGISTER {
                            lane.registers[usize::from(dst)] = mask;
                        }
                        if let Some(target) = all_predicate.filter(|&p| p != TRUE_PREDICATE) {
                            lane.predicates[target] = mask != 0;
                        }
                    }
                    Instruction::Shuffle {
                        dst,
                        lane: selector,
                        clamp,
                        predicate,
                        mode,
                        ..
                    } => {
                        let lane_mask = WARP_THREADS as u32 - 1;
                        let selector = selector.value(&lane.registers) & lane_mask;
                        let control = clamp.value(&lane.registers);
                        let segment_mask = (control >> 8) & lane_mask;
                        let segment_base = lane_index & segment_mask;
                        let lane_bits = lane_mask ^ segment_mask;
                        let bound = segment_base | (control & lane_bits);
                        let source = match mode {
                            instruction::ShuffleMode::Up => lane_index
                                .checked_sub(selector)
                                .filter(|&source| source >= bound),
                            instruction::ShuffleMode::Down => lane_index
                                .checked_add(selector)
                                .filter(|&source| source <= bound),
                            instruction::ShuffleMode::Butterfly => {
                                // The butterfly clamp is an upper bound. XOR may select a lower segment.
                                let source = lane_index ^ selector;
                                (source <= bound).then_some(source)
                            }
                            instruction::ShuffleMode::Index => {
                                let source = segment_base | (selector & lane_bits);
                                (source <= bound).then_some(source)
                            }
                        };
                        if dst != ZERO_REGISTER {
                            lane.registers[usize::from(dst)] =
                                self.shuffle_sources[source.unwrap_or(lane_index) as usize];
                        }
                        if predicate != TRUE_PREDICATE {
                            lane.predicates[predicate] = source.is_some();
                        }
                    }
                    Instruction::StoreGlobal { system: true, .. }
                    | Instruction::LoadGlobal {
                        kind: LoadKind::Generic,
                        ..
                    } => {
                        if let Instruction::LoadGlobal {
                            dst,
                            address,
                            descriptor,
                            offset,
                            width,
                            signed,
                            ..
                        } = decoded.instruction
                        {
                            // Generic loads can address different CTAs per lane.
                            // In the shared window rank zero names CTA zero, even
                            // when a different CTA issues the load.
                            let address = global_address(
                                &lane.registers,
                                &lane.uniform,
                                address,
                                descriptor,
                                offset,
                                width,
                            )?;
                            if (address >> 32) as u32 == SHARED_WINDOW_HIGH {
                                self.load_cluster_shared(thread, dst, address, width, signed)?;
                                continue;
                            }
                        } else {
                            // Make strong GPU or system-scope stores visible before
                            // another warp instruction, including a peer poll.
                            self.store_publication = Some(StorePublication::Validate);
                        }
                        let inputs = DispatchInputs {
                            instruction: &decoded.instruction,
                            constants: &self.constants,
                            memory,
                            block_coordinates: cta.coordinates,
                            block_dimensions: self.block_dimensions,
                            thread_local_memory: self.thread_local_memory,
                            texture_headers: self.texture_headers,
                            texture_header_version: self.texture_header_version,
                            cluster_rank: self.rank as u32,
                            cluster_ctas,
                            exited_lanes: 0,
                        };
                        lane.execute(&inputs, thread as u32, &mut self.writes, &mut cta.shared)?;
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(yielded)
    }

    #[cold]
    fn lane_budget_error(thread: usize, block: u32, pc: usize, entry: usize) -> io::Error {
        let offset = (pc as i128 - entry as i128) * i128::from(INSTRUCTION_BYTES);
        log::debug!("Shader thread {thread} of block {block} exhausted its work budget at offset {offset:#x}");
        invalid("shader exceeds the per-thread execution budget")
    }

    // Keep the full-warp validation out of the scalar dispatch loop.
    #[inline(never)]
    fn try_uniform_warp_store(&mut self, warp: usize, decoded: &Decoded) -> bool {
        let Instruction::StoreGlobal {
            src,
            address,
            descriptor,
            offset,
            width,
            generic,
            ..
        } = decoded.instruction
        else {
            unreachable!();
        };
        let start = usize::from(src);
        let words = width / size_of::<u32>();
        if address == ZERO_REGISTER || !start.is_multiple_of(words) || start + words > 256 {
            return false;
        }
        let base = warp * WARP_THREADS;
        let lanes = &mut self.ctas[self.rank].lanes[base..base + WARP_THREADS];
        let first = &lanes[0];
        let value = first.registers[start];
        if lanes[1].registers[start] != value {
            return false;
        }
        let Ok(destination) = global_address(
            &first.registers,
            &first.uniform,
            address,
            descriptor,
            offset,
            width,
        ) else {
            return false;
        };
        let length = width * WARP_THREADS;
        let end = destination.saturating_add(length as u64 - 1);
        if generic
            && (self.thread_local_memory.is_local_or_shared(destination)
                || self.thread_local_memory.is_local_or_shared(end))
        {
            return false;
        }
        if (destination as usize & (STAGING_PAGE_BYTES - 1)) + length > STAGING_PAGE_BYTES {
            return false;
        }
        let address_register = usize::from(address);
        // The first lane checked both register pairs and the effective address.
        // Consecutive raw addresses preserve its alignment and offset.
        let raw = u64::from(first.registers[address_register])
            | (u64::from(first.registers[address_register + 1]) << 32);
        if raw.checked_add((length - width) as u64).is_none() {
            return false;
        }
        let descriptor_register = usize::from(descriptor);
        let implicit_descriptor = zero_uniform_pair(descriptor_register);
        let unconditional = decoded.predicate == TRUE_PREDICATE && !decoded.inverted;
        for (index, lane) in lanes.iter().enumerate() {
            let expected = raw + (index * width) as u64;
            if lane.remaining == 0
                || (!unconditional && !lane.enabled(*decoded))
                || lane.registers[address_register] != expected as u32
                || lane.registers[address_register + 1] != (expected >> 32) as u32
                || (!implicit_descriptor
                    && (lane.uniform[descriptor_register] | lane.uniform[descriptor_register + 1])
                        != 0)
                || lane.registers[start..start + words]
                    .iter()
                    .any(|&word| word != value)
            {
                return false;
            }
        }
        if !self
            .writes
            .try_stage_uniform_range(destination, length, value)
        {
            return false;
        }
        for lane in lanes {
            lane.remaining -= 1;
            lane.pc += 1;
        }
        true
    }

    // Keep the coalesced read's scratch storage and writeback outside the
    // dispatch loop used by every instruction.
    #[inline(never)]
    fn try_local_load(
        &mut self,
        memory: &Memory,
        dispatch: &mut Dispatch,
        decoded: &Decoded,
        count: usize,
    ) -> io::Result<bool> {
        let Some(load) = self.local_load(*dispatch, *decoded, count) else {
            return Ok(false);
        };
        let mut local_bytes = [0; WARP_THREADS * MAX_GLOBAL_LOAD_BYTES];
        let bytes = &mut local_bytes[..load.length];
        if !memory.read_local_loads(load.address, bytes)? {
            return Ok(false);
        }
        self.write_local_load(dispatch.warp, &load, bytes);
        dispatch.lanes ^= load.issued;
        Ok(true)
    }

    fn local_load(&self, dispatch: Dispatch, decoded: Decoded, count: usize) -> Option<LocalLoad> {
        let Instruction::LoadGlobal {
            dst,
            second_destination,
            address,
            descriptor,
            offset,
            width,
            kind,
            signed,
        } = decoded.instruction
        else {
            return None;
        };
        // Split ENL2 destinations use the scalar lane path below.
        if count < 2 || second_destination.is_some() || !valid_load_destination(dst, width) {
            return None;
        }

        // Limit the read to enabled lanes in this slice of this instruction.
        let mut lanes = dispatch.lanes;
        let mut enabled = 0;
        let mut start = None;
        let mut length = 0;
        let mut broadcast = false;
        for _ in 0..count {
            let index = lanes.trailing_zeros();
            let lane = &self.ctas[self.rank].lanes[dispatch.warp * WARP_THREADS + index as usize];
            lanes &= lanes - 1;
            if lane.remaining == 0 {
                return None;
            }
            if !lane.enabled(decoded) {
                continue;
            }
            enabled |= 1 << index;
            let next = global_address(
                &lane.registers,
                &lane.uniform,
                address,
                descriptor,
                offset,
                width,
            )
            .ok()?;
            if kind == LoadKind::Generic && self.thread_local_memory.is_local_or_shared(next) {
                return None;
            }
            let first = *start.get_or_insert(next);
            // Segment boundaries are often read by every lane at the same
            // address. Keep strong loads distinct even when addresses match.
            if length == width && next == first && kind != LoadKind::Strong {
                broadcast = true;
                continue;
            }
            if broadcast || first.checked_add(length as u64)? != next {
                return None;
            }
            length += width;
        }

        let start = start?;
        let last = start.checked_add(length as u64 - 1)?;
        let (page, first_word) = StagedWrites::split(start);
        let (last_page, last_word) = StagedWrites::split(last);
        // Leave staged accesses to the per-lane load so it can forward stores.
        if (length == width && !broadcast)
            || page != last_page
            || self.writes.overlaps(page, first_word..=last_word)
        {
            return None;
        }
        Some(LocalLoad {
            address: start,
            length,
            width,
            signed,
            destination: usize::from(dst),
            issued: dispatch.lanes ^ lanes,
            enabled,
        })
    }

    fn write_local_load(&mut self, warp: usize, load: &LocalLoad, bytes: &[u8]) {
        let lanes = &mut self.ctas[self.rank].lanes[warp * WARP_THREADS..];
        let mut issued = load.issued;
        let mut values = bytes.chunks_exact(load.width);
        let words = load.width.div_ceil(size_of::<u32>());
        // A destination can include RZ, which discards its word.
        let end = (load.destination + words).min(usize::from(ZERO_REGISTER));
        while issued != 0 {
            let index = issued.trailing_zeros();
            let bit = 1 << index;
            issued ^= bit;
            let lane = &mut lanes[index as usize];
            // The local-load scan checked the budget for every issued lane,
            // including lanes that skip the register write.
            lane.remaining -= 1;
            lane.pc += 1;
            if load.enabled & bit != 0 {
                let value = if load.length == load.width {
                    bytes
                } else {
                    values.next().unwrap()
                };
                let registers = &mut lane.registers[load.destination..end];
                if load.width < size_of::<u32>() {
                    load_register_bytes(registers, value, load.signed);
                } else {
                    for (register, word) in registers.iter_mut().zip(value.chunks_exact(4)) {
                        *register = u32::from_le_bytes(word.try_into().unwrap());
                    }
                }
            }
        }
    }

    fn instruction(&mut self, memory: &Memory, dispatch: Dispatch) -> io::Result<Decoded> {
        let pc = dispatch.pc;
        let entry_index = pc
            .checked_sub(self.entry)
            .filter(|&offset| offset < ENTRY_CACHE_INSTRUCTIONS);
        let cached = CachedInstruction::lookup(
            pc,
            self.entry,
            &self.entry_instructions,
            &self.external_instructions,
        )
        .copied();
        let (low, high) = match cached {
            Some(CachedInstruction::Decoded(instruction)) => return Ok(instruction),
            Some(CachedInstruction::Encoded { low, high }) => (low, high),
            None => {
                let address = (pc as u64)
                    .checked_mul(INSTRUCTION_BYTES)
                    .ok_or_else(|| invalid("Shader address wraps"))?;
                let mut bytes = [0; INSTRUCTION_BYTES as usize];
                memory.read(address, &mut bytes)?;
                (
                    u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                    u64::from_le_bytes(bytes[8..].try_into().unwrap()),
                )
            }
        };
        let predicate = ((low >> 12) & 7) as usize;
        let inverted = low & 0x8000 != 0;
        let uniform_predicate = Instruction::uses_uniform_predicate(low);
        // A later warp or block may enable this instruction. Retain its
        // encoding in the cache so disabled warps need no new page
        // walk, and defer decoding until a lane actually executes it.
        let enabled =
            self.ctas[self.rank].predicated_lanes(dispatch, predicate, inverted, uniform_predicate);
        if enabled == 0 {
            if cached.is_none() {
                self.cache_instruction(pc, entry_index, CachedInstruction::Encoded { low, high });
            }
            return Ok(Decoded {
                instruction: Instruction::Nop,
                predicate,
                inverted,
                uniform_predicate,
            });
        }
        let instruction = Instruction::decode(low, high)
            .inspect_err(|error| {
                log::debug!(
                    "Shader instruction at offset {:#x} ({low:#018x}/{high:#018x}) was rejected: {error}",
                    (pc as i128 - self.entry as i128) * i128::from(INSTRUCTION_BYTES)
                );
            })?
            .resolve_constant_load(&self.constants);
        self.cache_instruction(pc, entry_index, CachedInstruction::Decoded(instruction));
        Ok(instruction)
    }

    fn cache_instruction(
        &mut self,
        pc: usize,
        entry_index: Option<usize>,
        instruction: CachedInstruction,
    ) {
        if let Some(offset) = entry_index {
            self.entry_instructions[offset] = Some(instruction);
        } else {
            if self.external_instructions.is_empty() {
                self.external_instructions
                    .resize(EXTERNAL_CACHE_INSTRUCTIONS, None);
            }
            self.external_instructions[pc % EXTERNAL_CACHE_INSTRUCTIONS] = Some((pc, instruction));
        }
    }

    pub(super) fn validate_writes(
        &mut self,
        memory: &Memory,
        budget: &mut usize,
    ) -> io::Result<bool> {
        self.writes.validate(memory, budget)
    }

    pub(super) fn take_launch_slots(&mut self) -> Vec<(u64, u64)> {
        self.writes.take_launch_slots()
    }

    pub(super) fn has_sked_qmd(&self) -> bool {
        self.writes.has_sked_qmd()
    }

    pub(super) fn take_sked_qmds(&mut self) -> Vec<u64> {
        self.writes.take_sked_qmds()
    }

    // Commit validated stores in bounded batches before publishing completions.
    pub(super) fn publish(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        self.writes.publish(memory, budget)
    }
}

enum StagedWrites {
    Local(StagedWriteBuffer),
    Shared(Arc<SharedWrites>),
}

struct SharedWrites {
    // The launch pool is fixed for the grid. Ordinary data stores
    // outside the pool need only the lock used for staging their bytes.
    launch_range: Range<u64>,
    buffer: RwLock<StagedWriteBuffer>,
    // Workers check for child launches at every warp boundary. Publish
    // this signal under the write lock so readers can avoid contending
    // on the shared lock counter when no child is pending.
    sked_pending: AtomicBool,
}

impl Default for StagedWrites {
    fn default() -> Self {
        Self::Local(StagedWriteBuffer::default())
    }
}

impl StagedWrites {
    fn record_sked_qmd(&mut self, address: u64) -> io::Result<()> {
        match self {
            Self::Local(writes) => writes.record_sked_qmd(address),
            Self::Shared(writes) => {
                let mut buffer = writes.buffer.write().unwrap();
                buffer.record_sked_qmd(address)?;
                writes.sked_pending.store(true, Ordering::Release);
                Ok(())
            }
        }
    }

    fn has_sked_qmd(&self) -> bool {
        match self {
            Self::Local(writes) => !writes.sked_qmds.is_empty(),
            Self::Shared(writes) => writes.sked_pending.load(Ordering::Acquire),
        }
    }

    fn take_sked_qmds(&mut self) -> Vec<u64> {
        match self {
            Self::Local(writes) => std::mem::take(&mut writes.sked_qmds),
            Self::Shared(writes) => {
                let mut buffer = writes.buffer.write().unwrap();
                let queued = std::mem::take(&mut buffer.sked_qmds);
                writes.sked_pending.store(false, Ordering::Release);
                queued
            }
        }
    }

    fn record_launch_slot(&mut self, address: u64) {
        match self {
            Self::Local(writes) => writes.record_launch_slot(address),
            Self::Shared(writes) => {
                if writes.launch_range.contains(&address) {
                    writes.buffer.write().unwrap().record_launch_slot(address);
                }
            }
        }
    }

    fn take_launch_slots(&mut self) -> Vec<(u64, u64)> {
        match self {
            Self::Local(writes) => writes.take_launch_slots(),
            Self::Shared(writes) => writes.buffer.write().unwrap().take_launch_slots(),
        }
    }

    fn share(&mut self) -> Self {
        match self {
            Self::Local(writes) => {
                let shared = Arc::new(SharedWrites {
                    launch_range: writes
                        .launches
                        .as_ref()
                        .map_or(0..0, |tracking| tracking.pool.range()),
                    sked_pending: AtomicBool::new(!writes.sked_qmds.is_empty()),
                    buffer: RwLock::new(std::mem::take(writes)),
                });
                *self = Self::Shared(Arc::clone(&shared));
                Self::Shared(shared)
            }
            Self::Shared(shared) => Self::Shared(Arc::clone(shared)),
        }
    }

    fn split(address: u64) -> (u64, usize) {
        StagedWriteBuffer::split(address)
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Local(writes) => writes.page_slots.is_empty(),
            Self::Shared(writes) => writes.buffer.read().unwrap().page_slots.is_empty(),
        }
    }

    fn read(&self, address: u64) -> Option<(u32, u8)> {
        match self {
            Self::Local(writes) => writes.read(address),
            Self::Shared(writes) => writes.buffer.read().unwrap().read(address),
        }
    }

    fn read_words(
        &self,
        address: u64,
        count: usize,
    ) -> [Option<(u32, u8)>; MAX_GLOBAL_LOAD_BYTES / size_of::<u32>()] {
        let read = |writes: &StagedWriteBuffer| {
            std::array::from_fn(|index| {
                (index < count)
                    .then(|| writes.read(address + (index * size_of::<u32>()) as u64))
                    .flatten()
            })
        };
        match self {
            Self::Local(writes) => read(writes),
            Self::Shared(writes) => read(&writes.buffer.read().unwrap()),
        }
    }

    fn has_page(&self, page: u64) -> bool {
        match self {
            Self::Local(writes) => writes.page(page).is_some(),
            Self::Shared(writes) => writes.buffer.read().unwrap().page(page).is_some(),
        }
    }

    fn overlaps(&self, page: u64, words: std::ops::RangeInclusive<usize>) -> bool {
        match self {
            Self::Local(writes) => writes.overlaps(page, words),
            Self::Shared(writes) => writes.buffer.read().unwrap().overlaps(page, words),
        }
    }

    fn stage(&mut self, address: u64, values: &[u32]) -> io::Result<()> {
        match self {
            Self::Local(writes) => writes.stage(address, values),
            Self::Shared(writes) => writes.buffer.write().unwrap().stage(address, values),
        }
    }

    fn stage_bulk(&mut self, destination: u64, bytes: &[u8]) -> io::Result<()> {
        // Bound each lock hold to one page of data. Retain word order and
        // the exact prefix staged before address overflow or a staging limit.
        for (index, chunk) in bytes.chunks(STAGING_PAGE_BYTES).enumerate() {
            let stage = |buffer: &mut StagedWriteBuffer| -> io::Result<()> {
                for (word, bytes) in chunk.chunks_exact(4).enumerate() {
                    let offset = index * STAGING_PAGE_BYTES + word * 4;
                    let address = destination
                        .checked_add(offset as u64)
                        .ok_or_else(|| invalid("Bulk copy destination wraps"))?;
                    buffer.stage(address, &[u32::from_le_bytes(bytes.try_into().unwrap())])?;
                }
                Ok(())
            };
            match self {
                Self::Local(writes) => stage(writes)?,
                Self::Shared(writes) => stage(&mut writes.buffer.write().unwrap())?,
            }
        }
        Ok(())
    }

    fn stage_subword(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Local(writes) => writes.stage_subword(address, bytes),
            Self::Shared(writes) => writes.buffer.write().unwrap().stage_subword(address, bytes),
        }
    }

    fn try_stage_uniform_range(&mut self, address: u64, length: usize, value: u32) -> bool {
        match self {
            Self::Local(writes) => writes.try_stage_uniform_range(address, length, value),
            Self::Shared(writes) => writes
                .buffer
                .write()
                .unwrap()
                .try_stage_uniform_range(address, length, value),
        }
    }

    fn validate(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        match self {
            Self::Local(writes) => writes.validate(memory, budget),
            Self::Shared(writes) => writes.buffer.write().unwrap().validate(memory, budget),
        }
    }

    fn publish(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        match self {
            Self::Local(writes) => writes.publish(memory, budget),
            Self::Shared(writes) => writes.buffer.write().unwrap().publish(memory, budget),
        }
    }
}

#[derive(Default)]
struct StagedWriteBuffer {
    launches: Option<Box<DeviceLaunchTracking>>,
    sked_qmds: Vec<u64>,
    // Ordered addresses drive validation and publication. Slot indices stay
    // valid as staging storage grows, so consecutive stores can reuse a slot.
    page_slots: BTreeMap<u64, usize>,
    pages: Vec<Option<Box<DirtyPage>>>,
    last_staged: Option<(u64, usize)>,
    checked_through: Option<(u64, usize)>,
    mixed_pages: usize,
}

struct DeviceLaunchTracking {
    pool: DeviceLaunchPool,
    slots: Vec<u64>,
    seen: HashSet<u64>,
}

impl DeviceLaunchTracking {
    fn new(pool: DeviceLaunchPool) -> Self {
        Self {
            pool,
            slots: Vec::new(),
            seen: HashSet::new(),
        }
    }
}

impl StagedWriteBuffer {
    fn record_sked_qmd(&mut self, address: u64) -> io::Result<()> {
        let launches = self
            .launches
            .as_mut()
            .ok_or_else(|| invalid("SKED message has no device launch pool"))?;
        if launches.pool.slot(address) != Some(address) {
            return Err(invalid("SKED message targets no launch slot"));
        }
        launches.slots.retain(|&slot| slot != address);
        self.sked_qmds.push(address);
        Ok(())
    }

    fn record_launch_slot(&mut self, address: u64) {
        if let Some(launches) = self.launches.as_mut() {
            if let Some(slot) = launches.pool.slot(address) {
                if launches.seen.insert(slot) {
                    launches.slots.push(slot);
                }
            }
        }
    }

    fn take_launch_slots(&mut self) -> Vec<(u64, u64)> {
        let Some(launches) = self.launches.as_mut() else {
            return Vec::new();
        };
        launches.seen.clear();
        std::mem::take(&mut launches.slots)
            .into_iter()
            .map(|slot| (launches.pool.queue, slot))
            .collect()
    }
}

enum DirtyWords {
    Uniform(u32),
    Mixed(Box<[u32; WORDS_PER_PAGE]>),
}

struct DirtyPage {
    words: DirtyWords,
    dirty: [u64; STAGING_PAGE_BYTES / DIRTY_MASK_BITS],
}

impl DirtyPage {
    fn word(&self, index: usize) -> u32 {
        match &self.words {
            DirtyWords::Uniform(word) => *word,
            DirtyWords::Mixed(words) => words[index],
        }
    }

    fn valid_bytes(&self, word: usize) -> u8 {
        let byte = word * size_of::<u32>();
        ((self.dirty[byte / DIRTY_MASK_BITS] >> (byte % DIRTY_MASK_BITS)) & 0xf) as u8
    }

    fn dirty_run(&self, cursor: usize, limit: usize) -> Option<Range<usize>> {
        debug_assert!(limit != 0);
        let mut index = cursor / DIRTY_MASK_BITS;
        let mut mask = *self.dirty.get(index)? & (u64::MAX << (cursor % DIRTY_MASK_BITS));
        while mask == 0 {
            index += 1;
            mask = *self.dirty.get(index)?;
        }
        let bit = mask.trailing_zeros() as usize;
        let start = index * DIRTY_MASK_BITS + bit;
        let mut length = (mask >> bit).trailing_ones() as usize;

        if bit + length == DIRTY_MASK_BITS {
            for &mask in &self.dirty[index + 1..] {
                if length >= limit {
                    break;
                }
                let ones = mask.trailing_ones() as usize;
                length += ones;
                if ones < DIRTY_MASK_BITS {
                    break;
                }
            }
        }
        Some(start..start + length.min(limit))
    }

    fn clear_dirty_run(&mut self, run: Range<usize>) {
        let first = run.start / DIRTY_MASK_BITS;
        let last_bit = run.end - 1;
        let last = last_bit / DIRTY_MASK_BITS;
        let first_mask = u64::MAX << (run.start % DIRTY_MASK_BITS);
        let last_mask = u64::MAX >> (DIRTY_MASK_BITS - 1 - last_bit % DIRTY_MASK_BITS);
        if first == last {
            self.dirty[first] &= !(first_mask & last_mask);
        } else {
            self.dirty[first] &= !first_mask;
            self.dirty[first + 1..last].fill(0);
            self.dirty[last] &= !last_mask;
        }
    }
}

impl StagedWriteBuffer {
    fn split(address: u64) -> (u64, usize) {
        let offset = (address as usize) & (STAGING_PAGE_BYTES - 1);
        (address - offset as u64, offset / size_of::<u32>())
    }

    fn read(&self, address: u64) -> Option<(u32, u8)> {
        let (base, index) = Self::split(address);
        let page = self.page(base)?;
        let valid = page.valid_bytes(index);
        (valid != 0).then(|| (page.word(index), valid))
    }

    fn overlaps(&self, page: u64, mut words: std::ops::RangeInclusive<usize>) -> bool {
        self.page(page)
            .is_some_and(|writes| words.any(|word| writes.valid_bytes(word) != 0))
    }

    fn page(&self, base: u64) -> Option<&DirtyPage> {
        let slot = match self.last_staged {
            Some((last, slot)) if last == base => slot,
            _ => *self.page_slots.get(&base)?,
        };
        self.pages[slot].as_deref()
    }

    fn stage(&mut self, address: u64, values: &[u32]) -> io::Result<()> {
        // A full word sets four byte bits. Naturally aligned stores of
        // one, two, or four words fit in a single dirty mask.
        self.stage_words(address, values, (1 << size_of_val(values)) - 1)
    }

    fn stage_subword(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        let offset = address as usize % size_of::<u32>();
        let mut word = self.read(address).map_or(0, |(word, _)| word).to_le_bytes();
        word[offset..offset + bytes.len()].copy_from_slice(bytes);
        let valid = ((1 << bytes.len()) - 1) << offset;
        self.stage_words(address, &[u32::from_le_bytes(word)], valid)
    }

    fn stage_words(&mut self, address: u64, values: &[u32], valid: u64) -> io::Result<()> {
        let (base, index) = Self::split(address);
        debug_assert!(matches!(values.len(), 1 | 2 | 4) && index.is_multiple_of(values.len()));
        let slot = self.staging_slot(base, values[0])?;
        let page = self.pages[slot].as_deref_mut().unwrap();
        if let DirtyWords::Uniform(previous) = page.words {
            if values.iter().any(|&value| value != previous) {
                if self.mixed_pages >= MAX_MIXED_PAGES {
                    return Err(invalid("shader writes exceed the mixed staging limit"));
                }
                page.words = DirtyWords::Mixed(Box::new([previous; WORDS_PER_PAGE]));
                self.mixed_pages += 1;
            }
        }
        if let DirtyWords::Mixed(words) = &mut page.words {
            words[index..index + values.len()].copy_from_slice(values);
        }
        let byte = index * size_of::<u32>();
        page.dirty[byte / DIRTY_MASK_BITS] |= valid << (byte % DIRTY_MASK_BITS);
        Ok(())
    }

    fn try_stage_uniform_range(&mut self, address: u64, length: usize, value: u32) -> bool {
        let (base, index) = Self::split(address);
        let Ok(slot) = self.staging_slot(base, value) else {
            return false;
        };
        let page = self.pages[slot].as_deref_mut().unwrap();
        if !matches!(page.words, DirtyWords::Uniform(previous) if previous == value) {
            return false;
        }
        let first_bit = index * size_of::<u32>();
        let last_bit = first_bit + length - 1;
        let first = first_bit / DIRTY_MASK_BITS;
        let last = last_bit / DIRTY_MASK_BITS;
        let first_mask = u64::MAX << (first_bit % DIRTY_MASK_BITS);
        let last_mask = u64::MAX >> (DIRTY_MASK_BITS - 1 - last_bit % DIRTY_MASK_BITS);
        if first == last {
            page.dirty[first] |= first_mask & last_mask;
        } else {
            page.dirty[first] |= first_mask;
            page.dirty[first + 1..last].fill(u64::MAX);
            page.dirty[last] |= last_mask;
        }
        true
    }

    fn staging_slot(&mut self, base: u64, value: u32) -> io::Result<usize> {
        let slot = match self.last_staged {
            Some((last, slot)) if last == base => slot,
            _ => {
                let page_limit = self.page_slots.len() >= MAX_STAGED_PAGES;
                let slot = match self.page_slots.entry(base) {
                    std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::btree_map::Entry::Vacant(_) if page_limit => {
                        return Err(invalid("shader writes exceed the staging limit"));
                    }
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let slot = self.pages.len();
                        self.pages.push(Some(Box::new(DirtyPage {
                            words: DirtyWords::Uniform(value),
                            dirty: [0; STAGING_PAGE_BYTES / DIRTY_MASK_BITS],
                        })));
                        entry.insert(slot);
                        slot
                    }
                };
                self.last_staged = Some((base, slot));
                slot
            }
        };
        Ok(slot)
    }

    fn validate(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        while *budget != 0 {
            let (base, slot, cursor) = match self.checked_through {
                Some((base, cursor)) if cursor < STAGING_PAGE_BYTES => {
                    (base, self.page_slots[&base], cursor)
                }
                Some((base, _)) => {
                    let Some((&base, &slot)) =
                        self.page_slots.range((Excluded(base), Unbounded)).next()
                    else {
                        return Ok(true);
                    };
                    (base, slot, 0)
                }
                None => {
                    let Some((&base, &slot)) = self.page_slots.first_key_value() else {
                        return Ok(true);
                    };
                    (base, slot, 0)
                }
            };
            let page = self.pages[slot].as_deref().unwrap();
            let Some(run) = page.dirty_run(cursor, budget.saturating_mul(size_of::<u32>())) else {
                self.checked_through = Some((base, STAGING_PAGE_BYTES));
                continue;
            };
            memory.check_write(base + run.start as u64, run.len())?;
            self.checked_through = Some((base, run.end));
            *budget -= run.len().div_ceil(size_of::<u32>());
        }
        Ok(false)
    }

    fn publish(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        self.last_staged = None;
        let mut bytes = [0; STAGING_PAGE_BYTES];
        while *budget != 0 {
            let Some(entry) = self.page_slots.first_entry() else {
                break;
            };
            let base = *entry.key();
            let slot = *entry.get();
            let page = self.pages[slot].as_deref_mut().unwrap();
            let run = page
                .dirty_run(0, budget.saturating_mul(size_of::<u32>()))
                .unwrap();
            for (target, index) in bytes
                .chunks_exact_mut(4)
                .zip(run.start / size_of::<u32>()..run.end.div_ceil(size_of::<u32>()))
            {
                target.copy_from_slice(&page.word(index).to_le_bytes());
            }
            let leading = run.start % size_of::<u32>();
            memory.write(
                base + run.start as u64,
                &bytes[leading..leading + run.len()],
            )?;
            *budget -= run.len().div_ceil(size_of::<u32>());
            page.clear_dirty_run(run);
            if page.dirty.iter().all(|&mask| mask == 0) {
                entry.remove();
                self.pages[slot] = None;
            }
        }
        if self.page_slots.is_empty() {
            self.pages.clear();
            self.checked_through = None;
            self.mixed_pages = 0;
        }
        Ok(self.page_slots.is_empty())
    }
}

// CUDA linearizes lanes within a CTA with X varying fastest. Use the
// same order for CTAs while keeping a single linear execution cursor.
fn coordinates(index: u32, [width, height, _]: [u32; 3]) -> [u32; 3] {
    if index < width {
        return [index, 0, 0];
    }
    let row = index / width;
    [index % width, row % height, row / height]
}

struct DispatchInputs<'a> {
    instruction: &'a Instruction,
    constants: &'a ConstantBanks,
    memory: &'a Memory<'a>,
    block_coordinates: [u32; 3],
    block_dimensions: [u32; 3],
    thread_local_memory: ThreadLocalLayout,
    texture_headers: TexturePool,
    texture_header_version: u8,
    cluster_rank: u32,
    cluster_ctas: u32,
    exited_lanes: u32,
}

struct Lane {
    pc: usize,
    remaining: usize,
    cluster_arrival: Option<u32>,
    local_memory: ThreadLocalMemory,
    exited_mask: u32,
    convergence_state: [u32; 8],
    optimization_stack: u32,
    return_pc_low: u32,
    registers: [u32; 256],
    uniform: [u32; UNIFORM_SLOTS],
    predicates: [bool; 8],
    uniform_predicates: [bool; 8],
    barrier_result: Option<bool>,
    completed_bulk_copy_bytes: usize,
}

impl Default for Lane {
    fn default() -> Self {
        Self {
            pc: 0,
            remaining: MAX_INSTRUCTIONS_PER_THREAD,
            cluster_arrival: None,
            local_memory: ThreadLocalMemory::default(),
            exited_mask: 0,
            convergence_state: [0; 8],
            optimization_stack: 0,
            return_pc_low: 0,
            registers: [0; 256],
            uniform: [0; UNIFORM_SLOTS],
            predicates: [false, false, false, false, false, false, false, true],
            uniform_predicates: [false, false, false, false, false, false, false, true],
            barrier_result: None,
            completed_bulk_copy_bytes: 0,
        }
    }
}

fn constant_bytes(
    constants: &ConstantBanks,
    bank: u8,
    offset: u32,
    width: usize,
) -> io::Result<&[u8]> {
    let offset = offset as usize;
    constants
        .get(usize::from(bank))
        .and_then(|buffer| buffer.get(offset..)?.get(..width))
        .ok_or_else(|| invalid("constant load exceeds its buffer"))
}

fn constant_value(
    constants: &ConstantBanks,
    bank: u8,
    offset: u32,
    width: usize,
) -> io::Result<u64> {
    let bytes = constant_bytes(constants, bank, offset, width)?;
    let mut value = [0; 8];
    value[..width].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}

impl Decoded {
    fn resolve_constant_load(mut self, constants: &ConstantBanks) -> Self {
        let Instruction::LoadConstant {
            dst,
            bank,
            offset,
            index: ZERO_REGISTER,
            width,
            uniform,
            signed: _,
        } = self.instruction
        else {
            return self;
        };
        if width < size_of::<u32>() {
            return self;
        }
        let count = width / size_of::<u32>();
        let start = usize::from(dst);
        let registers = if uniform { 64 } else { 256 };
        // The constant buffer is fixed for the grid. Leave invalid operands
        // on the checked instruction so only an executing lane rejects them.
        if !start.is_multiple_of(count) || start + count > registers {
            return self;
        }
        let Ok(bytes) = constant_bytes(constants, bank, offset as u32, width) else {
            return self;
        };
        let mut values = [0; 4];
        for (value, bytes) in values.iter_mut().zip(bytes.chunks_exact(size_of::<u32>())) {
            *value = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        let pair = [values[0], values[1]];
        self.instruction = match (count, uniform) {
            (1, true) => Instruction::MoveUniformImmediate(dst, values[0]),
            (1, false) => Instruction::MoveImmediate(dst, values[0]),
            (2, true) => Instruction::MoveUniformImmediatePair(dst, pair),
            (2, false) => Instruction::MoveImmediatePair(dst, pair),
            (4, true) => Instruction::MoveUniformImmediateQuad(dst, values),
            _ => return self,
        };
        self
    }
}

fn multiply_add_immediate(
    registers: &[u32],
    multiplicand: u8,
    immediate: u32,
    addend: u8,
    negate_addend: bool,
) -> u32 {
    let addend = registers[usize::from(addend)];
    let addend = if negate_addend {
        addend.wrapping_neg()
    } else {
        addend
    };
    registers[usize::from(multiplicand)]
        .wrapping_mul(immediate)
        .wrapping_add(addend)
}

fn pair(registers: &[u32], index: u8) -> io::Result<u64> {
    let index = usize::from(index);
    // RZ and URZ supply zero for both words of a wide source operand.
    if (registers.len() == 256 && index == usize::from(ZERO_REGISTER))
        || (registers.len() == UNIFORM_SLOTS && zero_uniform_pair(index))
    {
        return Ok(0);
    }
    if index % 2 != 0 || index + 1 >= registers.len() {
        return Err(invalid("Invalid source register pair"));
    }
    Ok(u64::from(registers[index]) | (u64::from(registers[index + 1]) << 32))
}

// A pair starting at R254 still writes its low word. Warp dispatches can
// read RZ again before the general executor gets a chance to clear it.
fn write_pair_words(registers: &mut [u32], start: usize, words: [u32; 2]) {
    if start < usize::from(ZERO_REGISTER) {
        registers[start] = words[0];
        if start + 1 < usize::from(ZERO_REGISTER) {
            registers[start + 1] = words[1];
        }
    }
}

fn set_pair(registers: &mut [u32], index: u8, value: u64) -> io::Result<()> {
    let index = usize::from(index);
    // A wide result targeting RZ or URZ is discarded, while predicate outputs
    // from the same instruction still take effect.
    if (registers.len() == 256 && index == usize::from(ZERO_REGISTER))
        || (registers.len() == UNIFORM_SLOTS && zero_uniform_pair(index))
    {
        return Ok(());
    }
    if index % 2 != 0 || index + 1 >= registers.len() {
        return Err(invalid("Invalid destination register pair"));
    }
    write_pair_words(registers, index, [value as u32, (value >> 32) as u32]);
    Ok(())
}

fn global_address(
    registers: &[u32],
    uniform: &[u32],
    address: u8,
    descriptor: u8,
    offset: i32,
    width: usize,
) -> io::Result<u64> {
    // The stock driver supplies the flat global descriptor in constant bank 0.
    // SM120 createpolicy.fractional with fraction 1 and no secondary policy
    // uses bits 58:57 for unchanged, first, last or normal. These L2 hints
    // leave the address flat. Keep every other descriptor bit constrained.
    let descriptor_value = pair(uniform, descriptor)?;
    if descriptor_value != 0 && descriptor_value & !(3 << 57) != 0x10f0_0000_0000_0000 {
        return Err(invalid("Unsupported global memory descriptor"));
    }
    let address = pair(registers, address)?
        .checked_add_signed(i64::from(offset))
        .ok_or_else(|| invalid("Global memory address wraps"))?;
    if !address.is_multiple_of(width as u64) {
        return Err(invalid("Unaligned global address"));
    }
    Ok(address)
}

fn read_global_subword(
    memory: &Memory<'_>,
    address: u64,
    width: usize,
    signed: bool,
    staged: Option<(u32, u8)>,
) -> io::Result<u32> {
    let offset = address as usize % size_of::<u32>();
    let needed = ((1 << width) - 1) << offset;
    let (word, valid) = staged.unwrap_or((0, 0));
    let mut bytes = [0; size_of::<u32>()];
    if valid & needed != needed {
        memory.read(address, &mut bytes[..width])?;
    }
    let staged = word.to_le_bytes();
    for (index, byte) in bytes[..width].iter_mut().enumerate() {
        if valid & (1 << (index + offset)) != 0 {
            *byte = staged[index + offset];
        }
    }
    let mut result = [0];
    load_register_bytes(&mut result, &bytes[..width], signed);
    Ok(result[0])
}

fn read_staged_global_bytes(
    memory: &Memory<'_>,
    writes: &StagedWrites,
    address: u64,
    output: &mut [u8],
) -> io::Result<()> {
    debug_assert!(address.is_multiple_of(4) && output.len().is_multiple_of(4));
    if writes.is_empty() {
        return memory.read(address, output);
    }
    let mut offset = 0;
    while offset < output.len() {
        let address = address
            .checked_add(offset as u64)
            .ok_or_else(|| invalid("Global memory address wraps"))?;
        let remaining = &mut output[offset..];
        if remaining.len() > MAX_GLOBAL_LOAD_BYTES {
            // Unrelated stores need not split a bulk read into 32-byte lookups.
            // Stay on this page and leave any straddling chunk intact so a
            // fault still stops at the same chunk as the staged read below.
            let (page, first) = StagedWrites::split(address);
            let available = (WORDS_PER_PAGE - first) * size_of::<u32>();
            let length = remaining.len().min(available);
            let run = length - length % MAX_GLOBAL_LOAD_BYTES;
            if run > MAX_GLOBAL_LOAD_BYTES && !writes.has_page(page) {
                memory.read(address, &mut remaining[..run])?;
                offset += run;
                continue;
            }
        }
        let length = remaining.len().min(MAX_GLOBAL_LOAD_BYTES);
        let bytes = &mut remaining[..length];
        offset += length;
        let words = bytes.len() / 4;
        let staged = writes.read_words(address, words);
        if staged[..words]
            .iter()
            .any(|word| !matches!(word, Some((_, 0xf))))
        {
            memory.read(address, bytes)?;
        }
        for (destination, staged) in bytes.chunks_exact_mut(4).zip(staged) {
            if let Some((word, valid)) = staged {
                for (index, (byte, source)) in
                    destination.iter_mut().zip(word.to_le_bytes()).enumerate()
                {
                    if valid & (1 << index) != 0 {
                        *byte = source;
                    }
                }
            }
        }
    }
    Ok(())
}

fn valid_load_destination(dst: u8, width: usize) -> bool {
    let words = width.div_ceil(size_of::<u32>());
    let start = usize::from(dst);
    start.is_multiple_of(words.min(4)) && start + words <= 256
}

fn global_store_words(registers: &[u32; 256], src: u8, width: usize) -> io::Result<&[u32]> {
    let words = width / size_of::<u32>();
    if src == ZERO_REGISTER {
        return Ok(&[0; MAX_GLOBAL_LOAD_BYTES / size_of::<u32>()][..words]);
    }
    if !valid_load_destination(src, width) {
        return Err(invalid("Invalid global store source registers"));
    }
    let start = usize::from(src);
    Ok(&registers[start..start + words])
}

fn shared_range(address: u32, width: usize) -> io::Result<Range<usize>> {
    let address = address as usize;
    if !address.is_multiple_of(width) {
        return Err(invalid("Unaligned CTA shared memory access"));
    }
    Ok(address..address + width)
}

#[derive(Clone, Copy, Default)]
struct ThreadLocalLayout {
    low: usize,
    high: usize,
    window: Option<u64>,
}

impl ThreadLocalLayout {
    fn is_local_or_shared(self, address: u64) -> bool {
        (address >> 32) as u32 == SHARED_WINDOW_HIGH || self.offset(address).is_some()
    }

    fn offset(self, address: u64) -> Option<u32> {
        let offset = address.checked_sub(self.window?)?;
        (offset < THREAD_LOCAL_WINDOW_END as u64).then_some(offset as u32)
    }

    fn range(self, base: u32, offset: i32, width: usize) -> io::Result<Range<usize>> {
        let address = i64::from(base) + i64::from(offset);
        // Local instructions can address the top of the window with a
        // negative displacement from RZ, including the device runtime stack.
        let address = if address < 0 {
            address + THREAD_LOCAL_WINDOW_END as i64
        } else {
            address
        };
        let address =
            usize::try_from(address).map_err(|_| invalid("Thread-local memory address wraps"))?;
        if !address.is_multiple_of(width) {
            return Err(invalid("Unaligned thread-local memory access"));
        }
        // The ABI stack occupies the high allocation and grows downward
        // from the end of the 24-bit per-thread address window.
        let end = address + width;
        let high_start = THREAD_LOCAL_WINDOW_END - self.high;
        if end <= self.low {
            Ok(address..end)
        } else if address >= high_start && end <= THREAD_LOCAL_WINDOW_END {
            let start = self.low + address - high_start;
            Ok(start..start + width)
        } else {
            Err(invalid("Thread-local memory access exceeds QMD allocation"))
        }
    }
}

#[derive(Default)]
struct ThreadLocalMemory(Vec<u8>);

impl ThreadLocalMemory {
    fn load(
        &self,
        registers: &mut [u32; 256],
        dst: u8,
        range: Range<usize>,
        signed: bool,
    ) -> io::Result<()> {
        let width = range.len();
        if !valid_load_destination(dst, width) {
            return Err(invalid("Invalid local load destination registers"));
        }
        let mut bytes = [0; MAX_GLOBAL_LOAD_BYTES];
        if range.start < self.0.len() {
            let stored = &self.0[range.start..range.end.min(self.0.len())];
            bytes[..stored.len()].copy_from_slice(stored);
        }
        load_register_bytes(&mut registers[usize::from(dst)..], &bytes[..width], signed);
        Ok(())
    }

    fn store(&mut self, registers: &[u32; 256], src: u8, range: Range<usize>) -> io::Result<()> {
        if src != ZERO_REGISTER && !valid_load_destination(src, range.len()) {
            return Err(invalid("Invalid local store source registers"));
        }
        if self.0.len() < range.end {
            self.0
                .try_reserve(range.end - self.0.len())
                .map_err(io::Error::other)?;
            self.0.resize(range.end, 0);
        }
        store_register_bytes(registers, src, &mut self.0[range]);
        Ok(())
    }
}

fn load_register_bytes(registers: &mut [u32], bytes: &[u8], signed: bool) {
    let Some(first) = registers.first_mut() else {
        return;
    };
    match *bytes {
        [b] if signed => *first = b as i8 as u32,
        [b] => *first = u32::from(b),
        [lo, hi] if signed => *first = i16::from_le_bytes([lo, hi]) as u32,
        [lo, hi] => *first = u32::from(u16::from_le_bytes([lo, hi])),
        _ => {
            let words = bytes.chunks_exact(4);
            let tail = words.remainder();
            let mut dest = registers.iter_mut();
            for (word, register) in words.zip(&mut dest) {
                *register = u32::from_le_bytes(word.try_into().unwrap());
            }
            if let (Some(register), [_, ..]) = (dest.next(), tail) {
                let mut word = [0; 4];
                word[..tail.len()].copy_from_slice(tail);
                *register = u32::from_le_bytes(word);
            }
        }
    }
}

fn store_register_bytes(registers: &[u32; 256], src: u8, target: &mut [u8]) {
    if src == ZERO_REGISTER {
        target.fill(0);
    } else {
        for (bytes, register) in target.chunks_mut(4).zip(&registers[usize::from(src)..]) {
            bytes.copy_from_slice(&register.to_le_bytes()[..bytes.len()]);
        }
    }
}

fn instruction_index(address: u64) -> io::Result<usize> {
    if !address.is_multiple_of(INSTRUCTION_BYTES) {
        return Err(invalid("Unaligned shader branch target"));
    }
    usize::try_from(address / INSTRUCTION_BYTES)
        .map_err(|_| invalid("Shader branch exceeds the execution address space"))
}

fn branch_if(
    pc: &mut usize,
    delta: isize,
    predicates: &[bool; 8],
    condition: u8,
) -> io::Result<()> {
    if predicate_value(predicates, condition) {
        *pc = branch_target(*pc, delta)?;
    }
    Ok(())
}

fn branch_target(pc: usize, delta: isize) -> io::Result<usize> {
    pc.checked_add_signed(delta)
        .ok_or_else(|| invalid("shader branch target underflows"))
}

fn logic_table(truth: u8, a: u32, b: u32, c: u32) -> u32 {
    // Each two-bit slice of the LUT is a function of C for fixed A and B.
    // Select those slices with B and then A, in parallel for all 32 bits.
    let pairs = [0, !c, c, u32::MAX];
    let pair = |shift: u8| pairs[usize::from((truth >> shift) & 3)];
    let low = (!b & pair(0)) | (b & pair(2));
    let high = (!b & pair(4)) | (b & pair(6));
    (!a & low) | (a & high)
}

fn predicate_value(predicates: &[bool; 8], encoded: u8) -> bool {
    predicates[usize::from(encoded & 7)] ^ (encoded & 8 != 0)
}

// F32 arithmetic on SM120 produces the same quiet NaN for all input
// payloads and invalid operations. A register move or select keeps the bits.
fn single_result_bits(value: f32) -> u32 {
    if value.is_nan() {
        0x7fff_ffff
    } else {
        value.to_bits()
    }
}

fn convert_to_integer<T: Float>(input: T, width: usize, signed: bool, rounding: Round) -> u64 {
    // The wide F2I forms return the top bit for NaN even for unsigned
    // destinations. APFloat handles saturation of all other inputs.
    if input.is_nan() {
        1 << (width - 1)
    } else if signed {
        input.to_i128_r(width, rounding, &mut false).value as u64
    } else {
        input.to_u128_r(width, rounding, &mut false).value as u64
    }
}

impl UniformAddress {
    fn sum(self, uniform: &[u32], predicates: &[bool; 8]) -> (u32, Option<(usize, bool)>) {
        let shifted = uniform[usize::from(self.src)] << self.shift;
        let base = integer_addend(
            self.base.value(uniform),
            self.negate_base,
            self.carry_in.is_some(),
        );
        let carry = self.carry_in.is_some_and(|index| predicates[index]);
        let sum = u64::from(shifted) + base + u64::from(carry);
        let output = (self.carry_out != TRUE_PREDICATE).then_some((self.carry_out, sum >> 32 != 0));
        (sum as u32, output)
    }
}

fn integer_addend(word: u32, negated: bool, extended: bool) -> u64 {
    if negated {
        // IADD3.X takes the complement and uses the carry from the preceding word.
        u64::from(!word) + u64::from(!extended)
    } else {
        u64::from(word)
    }
}

fn wide_integer_addend(pair: u64, negated: bool, extended: bool) -> u128 {
    if negated {
        // Keep the carry from negating zero. Extended forms take the low-word
        // carry as an input and therefore only complement this operand.
        u128::from(!pair) + u128::from(!extended)
    } else {
        u128::from(pair)
    }
}

fn flush_subnormal(value: f32, enabled: bool) -> f32 {
    if enabled && value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

impl HalfInput {
    fn read(self, registers: &[u32], uniform: &[u32]) -> [u16; 2] {
        let packed = match self.source {
            HalfSource::Lane(ZERO_REGISTER) => 0,
            HalfSource::Lane(reg) => registers[usize::from(reg)],
            HalfSource::Uniform(reg) => uniform[usize::from(reg)],
            HalfSource::Immediate(bits) => bits,
        };
        let low = packed as u16;
        let high = (packed >> 16) as u16;
        let halves = match self.lanes {
            HalfLanes::Pair => [low, high],
            HalfLanes::Low => [low, low],
            HalfLanes::High => [high, high],
        };
        halves
            .map(|bits| (bits & !(u16::from(self.absolute) << 15)) ^ (u16::from(self.negate) << 15))
    }
}

fn packed_half_result<T: Float>(a: u16, b: u16, op: HalfOperation, addend: u16) -> u32 {
    let a = T::from_bits(u128::from(a));
    let b = T::from_bits(u128::from(b));
    half_bits(match op {
        HalfOperation::Equal { .. } if a != b => return 0,
        HalfOperation::Equal {
            float_result: false,
        } => return 0xffff,
        HalfOperation::Equal { float_result: true } => T::from_u128(1).value,
        HalfOperation::Add => a.add_r(b, Round::NearestTiesToEven).value,
        // Ignore one NaN and preserve the ordering of signed zeros.
        HalfOperation::Min | HalfOperation::Max if a.is_nan() => b,
        HalfOperation::Min | HalfOperation::Max if b.is_nan() => a,
        HalfOperation::Min => a.minimum(b),
        HalfOperation::Max => a.maximum(b),
        HalfOperation::Multiply => a.mul_r(b, Round::NearestTiesToEven).value,
        HalfOperation::MultiplyAdd(_) => {
            a.mul_add_r(
                b,
                T::from_bits(u128::from(addend)),
                Round::NearestTiesToEven,
            )
            .value
        }
    })
}

// F2FP and packed half arithmetic produce the same canonical NaN for
// both formats regardless of the input sign and payload.
fn half_bits<T: Float>(value: T) -> u32 {
    if value.is_nan() {
        0x7fff
    } else {
        value.to_bits() as u32
    }
}

impl Fp8Format {
    fn pack_saturated(self, bits: u32) -> u32 {
        let value = f32::from_bits(bits);
        if value.is_nan() {
            return 0x7f;
        }
        match self {
            Self::E4M3 => {
                let input = Single::from_bits(u128::from(value.clamp(-448.0, 448.0).to_bits()));
                let converted: Float8E4M3FN = input.convert(&mut false).value;
                converted.to_bits() as u32
            }
            Self::E5M2 => {
                let input =
                    Single::from_bits(u128::from(value.clamp(-57_344.0, 57_344.0).to_bits()));
                let converted: Float8E5M2 = input.convert(&mut false).value;
                converted.to_bits() as u32
            }
        }
    }

    fn unpack_half(self, byte: u8) -> u32 {
        let bits = u128::from(byte);
        let half: Half = match self {
            Self::E4M3 => Float8E4M3FN::from_bits(bits).convert(&mut false).value,
            Self::E5M2 => Float8E5M2::from_bits(bits).convert(&mut false).value,
        };
        half_bits(half)
    }
}

fn unpack_half(bits: u16, bfloat: bool) -> f32 {
    if bfloat {
        f32::from_bits(u32::from(bits) << 16)
    } else {
        let single: Single = Half::from_bits(u128::from(bits)).convert(&mut false).value;
        f32::from_bits(single.to_bits() as u32)
    }
}

impl PredicateCombination {
    fn combine(self, compared: bool, input: bool) -> bool {
        match self {
            Self::And => compared && input,
            Self::Or => compared || input,
            Self::Xor => compared ^ input,
        }
    }
}

impl FloatInput {
    fn word(self, registers: &[u32; 256], uniform: &[u32; UNIFORM_SLOTS]) -> u32 {
        let bits = self
            .value
            .value(if self.uniform { uniform } else { registers });
        let magnitude = if self.absolute {
            bits & !(1 << 31)
        } else {
            bits
        };
        magnitude ^ (u32::from(self.negate) << 31)
    }

    fn single(self, registers: &[u32; 256], uniform: &[u32; UNIFORM_SLOTS], ftz: bool) -> f32 {
        flush_subnormal(f32::from_bits(self.word(registers, uniform)), ftz)
    }

    fn double(self, registers: &[u32; 256], uniform: &[u32; UNIFORM_SLOTS]) -> io::Result<Double> {
        let value = self.native_double(registers, uniform)?;
        Ok(Double::from_bits(u128::from(value.to_bits())))
    }

    fn native_double(
        self,
        registers: &[u32; 256],
        uniform: &[u32; UNIFORM_SLOTS],
    ) -> io::Result<f64> {
        Ok(self.modify_double(self.raw_double(registers, uniform)?))
    }

    fn raw_double(self, registers: &[u32; 256], uniform: &[u32; UNIFORM_SLOTS]) -> io::Result<f64> {
        let bits = match self.value {
            ScalarOperand::Immediate(high) => u64::from(high) << 32,
            ScalarOperand::Register(index) => {
                pair(if self.uniform { uniform } else { registers }, index)?
            }
        };
        Ok(f64::from_bits(bits))
    }

    fn modify_double(self, value: f64) -> f64 {
        let magnitude = if self.absolute { value.abs() } else { value };
        if self.negate {
            -magnitude
        } else {
            magnitude
        }
    }
}

fn compare_float<T: PartialOrd>(left: T, right: T, comparison: FloatComparison) -> bool {
    let unordered = left.partial_cmp(&right).is_none();
    match comparison {
        FloatComparison::Less => left < right,
        FloatComparison::LessOrEqual => left <= right,
        FloatComparison::Number => !unordered,
        FloatComparison::Greater => left > right,
        FloatComparison::Equal => left == right,
        FloatComparison::GreaterOrEqual => left >= right,
        FloatComparison::LessUnordered => unordered || left < right,
        FloatComparison::LessOrEqualUnordered => unordered || left <= right,
        FloatComparison::GreaterOrEqualUnordered => unordered || left >= right,
        FloatComparison::GreaterUnordered => unordered || left > right,
        FloatComparison::NotEqual => !unordered && left != right,
        FloatComparison::NotEqualUnordered => left != right,
        FloatComparison::EqualUnordered => unordered || left == right,
        FloatComparison::Nan => unordered,
    }
}

impl IntToFloatFormat {
    fn read(self, operand: ScalarOperand, bank: &[u32]) -> io::Result<i128> {
        let word = operand.value(bank);
        Ok(match self {
            Self::U16 => i128::from(word as u16),
            Self::U32 => i128::from(word),
            // The immediate in I2F.F64.U64 supplies bits 63:32.
            Self::U64 => match operand {
                ScalarOperand::Immediate(high) => i128::from(high) << 32,
                ScalarOperand::Register(index) => i128::from(pair(bank, index)?),
            },
            Self::S8 { byte } => i128::from((word >> (byte * 8)) as i8),
            Self::S16 => i128::from(word as i16),
            Self::S32 => i128::from(word as i32),
            Self::S64 => i128::from(operand.wide_value(bank, true)? as i64),
        })
    }
}

impl IntegerLanes {
    // Extend each field before computing in i64 so even unsigned 32-bit
    // values preserve their ordering. Only the low bits re-enter that field.
    fn zip(self, a: u32, b: u32, signed: bool, op: impl Fn(i64, i64) -> i64) -> u32 {
        let bits = match self {
            Self::Word => 32,
            Self::Halfwords => 16,
            Self::Bytes => 8,
        };
        let mask = u32::MAX >> (32 - bits);
        let extend = |value: u32| {
            if signed {
                i64::from(((value << (32 - bits)) as i32) >> (32 - bits))
            } else {
                i64::from(value & mask)
            }
        };
        let mut result = 0;
        for shift in (0..32).step_by(bits) {
            let value = op(extend(a >> shift), extend(b >> shift));
            result |= (value as u32 & mask) << shift;
        }
        result
    }
}

impl ScalarOperand {
    fn value(self, registers: &[u32]) -> u32 {
        match self {
            Self::Immediate(value) => value,
            Self::Register(register) => registers[usize::from(register)],
        }
    }

    fn wide_value(self, registers: &[u32], signed: bool) -> io::Result<u64> {
        match self {
            Self::Register(reg) => pair(registers, reg),
            Self::Immediate(value) if signed => Ok(i64::from(value as i32) as u64),
            Self::Immediate(value) => Ok(u64::from(value)),
        }
    }
}

impl Lane {
    fn predicate_enabled(&self, predicate: usize, inverted: bool, uniform: bool) -> bool {
        let bank = if uniform {
            &self.uniform_predicates
        } else {
            &self.predicates
        };
        bank[predicate] != inverted
    }

    fn enabled(&self, decoded: Decoded) -> bool {
        self.predicate_enabled(
            decoded.predicate,
            decoded.inverted,
            decoded.uniform_predicate,
        )
    }

    // These register operations bypass the general executor's end-of-instruction
    // reset. Discard writes to zero registers, including Hopper's UR63.
    fn write_word(&mut self, dst: u8, value: u32, uniform: bool, hopper: bool) {
        if uniform {
            let index = usize::from(dst);
            if index != UNIFORM_ZERO_REGISTER && !(hopper && index == HOPPER_URZ) {
                self.uniform[index] = value;
            }
        } else if dst != ZERO_REGISTER {
            self.registers[usize::from(dst)] = value;
        }
    }

    fn write_uniform_pair(&mut self, dst: u8, value: u64, hopper: bool) -> io::Result<()> {
        // UR62's high word is URZ on Hopper and a normal register on Blackwell.
        if hopper && usize::from(dst) + 1 == HOPPER_URZ {
            self.uniform[usize::from(dst)] = value as u32;
            return Ok(());
        }
        set_pair(&mut self.uniform, dst, value)
    }

    fn logic(
        &mut self,
        op: instruction::Logic,
        hopper: bool,
        combine: impl FnOnce(u32, u32, u32) -> u32,
    ) {
        let bank = self.words(op.uniform);
        let a = bank[usize::from(op.left)];
        let b = self.operand(op.source, op.right);
        let c = bank[usize::from(op.third)];
        let result = combine(a, b, c);
        self.write_word(op.dst, result, op.uniform, hopper);
        if op.predicate != TRUE_PREDICATE {
            let bank = if op.uniform {
                &mut self.uniform_predicates
            } else {
                &mut self.predicates
            };
            bank[op.predicate] = result != 0 || predicate_value(bank, op.predicate_input);
        }
    }

    fn words(&self, uniform: bool) -> &[u32] {
        if uniform {
            &self.uniform
        } else {
            &self.registers
        }
    }

    fn operand(&self, source: OperandSource, value: u32) -> u32 {
        match source {
            OperandSource::Immediate => value,
            OperandSource::Register => self.registers[value as usize],
            OperandSource::Uniform => self.uniform[value as usize],
        }
    }

    fn compare(&mut self, op: instruction::IntegerCompare) -> io::Result<()> {
        let bank = self.words(op.uniform);
        let order = if op.wide {
            let left = pair(bank, op.left)?;
            let right = match op.source {
                OperandSource::Register => pair(&self.registers, op.right as u8)?,
                OperandSource::Uniform => pair(&self.uniform, op.right as u8)?,
                // Wide ISETP immediates are signed encodings even with unsigned ordering.
                OperandSource::Immediate => i64::from(op.right as i32) as u64,
            };
            if op.signed {
                (left as i64).cmp(&(right as i64))
            } else {
                left.cmp(&right)
            }
        } else {
            let left = bank[usize::from(op.left)];
            let right = self.operand(op.source, op.right);
            if op.signed {
                (left as i32).cmp(&(right as i32))
            } else {
                left.cmp(&right)
            }
        };
        if op.target != TRUE_PREDICATE {
            let predicates = if op.uniform {
                &mut self.uniform_predicates
            } else {
                &mut self.predicates
            };
            let compared = match order {
                std::cmp::Ordering::Less => op.kind & 1 != 0,
                std::cmp::Ordering::Equal => op
                    .extended
                    .map_or(op.kind & 2 != 0, |p| predicate_value(predicates, p)),
                std::cmp::Ordering::Greater => op.kind & 4 != 0,
            };
            predicates[op.target] = op
                .combination
                .combine(compared, predicate_value(predicates, op.input));
        }
        Ok(())
    }

    fn select(&mut self, op: instruction::Select, hopper: bool) {
        let predicates = if op.uniform {
            &self.uniform_predicates
        } else {
            &self.predicates
        };
        let selected = if predicate_value(predicates, op.condition) {
            op.left
        } else {
            op.right
        };
        let bits = selected.word(&self.registers, &self.uniform);
        self.write_word(op.dst, bits, op.uniform, hopper);
    }

    fn execute(
        &mut self,
        inputs: &DispatchInputs<'_>,
        thread: u32,
        writes: &mut StagedWrites,
        shared: &mut [u8],
    ) -> io::Result<()> {
        let registers = &mut self.registers;
        let uniform = &mut self.uniform;
        let predicates = &mut self.predicates;
        let uniform_predicates = &mut self.uniform_predicates;
        match *inputs.instruction {
            Instruction::LoadConstant {
                dst,
                bank,
                offset,
                index,
                width,
                uniform: true,
                signed: _,
            } => {
                let offset =
                    uniform[usize::from(uniform_register(index))].wrapping_add_signed(offset);
                let start = usize::from(dst);
                if width <= 2 {
                    let register = uniform
                        .get_mut(start)
                        .ok_or_else(|| invalid("Invalid uniform destination register"))?;
                    *register = constant_value(inputs.constants, bank, offset, width)? as u32;
                    return Ok(());
                }
                let words = width / 4;
                if start % words != 0 || start + words > UNIFORM_REGISTERS {
                    return Err(invalid("Invalid uniform destination register"));
                }
                for (register, bytes) in uniform[start..start + words]
                    .iter_mut()
                    .zip(constant_bytes(inputs.constants, bank, offset, width)?.chunks_exact(4))
                {
                    *register = u32::from_le_bytes(bytes.try_into().unwrap());
                }
            }
            Instruction::LoadConstant {
                dst,
                bank,
                offset,
                index,
                width,
                uniform: false,
                signed,
            } => {
                let offset = registers[usize::from(index)].wrapping_add_signed(offset);
                let value = constant_value(inputs.constants, bank, offset, width)?;
                if width == 8 {
                    set_pair(registers, dst, value)?;
                } else {
                    registers[usize::from(dst)] = if signed {
                        (value as u8 as i8 as i32) as u32
                    } else {
                        value as u32
                    };
                }
            }
            Instruction::ReadThreadId { dst, axis } => {
                registers[usize::from(dst)] =
                    coordinates(thread, inputs.block_dimensions)[usize::from(axis)];
            }
            Instruction::ReadBlockId { dst, axis } => {
                registers[usize::from(dst)] = inputs.block_coordinates[usize::from(axis)];
            }
            Instruction::ReadLaneId(dst) => {
                registers[usize::from(dst)] = thread % WARP_THREADS as u32;
            }
            Instruction::ReadLowerLaneMask(dst) => {
                registers[usize::from(dst)] = (1 << (thread % WARP_THREADS as u32)) - 1;
            }
            Instruction::ReadLowerEqualLaneMask(dst) => {
                let lane = thread % WARP_THREADS as u32;
                registers[usize::from(dst)] = ((1u64 << (lane + 1)) - 1) as u32;
            }
            Instruction::ReadEqualLaneMask(dst) => {
                registers[usize::from(dst)] = 1 << (thread % WARP_THREADS as u32);
            }
            Instruction::ReadGreaterEqualLaneMask(dst) => {
                registers[usize::from(dst)] = u32::MAX << (thread % WARP_THREADS as u32);
            }
            Instruction::ReadGreaterLaneMask(dst) => {
                registers[usize::from(dst)] = u32::MAX
                    .checked_shl((thread % WARP_THREADS as u32) + 1)
                    .unwrap_or(0);
            }
            Instruction::ReadVirtualWarpId(dst) => {
                let warp = thread / WARP_THREADS as u32;
                // VIRTID identifies the scheduler group and its local warp slot.
                registers[usize::from(dst)] = ((warp / 16) << 29) | ((warp % 16) << 16);
            }
            Instruction::ReadReturnPcLow(dst) => {
                registers[usize::from(dst)] = self.return_pc_low;
            }
            Instruction::WriteReturnPcLow(src) => {
                self.return_pc_low = registers[usize::from(src)];
            }
            Instruction::ReadUniformBlockId { dst, axis } => {
                uniform[usize::from(dst)] = inputs.block_coordinates[usize::from(axis)];
            }
            Instruction::MovePair(dst, src) => {
                let value = pair(registers, src)?;
                set_pair(registers, dst, value)?;
            }
            Instruction::MoveUniformToPair(dst, src) => {
                set_pair(registers, dst, pair(uniform, src)?)?;
            }
            Instruction::Move(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)]
            }
            Instruction::RegisterToPredicates { src, mask, byte } => {
                let value = registers[usize::from(src)] >> (u32::from(byte) * 8);
                for (index, predicate) in predicates[..7].iter_mut().enumerate() {
                    if mask & (1 << index) != 0 {
                        *predicate = value & (1 << index) != 0;
                    }
                }
            }
            Instruction::MoveUniform(dst, src) => {
                uniform[usize::from(dst)] = uniform[usize::from(src)];
            }
            Instruction::MoveUniformPair(dst, src) => {
                let value = pair(uniform, src)?;
                set_pair(uniform, dst, value)?;
            }
            Instruction::MultiplyAdd {
                dst,
                multiplicand,
                immediate,
                addend,
                negate_addend,
            } => {
                registers[usize::from(dst)] = multiply_add_immediate(
                    registers,
                    multiplicand,
                    immediate,
                    addend,
                    negate_addend,
                );
            }
            Instruction::MultiplyAddWide {
                dst,
                multiplicand,
                immediate,
                addend,
                signed,
                carry_in,
                carry_out,
            } => {
                let left = registers[usize::from(multiplicand)];
                let product = if signed {
                    (i64::from(left as i32) * i64::from(immediate as i32)) as u64
                } else {
                    u64::from(left) * u64::from(immediate)
                };
                let (value, carry) = product.overflowing_add(pair(registers, addend)?);
                let (value, extra_carry) = value.overflowing_add(u64::from(
                    carry_in.is_some_and(|encoded| predicate_value(predicates, encoded)),
                ));
                set_pair(registers, dst, value)?;
                if let Some(target) = carry_out {
                    predicates[target] = carry || extra_carry;
                }
            }
            Instruction::Add3 {
                dst,
                left,
                right,
                third,
                carry_in,
                carry_out,
                negated,
                extended,
                uniform: use_uniform,
                uniform_right,
            } => {
                let uniform_right_value = uniform_right.then(|| right.value(uniform));
                let (registers, predicates): (&mut [u32], _) = if use_uniform {
                    (&mut uniform[..], &mut *uniform_predicates)
                } else {
                    (&mut registers[..], &mut *predicates)
                };
                let operands = [
                    registers[usize::from(left)],
                    uniform_right_value.unwrap_or_else(|| right.value(registers)),
                    registers[usize::from(third)],
                ];
                let mut sum = 0u64;
                for (index, word) in operands.into_iter().enumerate() {
                    sum += integer_addend(word, negated & (1 << index) != 0, extended);
                }
                sum += carry_in
                    .into_iter()
                    .map(|encoded| u64::from(predicate_value(predicates, encoded)))
                    .sum::<u64>();
                registers[usize::from(dst)] = sum as u32;
                predicates[carry_out[0]] = sum >> 32 >= 1;
                predicates[carry_out[1]] = sum >> 32 >= 2;
            }
            Instruction::AddUniform {
                dst,
                left,
                right,
                third,
                negate_left,
                negate_right,
                negate_third,
                carry_in,
                carry_in_second,
                carry_out,
            } => {
                let extended = carry_in.is_some();
                let value = integer_addend(registers[usize::from(left)], negate_left, extended)
                    + integer_addend(uniform[usize::from(right)], negate_right, extended)
                    + third.map_or(0, |index| {
                        integer_addend(registers[usize::from(index)], negate_third, extended)
                    })
                    // IADD3.X consumes both predicate inputs; PT contributes one.
                    + u64::from(carry_in.is_some_and(|index| predicates[index]))
                    + u64::from(
                        carry_in_second.is_some_and(|encoded| predicate_value(predicates, encoded)),
                    );
                registers[usize::from(dst)] = value as u32;
                predicates[carry_out] = value >> 32 != 0;
            }
            Instruction::AddWide {
                dst,
                left,
                right,
                uniform_right,
                negate_left,
                negate_right,
                carry_out,
                carry_in,
            } => {
                let left = pair(registers, left)?;
                let right =
                    right.wide_value(if uniform_right { uniform } else { registers }, true)?;
                let extended = carry_in.is_some();
                let sum = wide_integer_addend(left, negate_left, extended)
                    + wide_integer_addend(right, negate_right, extended)
                    + u128::from(
                        carry_in.is_some_and(|encoded| predicate_value(predicates, encoded)),
                    );
                set_pair(registers, dst, sum as u64)?;
                if let Some(target) = carry_out {
                    predicates[target] = sum >> 64 != 0;
                }
            }
            Instruction::AddUniformPair {
                dst,
                left,
                right,
                third,
                negated,
                carry_in,
                carry_out,
            } => {
                let extended = carry_in.is_some();
                let sum = wide_integer_addend(pair(uniform, left)?, negated & 1 != 0, extended)
                    + wide_integer_addend(
                        right.wide_value(uniform, true)?,
                        negated & 2 != 0,
                        extended,
                    )
                    + wide_integer_addend(pair(uniform, third)?, negated & 4 != 0, extended)
                    + carry_in
                        .into_iter()
                        .flatten()
                        .map(|encoded| u128::from(predicate_value(uniform_predicates, encoded)))
                        .sum::<u128>();
                set_pair(uniform, dst, sum as u64)?;
                for (index, target) in carry_out.into_iter().enumerate() {
                    if target < TRUE_PREDICATE {
                        uniform_predicates[target] = (sum >> 64) >= (index + 1) as u128;
                    }
                }
            }
            Instruction::MaskLowBits {
                dst,
                width,
                uniform: uniform_width,
                uniform_destination,
            } => {
                let width = if uniform_width {
                    uniform[usize::from(width)]
                } else {
                    registers[usize::from(width)]
                }
                .min(32);
                let mask = ((1u64 << width) - 1) as u32;
                if uniform_destination {
                    uniform[usize::from(dst)] = mask;
                } else {
                    registers[usize::from(dst)] = mask;
                }
            }
            Instruction::ShiftLeftHigh {
                dst,
                low,
                high,
                shift,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                registers[usize::from(dst)] = ((value << shift) >> 32) as u32;
            }
            Instruction::ShiftLeftHighUniform {
                dst,
                low,
                high,
                shift,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                let shift = uniform[usize::from(shift)];
                registers[usize::from(dst)] = (value.checked_shl(shift).unwrap_or(0) >> 32) as u32;
            }
            Instruction::UniformMultiplyAdd {
                dst,
                left,
                right,
                addend,
                negate_addend,
                wide,
                high,
                carry_out,
                carry_in,
            } => {
                let value = u64::from(uniform[usize::from(left)]) * u64::from(right.value(uniform));
                // HI and WIDE both add the full register pair before selecting
                // the result words. The low word can carry into a HI result.
                if wide || high {
                    let addend = match addend {
                        ScalarOperand::Register(register) => pair(uniform, register)?,
                        ScalarOperand::Immediate(value) => u64::from(value),
                    };
                    let (value, carry) = value.overflowing_add(addend);
                    let (value, extra_carry) = value.overflowing_add(u64::from(
                        carry_in.is_some_and(|index| uniform_predicates[index]),
                    ));
                    if high {
                        uniform[usize::from(dst)] = (value >> 32) as u32;
                    } else {
                        set_pair(uniform, dst, value)?;
                    }
                    if carry_out < TRUE_PREDICATE {
                        uniform_predicates[carry_out] = carry || extra_carry;
                    }
                } else {
                    let addend_value = addend.value(uniform);
                    let product = value as u32;
                    let result = if negate_addend {
                        product.wrapping_sub(addend_value)
                    } else {
                        product.wrapping_add(addend_value)
                    };
                    uniform[usize::from(dst)] = result.wrapping_add(u32::from(
                        carry_in.is_some_and(|index| uniform_predicates[index]),
                    ));
                }
            }
            Instruction::MultiplyWideMixed {
                dst,
                left,
                right,
                right_uniform,
                addend,
                addend_uniform,
                carry_out,
                carry_in,
                signed,
            } => {
                let right = if right_uniform {
                    uniform[usize::from(right)]
                } else {
                    registers[usize::from(right)]
                };
                let value = if signed {
                    (i64::from(registers[usize::from(left)] as i32) * i64::from(right as i32))
                        as u64
                } else {
                    u64::from(registers[usize::from(left)]) * u64::from(right)
                };
                let addend = if addend_uniform {
                    pair(uniform, addend)?
                } else {
                    pair(registers, addend)?
                };
                let (value, carry) = value.overflowing_add(addend);
                let (value, extra_carry) = value.overflowing_add(u64::from(
                    carry_in.is_some_and(|encoded| predicate_value(predicates, encoded)),
                ));
                set_pair(registers, dst, value)?;
                if let Some(target) = carry_out {
                    predicates[target] = carry || extra_carry;
                }
            }
            Instruction::UniformExtractUnsigned(dst, src, width) => {
                uniform[usize::from(dst)] = uniform[usize::from(src)] & ((1u32 << width) - 1);
            }
            Instruction::AddressAdd {
                dst,
                src,
                base,
                shift,
                carry,
            } => {
                let shifted = registers[usize::from(src)].wrapping_shl(shift);
                let (value, overflow) = shifted.overflowing_add(uniform[usize::from(base)]);
                registers[usize::from(dst)] = value;
                predicates[carry] = overflow;
            }
            Instruction::AddressAddHigh {
                dst,
                low,
                high,
                base,
                shift,
                carry,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                registers[usize::from(dst)] = ((value << shift) >> 32) as u32;
                registers[usize::from(dst)] = registers[usize::from(dst)]
                    .wrapping_add(uniform[usize::from(base)])
                    .wrapping_add(u32::from(predicates[carry]));
            }
            Instruction::MultiplyAddCarry {
                dst,
                src,
                multiplier,
                addend,
                carry,
                complement,
                uniform_addend,
            } => {
                let addend = addend.value(if uniform_addend { uniform } else { registers });
                let addend = if complement { !addend } else { addend };
                registers[usize::from(dst)] = registers[usize::from(src)]
                    .wrapping_mul(multiplier.value(registers))
                    .wrapping_add(addend)
                    .wrapping_add(u32::from(carry.is_some_and(|carry| predicates[carry])));
            }
            Instruction::ReadClusterBlock { dst, uniform: true } => {
                uniform[usize::from(dst)] = inputs.cluster_rank;
            }
            Instruction::ReadClusterBlock {
                dst,
                uniform: false,
            } => {
                registers[usize::from(dst)] = inputs.cluster_rank;
            }
            Instruction::ReadSharedWindow(dst) => {
                registers[usize::from(dst)] = SHARED_WINDOW_HIGH;
            }
            Instruction::ReadUniformSharedSize(dst) => {
                uniform[usize::from(dst)] = shared.len() as u32;
            }
            Instruction::ReadClusterSizeMode(dst) => {
                // The modeled GPC clusters use the standard constant bank,
                // rather than the alternate bank selected by the large-CGA mode.
                registers[usize::from(dst)] = 0;
            }
            Instruction::MoveUniformImmediate(dst, value) => uniform[usize::from(dst)] = value,
            Instruction::SetUniformPredicate(dst, value) => uniform_predicates[dst] = value,
            Instruction::WriteVote {
                dst,
                target,
                mask,
                value,
            } => {
                if dst != ZERO_REGISTER {
                    registers[usize::from(dst)] = mask;
                }
                predicates[target] = value;
            }
            Instruction::FindLeadingBit {
                dst,
                src,
                uniform_source,
                complement,
                shift,
            } => {
                let bank: &[u32] = if uniform_source { uniform } else { registers };
                let source = bank[usize::from(src)];
                let value = if complement { !source } else { source };
                registers[usize::from(dst)] = if shift && value != 0 {
                    value.leading_zeros()
                } else {
                    31u32.wrapping_sub(value.leading_zeros())
                };
            }
            Instruction::ReverseBits(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)].reverse_bits();
            }
            Instruction::UniformFindLeadingBit(dst, src) => {
                uniform[usize::from(dst)] =
                    31u32.wrapping_sub(uniform[usize::from(src)].leading_zeros());
            }
            Instruction::CountBitsFromUniform(dst, src) => {
                registers[usize::from(dst)] = uniform[usize::from(src)].count_ones();
            }
            Instruction::UniformPopulationCount(dst, src) => {
                uniform[usize::from(dst)] = uniform[usize::from(src)].count_ones();
            }
            Instruction::MoveUniformPredicates(dst, mask) => {
                let mut word = 0;
                for (bit, &active) in uniform_predicates.iter().enumerate() {
                    word |= u32::from(active) << bit;
                }
                uniform[usize::from(dst)] = word & u32::from(mask);
            }
            Instruction::MoveUniformImmediatePair(dst, values) => {
                let start = usize::from(dst);
                uniform[start..start + 2].copy_from_slice(&values);
            }
            Instruction::MoveUniformImmediateQuad(dst, values) => {
                let start = usize::from(dst);
                uniform[start..start + 4].copy_from_slice(&values);
            }
            Instruction::ShiftLeft(dst, src, shift) => {
                registers[usize::from(dst)] = registers[usize::from(src)] << shift;
            }
            Instruction::UniformAddressAdd(dst, address) => {
                let (value, carry) = address.sum(uniform, uniform_predicates);
                uniform[usize::from(dst)] = value;
                if let Some((index, overflow)) = carry {
                    uniform_predicates[index] = overflow;
                }
            }
            Instruction::UniformAddressAddHigh {
                dst,
                low,
                high,
                base,
                shift,
                carry_in,
                carry_out,
            } => {
                let value =
                    u64::from(uniform[usize::from(low)]) | (u64::from(high.value(uniform)) << 32);
                let sum = ((value << shift) >> 32)
                    + u64::from(base.value(uniform))
                    + u64::from(carry_in.is_some_and(|index| uniform_predicates[index]));
                uniform[usize::from(dst)] = sum as u32;
                if carry_out != TRUE_PREDICATE {
                    uniform_predicates[carry_out] = sum >> 32 != 0;
                }
            }
            Instruction::CopyGlobalToShared {
                shared: destination,
                global: source,
                descriptor,
                shared_offset,
                global_offset,
                width,
            } => {
                let source =
                    global_address(registers, uniform, source, descriptor, global_offset, width)?;
                let range = local_shared_range(
                    registers[usize::from(destination)],
                    0,
                    shared_offset,
                    width,
                    inputs.cluster_rank,
                )?;
                let bytes = shared
                    .get_mut(range)
                    .ok_or_else(|| invalid("LDGSTS exceeds CTA shared allocation"))?;
                // The interpreter completes the copy at issue time. A later
                // ARRIVES observes that completion on the same lane.
                read_staged_global_bytes(inputs.memory, writes, source, bytes)?;
            }
            Instruction::BulkCopyGlobalToShared {
                shared: destination,
                global: source,
                size,
            } => {
                // UBLKCP takes a 16-byte unit count. The released mdspan
                // kernel shifts its byte count by four before issuing it.
                let size = (uniform[usize::from(size)] as usize)
                    .checked_mul(16)
                    .ok_or_else(|| invalid("Bulk copy size wraps"))?;
                let start = local_shared_range(
                    uniform[usize::from(destination)],
                    0,
                    0,
                    1,
                    inputs.cluster_rank,
                )?
                .start;
                let end = start
                    .checked_add(size)
                    .ok_or_else(|| invalid("Bulk copy shared range wraps"))?;
                let bytes = shared
                    .get_mut(start..end)
                    .ok_or_else(|| invalid("Bulk copy exceeds CTA shared allocation"))?;
                read_staged_global_bytes(inputs.memory, writes, pair(uniform, source)?, bytes)?;
                // UBLKCP.S.G has completed by the time its issuing lane
                // reaches the following transaction-barrier arrival. Several
                // copies may contribute to one arrival's transaction count.
                self.completed_bulk_copy_bytes =
                    self.completed_bulk_copy_bytes
                        .checked_add(size)
                        .ok_or_else(|| invalid("Bulk copy completion count wraps"))?;
            }
            Instruction::BulkCopySharedToGlobal {
                global,
                shared: source,
                size,
            } => {
                let destination = pair(uniform, global)?;
                if !destination.is_multiple_of(16) {
                    return Err(invalid("Unaligned bulk copy destination"));
                }
                let size = (uniform[usize::from(size)] as usize)
                    .checked_mul(16)
                    .ok_or_else(|| invalid("Bulk copy size wraps"))?;
                let start =
                    local_shared_range(uniform[usize::from(source)], 0, 0, 1, inputs.cluster_rank)?
                        .start;
                let end = start
                    .checked_add(size)
                    .ok_or_else(|| invalid("Bulk copy shared range wraps"))?;
                let bytes = shared
                    .get(start..end)
                    .ok_or_else(|| invalid("Bulk copy exceeds CTA shared allocation"))?;
                writes.stage_bulk(destination, bytes)?;
            }
            Instruction::BulkCopySharedToGlobalMasked {
                global,
                shared: source,
                mask,
            } => {
                let destination = pair(uniform, global)?;
                if !destination.is_multiple_of(16) {
                    return Err(invalid("Unaligned masked bulk copy destination"));
                }
                // SASS packs the 16-byte unit count in bits 0..15 and the
                // PTX byte mask in bits 16..31. CUDA 13.5 lowers a 16-byte
                // copy with PTX mask 0x000f to a UBLKCP control of 0x000f0001.
                let control = uniform[usize::from(mask)];
                let units = (control & 0xffff) as usize;
                let mask = (control >> 16) as u16;
                let size = units
                    .checked_mul(16)
                    .ok_or_else(|| invalid("Masked bulk copy size wraps"))?;
                if size == 0 {
                    return Ok(());
                }
                let source = local_shared_range(
                    uniform[usize::from(source)],
                    0,
                    0,
                    size,
                    inputs.cluster_rank,
                )?;
                let bytes = shared
                    .get(source)
                    .ok_or_else(|| invalid("Masked bulk copy exceeds CTA shared allocation"))?;
                for unit in 0..units {
                    for byte in 0..16 {
                        if mask & (1 << byte) != 0 {
                            let index = unit * 16 + byte;
                            let address = destination
                                .checked_add(index as u64)
                                .ok_or_else(|| invalid("Masked bulk copy destination wraps"))?;
                            writes.stage_subword(address, &bytes[index..index + 1])?;
                        }
                    }
                }
            }
            Instruction::Logic(op) => {
                self.logic(op, inputs.memory.model.is_gh100(), |a, b, c| {
                    logic_table(op.truth, a, b, c)
                });
                return Ok(());
            }
            Instruction::PredicateLogic {
                input,
                output,
                tables,
                uniform_input,
                uniform_destination,
            } => {
                let bank = if uniform_destination {
                    &*uniform_predicates
                } else {
                    &*predicates
                };
                let a = predicate_value(bank, input[0]);
                let b = predicate_value(bank, input[1]);
                let c = predicate_value(
                    if uniform_input {
                        uniform_predicates
                    } else {
                        bank
                    },
                    input[2],
                );
                let index = (u8::from(a) << 2) | (u8::from(b) << 1) | u8::from(c);
                let bank = if uniform_destination {
                    &mut *uniform_predicates
                } else {
                    &mut *predicates
                };
                for (destination, table) in output.into_iter().zip(tables) {
                    bank[destination] = table & (1 << index) != 0;
                }
            }
            Instruction::Compare(op) => return self.compare(op),
            Instruction::MoveImmediate(dst, value) => registers[usize::from(dst)] = value,
            Instruction::MoveImmediatePair(dst, values) => {
                write_pair_words(registers, usize::from(dst), values);
            }
            Instruction::MoveFromUniform(dst, src) => {
                registers[usize::from(dst)] = uniform[usize::from(src)]
            }
            Instruction::CountBits(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)].count_ones()
            }
            Instruction::ShiftLeftRegister(dst, src, shift, wrap) => {
                let value = registers[usize::from(src)];
                let shift = registers[usize::from(shift)];
                registers[usize::from(dst)] = if wrap {
                    value.wrapping_shl(shift)
                } else {
                    value.checked_shl(shift).unwrap_or(0)
                };
            }
            Instruction::ShiftLeftUniform(dst, src, shift) => {
                registers[usize::from(dst)] = registers[usize::from(src)]
                    .checked_shl(uniform[usize::from(shift)])
                    .unwrap_or(0);
            }
            Instruction::FunnelShift {
                dst,
                low,
                high,
                shift,
                uniform: uniform_result,
                uniform_shift,
                kind,
            } => {
                let shift = shift.value(if uniform_shift { uniform } else { registers });
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                let high = high.value(bank);
                let value = u64::from(bank[usize::from(low)]) | (u64::from(high) << 32);
                // Clamped shifts consume at most the operand width. The .W
                // forms instead use the count modulo the word size.
                bank[usize::from(dst)] = match kind {
                    FunnelShiftKind::LeftLow32 => (value as u32).checked_shl(shift).unwrap_or(0),
                    FunnelShiftKind::LeftHigh32 => ((value << shift.min(32)) >> 32) as u32,
                    FunnelShiftKind::LeftHigh64 => {
                        (value.checked_shl(shift).unwrap_or(0) >> 32) as u32
                    }
                    FunnelShiftKind::LeftWrapHigh => ((value << (shift & 31)) >> 32) as u32,
                    FunnelShiftKind::RightSigned64 => ((value as i64) >> shift.min(63)) as u32,
                    FunnelShiftKind::RightUnsigned64 => {
                        value.checked_shr(shift).unwrap_or(0) as u32
                    }
                    FunnelShiftKind::RightLow32 => (value >> shift.min(32)) as u32,
                    FunnelShiftKind::RightSignedHigh => ((high as i32) >> shift.min(31)) as u32,
                    FunnelShiftKind::RightUnsignedHigh => high.checked_shr(shift).unwrap_or(0),
                    FunnelShiftKind::RightWrapLow => (value >> (shift & 31)) as u32,
                    FunnelShiftKind::RightWrapHigh => high.wrapping_shr(shift),
                };
            }
            Instruction::AddImmediate(dst, src, value) => {
                registers[usize::from(dst)] = registers[usize::from(src)].wrapping_add(value);
            }
            Instruction::AddressInteger {
                dst,
                low,
                high,
                base,
                negate_base,
                uniform_base,
                shift,
                output_high,
                signed,
                carry_in,
                carry_out,
            } => {
                let low = registers[usize::from(low)];
                let source = if signed {
                    i64::from(low as i32) as u64
                } else {
                    u64::from(low) | (u64::from(registers[usize::from(high)]) << 32)
                };
                let shifted = source << shift;
                let value = if output_high {
                    (shifted >> 32) as u32
                } else {
                    shifted as u32
                };
                let base = base.value(if uniform_base { uniform } else { registers });
                let base = if negate_base {
                    base.wrapping_neg()
                } else {
                    base
                };
                let result = u64::from(value)
                    + u64::from(base)
                    + u64::from(predicate_value(predicates, carry_in));
                registers[usize::from(dst)] = result as u32;
                predicates[carry_out] = result >> 32 != 0;
            }
            Instruction::AddUniformImmediate(dst, src, value) => {
                uniform[usize::from(dst)] = uniform[usize::from(src)].wrapping_add(value);
            }
            Instruction::Select(op) => {
                self.select(op, inputs.memory.model.is_gh100());
                return Ok(());
            }
            Instruction::SelectPair {
                dst,
                left,
                right,
                condition,
                negative_immediate,
                uniform_right,
                uniform_destination,
            } => {
                let (left_bank, condition_bank) = if uniform_destination {
                    (&uniform[..], &*uniform_predicates)
                } else {
                    (&registers[..], &*predicates)
                };
                let value = if predicate_value(condition_bank, condition) {
                    pair(left_bank, left)?
                } else if let ScalarOperand::Immediate(low) = right {
                    // SEL.64 carries a 33-bit literal. Bit 32 supplies the
                    // entire high word, independently of the low word's sign.
                    let high = if negative_immediate { u32::MAX } else { 0 };
                    u64::from(low) | (u64::from(high) << 32)
                } else {
                    right.wide_value(if uniform_right { uniform } else { registers }, false)?
                };
                let destination = if uniform_destination {
                    &mut uniform[..]
                } else {
                    &mut registers[..]
                };
                set_pair(destination, dst, value)?;
            }
            Instruction::IntegerPairMinMax {
                dst,
                left,
                right,
                selector,
                uniform_right,
                uniform_destination,
                signed,
            } => {
                let right =
                    right.wide_value(if uniform_right { uniform } else { registers }, signed)?;
                let (destination, predicate_bank) = if uniform_destination {
                    (&mut uniform[..], &*uniform_predicates)
                } else {
                    (&mut registers[..], &*predicates)
                };
                let left = pair(destination, left)?;
                let left_is_less = if signed {
                    (left as i64) < (right as i64)
                } else {
                    left < right
                };
                let select_minimum = predicate_value(predicate_bank, selector);
                set_pair(
                    destination,
                    dst,
                    if left_is_less == select_minimum {
                        left
                    } else {
                        right
                    },
                )?;
            }
            Instruction::SaturatingNarrow {
                dst,
                src,
                signed,
                halfword,
            } => {
                let value = registers[usize::from(src)] as i32;
                let (lo, hi) = match (signed, halfword) {
                    (true, false) => (i8::MIN as i32, i8::MAX as i32),
                    (true, true) => (i16::MIN as i32, i16::MAX as i32),
                    (false, false) => (0, u8::MAX as i32),
                    (false, true) => (0, u16::MAX as i32),
                };
                registers[usize::from(dst)] = value.clamp(lo, hi) as u32;
            }
            Instruction::SaturatingAdd {
                dst,
                left,
                right,
                subtract,
            } => {
                let a = registers[usize::from(left)] as i32;
                let b = registers[usize::from(right)] as i32;
                registers[usize::from(dst)] = if subtract {
                    a.saturating_sub(b)
                } else {
                    a.saturating_add(b)
                } as u32;
            }
            Instruction::PackedAdd {
                dst,
                left,
                right,
                lanes,
                subtract,
            } => {
                let a = registers[usize::from(left)];
                let b = right.value(registers);
                registers[usize::from(dst)] =
                    lanes.zip(a, b, false, |x, y| if subtract { x - y } else { x + y });
            }
            Instruction::IntegerMinMax {
                dst,
                left,
                right,
                selector,
                uniform_right,
                uniform_destination,
                signed,
                lanes,
                relu,
            } => {
                let right = right.value(if uniform_right { uniform } else { registers });
                let (bank, predicate_bank) = if uniform_destination {
                    (&mut uniform[..], &*uniform_predicates)
                } else {
                    (&mut registers[..], &*predicates)
                };
                let minimum = predicate_value(predicate_bank, selector);
                bank[usize::from(dst)] =
                    lanes.zip(bank[usize::from(left)], right, signed, |x, y| {
                        let value = if minimum { x.min(y) } else { x.max(y) };
                        if relu {
                            value.max(0)
                        } else {
                            value
                        }
                    });
            }
            Instruction::PredicatesToRegister(dst, src, mask) => {
                let bits = predicates
                    .iter()
                    .enumerate()
                    .fold(0u32, |bits, (index, &set)| bits | (u32::from(set) << index));
                let mask = u32::from(mask);
                registers[usize::from(dst)] = (registers[usize::from(src)] & !mask) | (bits & mask);
            }
            Instruction::AddPredicate(dst, src, carry, complement) => {
                let value = registers[usize::from(src)];
                let value = if complement { !value } else { value };
                registers[usize::from(dst)] = value.wrapping_add(u32::from(predicates[carry]));
            }
            Instruction::ShiftLeftHighVariable {
                dst,
                low,
                high,
                shift,
                wrap,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(high.value(registers)) << 32);
                let shift = registers[usize::from(shift)];
                let shift = if wrap { shift & 31 } else { shift };
                registers[usize::from(dst)] = (value.checked_shl(shift).unwrap_or(0) >> 32) as u32;
            }
            Instruction::DotProduct {
                dst,
                left,
                right,
                uniform_right,
                addend,
                signed_left,
                signed_right,
                half_words,
                high_bytes,
            } => {
                let left = registers[usize::from(left)];
                let right = if uniform_right {
                    uniform[usize::from(right)]
                } else {
                    registers[usize::from(right)]
                };
                let mut result = registers[usize::from(addend)];
                if half_words {
                    let byte_offset = usize::from(high_bytes) * 2;
                    for index in 0..2 {
                        let half = (left >> (index * 16)) as u16;
                        let byte = (right >> ((index + byte_offset) * 8)) as u8;
                        let half = if signed_left {
                            i32::from(half as i16)
                        } else {
                            i32::from(half)
                        };
                        let byte = if signed_right {
                            i32::from(byte as i8)
                        } else {
                            i32::from(byte)
                        };
                        result = result.wrapping_add((half * byte) as u32);
                    }
                } else {
                    for index in 0..4 {
                        let left_byte = (left >> (index * 8)) as u8;
                        let right_byte = (right >> (index * 8)) as u8;
                        let left_byte = if signed_left {
                            i32::from(left_byte as i8)
                        } else {
                            i32::from(left_byte)
                        };
                        let right_byte = if signed_right {
                            i32::from(right_byte as i8)
                        } else {
                            i32::from(right_byte)
                        };
                        result = result.wrapping_add((left_byte * right_byte) as u32);
                    }
                }
                registers[usize::from(dst)] = result;
            }
            Instruction::MultiplyAddRegisters {
                carry_in,
                dst,
                left,
                right,
                addend,
                negate_addend,
                uniform_addend,
                uniform_right,
            } => {
                let left = registers[usize::from(left)];
                let right = if uniform_right {
                    uniform[usize::from(right)]
                } else {
                    registers[usize::from(right)]
                };
                let addend = if uniform_addend {
                    uniform[usize::from(addend)]
                } else {
                    registers[usize::from(addend)]
                };
                let addend = if negate_addend {
                    addend.wrapping_neg()
                } else {
                    addend
                };
                registers[usize::from(dst)] = left
                    .wrapping_mul(right)
                    .wrapping_add(addend)
                    .wrapping_add(u32::from(carry_in.is_some_and(|p| predicates[p])));
            }
            Instruction::ClearPair(dst) => set_pair(registers, dst, 0)?,
            Instruction::Absolute {
                dst,
                src,
                uniform_source,
            } => {
                let bank: &[u32] = if uniform_source { uniform } else { registers };
                registers[usize::from(dst)] = (bank[usize::from(src)] as i32).unsigned_abs();
            }
            Instruction::FloatArithmetic {
                dst,
                left,
                right,
                operation,
                uniform: uniform_result,
                rounding,
                flush_subnormal: ftz,
                saturate,
            } => {
                let single = |v: f32| Single::from_bits(u128::from(v.to_bits()));
                let left = left.single(registers, uniform, ftz);
                let right = right.single(registers, uniform, ftz);
                let result = match operation {
                    FloatOperation::Add if rounding == Round::NearestTiesToEven => left + right,
                    FloatOperation::Multiply if rounding == Round::NearestTiesToEven => {
                        left * right
                    }
                    _ => {
                        let left = single(left);
                        let right = single(right);
                        let result = match operation {
                            FloatOperation::Add => left.add_r(right, rounding),
                            FloatOperation::Multiply => left.mul_r(right, rounding),
                            FloatOperation::MultiplyAdd(addend) => {
                                let addend = single(addend.single(registers, uniform, ftz));
                                left.mul_add_r(right, addend, rounding)
                            }
                        };
                        f32::from_bits(result.value.to_bits() as u32)
                    }
                };
                // .SAT maps NaN and negative results to positive zero.
                let result = if saturate {
                    if result.is_nan() || result <= 0.0 {
                        0.0
                    } else {
                        result.min(1.0)
                    }
                } else {
                    flush_subnormal(result, ftz)
                };
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                bank[usize::from(dst)] = single_result_bits(result);
            }
            Instruction::DoubleArithmetic {
                dst,
                rounding,
                left,
                right,
                operation,
            } => {
                let left = left.native_double(registers, uniform)?;
                let right = right.native_double(registers, uniform)?;
                // Finite sums and products cannot produce a NaN. Keep
                // payload propagation, directed rounding and fusion in APFloat.
                let bits = if rounding == Round::NearestTiesToEven
                    && left.is_finite()
                    && right.is_finite()
                    && matches!(operation, DoubleOperation::Add | DoubleOperation::Multiply)
                {
                    if matches!(operation, DoubleOperation::Add) {
                        (left + right).to_bits()
                    } else {
                        (left * right).to_bits()
                    }
                } else {
                    let left = Double::from_bits(u128::from(left.to_bits()));
                    let right = Double::from_bits(u128::from(right.to_bits()));
                    let result = match operation {
                        DoubleOperation::Add => left.add_r(right, rounding),
                        DoubleOperation::Multiply => left.mul_r(right, rounding),
                        DoubleOperation::MultiplyAdd(addend) => {
                            left.mul_add_r(right, addend.double(registers, uniform)?, rounding)
                        }
                    };
                    result.value.to_bits() as u64
                };
                set_pair(registers, dst, bits)?;
            }
            Instruction::HalfRound {
                dst,
                uniform: uniform_result,
                input,
                bfloat,
                rounding,
            } => {
                let bits = u128::from(input.read(registers, uniform)[0]);
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                bank[usize::from(dst)] = if bfloat {
                    half_bits(BFloat::from_bits(bits).round_to_integral(rounding).value)
                } else {
                    half_bits(Half::from_bits(bits).round_to_integral(rounding).value)
                };
            }
            Instruction::FloatRound {
                dst,
                input,
                rounding,
                double,
                uniform: uniform_result,
            } => {
                if double {
                    let value = input.double(registers, uniform)?;
                    let result = value.round_to_integral(rounding);
                    set_pair(registers, dst, result.value.to_bits() as u64)?;
                } else {
                    let bits = input.single(registers, uniform, false).to_bits();
                    let result = Single::from_bits(u128::from(bits)).round_to_integral(rounding);
                    let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                    bank[usize::from(dst)] =
                        single_result_bits(f32::from_bits(result.value.to_bits() as u32));
                }
            }
            Instruction::FloatCompare {
                uniform: uniform_result,
                target,
                input,
                combination,
                comparison,
                left,
                right,
                precision,
            } => {
                let compared = match precision {
                    ComparePrecision::Double => compare_float(
                        left.double(registers, uniform)?,
                        right.double(registers, uniform)?,
                        comparison,
                    ),
                    ComparePrecision::Single {
                        flush_subnormal: ftz,
                    } => compare_float(
                        left.single(registers, uniform, ftz),
                        right.single(registers, uniform, ftz),
                        comparison,
                    ),
                };
                let predicates = if uniform_result {
                    &mut *uniform_predicates
                } else {
                    &mut *predicates
                };
                predicates[target] =
                    combination.combine(compared, predicate_value(predicates, input));
            }
            Instruction::FloatSet {
                dst,
                left,
                right,
                comparison,
            } => {
                let left = left.single(registers, uniform, false);
                let right = right.single(registers, uniform, false);
                // FSET.BF writes the floating-point Boolean 1.0 or 0.0.
                registers[usize::from(dst)] =
                    f32::from(compare_float(left, right, comparison)).to_bits();
            }
            Instruction::DoubleMinMaxCompare {
                left,
                right,
                select_left,
                both_nan,
                minimum,
            } => {
                let left = left.double(registers, uniform)?;
                let right = right.double(registers, uniform)?;
                predicates[select_left] = if right.is_nan() {
                    true
                } else if left.is_nan() {
                    false
                } else if minimum {
                    left <= right
                } else {
                    left >= right
                };
                // The following SASS selects the floating-point value and
                // quiets its NaN payload when both operands are NaNs.
                predicates[both_nan] = left.is_nan() && right.is_nan();
            }
            Instruction::FloatMinMax {
                dst,
                left,
                right,
                minimum,
                propagate_nan,
            } => {
                let left = left.single(registers, uniform, false);
                let right = right.single(registers, uniform, false);
                let minimum = predicate_value(predicates, minimum);
                registers[usize::from(dst)] = if propagate_nan && (left.is_nan() || right.is_nan())
                {
                    0x7fff_ffff
                } else if left.is_nan() || right.is_nan() {
                    left.min(right).to_bits()
                } else if left.total_cmp(&right).is_lt() == minimum {
                    left.to_bits()
                } else {
                    right.to_bits()
                };
            }
            Instruction::PackedHalfCompare {
                left,
                right,
                bfloat,
                targets,
                input,
                combination,
                comparison,
            } => {
                // An output can alias the input predicate. Sample it once.
                let input = predicate_value(predicates, input);
                let left = left.read(registers, uniform);
                let right = right.read(registers, uniform);
                for (i, target) in targets.into_iter().enumerate() {
                    if target != TRUE_PREDICATE {
                        let result = compare_float(
                            unpack_half(left[i], bfloat),
                            unpack_half(right[i], bfloat),
                            comparison,
                        );
                        predicates[target] = combination.combine(result, input);
                    }
                }
            }
            Instruction::PackedHalf {
                dst,
                left,
                right,
                operation,
                bfloat,
            } => {
                let left = left.read(registers, uniform);
                let right = right.read(registers, uniform);
                let addend = match operation {
                    HalfOperation::MultiplyAdd(input) => input.read(registers, uniform),
                    _ => [0; 2],
                };
                let [low, high] = [0, 1].map(|i| {
                    if bfloat {
                        packed_half_result::<BFloat>(left[i], right[i], operation, addend[i])
                    } else {
                        packed_half_result::<Half>(left[i], right[i], operation, addend[i])
                    }
                });
                registers[usize::from(dst)] = low | (high << 16);
            }
            Instruction::FloatDivideRangeCheck(left, right, target) => {
                let numerator = left.single(registers, uniform, false);
                let denominator = right.single(registers, uniform, false);
                // The FMA correction is near one ulp of the numerator. Leave a
                // full significand of exponent headroom so that correction can
                // stay normal, even when the final quotient is already normal.
                const MIN_NUMERATOR: f32 = f32::MIN_POSITIVE * (1 << f32::MANTISSA_DIGITS) as f32;
                predicates[target] = !numerator.is_finite()
                    || numerator.abs() < MIN_NUMERATOR
                    || !denominator.is_normal()
                    || !denominator.recip().is_normal()
                    || !(numerator / denominator).is_normal();
            }
            Instruction::PackFloatPair {
                dst,
                high,
                low,
                bfloat,
                rounding,
                uniform: uniform_result,
            } => {
                let convert = |bits: u32| {
                    let input = Single::from_bits(u128::from(bits));
                    if bfloat {
                        let value: BFloat = input.convert_r(rounding, &mut false).value;
                        half_bits(value)
                    } else {
                        let value: Half = input.convert_r(rounding, &mut false).value;
                        half_bits(value)
                    }
                };
                let low = low.single(registers, uniform, false).to_bits();
                let bits = (convert(registers[usize::from(high)]) << 16) | convert(low);
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                bank[usize::from(dst)] = bits;
            }
            Instruction::PackFloatToFp8 {
                dst,
                high,
                low,
                merge,
                uniform: uniform_result,
                format,
            } => {
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                let a = format.pack_saturated(bank[usize::from(high)]);
                let b = format.pack_saturated(bank[usize::from(low)]);
                bank[usize::from(dst)] = (bank[usize::from(merge)] << 16) | (a << 8) | b;
            }
            Instruction::UnpackFp8ToHalf { dst, pair, format } => {
                let [low, high] = pair.to_le_bytes();
                registers[usize::from(dst)] =
                    format.unpack_half(low) | (format.unpack_half(high) << 16);
            }
            Instruction::HalfToFloat {
                dst,
                src,
                high,
                negate,
            } => {
                let word = registers[usize::from(src)];
                let bits = if high { word >> 16 } else { word & 0xffff };
                let half = Half::from_bits(u128::from(bits ^ (u32::from(negate) << 15)));
                let single: Single = half.convert(&mut false).value;
                registers[usize::from(dst)] = single.to_bits() as u32;
            }
            Instruction::IntToFloat {
                dst,
                source,
                format,
                source_uniform,
                destination,
                destination_uniform,
                rounding,
            } => {
                let value =
                    format.read(source, if source_uniform { uniform } else { registers })?;
                let bits = match destination {
                    FloatFormat::Half => Half::from_i128_r(value, rounding).value.to_bits(),
                    FloatFormat::BFloat => BFloat::from_i128_r(value, rounding).value.to_bits(),
                    FloatFormat::Single => Single::from_i128_r(value, rounding).value.to_bits(),
                    // Every 32-bit or narrower integer is exactly representable in f64.
                    FloatFormat::Double
                        if !matches!(format, IntToFloatFormat::S64 | IntToFloatFormat::U64) =>
                    {
                        u128::from((value as i64 as f64).to_bits())
                    }
                    FloatFormat::Double => Double::from_i128_r(value, rounding).value.to_bits(),
                };
                let bank: &mut [u32] = if destination_uniform {
                    uniform
                } else {
                    registers
                };
                if matches!(destination, FloatFormat::Double) {
                    set_pair(bank, dst, bits as u64)?;
                } else {
                    bank[usize::from(dst)] = bits as u32;
                }
            }
            Instruction::FloatToDouble(dst, src) => {
                let input =
                    Single::from_bits(u128::from(src.single(registers, uniform, false).to_bits()));
                let result: Double = input.convert(&mut false).value;
                set_pair(registers, dst, result.to_bits() as u64)?;
            }
            Instruction::DoubleToFloat(dst, src) => {
                // SM120 preserves the input NaN sign and quiets the payload.
                // Apply the encoded sign modifiers only to numeric inputs.
                let raw = src.raw_double(registers, uniform)?;
                registers[usize::from(dst)] = if raw.is_nan() {
                    let input = Double::from_bits(u128::from(raw.to_bits()));
                    let result: Single = input.convert(&mut false).value;
                    result.to_bits() as u32
                } else {
                    (src.modify_double(raw) as f32).to_bits()
                };
            }
            Instruction::FloatToInt {
                dst,
                input,
                uniform: uniform_result,
                signed,
                rounding,
                flush_subnormal: ftz,
            } => {
                let input = input.single(registers, uniform, ftz);
                // F2I.NTZ maps NaN to zero, as do Rust float-to-integer casts.
                let value = match rounding {
                    Round::NearestTiesToEven => input.round_ties_even(),
                    Round::TowardNegative => input.floor(),
                    Round::TowardPositive => input.ceil(),
                    Round::TowardZero => input,
                    _ => unreachable!(),
                };
                let bank: &mut [u32] = if uniform_result { uniform } else { registers };
                bank[usize::from(dst)] = if signed {
                    value as i32 as u32
                } else {
                    value as u32
                };
            }
            Instruction::ConvertNarrowFloat {
                dst,
                src,
                double,
                bfloat,
            } => {
                // Convert directly so an intermediate f32 cannot round a double twice.
                let bits = if double {
                    let input = Double::from_bits(u128::from(pair(registers, src)?));
                    if bfloat {
                        let result: BFloat = input.convert(&mut false).value;
                        result.to_bits()
                    } else {
                        let result: Half = input.convert(&mut false).value;
                        result.to_bits()
                    }
                } else {
                    let bits = u128::from(registers[usize::from(src)] as u16);
                    if bfloat {
                        let result: BFloat = Half::from_bits(bits).convert(&mut false).value;
                        result.to_bits()
                    } else {
                        let result: Half = BFloat::from_bits(bits).convert(&mut false).value;
                        result.to_bits()
                    }
                };
                registers[usize::from(dst)] = bits as u32;
            }
            Instruction::NarrowFloatToInt {
                dst,
                src,
                bfloat,
                uniform: uniform_bank,
                width,
                signed,
            } => {
                let bank: &mut [u32] = if uniform_bank { uniform } else { registers };
                let input = unpack_half(bank[usize::from(src)] as u16, bfloat);
                match (width, signed) {
                    (8, true) => bank[usize::from(dst)] = input as i8 as u32,
                    (8, false) => bank[usize::from(dst)] = input as u8 as u32,
                    (16, true) => bank[usize::from(dst)] = input as i16 as u32,
                    (16, false) => bank[usize::from(dst)] = input as u16 as u32,
                    (32, true) => bank[usize::from(dst)] = input as i32 as u32,
                    (32, false) => bank[usize::from(dst)] = input as u32,
                    (64, _) => {
                        let value = if input.is_nan() {
                            1 << 63
                        } else if signed {
                            input as i64 as u64
                        } else {
                            input as u64
                        };
                        set_pair(bank, dst, value)?;
                    }
                    _ => unreachable!(),
                }
            }
            Instruction::WideConversionToInt {
                dst,
                input,
                double,
                wide,
                signed,
                rounding,
            } => {
                let width = if wide { 64 } else { 32 };
                let bits = if double {
                    convert_to_integer(input.double(registers, uniform)?, width, signed, rounding)
                } else {
                    let bits = input.single(registers, uniform, false).to_bits();
                    convert_to_integer(Single::from_bits(u128::from(bits)), width, signed, rounding)
                };
                if wide {
                    set_pair(registers, dst, bits)?;
                } else {
                    registers[usize::from(dst)] = bits as u32;
                }
            }
            Instruction::Elect { target, leader } => {
                predicates[target] = thread % WARP_THREADS as u32 == leader;
            }
            Instruction::Reciprocal(dst, input) => {
                registers[usize::from(dst)] =
                    single_result_bits(input.single(registers, uniform, false).recip());
            }
            Instruction::ReciprocalDoubleHigh(dst, src) => {
                let high = src.value(registers);
                let input = f64::from_bits(u64::from(high) << 32);
                registers[usize::from(dst)] = (input.recip().to_bits() >> 32) as u32;
            }
            Instruction::SquareRoot(dst, src) => {
                registers[usize::from(dst)] =
                    single_result_bits(f32::from_bits(registers[usize::from(src)]).sqrt());
            }
            Instruction::Exp2(dst, input) => {
                registers[usize::from(dst)] = mufu::exp2(input.single(registers, uniform, false));
            }
            Instruction::Log2(dst, src) => {
                registers[usize::from(dst)] =
                    mufu::log2(f32::from_bits(registers[usize::from(src)]));
            }
            Instruction::ReciprocalSquareRootDoubleHigh(dst, src) => {
                registers[usize::from(dst)] = mufu::rsq64h(src.word(registers, uniform));
            }
            Instruction::ReciprocalSquareRoot(dst, src) => {
                let input = src.single(registers, uniform, true);
                registers[usize::from(dst)] = single_result_bits(input.sqrt().recip());
            }
            Instruction::MultiplyHigh {
                carry_in,
                dst,
                carry_out,
                left,
                right,
                addend,
                signed,
                uniform_right,
            } => {
                let left = registers[usize::from(left)];
                let right = right.value(if uniform_right { uniform } else { registers });
                let product = if signed {
                    (i64::from(left as i32) * i64::from(right as i32)) as u64
                } else {
                    u64::from(left) * u64::from(right)
                };
                // IMAD.HI adds a 64-bit register pair before selecting
                // the high word, including any carry from its low word.
                let (sum, carry) = product.overflowing_add(pair(registers, addend)?);
                let (sum, extra) =
                    sum.overflowing_add(u64::from(carry_in.is_some_and(|p| predicates[p])));
                let carry = carry || extra;
                registers[usize::from(dst)] = (sum >> 32) as u32;
                if carry_out != TRUE_PREDICATE {
                    predicates[carry_out] = carry;
                }
            }
            Instruction::Negate(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)].wrapping_neg();
            }
            Instruction::Permute {
                dst,
                low,
                high,
                selectors,
                uniform: is_uniform,
            } => {
                let registers = if is_uniform {
                    &mut uniform[..]
                } else {
                    &mut registers[..]
                };
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(high.value(registers)) << 32);
                let selectors = selectors.value(registers);
                let bytes = std::array::from_fn(|index| {
                    let select = (selectors >> (index * 4)) & 15;
                    let byte = (value >> ((select & 7) * 8)) as u8;
                    if select & 8 == 0 {
                        byte
                    } else {
                        0u8.wrapping_sub(byte >> 7)
                    }
                });
                registers[usize::from(dst)] = u32::from_le_bytes(bytes);
            }
            Instruction::PermuteForward4 {
                dst,
                low,
                high,
                selector,
            } => {
                let pair = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                let byte_offset = registers[usize::from(selector)] & 3;
                registers[usize::from(dst)] = (pair >> (byte_offset * 8)) as u32;
            }
            Instruction::ExtractLowBits {
                dst,
                src,
                width,
                signed,
            } => {
                let width = width.value(registers).min(32);
                let mask = ((1u64 << width) - 1) as u32;
                let value = registers[usize::from(src)] & mask;
                registers[usize::from(dst)] = if signed && width != 0 {
                    ((value << (32 - width)) as i32 >> (32 - width)) as u32
                } else {
                    value
                };
            }
            Instruction::LoadShared {
                dst,
                address,
                uniform: base,
                offset,
                width,
                signed,
            } => {
                let range = local_shared_range(
                    registers[usize::from(address)],
                    uniform[usize::from(base)],
                    offset,
                    width,
                    inputs.cluster_rank,
                )?;
                let bytes = shared
                    .get(range)
                    .ok_or_else(|| invalid("CTA shared read exceeds allocation"))?;
                if !valid_load_destination(dst, width) {
                    return Err(invalid("Invalid shared load destination registers"));
                }
                load_register_bytes(&mut registers[usize::from(dst)..], bytes, signed);
            }
            Instruction::StoreShared {
                src,
                address,
                uniform: base,
                offset,
                width,
            } => {
                let range = local_shared_range(
                    registers[usize::from(address)],
                    uniform[usize::from(base)],
                    offset,
                    width,
                    inputs.cluster_rank,
                )?;
                let bytes = shared
                    .get_mut(range)
                    .ok_or_else(|| invalid("CTA shared write exceeds allocation"))?;
                if src != ZERO_REGISTER && !valid_load_destination(src, width) {
                    return Err(invalid("Invalid shared store source registers"));
                }
                store_register_bytes(registers, src, bytes);
            }
            Instruction::LoadThreadLocal {
                dst,
                uniform: index,
                address,
                offset,
                width,
                signed,
            } => {
                let base =
                    registers[usize::from(address)].wrapping_add(uniform[usize::from(index)]);
                let range = inputs.thread_local_memory.range(base, offset, width)?;
                self.local_memory.load(registers, dst, range, signed)?;
            }
            Instruction::QueryAddressSpace {
                address,
                uniform_address,
                offset,
                predicate,
                space,
            } => {
                predicates[predicate] =
                    pair(if uniform_address { uniform } else { registers }, address)?
                        .checked_add_signed(i64::from(offset))
                        .is_some_and(|address| match space {
                            QueriedAddressSpace::Global => {
                                !inputs.thread_local_memory.is_local_or_shared(address)
                            }
                            QueriedAddressSpace::Local => {
                                inputs.thread_local_memory.offset(address).is_some()
                            }
                            QueriedAddressSpace::Shared => {
                                (address >> 32) as u32 == SHARED_WINDOW_HIGH
                                    && local_shared_range(
                                        address as u32,
                                        0,
                                        0,
                                        1,
                                        inputs.cluster_rank,
                                    )
                                    .is_ok()
                            }
                            QueriedAddressSpace::ClusterShared => {
                                is_cluster_shared_address(address, inputs.cluster_ctas)
                            }
                        });
            }
            Instruction::StoreThreadLocal {
                src,
                address,
                uniform_address,
                offset,
                width,
            } => {
                let base = if uniform_address {
                    uniform[usize::from(address)]
                } else {
                    registers[usize::from(address)]
                };
                let range = inputs.thread_local_memory.range(base, offset, width)?;
                self.local_memory.store(registers, src, range)?;
            }
            Instruction::BranchUniform(delta, condition) => {
                branch_if(&mut self.pc, delta, uniform_predicates, condition)?;
            }
            Instruction::BarrierResultPredicate { target } => {
                predicates[target] = self
                    .barrier_result
                    .take()
                    .ok_or_else(|| invalid("barrier reduction result is not ready"))?;
            }
            Instruction::TextureLoad {
                data,
                coord,
                handle,
                components,
                extra_data,
            } => {
                let pool = inputs.texture_headers;
                if inputs.texture_header_version != 1 || pool.address == 0 {
                    return Err(invalid("Unsupported texture header pool"));
                }
                // The low twenty bits select a 32-byte header in the compute
                // channel pool. CCCL uses 1D raw typed integer and float data.
                let header_index = uniform[usize::from(handle)] & 0x000f_ffff;
                if header_index > pool.maximum_index {
                    return Err(invalid("Texture header index exceeds the pool"));
                }
                let header_address = pool
                    .address
                    .checked_add(u64::from(header_index) * 32)
                    .ok_or_else(|| invalid("Texture header address overflow"))?;
                let mut header = [0u8; 32];
                inputs.memory.read(header_address, &mut header)?;
                let base = u64::from_le_bytes(header[0..8].try_into().unwrap());
                let width = u32::from_le_bytes(header[8..12].try_into().unwrap());
                let format = u32::from_le_bytes(header[12..16].try_into().unwrap());
                // NVIDIA clce97tex.h V2_1DRT component size encodings.
                let (channel_count, channel_bytes) = match (format >> 16) & 0x3f {
                    0x1d => (1usize, 1usize), // R8
                    0x1b => (1, 2),           // R16
                    0x0f => (1, 4),           // R32
                    0x18 => (2, 1),           // G8R8
                    0x0c => (2, 2),           // R16_G16
                    0x04 => (2, 4),           // R32_G32
                    0x08 => (4, 1),           // A8B8G8R8
                    0x03 => (4, 2),           // R16_G16_B16_A16
                    0x01 => (4, 4),           // R32_G32_B32_A32
                    _ => return Err(invalid("Unsupported texture component sizes")),
                };
                let data_type = (format >> 12) & 0xf;
                let sources = match channel_count {
                    1 => 0x002, // X=R
                    2 => 0x01a, // X=R, Y=G
                    _ => 0xb1a, // X=R, Y=G, Z=B, W=A
                };
                if format >> 28 != 5
                    || format & 0x0fc0_0fff != sources
                    || !matches!(data_type, 2 | 6 | 7)
                    || (data_type == 2 && channel_bytes != 4)
                    || usize::from(components) > channel_count
                    || header[16..].iter().any(|&byte| byte != 0)
                {
                    return Err(invalid("Unsupported texture header format"));
                }
                let index = registers[usize::from(coord)];
                let mut bytes = [0u8; 16];
                if index <= width {
                    let stride = channel_count * channel_bytes;
                    let address = base
                        .checked_add(u64::from(index) * stride as u64)
                        .ok_or_else(|| invalid("Texture data address overflow"))?;
                    inputs.memory.read(address, &mut bytes[..stride])?;
                }
                let mut words = [0u32; 4];
                for (component, word) in words.iter_mut().enumerate().take(usize::from(components))
                {
                    let start = component * channel_bytes;
                    let raw = match channel_bytes {
                        1 => u32::from(bytes[start]),
                        2 => u32::from(u16::from_le_bytes(
                            bytes[start..start + 2].try_into().unwrap(),
                        )),
                        _ => u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()),
                    };
                    *word = if data_type == 7 {
                        match channel_bytes {
                            1 => (raw as u8 as i8 as i32) as u32,
                            2 => (raw as u16 as i16 as i32) as u32,
                            _ => raw,
                        }
                    } else {
                        raw
                    };
                }
                if components == 1 {
                    if data != ZERO_REGISTER {
                        registers[usize::from(data)] = words[0];
                    }
                } else {
                    set_pair(
                        registers,
                        data,
                        u64::from(words[0]) | u64::from(words[1]) << 32,
                    )?;
                    if components == 4 {
                        set_pair(
                            registers,
                            extra_data,
                            u64::from(words[2]) | u64::from(words[3]) << 32,
                        )?;
                    }
                }
            }
            Instruction::BeginReconvergence { .. } | Instruction::Nop => {}
            Instruction::Tensor(_)
            | Instruction::ReadClock { .. }
            | Instruction::BranchWarpAny(_)
            | Instruction::Yield
            | Instruction::NanoSleep(_)
            | Instruction::Exit(_)
            | Instruction::BlockBarrier { .. }
            | Instruction::PackedBlockBarrier(_)
            | Instruction::BlockBarrierRedOr { .. }
            | Instruction::BlockBarrierRedAnd { .. }
            | Instruction::ClusterArrive
            | Instruction::ClusterWait
            | Instruction::CancelClusterLaunchControl { .. }
            | Instruction::MemoryFence
            | Instruction::LoadClusterShared { .. }
            | Instruction::StoreClusterShared { .. }
            | Instruction::AddClusterShared { .. }
            | Instruction::ReduceBarrier { .. }
            | Instruction::Reconverge(_)
            | Instruction::BreakReconvergence { .. }
            | Instruction::SynchronizeWarp(..)
            | Instruction::Shuffle { .. }
            | Instruction::Match { .. }
            | Instruction::BeginCollective { .. }
            | Instruction::EndCollective
            | Instruction::BranchIfDivergent { .. }
            | Instruction::BranchIfConverged { .. }
            | Instruction::MoveToUniform { .. }
            | Instruction::ReduceWarpAnd(..)
            | Instruction::ReduceWarpMin(..)
            | Instruction::ReduceWarpSum(..)
            | Instruction::ReduceWarpMaxSigned(..)
            | Instruction::ReduceWarpMinSigned(..)
            | Instruction::ReduceWarpMax(..)
            | Instruction::ReduceWarpOr(..)
            | Instruction::ReduceWarpXor(..)
            | Instruction::SaveReconvergence { .. }
            | Instruction::RestoreReconvergence { .. }
            | Instruction::WriteActiveMask(..)
            | Instruction::VoteUniformMask(..)
            | Instruction::VoteAny { .. }
            | Instruction::VoteAll { .. }
            | Instruction::VoteUniformAny { .. }
            | Instruction::VoteUniformAll { .. } => {
                unreachable!("instruction is handled by warp dispatch")
            }
            Instruction::ReadConvergenceRegister(dst, register) => {
                registers[usize::from(dst)] = match register {
                    ConvergenceRegister::ThreadState(index) => self.convergence_state[index],
                    ConvergenceRegister::Exited => self.exited_mask | inputs.exited_lanes,
                    ConvergenceRegister::OptimizationStack => self.optimization_stack,
                    ConvergenceRegister::Active => {
                        unreachable!("active mask is captured at dispatch")
                    }
                };
            }
            Instruction::WriteConvergenceRegister(register, src) => {
                let value = registers[usize::from(src)];
                match register {
                    ConvergenceRegister::ThreadState(index) => {
                        self.convergence_state[index] = value
                    }
                    ConvergenceRegister::Exited => self.exited_mask = value,
                    ConvergenceRegister::OptimizationStack => self.optimization_stack = value,
                    ConvergenceRegister::Active => {
                        unreachable!("active mask writes are not decoded")
                    }
                }
            }
            Instruction::JumpImmediate(address) => self.pc = instruction_index(address)?,
            Instruction::JumpRegister(source) => {
                self.pc = instruction_index(pair(registers, source)?)?
            }
            Instruction::JumpUniformRegister(source) => {
                self.pc = instruction_index(pair(uniform, source)?)?
            }
            Instruction::LoadEffectivePc(dst, delta) => {
                let target = branch_target(self.pc, delta)? as u64;
                let address = target
                    .checked_mul(INSTRUCTION_BYTES)
                    .ok_or_else(|| invalid("Effective shader address wraps"))?;
                set_pair(registers, dst, address)?;
            }
            Instruction::BranchRelativeRegister(_, _, condition)
                if !predicate_value(predicates, condition) => {}
            Instruction::BranchRelativeRegister(source, delta, _) => {
                // BRX tables load a signed byte offset, extended into the high word.
                let bytes = pair(registers, source)? as i64;
                let magnitude = instruction_index(bytes.unsigned_abs())?;
                let offset = isize::try_from(magnitude)
                    .map_err(|_| invalid("Relative shader branch exceeds the address space"))?;
                let total = delta
                    .checked_add(if bytes < 0 { -offset } else { offset })
                    .ok_or_else(|| invalid("Relative shader branch target wraps"))?;
                self.pc = branch_target(self.pc, total)?;
            }
            Instruction::Branch(delta, condition) => {
                branch_if(&mut self.pc, delta, predicates, condition)?;
            }
            Instruction::LoadGlobal {
                dst,
                second_destination,
                address,
                descriptor,
                offset,
                width,
                kind,
                signed,
            } => {
                let address =
                    global_address(registers, uniform, address, descriptor, offset, width)?;
                if let Some(second) = second_destination {
                    if width != 32
                        || !valid_load_destination(dst, 16)
                        || !valid_load_destination(second, 16)
                        || usize::from(dst).abs_diff(usize::from(second)) < 4
                    {
                        return Err(invalid("Invalid split global load destinations"));
                    }
                } else if !valid_load_destination(dst, width) {
                    return Err(invalid("Invalid global load destination registers"));
                }
                let start = usize::from(dst);
                let generic = kind == LoadKind::Generic;
                let local = inputs
                    .thread_local_memory
                    .offset(address)
                    .filter(|_| generic);
                if let Some(local) = local {
                    let range = inputs.thread_local_memory.range(local, 0, width)?;
                    self.local_memory.load(registers, dst, range, signed)?;
                } else if generic && (address >> 32) as u32 == SHARED_WINDOW_HIGH {
                    let range =
                        local_shared_range(address as u32, 0, 0, width, inputs.cluster_rank)?;
                    let bytes = shared
                        .get(range)
                        .ok_or_else(|| invalid("CTA shared read exceeds allocation"))?;
                    load_register_bytes(&mut registers[start..], bytes, signed);
                } else if width < size_of::<u32>() {
                    registers[start] = read_global_subword(
                        inputs.memory,
                        address,
                        width,
                        signed,
                        writes.read(address),
                    )?;
                } else {
                    let mut bytes = [0; MAX_GLOBAL_LOAD_BYTES];
                    // A naturally aligned multiword load must see one staged
                    // store version across all its words, including another
                    // CTA's status and payload written together.
                    read_staged_global_bytes(inputs.memory, writes, address, &mut bytes[..width])?;
                    if let Some(second) = second_destination {
                        load_register_bytes(&mut registers[start..], &bytes[..16], false);
                        let second = usize::from(second);
                        load_register_bytes(&mut registers[second..], &bytes[16..32], false);
                    } else {
                        load_register_bytes(&mut registers[start..], &bytes[..width], signed);
                    }
                }
            }
            Instruction::StoreGlobal {
                src,
                second_source,
                word_mask,
                address,
                descriptor,
                offset,
                width,
                generic,
                ..
            } => {
                let address =
                    global_address(registers, uniform, address, descriptor, offset, width)?;
                writes.record_launch_slot(address);
                let start = usize::from(src);
                let local = inputs
                    .thread_local_memory
                    .offset(address)
                    .filter(|_| generic);
                if let Some(local) = local {
                    let range = inputs.thread_local_memory.range(local, 0, width)?;
                    self.local_memory.store(registers, src, range)?;
                } else if generic && (address >> 32) as u32 == SHARED_WINDOW_HIGH {
                    let range =
                        local_shared_range(address as u32, 0, 0, width, inputs.cluster_rank)?;
                    let bytes = shared
                        .get_mut(range)
                        .ok_or_else(|| invalid("CTA shared write exceeds allocation"))?;
                    if src != ZERO_REGISTER && !valid_load_destination(src, width) {
                        return Err(invalid("Invalid shared store source registers"));
                    }
                    store_register_bytes(registers, src, bytes);
                } else if width < size_of::<u32>() {
                    writes.stage_subword(address, &registers[start].to_le_bytes()[..width])?;
                } else {
                    if second_source.is_some() && width != 32 {
                        return Err(invalid("Invalid global store source registers"));
                    }
                    // Staging slots hold at most four words; a 256-bit store
                    // spans two adjacent slots before publication.
                    let values = global_store_words(registers, src, width)?;
                    let (source, contiguous_upper) = values.split_at(values.len().min(4));
                    let upper = if let Some(second_source) = second_source {
                        let second_start = usize::from(second_source);
                        if second_start + 4 > registers.len() {
                            return Err(invalid("Invalid global store second source registers"));
                        }
                        &registers[second_start..second_start + 4]
                    } else {
                        contiguous_upper
                    };
                    // Each 128-bit source group packs its enabled words into
                    // the corresponding half of the masked 256-bit store.
                    for (index, chunk) in [source, upper]
                        .into_iter()
                        .filter(|part| !part.is_empty())
                        .enumerate()
                    {
                        let part = address
                            .checked_add((index * 16) as u64)
                            .ok_or_else(|| invalid("Global store address wraps"))?;
                        if word_mask == 0xff {
                            writes.stage(part, chunk)?;
                        } else {
                            let mut packed_source = chunk.iter();
                            for word in 0..chunk.len() {
                                if word_mask & (1 << (index * 4 + word)) != 0 {
                                    let value = packed_source.next().ok_or_else(|| {
                                        invalid("Masked global store source exhausted")
                                    })?;
                                    writes.stage(part + (word * 4) as u64, &[*value])?;
                                }
                            }
                        }
                    }
                }
            }
            Instruction::ReduceAdd64 {
                system,
                src,
                address,
                descriptor,
                offset,
            } => {
                let address = global_address(registers, uniform, address, descriptor, offset, 8)?;
                let value = pair(registers, src)?;
                if system {
                    inputs
                        .memory
                        .system_atomic(address, AtomicOperation::Add64(value))?;
                } else {
                    if let Some(qmd) = inputs.memory.add_global_u64(address, value)? {
                        writes.record_sked_qmd(qmd)?;
                    }
                }
            }
            Instruction::Atomic {
                system,
                dst,
                predicate,
                address,
                descriptor,
                offset,
                operands,
            } => {
                let operation = match operands {
                    AtomicOperands::Add32(value) => {
                        AtomicOperation::Add32(registers[usize::from(value)])
                    }
                    AtomicOperands::Increment32(limit) => {
                        AtomicOperation::Increment32(registers[usize::from(limit)])
                    }
                    AtomicOperands::Add64(value) => AtomicOperation::Add64(pair(registers, value)?),
                    AtomicOperands::AddFloat32(value) => {
                        AtomicOperation::AddFloat32(registers[usize::from(value)])
                    }
                    AtomicOperands::AddFloat64(value) => {
                        AtomicOperation::AddFloat64(pair(registers, value)?)
                    }
                    AtomicOperands::And32(value) => {
                        AtomicOperation::And32(registers[usize::from(value)])
                    }
                    AtomicOperands::And64(value) => AtomicOperation::And64(pair(registers, value)?),
                    AtomicOperands::Or32(value) => {
                        AtomicOperation::Or32(registers[usize::from(value)])
                    }
                    AtomicOperands::Or64(value) => AtomicOperation::Or64(pair(registers, value)?),
                    AtomicOperands::Xor32(value) => {
                        AtomicOperation::Xor32(registers[usize::from(value)])
                    }
                    AtomicOperands::Xor64(value) => AtomicOperation::Xor64(pair(registers, value)?),
                    AtomicOperands::Extremum {
                        src,
                        wide,
                        signed,
                        minimum,
                    } => {
                        if wide {
                            AtomicOperation::Extremum64 {
                                value: pair(registers, src)?,
                                signed,
                                minimum,
                            }
                        } else {
                            AtomicOperation::Extremum32 {
                                value: registers[usize::from(src)],
                                signed,
                                minimum,
                            }
                        }
                    }
                    AtomicOperands::CompareExchange32(compare, value) => {
                        AtomicOperation::CompareExchange32 {
                            compare: registers[usize::from(compare)],
                            value: registers[usize::from(value)],
                        }
                    }
                    AtomicOperands::CompareExchange64(compare, value) => {
                        AtomicOperation::CompareExchange64 {
                            compare: pair(registers, compare)?,
                            value: pair(registers, value)?,
                        }
                    }
                    AtomicOperands::Exchange32(value) => {
                        AtomicOperation::Exchange32(registers[usize::from(value)])
                    }
                    AtomicOperands::Exchange64(value) => {
                        AtomicOperation::Exchange64(pair(registers, value)?)
                    }
                    AtomicOperands::Exchange128 { compare, value } => {
                        // The result can alias either input. Snapshot both before the RMW.
                        let quad = |index: u8| {
                            if index != ZERO_REGISTER && (index >= 252 || !index.is_multiple_of(4))
                            {
                                return Err(invalid("Invalid atomic source register group"));
                            }
                            let mut bytes = [0; 16];
                            store_register_bytes(registers, index, &mut bytes);
                            Ok(u128::from_le_bytes(bytes))
                        };
                        AtomicOperation::Exchange128 {
                            compare: compare.map(quad).transpose()?,
                            value: quad(value)?,
                        }
                    }
                };
                let width = operation.width();
                if dst != ZERO_REGISTER
                    && (!valid_load_destination(dst, width) || (width == 16 && dst >= 252))
                {
                    return Err(invalid("Invalid atomic destination registers"));
                }
                let address =
                    global_address(registers, uniform, address, descriptor, offset, width)?;
                let previous = if (address >> 32) as u32 == SHARED_WINDOW_HIGH {
                    let range =
                        local_shared_range(address as u32, 0, 0, width, inputs.cluster_rank)?;
                    let bytes = shared
                        .get_mut(range)
                        .ok_or_else(|| invalid("CTA atomic exceeds shared allocation"))?;
                    operation.execute_shared(bytes)
                } else if system {
                    inputs.memory.system_atomic(address, operation)?
                } else {
                    inputs.memory.worker_atomic(address, operation)?
                };
                if dst != ZERO_REGISTER {
                    load_register_bytes(
                        &mut registers[usize::from(dst)..],
                        &previous.to_le_bytes()[..width],
                        false,
                    );
                }
                // The predicate reports execution of the atomic path, including CAS mismatch.
                predicates[predicate] = true;
            }
            Instruction::AtomicSharedIncrement {
                address,
                uniform_offset,
                offset,
            } => {
                let range = local_shared_range(
                    if address == ZERO_REGISTER {
                        0
                    } else {
                        registers[usize::from(address)]
                    },
                    uniform[usize::from(uniform_offset)],
                    offset,
                    4,
                    inputs.cluster_rank,
                )?;
                if !range.start.is_multiple_of(4) {
                    return Err(invalid("Unaligned shared atomic increment"));
                }
                let bytes = shared
                    .get_mut(range)
                    .ok_or_else(|| invalid("CTA atomic exceeds shared allocation"))?;
                AtomicOperation::Add32(1).execute_shared(bytes);
            }
            Instruction::AtomicSharedOperation {
                dst,
                address,
                uniform_address,
                offset,
                value,
                operation,
            } => {
                let width = match operation {
                    SharedAtomicOperation::Exchange { width, .. } => width,
                    _ => 4,
                };
                for register in [value, dst] {
                    if register != ZERO_REGISTER && !valid_load_destination(register, width) {
                        return Err(invalid("Invalid shared atomic register group"));
                    }
                }
                let range = local_shared_range(
                    if uniform_address {
                        uniform[usize::from(address)]
                    } else {
                        registers[usize::from(address)]
                    },
                    0,
                    offset,
                    width,
                    inputs.cluster_rank,
                )?;
                if !range.start.is_multiple_of(width) {
                    return Err(invalid("Unaligned shared atomic"));
                }
                let bytes = shared
                    .get_mut(range)
                    .ok_or_else(|| invalid("CTA atomic exceeds shared allocation"))?;
                let source = registers[usize::from(value)];
                let update = match operation {
                    // This worker exclusively owns CTA shared memory. Snapshot both
                    // inputs before writing a potentially aliased result group.
                    SharedAtomicOperation::Exchange {
                        compare, predicate, ..
                    } => {
                        let matched = if let Some(compare) = compare {
                            if compare != ZERO_REGISTER && !valid_load_destination(compare, width) {
                                return Err(invalid(
                                    "Invalid shared atomic compare register group",
                                ));
                            }
                            let mut expected = [0; 16];
                            store_register_bytes(registers, compare, &mut expected[..width]);
                            *bytes == expected[..width]
                        } else {
                            true
                        };
                        let mut replacement = [0; 16];
                        store_register_bytes(registers, value, &mut replacement[..width]);
                        if dst != ZERO_REGISTER {
                            load_register_bytes(&mut registers[usize::from(dst)..], bytes, false);
                        }
                        if matched {
                            bytes.copy_from_slice(&replacement[..width]);
                        }
                        if let Some(predicate) = predicate {
                            predicates[predicate] = matched;
                        }
                        None
                    }
                    SharedAtomicOperation::Extremum32 { signed, minimum } => {
                        Some(AtomicOperation::Extremum32 {
                            value: source,
                            signed,
                            minimum,
                        })
                    }
                    SharedAtomicOperation::Add32 => Some(AtomicOperation::Add32(source)),
                    SharedAtomicOperation::And32 => Some(AtomicOperation::And32(source)),
                    SharedAtomicOperation::Or32 => Some(AtomicOperation::Or32(source)),
                    SharedAtomicOperation::Xor32 => Some(AtomicOperation::Xor32(source)),
                };
                if let Some(update) = update {
                    let previous = update.execute_shared(bytes);
                    if dst != ZERO_REGISTER {
                        registers[usize::from(dst)] = previous as u32;
                    }
                }
            }
        }
        registers[usize::from(ZERO_REGISTER)] = 0;
        uniform[UNIFORM_ZERO_REGISTER] = 0;
        if inputs.memory.model.is_gh100() {
            uniform[HOPPER_URZ] = 0;
        }
        predicates[TRUE_PREDICATE] = true;
        uniform_predicates[TRUE_PREDICATE] = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    mod control_flow;
    mod integer_logic;
    mod shared_memory;
    mod system_atomics;
    mod thread_local_memory;

    use std::fs::File;
    use std::sync::Barrier;

    use rustix::fs::{fcntl_add_seals, memfd_create, MemfdFlags, SealFlags};

    use crate::gpu::bar2::allocate_framebuffer;

    use super::*;
    use crate::dma::DmaMappings;
    use crate::gpu::{bar2::Bar2, bar2::VirtualDirectory, Model};

    mod float_conversion;
    mod wide_integer;

    impl Grid {
        fn step(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
            let mut slice = WorkSlice::fixed(*budget);
            let result = self.service(memory, &mut slice);
            *budget = slice.remaining;
            result
        }
    }

    #[test]
    fn device_launch_pool_accepts_both_stock_driver_layouts() {
        for offset in [0x138, 0x140] {
            let mut constants = ConstantBanks::default();
            constants[1].resize(0x200, 0);
            let bank = &mut constants[1];
            bank[offset..offset + 8].copy_from_slice(&0x0002_0380_0000_u64.to_le_bytes());
            bank[offset + 0x18..offset + 0x1c].copy_from_slice(&2048u32.to_le_bytes());
            bank[offset + 0x1c..offset + 0x20].copy_from_slice(&2048u32.to_le_bytes());
            bank[offset + 0x80..offset + 0x88].copy_from_slice(&0x0002_0003_4000_u64.to_le_bytes());
            let pool = DeviceLaunchPool::from_constants(&constants).unwrap();
            assert_eq!(pool.base, 0x0002_0380_0000);
            assert_eq!(pool.slot(pool.base + 0x2800), Some(pool.base + 0x2800));
            assert_eq!(pool.slot(pool.end), None);
            assert_eq!(pool.queue, 0x0002_0003_4000);
        }
    }

    #[test]
    fn device_launch_slot_survives_early_store_publication() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();
        let mut constants = ConstantBanks::default();
        constants[1].resize(0x1c8, 0);
        constants[1][0x140..0x148].copy_from_slice(&0x3000u64.to_le_bytes());
        constants[1][0x158..0x15c].copy_from_slice(&2u32.to_le_bytes());
        constants[1][0x15c..0x160].copy_from_slice(&0x800u32.to_le_bytes());
        constants[1][0x1c0..0x1c8].copy_from_slice(&0x5000u64.to_le_bytes());
        let mut grid = Grid::new(0, constants, [1; 3], [1; 3], 0, [1; 3]).unwrap();

        grid.writes.record_launch_slot(0x3804);
        grid.writes.record_launch_slot(0x3ff0);
        grid.writes.record_launch_slot(0x4000);
        grid.writes.stage(0x3804, &[0x50]).unwrap();
        let mut budget = 32;
        assert!(grid.validate_writes(&memory, &mut budget).unwrap());
        assert!(grid.publish(&memory, &mut budget).unwrap());
        assert_eq!(grid.take_launch_slots(), vec![(0x5000, 0x3800)]);
        assert!(grid.take_launch_slots().is_empty());
        grid.writes.record_launch_slot(0x3804);
        assert!(grid.writes.record_sked_qmd(0x3804).is_err());
        grid.writes.record_sked_qmd(0x3800).unwrap();
        assert!(grid.has_sked_qmd());
        // A queued launch must survive the transition to parallel workers.
        // Drain in submission order and notify every worker on the next launch.
        let mut worker = grid.writes.share();
        let mut peer = grid.writes.share();
        assert!(peer.has_sked_qmd());
        worker.record_sked_qmd(0x3000).unwrap();
        assert_eq!(grid.take_sked_qmds(), vec![0x3800, 0x3000]);
        assert!(!worker.has_sked_qmd());
        assert!(worker.record_sked_qmd(0x3804).is_err());
        assert!(!grid.has_sked_qmd());
        peer.record_sked_qmd(0x3800).unwrap();
        assert!(worker.has_sked_qmd());
        assert_eq!(grid.take_sked_qmds(), vec![0x3800]);
        assert!(!peer.has_sked_qmd());
        assert!(grid.take_launch_slots().is_empty());

        // Both ends of the pool remain visible after sharing. Workers
        // deduplicate interior stores, including stores in the last slot.
        worker.record_launch_slot(0x2fff);
        peer.record_launch_slot(0x3000);
        worker.record_launch_slot(0x37ff);
        worker.record_launch_slot(0x3fff);
        peer.record_launch_slot(0x4000);
        assert_eq!(
            grid.take_launch_slots(),
            vec![(0x5000, 0x3000), (0x5000, 0x3800)]
        );
    }

    impl Lane {
        fn execute_for_test(
            &mut self,
            decoded: &Decoded,
            memory: &Memory,
            writes: &mut StagedWrites,
        ) -> io::Result<()> {
            let inputs = DispatchInputs {
                instruction: &decoded.instruction,
                constants: &Default::default(),
                memory,
                block_coordinates: [0; 3],
                block_dimensions: [1; 3],
                thread_local_memory: ThreadLocalLayout::default(),
                texture_headers: TexturePool::default(),
                texture_header_version: 0,
                cluster_rank: 0,
                cluster_ctas: 1,
                exited_lanes: 0,
            };
            self.execute(&inputs, 0, writes, &mut [])
        }
    }

    #[test]
    fn launch_dimensions_reject_empty_and_over_budget_work() {
        for (grid, block) in [
            ([1, 0, 2], [1; 3]),
            ([1; 3], [1, 2, 0]),
            ([1; 3], [32, 16, 3]),
            ([u32::MAX, 2, 1], [1; 3]),
            ([1 << 30, 1, 1], [128, 1, 1]),
        ] {
            assert!(Grid::new(0, Default::default(), grid, block, 0, [1; 3]).is_err());
        }
        assert!(Grid::new(0, Default::default(), [2, 2, 2], [16, 8, 8], 0, [1; 3]).is_ok());
        for blocks in [12_504, 703_808] {
            assert!(Grid::new(
                0,
                Default::default(),
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                [1; 3]
            )
            .is_ok());
        }
    }

    #[test]
    fn thread_limits_allow_finite_work_and_still_stop_across_slices() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let program = 0x3000;
        // BRA back to the same instruction.
        memory
            .write(program, &0xffff_fffc_00fc_7947u64.to_le_bytes())
            .unwrap();
        memory
            .write(program + 8, &0x0383_ffffu64.to_le_bytes())
            .unwrap();
        for (blocks, threads, clusters) in [
            (1, 1, 1),
            (1, 128, 1),
            (2, 1, 1),
            (1, 1, 2),
            (400, 128, 1),
            (8, 256, 1),
            (4, 256, 2),
        ] {
            let mut grid = Grid::new(
                program,
                Default::default(),
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                [clusters, 1, 1],
            )
            .unwrap();
            if blocks * clusters == 1 {
                if threads > 1 {
                    // The half_t checker in #841 can take all 56 slots
                    // from 0x4d0 through 0x840 for each key. Leave room
                    // for setup and the loop over eight segments per lane.
                    for lane in &grid.ctas[0].lanes {
                        assert!(lane.remaining > 8 * 32_768 * 56);
                        assert!(lane.remaining < MAX_SERIAL_INSTRUCTIONS);
                    }
                }
                // Exercise the actual runaway check across service slices.
                grid.ctas[0].lanes[0].remaining = 2;
                for _ in 0..2 {
                    let mut slice = threads as usize;
                    assert!(!grid.step(&memory, &mut slice).unwrap());
                    assert_eq!(slice, 0);
                }
                assert_eq!(
                    grid.step(&memory, &mut 1).unwrap_err().to_string(),
                    "shader exceeds the per-thread execution budget"
                );
            } else if threads == 1 {
                // A polling thread in a multi-CTA launch keeps its original limit.
                assert!(grid
                    .ctas
                    .iter()
                    .all(|cta| cta.lanes[0].remaining == 1 << 21));
            } else {
                // The 400 x 128 deterministic reduction (#832) takes 8,389
                // iterations at 396 or more instructions each, plus its epilogue.
                let lane = &grid.ctas[0].lanes[0];
                assert!(lane.remaining > 8389 * 396);
                assert!(lane.remaining <= 1 << 22);
            }
        }

        // The SM120 half_t filler processes two segments per lane in
        // the first of two CTAs (#841). Reusing the CTA must not carry
        // over an exhausted allowance or revert to a smaller one.
        let mut pair = Grid::new(
            program,
            Default::default(),
            [2, 1, 1],
            [256, 1, 1],
            0,
            [1; 3],
        )
        .unwrap();
        pair.entry_instructions[0] = Some(CachedInstruction::Decoded(
            Instruction::decode(0x794d, 0x0380_0000).unwrap(), // EXIT
        ));
        for block in 0..2 {
            assert_eq!(pair.block, block);
            for lane in &mut pair.ctas[0].lanes {
                assert!(lane.remaining >= 2_818_152);
                assert!(lane.remaining <= MAX_SINGLE_CTA_INSTRUCTIONS_PER_THREAD / 2);
                lane.remaining = 1;
            }
            assert_eq!(pair.step(&memory, &mut 256).unwrap(), block == 1);
        }

        // Retrying a sleeping lane before its deadline consumes no work.
        let mut grid = Grid::new(program, Default::default(), [1; 3], [1; 3], 0, [1; 3]).unwrap();
        grid.ctas[0].sleep_lane(0, 1, u64::MAX / 2, 1);
        let mut slice = 2;
        assert_eq!(
            grid.step(&memory, &mut slice).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(slice, 2);
        assert_eq!(grid.ctas[0].lanes[0].remaining, MAX_SERIAL_INSTRUCTIONS);
        assert_eq!(grid.remaining, GRID_INSTRUCTION_WINDOW);

        // A warm run of register instructions must stop exactly at either
        // slice or lane exhaustion, even when the middle guard is false.
        let mut grid = Grid::new(program, Default::default(), [1; 3], [1; 3], 0, [1; 3]).unwrap();
        for (slot, low) in grid.entry_instructions.iter_mut().zip([
            0x0000_0001_0008_7802, // MOV R8, 1
            0x0000_0002_0008_0802, // @P0 MOV R8, 2
            0x0000_0003_0008_7802, // MOV R8, 3
            0x0000_0004_0008_7802, // MOV R8, 4
        ]) {
            *slot = Some(CachedInstruction::Decoded(
                Instruction::decode(low, 0x0f00).unwrap(),
            ));
        }
        grid.ctas[0].lanes[0].remaining = 3;
        let mut slice = 2;
        assert!(!grid.step(&memory, &mut slice).unwrap());
        assert_eq!(slice, 0);
        assert_eq!(grid.ctas[0].lanes[0].registers[8], 1);
        assert_eq!(grid.ctas[0].lanes[0].remaining, 1);
        assert_eq!(grid.remaining, GRID_INSTRUCTION_WINDOW - 2);
        assert_eq!(
            grid.step(&memory, &mut 2).unwrap_err().to_string(),
            "shader exceeds the per-thread execution budget"
        );
        assert_eq!(grid.ctas[0].lanes[0].registers[8], 3);
        assert_eq!(grid.remaining, GRID_INSTRUCTION_WINDOW - 3);
    }

    #[test]
    fn grid_work_requires_completed_clusters_for_each_extension() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let program = 0x3000;
        // EXIT retires exactly one lane. Use two one-lane CTAs per cluster.
        memory.write(program, &0x794du64.to_le_bytes()).unwrap();
        memory
            .write(program + 8, &0x0380_0000u64.to_le_bytes())
            .unwrap();
        let mut grid =
            Grid::new(program, Default::default(), [8, 1, 1], [1; 3], 0, [2, 1, 1]).unwrap();
        // Start close to the boundary instead of executing billions of slots.
        grid.remaining = 4;
        assert!(!grid.step(&memory, &mut 4).unwrap());
        for quarter in 1..=3 {
            assert_eq!(grid.block, quarter * 4);
            assert_eq!(grid.remaining, 0);
            assert!(!grid.step(&memory, &mut 1).unwrap());
            assert_eq!(grid.remaining, GRID_INSTRUCTION_WINDOW - 1);
            if quarter < 3 {
                grid.remaining = 3;
                assert!(!grid.step(&memory, &mut 3).unwrap());
            }
        }
        // The last quarter cannot earn the same extension again.
        grid.remaining = 0;
        assert_eq!(
            grid.step(&memory, &mut 1).unwrap_err().to_string(),
            "shader exceeds the per-grid execution budget"
        );
    }

    #[test]
    fn concurrent_wide_load_observes_one_staged_store_version() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x10_000;
        for width in [8, 16] {
            let words = width / size_of::<u32>();
            let mut writes = StagedWrites::default();
            writes.stage(address, &[0; 4][..words]).unwrap();
            let mut writer = writes.share();
            let mut reader = writes.share();
            let start = Barrier::new(2);
            let load = Decoded {
                instruction: Instruction::LoadGlobal {
                    dst: 4,
                    second_destination: None,
                    address: 2,
                    descriptor: 0,
                    offset: 0,
                    width,
                    kind: LoadKind::Global,
                    signed: false,
                },
                predicate: TRUE_PREDICATE,
                inverted: false,
                uniform_predicate: false,
            };
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    start.wait();
                    for version in 0..100_000u32 {
                        writer.stage(address, &[version & 1; 4][..words]).unwrap();
                    }
                });
                let mut lane = Lane::default();
                set_pair(&mut lane.registers, 2, address).unwrap();
                start.wait();
                for _ in 0..100_000 {
                    lane.execute_for_test(&load, &memory, &mut reader).unwrap();
                    assert!(lane.registers[4..4 + words]
                        .iter()
                        .all(|&word| word == lane.registers[4]));
                }
            });
        }
    }

    #[test]
    fn parallel_clusters_publish_each_cta_store_once() {
        // The SM120 count reduction has 120 CTAs. Increasing the pool
        // from four to eight threads must not serialize that launch.
        for (threads, blocks, expected_workers) in [(2, 128, 2), (4, 120, 4), (8, 120, 7)] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let model = Model::H100_SXM;
                let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
                let bar = Bar2::new(framebuffer, model);
                bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
                    .unwrap();
                let dma = DmaMappings::default();
                let memory =
                    Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model)
                        .unwrap();
                let program = 0x3000;
                for (pc, (low, high)) in [
                    (0x0000_0000_0000_7919u64, 0x2500u64), // S2R R0, SR_CTAID.X
                    (0x0100_0000_ff04_7b82, 0x0a00),       // LDC.64 R4, c[4][0]
                    (0x0000_0004_0002_7825, 0x078e_0004),  // IMAD.WIDE.U32 R2, R0, 4, R4
                    (0x00ff_04ff_0000_7f66, 0x081e_01ff),  // Fetch the CTA's word via UR4.
                    (0x0000_0000_0200_7986, 0x0c10_193f),  // STG.E [R2], R0
                    (0x0000_0000_0000_7992, 0x000f_ec00_0000_2000), // MEMBAR.SC.GPU
                    (0x794d, 0x0380_0000),                 // EXIT
                ]
                .into_iter()
                .enumerate()
                {
                    let address = program + pc as u64 * INSTRUCTION_BYTES;
                    memory.write(address, &low.to_le_bytes()).unwrap();
                    memory.write(address + 8, &high.to_le_bytes()).unwrap();
                }
                let output = 0x10_000u64;
                let pool = TexturePool {
                    address: 0x4000,
                    maximum_index: 0,
                };
                let data = 0x5000u64;
                memory.write(pool.address, &data.to_le_bytes()).unwrap();
                memory
                    .write(pool.address + 8, &(blocks - 1u32).to_le_bytes())
                    .unwrap();
                // 1D raw R32 unsigned texture with a distinct value for each CTA.
                memory
                    .write(pool.address + 12, &0x500f_6002u32.to_le_bytes())
                    .unwrap();
                for index in 0..blocks {
                    memory
                        .write(data + 4 * u64::from(index), &(index + 1).to_le_bytes())
                        .unwrap();
                }
                let mut actual = vec![0xff; blocks as usize * 4];
                memory.write(output, &actual).unwrap();
                let mut constants = ConstantBanks::default();
                constants[4] = output.to_le_bytes().to_vec();
                let mut grid = Grid::new(program, constants, [blocks, 1, 1], [1; 3], 0, [1; 3])
                    .unwrap()
                    .with_texture_headers(pool, 1);
                // Small slices force the CTA stores and fences to resume across
                // service calls, as they do in the real GPU worker.
                for _ in 0..1024 {
                    if grid.step(&memory, &mut 8).unwrap() {
                        break;
                    }
                }
                assert_eq!(grid.block, grid.blocks);
                assert_eq!(
                    grid.parallel_workers.as_ref().unwrap().len(),
                    expected_workers
                );
                assert!(grid.validate_writes(&memory, &mut 8192).unwrap());
                assert!(grid.publish(&memory, &mut 8192).unwrap());
                memory.read(output, &mut actual).unwrap();
                for (index, bytes) in actual.chunks_exact(4).enumerate() {
                    assert_eq!(
                        u32::from_le_bytes(bytes.try_into().unwrap()),
                        index as u32 + 1
                    );
                }

                // A later CTA crosses the only mapped virtual page. No earlier
                // CTA's staged store may leak when whole-grid validation fails.
                let last = program + 5 * INSTRUCTION_BYTES;
                memory.write(last, &0x794du64.to_le_bytes()).unwrap();
                memory
                    .write(last + 8, &0x0380_0000u64.to_le_bytes())
                    .unwrap();
                let near_end = 0x1f_ff00u64;
                memory.write(near_end, &[0xff; 256]).unwrap();
                let mut constants = ConstantBanks::default();
                constants[4] = near_end.to_le_bytes().to_vec();
                let mut invalid = Grid::new(program, constants, [blocks, 1, 1], [1; 3], 0, [1; 3])
                    .unwrap()
                    .with_texture_headers(pool, 1);
                for _ in 0..1024 {
                    if invalid.step(&memory, &mut 8).unwrap() {
                        break;
                    }
                }
                assert_eq!(invalid.block, invalid.blocks);
                assert!(invalid.validate_writes(&memory, &mut 8192).is_err());
                let mut untouched = [0; 256];
                memory.read(near_end, &mut untouched).unwrap();
                assert_eq!(untouched, [0xff; 256]);
            });
        }
    }

    #[test]
    fn concurrent_gpu_scope_atomics_each_observe_a_distinct_previous_value() {
        let model = Model::H100_SXM;
        let framebuffer = File::from(
            memfd_create(
                "gpu-parallel-atomic",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        );
        framebuffer.set_len(model.framebuffer_bytes()).unwrap();
        fcntl_add_seals(&framebuffer, SealFlags::SHRINK).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x10_000;
        memory.write(address, &0u32.to_le_bytes()).unwrap();
        let mut previous = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|worker_index| {
                    scope.spawn(move || {
                        (0..64)
                            .map(|_| {
                                if worker_index % 2 == 0 {
                                    memory.worker_atomic(address, AtomicOperation::Add32(1))
                                } else {
                                    memory.system_atomic(address, AtomicOperation::Add32(1))
                                }
                                .unwrap()
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        previous.sort_unstable();
        assert_eq!(previous, (0..512).collect::<Vec<_>>());
        let mut actual = [0; 4];
        memory.read(address, &mut actual).unwrap();
        assert_eq!(u32::from_le_bytes(actual), 512);
    }

    #[test]
    fn lone_channel_batches_parallel_work_but_yields_to_requests_and_peers() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let model = Model::RTX_5090;
            let bar = Bar2::new(
                allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
                model,
            );
            bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
                .unwrap();
            let dma = DmaMappings::default();
            let memory =
                Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
            let program = 0x3000;
            // Keep all workers active with a branch to the same instruction.
            memory
                .write(program, &0xffff_fffc_00fc_7947u64.to_le_bytes())
                .unwrap();
            memory
                .write(program + 8, &0x0383_ffffu64.to_le_bytes())
                .unwrap();
            let mut grid = Grid::new(
                program,
                Default::default(),
                [120, 1, 1],
                [32, 1, 1],
                0,
                [1; 3],
            )
            .unwrap();
            let pending = AtomicBool::new(false);
            let mut shared = WorkSlice::for_channel(&pending, true);
            let normal = shared.remaining;
            assert!(!grid.service(&memory, &mut shared).unwrap());
            assert_eq!(shared.remaining, 0);
            assert_eq!(GRID_INSTRUCTION_WINDOW - grid.remaining, normal);
            pending.store(true, Ordering::Release);
            let before = grid.remaining;
            let mut blocked = WorkSlice::for_channel(&pending, false);
            assert!(!grid.service(&memory, &mut blocked).unwrap());
            assert_eq!(grid.remaining, before);
            assert_eq!(blocked.remaining, normal);
            pending.store(false, Ordering::Release);
            // One warp takes a shorter path. Its YIELD lands on the last slot
            // of a claim. Other workers can use the rest of the batch, but
            // this warp must not execute the following branch until resumed.
            for i in 1..=16 {
                let op = if i == 16 { 0x7946u64 } else { 0x782d };
                memory
                    .write(program + i * INSTRUCTION_BYTES, &op.to_le_bytes())
                    .unwrap();
            }
            let mut branch = [0; 16];
            memory.read(program, &mut branch).unwrap();
            memory
                .write(program + 17 * INSTRUCTION_BYTES, &branch)
                .unwrap();
            let worker = &mut grid.parallel_workers.as_mut().unwrap()[0];
            for lane in &mut worker.ctas[0].lanes {
                lane.pc += 1;
            }
            let start = worker.remaining;
            let mut solo = WorkSlice::for_channel(&pending, false);
            assert!(!grid.service(&memory, &mut solo).unwrap());
            assert_eq!(solo.remaining, 0);
            assert_eq!(before - grid.remaining, 4 * normal);
            let worker = &grid.parallel_workers.as_ref().unwrap()[0];
            assert_eq!(start - worker.remaining, 16 * WARP_THREADS);

            // The same allowance stays shared by all lanes of a serial grid.
            let mut serial =
                Grid::new(program, Default::default(), [1; 3], [32, 1, 1], 0, [1; 3]).unwrap();
            let mut single = WorkSlice::for_channel(&pending, false);
            assert!(!serial.service(&memory, &mut single).unwrap());
            assert_eq!(GRID_INSTRUCTION_WINDOW - serial.remaining, normal);

            // A partial final claim must charge exactly the slots the lanes
            // execute, even when workers take different numbers of claims.
            let remaining_slots = |grid: &Grid| {
                grid.parallel_workers
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flat_map(|worker| &worker.ctas[0].lanes)
                    .map(|lane| lane.remaining)
                    .sum::<usize>()
            };
            let before = remaining_slots(&grid);
            grid.remaining = normal + 3;
            let mut last = WorkSlice::for_channel(&pending, false);
            assert!(!grid.service(&memory, &mut last).unwrap());
            assert_eq!(last.remaining, 0);
            assert_eq!(before - remaining_slots(&grid), normal + 3);
            assert_eq!(grid.remaining, 0);
            assert_eq!(
                grid.service(&memory, &mut WorkSlice::for_channel(&pending, false))
                    .unwrap_err()
                    .to_string(),
                "shader exceeds the per-grid execution budget"
            );
        });
    }

    #[test]
    fn parallel_ctas_execute_global_atomic_add_without_lost_updates() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let model = Model::H100_SXM;
            let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
            let bar = Bar2::new(framebuffer, model);
            bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
                .unwrap();
            let dma = DmaMappings::default();
            let memory =
                Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
            let target = 0x10_000u64;
            memory.write(target, &0u32.to_le_bytes()).unwrap();
            let program = 0x3000;
            for (pc, (low, high)) in [
                (0x0001_0000_0002_7802u64, 0x0f00u64), // MOV R2, 0x10000
                (0x0000_0001_0004_7802, 0x0f00),       // MOV R4, 1
                (0x8000_0004_0201_798a, 0x0002_a800_0810_f13f), // ATOMG.ADD R1, [R2], R4
                (0x794d, 0x0380_0000),                 // EXIT
            ]
            .into_iter()
            .enumerate()
            {
                let address = program + pc as u64 * INSTRUCTION_BYTES;
                memory.write(address, &low.to_le_bytes()).unwrap();
                memory.write(address + 8, &high.to_le_bytes()).unwrap();
            }
            let mut grid =
                Grid::new(program, Default::default(), [128, 1, 1], [1; 3], 0, [1; 3]).unwrap();
            for _ in 0..64 {
                if grid.step(&memory, &mut 64).unwrap() {
                    break;
                }
            }
            assert_eq!(grid.block, grid.blocks);
            assert!(grid.parallel_workers.is_some());
            let mut actual = [0; 4];
            memory.read(target, &mut actual).unwrap();
            assert_eq!(u32::from_le_bytes(actual), 128);

            // Each worker completes 16 CTAs in this slice. Together they
            // retire a quarter of the grid and earn one shared extension.
            let mut progressing =
                Grid::new(program, Default::default(), [128, 1, 1], [1; 3], 0, [1; 3]).unwrap();
            progressing.remaining = 128;
            assert!(!progressing.step(&memory, &mut 128).unwrap());
            assert_eq!(progressing.remaining, 0);
            assert!(!progressing.step(&memory, &mut 2).unwrap());
            assert_eq!(progressing.remaining, GRID_INSTRUCTION_WINDOW - 2);
            progressing.remaining = 0;
            assert_eq!(
                progressing.step(&memory, &mut 1).unwrap_err().to_string(),
                "shader exceeds the per-grid execution budget"
            );

            let mut limited =
                Grid::new(program, Default::default(), [128, 1, 1], [1; 3], 0, [1; 3]).unwrap();
            // Both workers claim their 16th CTA but cannot finish it.
            // Counting assignments here would incorrectly grant more work.
            limited.remaining = 126;
            let mut budget = 128;
            assert!(!limited.step(&memory, &mut budget).unwrap());
            assert_eq!(budget, 2);
            assert_eq!(limited.remaining, 0);
            assert_eq!(
                limited.step(&memory, &mut 64).unwrap_err().to_string(),
                "shader exceeds the per-grid execution budget"
            );
        });
    }

    #[test]
    fn register_issue_resumes_at_a_fault_in_the_second_warp() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [96, 1, 1], 0, [1; 3]).unwrap();
        grid.ctas[0].reset(0);
        grid.entry_instructions[0] = Some(CachedInstruction::Decoded(
            Instruction::decode(0x0001_7919, 0x2100).unwrap(), // S2R R1, SR_TID.X
        ));
        let fault = WARP_THREADS + 17;
        grid.ctas[0].lanes[fault].remaining = 0;
        let before = grid.remaining;
        let mut budget = 96;
        assert_eq!(
            grid.step(&memory, &mut budget).unwrap_err().to_string(),
            "shader exceeds the per-thread execution budget"
        );
        assert_eq!(budget, 96 - fault);
        assert_eq!(before - grid.remaining, fault);
        for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
            assert_eq!(lane.pc, usize::from(thread < fault));
        }
        grid.ctas[0].lanes[fault].remaining = 1;
        assert!(!grid.step(&memory, &mut budget).unwrap());
        assert_eq!(budget, 0);
        assert_eq!(before - grid.remaining, 96);
        for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
            assert_eq!(lane.pc, 1);
            assert_eq!(lane.registers[1], thread as u32);
        }
    }

    #[test]
    fn reads_scalar_and_uniform_coordinates_across_warps_and_ctas() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let program = 0x3000;
        // Released CCCL PSTL: S2R R45, SR_GEMASK.
        let gemask = (0x0000_0000_002d_7919, 0x000e_2200_0000_3c00);
        let instructions = [
            (0x0000_7919u64, 0x2100u64), // S2R R0, SR_TID.X
            (0x0001_7919, 0x2200),       // S2R R1, SR_TID.Y
            (0x0002_7919, 0x2300),       // S2R R2, SR_TID.Z
            (0x0003_7919, 0x2500),       // S2R R3, SR_CTAID.X
            (0x0004_7919, 0x2600),       // S2R R4, SR_CTAID.Y
            (0x0005_7919, 0x2700),       // S2R R5, SR_CTAID.Z
            (0x0000_79c3, 0x2500),       // S2UR UR0, SR_CTAID.X
            (0x0001_79c3, 0x2600),       // S2UR UR1, SR_CTAID.Y
            (0x0002_79c3, 0x2700),       // S2UR UR2, SR_CTAID.Z
            (0x0006_7919, 0),            // S2R R6, SR_LANEID
            gemask,
            (0x794d, 0x0380_0000), // EXIT
        ];
        for (pc, (low, high)) in instructions.into_iter().enumerate() {
            let address = program + pc as u64 * INSTRUCTION_BYTES;
            memory.write(address, &low.to_le_bytes()).unwrap();
            memory.write(address + 8, &high.to_le_bytes()).unwrap();
        }
        let mut grid =
            Grid::new(program, Default::default(), [2, 3, 2], [3, 4, 3], 0, [1; 3]).unwrap();
        let threads = 36;
        for z in 0..2 {
            for y in 0..3 {
                for x in 0..2 {
                    let mut budget = (instructions.len() - 1) * threads;
                    assert!(!grid.step(&memory, &mut budget).unwrap());
                    for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                        let thread = thread as u32;
                        assert_eq!(
                            &lane.registers[..3],
                            &[thread % 3, thread / 3 % 4, thread / 12]
                        );
                        assert_eq!(&lane.registers[3..6], &[x, y, z]);
                        assert_eq!(&lane.uniform[..3], &[x, y, z]);
                        assert_eq!(lane.registers[6], thread % 32);
                        assert_eq!(lane.registers[45], u32::MAX << (thread % 32));
                    }
                    let mut budget = threads;
                    assert_eq!(
                        grid.step(&memory, &mut budget).unwrap(),
                        [x, y, z] == [1, 2, 1]
                    );
                }
            }
        }
    }

    #[test]
    fn released_uniform_compares_write_uniform_predicates() {
        let model = Model::Gb100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        // NCCL Tests uses unsigned and signed register NE, immediate NE, and signed immediate GE.
        let cases = [
            (0x0000_00ff_0500_728c, 0x001f_d200_0bf0_5070, u32::MAX, true),
            (0x0000_00ff_0500_728c, 0x001f_d200_0bf0_5070, 0, false),
            (0x0000_00ff_0400_728c, 0x000f_d200_0bf0_5270, u32::MAX, true),
            (0x0000_0001_0400_788c, 0x000f_e200_0bf0_5270, 1, false),
            (
                0x0000_0002_0500_788c,
                0x002f_c400_0bf0_6270,
                u32::MAX,
                false,
            ),
            (0x0000_0002_0500_788c, 0x002f_c400_0bf0_6270, 2, true),
        ];
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        for (low, high, word, expected) in cases {
            let instruction = Instruction::decode(low, high).unwrap();
            lane.uniform[4] = word;
            lane.uniform[5] = word;
            lane.predicates[0] = !expected;
            lane.uniform_predicates[0] = !expected;
            lane.execute_for_test(&instruction, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
            assert_eq!(lane.predicates[0], !expected);
        }

        // UISETP.LT.OR UP0, UPT, UR7, 0x2, UP0 from released CUB top-k.
        let compare = Instruction::decode(0x0000_0002_0700_788c, 0x000f_c800_0870_1670).unwrap();
        for (word, input, expected) in [(1, false, true), (3, false, false), (3, true, true)] {
            lane.uniform[7] = word;
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        // UISETP.GT.U32.OR UP0, UPT, UR26, 0x1f, !UP0.
        let compare = Instruction::decode(0x0000_001f_1a00_788c, 0x008f_e400_0c70_4470).unwrap();
        for (word, input, expected) in [(32, true, true), (31, true, false), (31, false, true)] {
            lane.uniform[26] = word;
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        // CCCL's device-side is_partitioned uses a signed 64-bit comparison
        // with a negative immediate and the inverted incoming predicate.
        // UISETP.GT.S64.OR UP0, UPT, UR4, -0x8, !UP0.
        let compare = Instruction::decode(0xffff_fff8_0400_788c, 0x000f_d200_0c71_4670).unwrap();
        for (word, input, expected) in [
            (-9i64, true, false),
            (-8, true, false),
            (-7, true, true),
            (-9, false, true),
        ] {
            lane.uniform[4] = word as u32;
            lane.uniform[5] = (word >> 32) as u32;
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        // The released top-k custom-key path uses two uniform operands.
        let compare = Instruction::decode(0x0000_0005_0400_728c, 0x001f_cc00_0c70_4470).unwrap();
        for (left, right, input, expected) in
            [(5, 4, true, true), (3, 4, true, false), (3, 4, false, true)]
        {
            lane.uniform[4] = left;
            lane.uniform[5] = right;
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        // The same comparison can write UP1 while reading !UP0.
        let compare = Instruction::decode(0x0000_001f_1500_788c, 0x00af_d600_0c72_4470).unwrap();
        lane.uniform[21] = 31;
        lane.uniform_predicates[0] = true;
        lane.execute_for_test(&compare, &memory, &mut writes)
            .unwrap();
        assert!(!lane.uniform_predicates[1]);

        // UISETP.EQ.AND UP1, UPT, UR28, 0x4, UPT.
        let compare = Instruction::decode(0x0000_0004_1c00_788c, 0x000f_e200_0bf2_2270).unwrap();
        for (word, expected) in [(4, true), (5, false)] {
            lane.uniform[28] = word;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[1], expected);
        }

        // The released CDP path compares a signed uniform value with URZ.
        // UISETP.LT.AND UP1, UPT, UR5, URZ, UPT.
        let compare = Instruction::decode(0x0000_00ff_0500_728c, 0x000f_e200_0bf2_1270).unwrap();
        for (word, expected) in [(u32::MAX, true), (0, false), (1, false)] {
            lane.uniform[5] = word;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[1], expected);
        }

        // UISETP.NE.U64.OR UP0, UPT, UR10, UR16, UP0.
        let compare = Instruction::decode(0x0000_0010_0a00_728c, 0x000f_e200_0871_5470).unwrap();
        for (left_high, right_high, input, expected) in [
            (1, 1, false, false),
            (1, 2, false, true),
            (1, 1, true, true),
        ] {
            lane.uniform[10] = 0;
            lane.uniform[11] = left_high;
            lane.uniform[16] = 0;
            lane.uniform[17] = right_high;
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&compare, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        // USEL UR16, UR4, 0xffffffff, !UP0 and UP1 selection forms.
        for (low, high, predicate) in [
            (0xffff_ffff_0410_7887, 0x000f_e200_0c00_0000, 0),
            (0xffff_ffff_0411_7887, 0x005f_d800_0c80_0000, 1),
        ] {
            let select = Instruction::decode(low, high).unwrap();
            lane.uniform[4] = 7;
            lane.uniform_predicates[predicate] = false;
            lane.execute_for_test(&select, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform[(low >> 16) as u8 as usize], 7);
            lane.uniform_predicates[predicate] = true;
            lane.execute_for_test(&select, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform[(low >> 16) as u8 as usize], u32::MAX);
        }

        // The released CUB histogram uses UISETP.LT.OR on two uniform registers.
        let less_or_incoming =
            Instruction::decode(0x0000_0010_0400_728c, 0x000f_c400_0870_1670).unwrap();
        for (left, right, incoming, expected) in [
            (3, 5, false, true),
            (8, 5, false, false),
            (8, 5, true, true),
        ] {
            lane.uniform[4] = left;
            lane.uniform[16] = right;
            lane.uniform_predicates[0] = incoming;
            lane.predicates[0] = !incoming;
            lane.execute_for_test(&less_or_incoming, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
            assert_eq!(lane.predicates[0], !incoming);
        }
    }

    #[test]
    fn released_cccl_uniform_shift_forms() {
        let model = Model::Gb100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();

        // USHF.R.S64 UR4, UR10, 0x2, UR11 from the released CDP test.
        // The low result is identical for signed and unsigned 64-bit shifts.
        let shift = Instruction::decode(0x0000_0002_0a04_7899, 0x000f_e200_0800_100b).unwrap();
        for (low, high, expected) in [
            (0x8000_0000, u32::MAX, 0xe000_0000),
            (u32::MAX, 0, 0x3fff_ffff),
        ] {
            lane.uniform[10] = low;
            lane.uniform[11] = high;
            lane.execute_for_test(&shift, &memory, &mut writes).unwrap();
            assert_eq!(lane.uniform[4], expected);
        }

        // Annotated-pointer memcpy shifts a uniform word right with URZ high.
        let shift = Instruction::decode(0x0000_0004_0404_7899, 0x000f_e200_0800_16ff).unwrap();
        lane.uniform[4] = 0x1234_5678;
        lane.execute_for_test(&shift, &memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[4], 0x0123_4567);
    }

    #[test]
    fn nccl_setup_uses_the_blackwell_uniform_zero_encoding() {
        let model = Model::Gb100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();

        // UIADD3 with URZ as its first and third operands clears the carry.
        let low = Instruction::decode(0x0000_0004_ff0a_7290, 0x001f_e400_0ff1_e0ff).unwrap();
        lane.uniform[4] = u32::MAX;
        lane.uniform_predicates[0] = true;
        lane.execute_for_test(&low, &memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[10], u32::MAX);
        assert!(!lane.uniform_predicates[0]);

        // UIADD3.X uses a one-word immediate as well as the uniform carry.
        let high = Instruction::decode(0x0000_0001_0505_7890, 0x000f_e400_087f_e4ff).unwrap();
        lane.uniform[5] = u32::MAX - 1;
        lane.uniform_predicates[0] = true;
        lane.execute_for_test(&high, &memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[5], 0);

        // USHF.R.S32.HI sign-extends UR11 with URZ in the other input slot.
        let shift = Instruction::decode(0x0000_001f_ff09_7899, 0x002f_c800_0801_140b).unwrap();
        lane.uniform[11] = i32::MIN as u32;
        lane.execute_for_test(&shift, &memory, &mut writes).unwrap();
        assert_eq!(lane.uniform[9], u32::MAX);

        // CCCL mdspan divides CTAID by two with USHF.R.U32.HI UR36, URZ, UR36, UR37.
        // UR36 is the shift count and UR37 is the CTAID value.
        let shift = Instruction::decode(0x0000_0024_ff24_8299, 0x004f_e200_0801_1625).unwrap();
        assert_eq!(shift.predicate, 0);
        assert!(shift.inverted);
        assert!(shift.uniform_predicate);
        for (value, count, expected) in [
            (0, 1, 0),
            (3, 1, 1),
            (0x8000_0001, 0, 0x8000_0001),
            (0x8000_0001, 1, 0x4000_0000),
            (0x8000_0001, 31, 1),
            (0x8000_0001, 32, 0),
            (0x8000_0001, 33, 0),
        ] {
            lane.uniform[36] = count;
            lane.uniform[37] = value;
            lane.execute_for_test(&shift, &memory, &mut writes).unwrap();
            assert_eq!(lane.uniform[36], expected);
        }
    }

    #[test]
    fn wide_arithmetic_covers_released_cccl_carry_modes() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // Hopper and Blackwell UIMAD.WIDE.U32 UR4, UR5, UR4, URZ.
        for high in [0x002f_cc00_0f8e_003f, 0x002f_cc00_0f8e_00ff] {
            let instruction = Instruction::decode(0x0000_0004_0504_72a5, high).unwrap();
            let mut lane = Lane::default();
            lane.uniform[4] = 0x1000_0001;
            lane.uniform[5] = 0x10;

            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();

            assert_eq!(&lane.uniform[4..6], &[0x10, 1]);
        }

        // Released CCCL PSTL: IMAD.WIDE.U32 R24, P4, R18, UR5, R16.
        let instruction =
            Instruction::decode(0x0000_0005_1218_7c25, 0x000f_c800_0f88_0010).unwrap();
        let mut lane = Lane::default();
        lane.registers[18] = 2;
        lane.uniform[5] = 3;
        set_pair(&mut lane.registers, 16, 5).unwrap();
        lane.predicates[4] = true;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 24).unwrap(), 11);
        assert!(!lane.predicates[4]);

        lane.registers[18] = u32::MAX;
        lane.uniform[5] = u32::MAX;
        set_pair(&mut lane.registers, 16, u64::MAX).unwrap();
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 24).unwrap(), 0xffff_fffe_0000_0000);
        assert!(lane.predicates[4]);

        let no_carry_output =
            Instruction::decode(0x0000_0005_1218_7c25, 0x000f_c800_0f8e_0010).unwrap();
        lane.execute_for_test(&no_carry_output, &memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[4]);

        // IMAD.WIDE R2, R0, R2, UR38 from released CUB run-length encode.
        let signed = Instruction::decode(0x0000_0026_0002_7e25, 0x000f_e200_0f8e_0202).unwrap();
        lane.registers[0] = u32::MAX;
        lane.registers[2] = 3;
        set_pair(&mut lane.uniform, 38, 100).unwrap();
        lane.execute_for_test(&signed, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 2).unwrap(), 97);

        // Released CCCL PSTL: IMAD.WIDE.U32.X R24, R19, UR5, R26, P4.
        let carry_input =
            Instruction::decode(0x0000_0005_1318_7c25, 0x000f_e200_0a0e_041a).unwrap();
        lane.registers[19] = 0;
        lane.uniform[5] = 0;
        set_pair(&mut lane.registers, 26, 10).unwrap();
        lane.predicates[4] = true;
        lane.execute_for_test(&carry_input, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 24).unwrap(), 11);
        lane.predicates[4] = false;
        lane.execute_for_test(&carry_input, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 24).unwrap(), 10);

        // Released CCCL PSTL: IADD.64 R16, P4, R16, UR8.
        let add = Instruction::decode(0x0000_0008_1010_7c35, 0x004f_e400_0f88_0200).unwrap();
        set_pair(&mut lane.registers, 16, 5).unwrap();
        set_pair(&mut lane.uniform, 8, 7).unwrap();
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 16).unwrap(), 12);
        assert!(!lane.predicates[4]);
        set_pair(&mut lane.registers, 16, u64::MAX).unwrap();
        set_pair(&mut lane.uniform, 8, 1).unwrap();
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 16).unwrap(), 0);
        assert!(lane.predicates[4]);

        // The device runtime also uses the extended uniform pair UR64:UR65.
        let add_extended =
            Instruction::decode(0x0000_0040_0404_7c35, 0x000f_c400_0f8e_0200).unwrap();
        set_pair(&mut lane.registers, 4, 0x1000).unwrap();
        set_pair(&mut lane.uniform, 64, 0x2000).unwrap();
        lane.execute_for_test(&add_extended, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 4).unwrap(), 0x3000);

        // Released CCCL remove_copy_if: IADD.64 RZ, P1, R22, UR4.
        let discard = Instruction::decode(0x0000_0004_16ff_7c35, 0x040f_e400_0f82_0200).unwrap();
        set_pair(&mut lane.registers, 22, u64::MAX).unwrap();
        set_pair(&mut lane.uniform, 4, 1).unwrap();
        lane.predicates[1] = false;
        lane.execute_for_test(&discard, &memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[1]);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        assert!(set_pair(&mut lane.registers, 3, 1).is_err());

        // Released CCCL replace_copy_if: IADD.64 RZ, P0, R26, R30 and
        // IADD.64.X R36, RZ, R16, P0 use lane register pairs.
        let carry = Instruction::decode(0x0000_001e_1aff_7235, 0x0c0f_e400_0780_0200).unwrap();
        let extended_lane =
            Instruction::decode(0x0000_0010_ff24_7235, 0x000f_cc00_000e_0600).unwrap();
        set_pair(&mut lane.registers, 26, u64::MAX).unwrap();
        set_pair(&mut lane.registers, 30, 1).unwrap();
        set_pair(&mut lane.registers, 16, 0x1234).unwrap();
        lane.predicates[0] = false;
        lane.execute_for_test(&carry, &memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[0]);
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        lane.execute_for_test(&extended_lane, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 36).unwrap(), 0x1235);

        // Released CCCL PSTL: IADD.64.X R18, R24, UR10, P4.
        let extended = Instruction::decode(0x0000_000a_1812_7c35, 0x000f_e400_0a0e_0600).unwrap();
        set_pair(&mut lane.registers, 24, 10).unwrap();
        set_pair(&mut lane.uniform, 10, 5).unwrap();
        lane.predicates[4] = true;
        lane.execute_for_test(&extended, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 18).unwrap(), 16);
        assert!(lane.predicates[4]);
        lane.predicates[4] = false;
        lane.execute_for_test(&extended, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 18).unwrap(), 15);
    }

    #[test]
    fn subword_global_stores_are_forwarded_and_publish_only_their_bytes() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x3000;
        memory.write(address, &[0x11, 0x22, 0x33, 0x44]).unwrap();

        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();
        lane.registers[0] = 0xabcd;
        set_pair(&mut lane.registers, 2, address + 2).unwrap();

        // ST.E.U16 desc[UR4][R2.64], R0 and LD.E.U16 R6, desc[UR4][R2.64].
        let store = Instruction::decode(0x0000_0000_0200_7985, 0x0c10_1504).unwrap();
        let load = Instruction::decode(0x0000_0004_0206_7980, 0x0c10_1500).unwrap();
        lane.execute_for_test(&store, &memory, &mut writes).unwrap();
        lane.execute_for_test(&load, &memory, &mut writes).unwrap();
        assert_eq!(lane.registers[6], 0xabcd);

        // ST.E.U8 from AllGather writes one byte, including when its offset is negative.
        let store_byte = Instruction::decode(0xffff_fe49_3a00_3985, 0x000f_e200_0c10_1124).unwrap();
        set_pair(&mut lane.registers, 58, address + 3).unwrap();
        lane.registers[73] = 0x125e;
        lane.execute_for_test(&store_byte, &memory, &mut writes)
            .unwrap();
        let load_byte = Instruction::decode(0x0000_0004_0206_7980, 0x0c10_1100).unwrap();
        set_pair(&mut lane.registers, 2, address + 1).unwrap();
        lane.execute_for_test(&load_byte, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[6], 0x5e);

        // Bernoulli reads signed bytes through the generic path with UR36.
        let signed = Instruction::decode(0x0000_0024_0815_7980, 0x000e_a400_0c10_1300).unwrap();
        let displaced = Instruction::decode(0x0000_0124_0c00_1980, 0x000e_e800_0c10_1300).unwrap();
        set_pair(&mut lane.registers, 8, address + 1).unwrap();
        set_pair(&mut lane.registers, 12, address + 1).unwrap();
        lane.predicates[1] = true;
        lane.execute_for_test(&signed, &memory, &mut writes)
            .unwrap();
        lane.execute_for_test(&displaced, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[21], 0x5e);
        assert_eq!(lane.registers[0], 0xffff_ffcd);
        assert!(Instruction::decode(0x0000_0024_0815_7980, 0x0c10_1301).is_err());

        // A full-word load merges the three staged bytes with the original first byte.
        let word_load = Instruction::decode(0x0000_0004_0206_7980, 0x0c10_1900).unwrap();
        set_pair(&mut lane.registers, 2, address).unwrap();
        lane.execute_for_test(&word_load, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[6], 0xabcd_5e11);

        // Released CCCL PSTL: LD.E.64.STRONG.GPU R30, desc[UR12][R42.64+0x100].
        let strong_load =
            Instruction::decode(0x0001_000c_2a1e_7980, 0x000e_e200_0c10_fb00).unwrap();
        memory
            .write(address + 0x100, &0x1234_5678_9abc_def0u64.to_le_bytes())
            .unwrap();
        set_pair(&mut lane.registers, 42, address).unwrap();
        lane.execute_for_test(&strong_load, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 30).unwrap(), 0x1234_5678_9abc_def0);
        let mut bytes = [0; 4];
        memory.read(address, &mut bytes).unwrap();
        assert_eq!(bytes, [0x11, 0x22, 0x33, 0x44]);

        let mut grid = pending_load(&[address, address + 2], 2);
        grid.writes = writes;
        assert!(!grid.step(&memory, &mut 2).unwrap());
        assert_eq!(grid.ctas[0].lanes[0].registers[4], 0x5e11);
        assert_eq!(grid.ctas[0].lanes[1].registers[4], 0xabcd);

        let mut writes = grid.writes;
        assert!(writes.validate(&memory, &mut 2).unwrap());
        assert!(writes.publish(&memory, &mut 1).unwrap());
        memory.read(address, &mut bytes).unwrap();
        assert_eq!(bytes, [0x11, 0x5e, 0xcd, 0xab]);
    }

    #[test]
    fn staged_halfwords_cross_bitmap_words_and_pages_in_budget_order() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x3000;
        let initial = [0x5a; STAGING_PAGE_BYTES + 2];
        memory.write(address, &initial).unwrap();

        let start = DIRTY_MASK_BITS / size_of::<u16>() - 1;
        let length = 2 * DIRTY_MASK_BITS + 3;
        let mut writes = StagedWrites::default();
        let mut expected = initial;
        for index in (start..start + length).chain([
            start + length + 1,
            STAGING_PAGE_BYTES / size_of::<u16>() - 1,
            STAGING_PAGE_BYTES / size_of::<u16>(),
        ]) {
            let value = 0xab00 ^ index as u16;
            let offset = index * 2;
            writes
                .stage_subword(address + offset as u64, &value.to_le_bytes())
                .unwrap();
            expected[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        }

        assert!(!writes.validate(&memory, &mut 1).unwrap());
        let mut validation_budget = WORDS_PER_PAGE;
        assert!(writes.validate(&memory, &mut validation_budget).unwrap());
        let mut actual = [0; STAGING_PAGE_BYTES + 2];
        memory.read(address, &mut actual).unwrap();
        assert_eq!(actual, initial);

        assert!(!writes.publish(&memory, &mut 1).unwrap());
        let mut partial = initial;
        partial[start * 2..start * 2 + 4].copy_from_slice(&expected[start * 2..start * 2 + 4]);
        memory.read(address, &mut actual).unwrap();
        assert_eq!(actual, partial);

        let mut first_page_budget = (length - 2).div_ceil(2) + 2;
        assert!(!writes.publish(&memory, &mut first_page_budget).unwrap());
        memory.read(address, &mut actual).unwrap();
        assert_eq!(actual[..STAGING_PAGE_BYTES], expected[..STAGING_PAGE_BYTES]);
        assert_eq!(actual[STAGING_PAGE_BYTES..], initial[STAGING_PAGE_BYTES..]);

        assert!(writes.publish(&memory, &mut 1).unwrap());
        memory.read(address, &mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn released_deferred_reduce_absolute_float_operands() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let absolute = Instruction::decode(0x4b80_0000_0f0a_7820, 0x040f_e200_0040_0200).unwrap();
        let ordinary = Instruction::decode(0x4b80_0000_0f0a_7820, 0x040f_e200_0040_0000).unwrap();
        let mut lane = Lane::default();
        for (input, absolute_result, ordinary_result) in [
            (-2.0f32, 33_554_432.0f32, -33_554_432.0f32),
            (2.0f32, 33_554_432.0f32, 33_554_432.0f32),
            (-0.0f32, 0.0f32, -0.0f32),
        ] {
            lane.registers[15] = input.to_bits();
            lane.execute_for_test(&absolute, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[10], absolute_result.to_bits());
            lane.execute_for_test(&ordinary, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[10], ordinary_result.to_bits());
        }

        let absolute_add =
            Instruction::decode(0x8000_00ff_0f0b_7221, 0x040f_e200_0000_0200).unwrap();
        let ordinary_add =
            Instruction::decode(0x8000_00ff_0f0b_7221, 0x040f_e200_0000_0000).unwrap();
        lane.registers[usize::from(ZERO_REGISTER)] = 0;
        for (input, absolute_result, ordinary_result) in
            [(-2.0f32, 2.0f32, -2.0f32), (2.0f32, 2.0f32, 2.0f32)]
        {
            lane.registers[15] = input.to_bits();
            lane.execute_for_test(&absolute_add, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[11], absolute_result.to_bits());
            lane.execute_for_test(&ordinary_add, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[11], ordinary_result.to_bits());
        }

        let absolute_select =
            Instruction::decode(0x4000_000f_0a0a_7208, 0x000f_ca00_0400_0000).unwrap();
        let ordinary_select =
            Instruction::decode(0x0000_000f_0a0a_7208, 0x000f_ca00_0400_0000).unwrap();
        lane.registers[10] = 5.0f32.to_bits();
        lane.registers[15] = (-3.0f32).to_bits();
        lane.predicates[0] = true;
        lane.execute_for_test(&absolute_select, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[10], 3.0f32.to_bits());
        lane.execute_for_test(&ordinary_select, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[10], (-3.0f32).to_bits());
        lane.predicates[0] = false;
        lane.registers[10] = 5.0f32.to_bits();
        lane.execute_for_test(&absolute_select, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[10], 5.0f32.to_bits());

        let ordered_equal =
            Instruction::decode(0x0000_00ff_0f00_720b, 0x000f_e400_0470_2600).unwrap();
        for (input, expected) in [(-0.0f32, true), (1.0f32, false), (f32::NAN, false)] {
            lane.registers[15] = input.to_bits();
            lane.predicates[0] = true;
            lane.execute_for_test(&ordered_equal, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
    }

    #[test]
    fn fused_multiply_add_respects_directed_rounding() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        lane.registers[14] = 1.0_f32.to_bits();
        lane.registers[12] = (f32::EPSILON / 2.0).to_bits();
        lane.registers[11] = 1.0_f32.to_bits();

        // FFMA with R14 * R12 + R11 produces exactly halfway between two floats.
        for (mode, expected) in [(0x400b, 1.0), (0x800b, 1.0 + f32::EPSILON), (0xc00b, 1.0)] {
            let instruction = Instruction::decode(0x0000_000c_0e03_7223, mode).unwrap();
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[3], expected.to_bits());
        }
    }

    #[test]
    fn blackwell_iadd_wraps_and_iadd3_respects_lane_predication() {
        let code = [
            // IADD R8, R2, 0x100 from the native sm_120 CUB initialization kernel.
            (0x0000_0100_0208_7835, 0x040f_e200_078e_0000),
            (0x0000_0004_08ff_7210, 0x07ff_e005), // IADD3 RZ, R8, R4, R5.
            (0x0000_0004_0808_0210, 0x07ff_e005), // @P0 IADD3 R8, R8, R4, R5.
            control_flow::EXIT,
        ];
        let grid = control_flow::execute(&code, 2, |grid| {
            for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[2] = 0xffff_ff80;
                lane.registers[4] = 0xffff_ff81;
                lane.registers[5] = 2;
                lane.predicates[0] = index == 1;
            }
        });
        let lanes = &grid.ctas[0].lanes;
        assert_eq!(lanes[0].registers[8], 0x80);
        assert_eq!(lanes[1].registers[8], 3);
        for lane in lanes {
            assert_eq!(lane.registers[2], 0xffff_ff80);
            assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        }
    }

    #[test]
    fn extended_add_propagates_the_carry_in_multiword_subtraction() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // IADD3 R4, P0, R4, -R6, RZ followed by IADD3.X R5, R5, ~R7, RZ, P0, !PT.
        let low = Instruction::decode(0x8000_0006_0404_7210, 0x07f1_e0ff).unwrap();
        let high = Instruction::decode(0x8000_0007_0505_7210, 0x007f_e4ff).unwrap();

        for minuend in [0x0000_0002_0000_0000u64, 0x0000_0002_0000_0003] {
            let mut lane = Lane::default();
            let mut writes = StagedWrites::default();
            let subtrahend = 0x0000_0001_0000_0001;
            set_pair(&mut lane.registers, 4, minuend).unwrap();
            set_pair(&mut lane.registers, 6, subtrahend).unwrap();

            lane.execute_for_test(&low, &memory, &mut writes).unwrap();
            lane.execute_for_test(&high, &memory, &mut writes).unwrap();

            assert_eq!(pair(&lane.registers, 4).unwrap(), minuend - subtrahend);
        }
    }

    #[test]
    fn predicated_exit_leaves_other_lanes_running_and_propagates_their_errors() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
        grid.ctas[0].lanes[0].predicates[0] = true;
        for (cached, (instruction, predicate)) in grid.entry_instructions.iter_mut().zip([
            (Instruction::Exit(TRUE_PREDICATE as u8), 0),
            (Instruction::MoveImmediate(4, 17), TRUE_PREDICATE),
            (
                Instruction::LoadConstant {
                    dst: 4,
                    bank: 0,
                    index: ZERO_REGISTER,
                    offset: 0,
                    width: 4,
                    uniform: false,
                    signed: false,
                },
                TRUE_PREDICATE,
            ),
        ]) {
            *cached = Some(CachedInstruction::Decoded(Decoded {
                instruction,
                predicate,
                inverted: false,
                uniform_predicate: false,
            }));
        }

        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert!(!grid.step(&memory, &mut 2).unwrap());
        assert_eq!(grid.ctas[0].lanes[0].registers[4], 0);
        assert_eq!(grid.ctas[0].lanes[1].registers[4], 17);
        let error = grid.step(&memory, &mut 1).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "constant load exceeds its buffer");
    }

    #[test]
    fn shared_halfword_store_resumes_at_the_first_faulting_lane() {
        let model = Model::RTX_5090;
        let bar = Bar2::new(
            allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
            model,
        );
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut grid = Grid::new(0, Default::default(), [1; 3], [32, 1, 1], 0, [1; 3]).unwrap();
        let mut peer = grid.writes.share();
        // @P0 STG.E.U16 desc[UR10][R2.64], R7. Lane 3 skips its bad
        // address. Lane 17 faults halfway through a word shared with lane 16.
        let store = Instruction::decode(0x0000_0007_0200_0986, 0x0c10_150a).unwrap();
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            lane.predicates[0] = index != 3;
            lane.registers[2] = 0x3000 + 2 * index as u32 + u32::from(matches!(index, 3 | 17));
            lane.registers[7] = index as u32 + 1;
        }
        grid.dispatch = Some((grid.ctas[0].dispatch().unwrap(), store));
        let mut budget = WARP_THREADS;
        let before = grid.remaining;
        let error = grid.step(&memory, &mut budget).unwrap_err();
        assert_eq!(error.to_string(), "Unaligned global address");
        assert_eq!(budget, 15);
        assert_eq!(before - grid.remaining, 17);
        assert_eq!(peer.read(0x3004), Some((3, 0x3)));
        assert_eq!(peer.read(0x3020), Some((17, 0x3)));
        assert_eq!(peer.read(0x3024), None);

        // A peer can update an already issued lane's bytes between slices.
        // Resuming must leave that update intact and charge each lane once.
        peer.stage_subword(0x3020, &0xabcd_u16.to_le_bytes())
            .unwrap();
        grid.ctas[0].lanes[17].registers[2] = 0x3022;
        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert_eq!(peer.read(0x3020), Some((0x0012_abcd, 0xf)));
        assert_eq!(peer.read(0x3024), None);
        assert!(!grid.step(&memory, &mut 14).unwrap());
        assert_eq!(peer.read(0x303c), Some((0x0020_001f, 0xf)));
        assert_eq!(before - grid.remaining, WARP_THREADS);
        assert!(grid.ctas[0].lanes.iter().all(
            |lane| lane.pc == 1 && lane.remaining == MAX_SINGLE_CTA_INSTRUCTIONS_PER_THREAD - 1
        ));
    }

    #[test]
    fn warp_stores_preserve_predication_order_and_staging_boundaries() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let value = 0x1234_abcd;

        for (address, width, offset, skip, mixed_page, shared) in [
            (0x3010u64, 16, 0, None, false, false),
            (0x3004, 4, 0, None, false, false),
            (0x1_0000_0010, 4, 32, None, false, false),
            (0x3010, 16, 0, Some(7), false, false),
            (0x3ff0, 16, 0, None, false, false),
            (0x3010, 16, 0, None, true, false),
            (0x3004, 4, 0, Some(3), false, true),
            (0x3008, 8, 0, Some(9), false, true),
            (0x3ff0, 16, 0, Some(7), true, true),
        ] {
            let mut grid = Grid::new(
                0,
                Default::default(),
                [1; 3],
                [WARP_THREADS as u32, 1, 1],
                0,
                [1; 3],
            )
            .unwrap();
            // Distinct words force the shared cases to stage each lane's data.
            let peer = shared.then(|| grid.writes.share());
            let expected_word = |lane: usize, word: usize| {
                if shared {
                    value + (lane * 4 + word) as u32
                } else {
                    value
                }
            };
            let words = width / size_of::<u32>();
            let end = address + (WARP_THREADS * width) as u64;
            if mixed_page {
                grid.writes.stage(end, &[value ^ 1]).unwrap();
            }
            for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                let base = address.checked_add_signed(-i64::from(offset)).unwrap();
                set_pair(&mut lane.registers, 2, base + (index * width) as u64).unwrap();
                for word in 0..words {
                    lane.registers[8 + word] = expected_word(index, word);
                }
                lane.predicates[0] = Some(index) != skip;
            }
            let dispatch = grid.ctas[0].dispatch().unwrap();
            grid.dispatch = Some((
                dispatch,
                Decoded {
                    instruction: Instruction::StoreGlobal {
                        src: 8,
                        second_source: None,
                        word_mask: 0xff,
                        address: 2,
                        descriptor: 0,
                        offset,
                        width,
                        system: false,
                        generic: false,
                    },
                    predicate: 0,
                    inverted: false,
                    uniform_predicate: false,
                },
            ));

            let before = grid.ctas[0].lanes[0].remaining;
            let mut budget = WARP_THREADS;
            assert!(!grid.step(&memory, &mut budget).unwrap());
            assert_eq!(budget, 0);
            let writes = peer.as_ref().unwrap_or(&grid.writes);
            assert_eq!(writes.read(address - 4), None);
            for (index, lane) in grid.ctas[0].lanes.iter().enumerate() {
                assert_eq!(lane.pc, 1);
                assert_eq!(lane.remaining, before - 1);
                for word in 0..words {
                    let location = address + (index * width + word * 4) as u64;
                    let expected =
                        (Some(index) != skip).then_some((expected_word(index, word), 0xf));
                    assert_eq!(writes.read(location), expected);
                }
            }
            assert_eq!(writes.read(end), mixed_page.then_some((value ^ 1, 0xf)));
        }

        // Top-k updates k, len, and key bits without replacing previous_len.
        let store = Instruction::decode(0xd800_0008_0c12_997f, 0x0005_e800_0912_180a).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 12, 0x3020).unwrap();
        lane.registers[8..12].copy_from_slice(&[1, 2, 3, 4]);
        lane.registers[18..22].copy_from_slice(&[5, 6, 7, 8]);
        let mut writes = StagedWrites::default();
        writes.stage(0x3028, &[10]).unwrap();
        lane.execute_for_test(&store, &memory, &mut writes).unwrap();
        for (index, value) in [
            Some(1),
            Some(2),
            Some(10),
            Some(3),
            Some(5),
            Some(6),
            None,
            None,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                writes.read(0x3020 + (index * 4) as u64),
                value.map(|value| (value, 0xf))
            );
        }
        let store = Instruction::decode(0xd800_0008_0e04_797f, 0x0013_e400_0f12_1808).unwrap();
        set_pair(&mut lane.registers, 14, 0x3120).unwrap();
        lane.registers[4..8].copy_from_slice(&[5, 6, 7, 8]);
        let mut writes = StagedWrites::default();
        lane.execute_for_test(&store, &memory, &mut writes).unwrap();
        for (index, value) in [
            Some(1),
            Some(2),
            None,
            Some(3),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                writes.read(0x3120 + (index * 4) as u64),
                value.map(|value| (value, 0xf))
            );
        }
    }

    fn pending_load(addresses: &[u64], width: usize) -> Grid {
        let mut grid = Grid::new(
            0,
            Default::default(),
            [1; 3],
            [addresses.len() as u32, 1, 1],
            0,
            [1; 3],
        )
        .unwrap();
        for (lane, &address) in grid.ctas[0].lanes.iter_mut().zip(addresses) {
            set_pair(&mut lane.registers, 6, address).unwrap();
            lane.predicates[0] = true;
        }
        let dispatch = grid.ctas[0].dispatch().unwrap();
        let load = Decoded {
            instruction: Instruction::LoadGlobal {
                dst: 4,
                second_destination: None,
                address: 6,
                descriptor: 0,
                offset: 0,
                width,
                kind: LoadKind::Global,
                signed: false,
            },
            predicate: 0,
            inverted: false,
            uniform_predicate: false,
        };
        grid.dispatch = Some((dispatch, load));
        grid
    }

    #[test]
    fn constant_loads_select_their_bank_and_keep_predication_and_bounds() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let program = 0x3000;
        for (pc, (low, high)) in [
            (0x0100_0400_ff02_0b82u64, 0x0000_0a00u64), // @P0 LDC.64 R2, c[4][0x10]
            (0x0100_0200_ff04_77ac, 0x0800_0c00),       // LDCU.128 UR4, c[4][0x10]
            (0x013f_ff00_0608_7b82, 0x0000_0800),       // LDC R8, c[4][R6-0x4]
            (0x0000_0000_ff0a_7b82, 0x0000_0400),       // LDC.U16 R10, c[0][0x0]
            (0x0000_e300_ff00_7b82, 0x0000_0000),       // LDC.U8 R0, c[0][0x38c]
            (0x0000_e540_ff01_7b82, 0x0000_0200),       // LDC.S8 R1, c[0][0x395]
            (0x0000_7040_ff0c_77ac, 0x0800_0400),       // LDCU.U16 UR12, c[0][0x382]
            (0x0000_7700_ff07_77ac, 0x000e_6200_0800_0000), // LDCU.U8 UR7, c[0][0x3b8]
            (0x0000_0000_0000_794d, 0x0380_0000),       // EXIT
        ]
        .into_iter()
        .enumerate()
        {
            let address = program + pc as u64 * INSTRUCTION_BYTES;
            memory.write(address, &low.to_le_bytes()).unwrap();
            memory.write(address + 8, &high.to_le_bytes()).unwrap();
        }
        let mut constants = ConstantBanks::default();
        constants[0] = vec![0xff; 0x400];
        constants[0][0x382..0x384].copy_from_slice(&0x1234u16.to_le_bytes());
        constants[0][0x395] = 0x80;
        constants[0][0x3b8] = 0x80;
        constants[4] = [0u32, 0, 0, 0, 11, 22, 33, 44]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut grid = Grid::new(program, constants.clone(), [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
        grid.ctas[0].lanes[0].predicates[0] = true;
        grid.ctas[0].lanes[0].registers[6] = 20;
        grid.ctas[0].lanes[1].registers[6] = 24;
        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert!(grid.step(&memory, &mut 20).unwrap());
        let [enabled, disabled] = grid.ctas[0].lanes.as_slice() else {
            unreachable!();
        };
        assert_eq!(&enabled.registers[2..4], &[11, 22]);
        assert_eq!(&disabled.registers[2..4], &[0, 0]);
        assert_eq!(&enabled.uniform[4..8], &[11, 22, 33, 0x80]);
        assert_eq!(&disabled.uniform[4..8], &[11, 22, 33, 0x80]);
        assert_eq!(enabled.registers[8], 11);
        assert_eq!(disabled.registers[8], 22);
        assert_eq!(enabled.registers[10], 0xffff);
        assert_eq!(disabled.registers[10], 0xffff);
        assert_eq!(enabled.registers[0], 0xff);
        assert_eq!(disabled.registers[0], 0xff);
        assert_eq!(enabled.registers[1], 0xffff_ff80);
        assert_eq!(disabled.registers[1], 0xffff_ff80);
        assert_eq!(enabled.uniform[12], 0x1234);
        assert_eq!(disabled.uniform[12], 0x1234);

        let mut short_byte_constants = constants.clone();
        short_byte_constants[0].truncate(0x3b8);
        let mut short_byte_grid =
            Grid::new(program, short_byte_constants, [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
        assert!(!short_byte_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(
            short_byte_grid
                .step(&memory, &mut 16)
                .unwrap_err()
                .to_string(),
            "constant load exceeds its buffer"
        );

        let mut short_constants = constants.clone();
        short_constants[0].truncate(0x38c);
        let mut short_grid =
            Grid::new(program, short_constants, [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
        short_grid.ctas[0].lanes[0].registers[6] = 20;
        short_grid.ctas[0].lanes[1].registers[6] = 24;
        assert!(!short_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(
            short_grid.step(&memory, &mut 16).unwrap_err().to_string(),
            "constant load exceeds its buffer"
        );

        for length in [20, 0] {
            constants[4].truncate(length);
            let mut truncated =
                Grid::new(program, constants.clone(), [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
            truncated.ctas[0].lanes[1].predicates[0] = true;
            assert!(!truncated.step(&memory, &mut 1).unwrap());
            assert_eq!(
                truncated.step(&memory, &mut 1).unwrap_err().to_string(),
                "constant load exceeds its buffer"
            );
        }
    }

    #[test]
    fn warp_load_observes_predication_and_resumes_at_the_next_lane() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let backing = 0x20_0000u64;
        bar.write_framebuffer(0x1000, &(backing | 1).to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        memory.write(0x3000, &[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();

        // This descriptor-based LDG.E.CONSTANT is emitted by the SM120 tensor-copy kernel.
        let mut constant_grid = pending_load(&[0x3004], 4);
        let constant_lane = &mut constant_grid.ctas[0].lanes[0];
        set_pair(&mut constant_lane.registers, 2, 0x3004).unwrap();
        constant_lane.registers[30] = u32::MAX;
        constant_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0024_021d_7981, 0x0003_6800_0c1e_9900).unwrap();
        assert!(!constant_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(
            constant_grid.ctas[0].lanes[0].registers[29..31],
            [2, u32::MAX]
        );

        // CCCL launch smoke uses a 32-bit strong-GPU load at a 4-byte displacement.
        let mut strong_grid = pending_load(&[0x3000], 4);
        set_pair(&mut strong_grid.ctas[0].lanes[0].registers, 2, 0x3000).unwrap();
        strong_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0404_0200_7980, 0x000e_a800_0c10_f900).unwrap();
        assert!(!strong_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(strong_grid.ctas[0].lanes[0].registers[0], 2);

        // The released warp-load CTest starts with LD.E.U16.STRONG.GPU.
        let mut warp_load_grid = pending_load(&[0x3000], 2);
        set_pair(&mut warp_load_grid.ctas[0].lanes[0].registers, 2, 0x3000).unwrap();
        warp_load_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0202_7980, 0x004e_a400_0c10_f500).unwrap();
        assert!(!warp_load_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(warp_load_grid.ctas[0].lanes[0].registers[2], 1);

        // The released block-reduce example uses a high uniform descriptor.
        memory.write(0x3340, &0x1234_5678u32.to_le_bytes()).unwrap();
        let mut high_descriptor_grid = pending_load(&[0x3340], 4);
        set_pair(
            &mut high_descriptor_grid.ctas[0].lanes[0].registers,
            36,
            0x3000,
        )
        .unwrap();
        high_descriptor_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0003_404c_2437_7981, 0x000f_6200_0c1e_1900).unwrap();
        assert!(!high_descriptor_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(
            high_descriptor_grid.ctas[0].lanes[0].registers[55],
            0x1234_5678
        );

        // associate_access_property loads through desc[UR4] with a -16 byte displacement.
        for policy in [0x10f0, 0x12f0, 0x14f0, 0x16f0] {
            let mut grid = pending_load(&[0x3004], 4);
            let lane = &mut grid.ctas[0].lanes[0];
            set_pair(&mut lane.registers, 16, 0x3014).unwrap();
            set_pair(&mut lane.uniform, 4, policy << 48).unwrap();
            grid.dispatch.as_mut().unwrap().1 =
                Instruction::decode(0xffff_f004_1000_7981, 0x000e_a200_0c1e_1900).unwrap();
            assert!(!grid.step(&memory, &mut 1).unwrap());
            assert_eq!(grid.ctas[0].lanes[0].registers[0], 2);
        }

        let mut unsupported_policy = pending_load(&[0x3004], 4);
        let unsupported_lane = &mut unsupported_policy.ctas[0].lanes[0];
        set_pair(&mut unsupported_lane.registers, 4, 0x3004).unwrap();
        set_pair(&mut unsupported_lane.uniform, 4, 0x14f0_0000_0000_0001).unwrap();
        unsupported_policy.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0409_7981, 0x005e_a200_0c1e_1900).unwrap();
        assert_eq!(
            unsupported_policy
                .step(&memory, &mut 1)
                .unwrap_err()
                .to_string(),
            "Unsupported global memory descriptor"
        );

        // CCCL mdspan uses the U8 constant-cache policy with a descriptor.
        let mut byte_grid = pending_load(&[0x3004], 1);
        let byte_lane = &mut byte_grid.ctas[0].lanes[0];
        set_pair(&mut byte_lane.registers, 12, 0x3004).unwrap();
        byte_lane.registers[21] = u32::MAX;
        byte_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0c15_7981, 0x0000_a200_0c1e_9100).unwrap();
        assert!(!byte_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(byte_grid.ctas[0].lanes[0].registers[21], 2);

        // CCCL buffer conversion uses a byte load with the strong GPU cache policy.
        let mut strong_byte_grid = pending_load(&[0x3004], 1);
        let strong_byte_lane = &mut strong_byte_grid.ctas[0].lanes[0];
        set_pair(&mut strong_byte_lane.registers, 4, 0x3004).unwrap();
        strong_byte_grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0405_7981, 0x002e_a200_0c1e_f100).unwrap();
        assert!(!strong_byte_grid.step(&memory, &mut 1).unwrap());
        assert_eq!(strong_byte_grid.ctas[0].lanes[0].registers[5], 2);

        // Nvmath's int16 copy also uses the U16 constant-cache policy.
        for (low, high, register) in [
            (0x0000_000a_0404_7981, 0x000e_a200_0c1e_1500, 4),
            (0x0000_0004_0606_7981, 0x000e_e200_0c1e_9500, 6),
        ] {
            let mut half_grid = pending_load(&[0x3004], 2);
            set_pair(&mut half_grid.ctas[0].lanes[0].registers, register, 0x3004).unwrap();
            half_grid.dispatch.as_mut().unwrap().1 = Instruction::decode(low, high).unwrap();
            assert!(!half_grid.step(&memory, &mut 1).unwrap());
            assert_eq!(
                half_grid.ctas[0].lanes[0].registers[usize::from(register)],
                2
            );
        }

        // CCCL PSTL and nvmath use 64-bit descriptor loads with distinct cache policies.
        for (low, high, address_register, destination_register) in [
            (0x0000_000c_0202_9981, 0x004e_a200_0c1e_fb00, 2, 2),
            (0x0000_0004_0604_7981, 0x000e_e200_0c1e_9b00, 6, 4),
        ] {
            let mut wide_grid = pending_load(&[0x3000], 8);
            let wide_lane = &mut wide_grid.ctas[0].lanes[0];
            set_pair(&mut wide_lane.registers, address_register, 0x3000).unwrap();
            wide_grid.dispatch.as_mut().unwrap().1 = Instruction::decode(low, high).unwrap();
            assert!(!wide_grid.step(&memory, &mut 1).unwrap());
            assert_eq!(
                &wide_grid.ctas[0].lanes[0].registers
                    [destination_register..destination_register + 2],
                &[1, 2]
            );
        }

        let mut grid = pending_load(&[0x3000, u64::MAX, 0x3004, 0x20_0000, 0x20_0004], 4);
        grid.ctas[0].lanes[1].predicates[0] = false;
        assert!(!grid.step(&memory, &mut 3).unwrap());
        assert_eq!(grid.ctas[0].lanes[0].registers[4], 1);
        assert_eq!(grid.ctas[0].lanes[1].registers[4], 0);
        assert_eq!(grid.ctas[0].lanes[2].registers[4], 2);
        assert_eq!(grid.ctas[0].lanes[3].pc, 0);

        // The unmapped loads are satisfied by the shader's own pending writes.
        grid.writes.stage(0x20_0000, &[3, 4]).unwrap();
        assert!(!grid.step(&memory, &mut 2).unwrap());
        assert_eq!(grid.ctas[0].lanes[3].registers[4], 3);
        assert_eq!(grid.ctas[0].lanes[4].registers[4], 4);

        // Only the enabled lanes in the current slice share the segment offset.
        let mut offsets = pending_load(&[0x3000, u64::MAX, 0x3000, 0x3000, 0x3000], 4);
        offsets.ctas[0].lanes[1].predicates[0] = false;
        assert!(!offsets.step(&memory, &mut 3).unwrap());
        offsets.writes.stage(0x3000, &[9]).unwrap();
        assert!(!offsets.step(&memory, &mut 2).unwrap());
        for (lane, expected) in offsets.ctas[0].lanes.iter().zip([1, 0, 1, 9, 9]) {
            assert_eq!(lane.registers[4], expected);
        }

        // A repeated prefix does not make the rest of the warp uniform.
        let mut mixed = pending_load(&[0x3000, 0x3000, 0x3004], 4);
        assert!(!mixed.step(&memory, &mut 3).unwrap());
        for (lane, expected) in mixed.ctas[0].lanes.iter().zip([1, 1, 2]) {
            assert_eq!(lane.registers[4], expected);
        }
    }

    #[test]
    fn shared_subword_loads_merge_staged_bytes_and_resume_after_a_fault() {
        let model = Model::RTX_5090;
        let bar = Bar2::new(
            allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
            model,
        );
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        memory.write(0x3002, &[0x34, 0x12]).unwrap();

        // @P0 LDG.E.S16 R4, desc[UR0][R6.64]. The high byte of the
        // first lane comes from a peer. Lane 1 skips its unaligned address.
        let mut grid = pending_load(&[0x3002, 1, 0x20_0000, 0x20_0002, 0x3003], 2);
        grid.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0000_0604_0981, 0x0c1e_1700).unwrap();
        grid.ctas[0].lanes[1].predicates[0] = false;
        let mut peer = grid.writes.share();
        peer.stage_subword(0x3003, &[0x80]).unwrap();
        // Fully staged bytes need no backing mapping. The next lane still
        // needs the unmapped high byte and must fault before changing R4.
        peer.stage_subword(0x20_0000, &[0x11, 0x22]).unwrap();
        peer.stage_subword(0x20_0002, &[0x78]).unwrap();
        let mut budget = 5;
        let before = grid.remaining;
        let error = grid.step(&memory, &mut budget).unwrap_err();
        let fault = error
            .get_ref()
            .unwrap()
            .downcast_ref::<crate::gpu::bar2::PageFault>()
            .unwrap();
        assert_eq!(fault.address, 0x20_0002);
        assert!(!fault.write);
        assert_eq!(budget, 2);
        assert_eq!(before - grid.remaining, 3);
        let values = |grid: &Grid| std::array::from_fn(|i| grid.ctas[0].lanes[i].registers[4]);
        assert_eq!(values(&grid), [0xffff_8034, 0, 0x2211, 0, 0]);

        // Lane 4 has a bad address. Report it only after lane 3 can finish.
        peer.stage_subword(0x20_0003, &[0x56]).unwrap();
        let error = grid.step(&memory, &mut budget).unwrap_err();
        assert_eq!(error.to_string(), "Unaligned global address");
        assert_eq!(budget, 1);
        set_pair(&mut grid.ctas[0].lanes[4].registers, 6, 0x3002).unwrap();
        peer.stage_subword(0x3003, &[0x7f]).unwrap();
        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert_eq!(values(&grid), [0xffff_8034, 0, 0x2211, 0x5678, 0x7f34]);
        assert_eq!(before - grid.remaining, 5);
    }

    #[test]
    fn released_memcpy_async_atomic_add64_returns_previous_global_value() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        memory.write(0x3008, &7u64.to_le_bytes()).unwrap();
        let mut grid = pending_load(&[0x3008], 8);
        let lane = &mut grid.ctas[0].lanes[0];
        set_pair(&mut lane.registers, 28, 0x3000).unwrap();
        set_pair(&mut lane.registers, 8, 3).unwrap();
        lane.predicates[0] = false;
        let decoded = Instruction::decode(0x8000_0808_1c04_798a, 0x0107_2400_0810_b504).unwrap();
        grid.dispatch.as_mut().unwrap().1 = decoded;

        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert_eq!(pair(&grid.ctas[0].lanes[0].registers, 4).unwrap(), 7);
        assert!(grid.ctas[0].lanes[0].predicates[0]);
        let mut updated = [0; 8];
        memory.read(0x3008, &mut updated).unwrap();
        assert_eq!(u64::from_le_bytes(updated), 10);
    }

    #[test]
    fn released_ldgsts_copies_global_words_into_cta_shared_memory() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        memory.write(0x3004, &24u32.to_le_bytes()).unwrap();
        memory
            .write(0x3020, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();
        let first = Instruction::decode(0x0009_0004_1e03_2fae, 0x0003_e800_0b9a_1004).unwrap();
        let inputs = DispatchInputs {
            instruction: &first.instruction,
            constants: &Default::default(),
            memory: &memory,
            block_coordinates: [0; 3],
            block_dimensions: [1; 3],
            thread_local_memory: ThreadLocalLayout::default(),
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_rank: 0,
            cluster_ctas: 1,
            exited_lanes: 0,
        };
        let mut lane = Lane::default();
        lane.registers[3] = 0x20;
        set_pair(&mut lane.registers, 30, 0x3000).unwrap();
        let mut shared = vec![0; 0x100];
        let mut writes = StagedWrites::default();
        writes.stage(0x3004, &[12]).unwrap();
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert_eq!(&shared[0xb0..0xb4], &12u32.to_le_bytes());

        let second = Instruction::decode(0x0000_8000_020b_7fae, 0x0003_e400_0b9a_1404).unwrap();
        let inputs = DispatchInputs {
            instruction: &second.instruction,
            ..inputs
        };
        lane.registers[11] = 0x40;
        set_pair(&mut lane.registers, 2, 0x3020).unwrap();
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert_eq!(&shared[0x48..0x50], &0x1122_3344_5566_7788u64.to_le_bytes());

        let bypass = Instruction::decode(0x0000_0000_0403_7fae, 0x0b98_1824).unwrap();
        let inputs = DispatchInputs {
            instruction: &bypass.instruction,
            ..inputs
        };
        let bytes = *b"0123456789abcdef";
        memory.write(0x3030, &bytes).unwrap();
        set_pair(&mut lane.registers, 4, 0x3030).unwrap();
        lane.registers[3] = 0xf0;
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert_eq!(&shared[0xf0..], &bytes);
        shared.pop();
        assert!(lane.execute(&inputs, 0, &mut writes, &mut shared).is_err());
    }

    #[test]
    fn coalesced_loads_write_halfwords_and_wide_values_without_changing_rz() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let address = 0x3000;

        let halfwords = [0xa1b2u16, 0xc3d4];
        let bytes: Vec<_> = halfwords.into_iter().flat_map(u16::to_le_bytes).collect();
        memory.write(address, &bytes).unwrap();
        let mut half = pending_load(&[address, address + 2], 2);
        assert!(!half.step(&memory, &mut 2).unwrap());
        for (lane, value) in half.ctas[0].lanes.iter().zip(halfwords) {
            assert_eq!(lane.registers[4], u32::from(value));
        }

        // The released partial thread scan reads signed 16-bit input through LDG.E.S16.
        memory.write(address, &[1, 0x80, 0xff, 0x7f]).unwrap();
        let mut signed_half = pending_load(&[address, address + 2], 2);
        for (lane, offset) in signed_half.ctas[0].lanes.iter_mut().zip([0, 2]) {
            set_pair(&mut lane.registers, 2, address + offset).unwrap();
        }
        signed_half.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0204_7981, 0x001e_ee00_0c1e_1700).unwrap();
        assert!(!signed_half.step(&memory, &mut 2).unwrap());
        assert_eq!(signed_half.ctas[0].lanes[0].registers[4], 0xffff_8001);
        assert_eq!(signed_half.ctas[0].lanes[1].registers[4], 0x7fff);

        // The released thread reduction reads signed bytes with CONSTANT cache policy.
        memory.write(address, &[0x80, 0x7f]).unwrap();
        let mut signed_byte = pending_load(&[address, address + 1], 1);
        for (lane, offset) in signed_byte.ctas[0].lanes.iter_mut().zip([0, 1]) {
            set_pair(&mut lane.registers, 2, address + offset).unwrap();
        }
        signed_byte.dispatch.as_mut().unwrap().1 =
            Instruction::decode(0x0000_0004_0204_7981, 0x001e_a800_0c1e_9300).unwrap();
        assert!(!signed_byte.step(&memory, &mut 2).unwrap());
        assert_eq!(signed_byte.ctas[0].lanes[0].registers[4], 0xffff_ff80);
        assert_eq!(signed_byte.ctas[0].lanes[1].registers[4], 0x7f);

        let words = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        memory.write(address, &bytes).unwrap();
        let mut wide = pending_load(&[address, address + 16], 16);
        let (_, decoded) = wide.dispatch.as_mut().unwrap();
        let Instruction::LoadGlobal { dst, .. } = &mut decoded.instruction else {
            unreachable!();
        };
        *dst = 252;
        assert!(!wide.step(&memory, &mut 2).unwrap());
        for (lane, values) in wide.ctas[0].lanes.iter().zip(words.chunks_exact(4)) {
            assert_eq!(&lane.registers[252..255], &values[..3]);
            assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        }

        // Released replace_copy_if: LDG.E.128.CONSTANT R28,
        // desc[UR38][R4.64+0x10]. Its cache policy does not change the load width.
        let constant = Instruction::decode(0x0000_1026_041c_7981, 0x0001_6800_0c1e_9d00).unwrap();
        assert!(matches!(
            constant.instruction,
            Instruction::LoadGlobal {
                dst: 28,
                second_destination: None,
                address: 4,
                descriptor: 38,
                offset: 16,
                width: 16,
                kind: LoadKind::Constant,
                signed: false
            }
        ));

        // Released scan alignment: LDG.E.128.STRONG.GPU R48,
        // desc[UR36][R16.64]. Scope does not change the transferred bytes.
        let strong_gpu = Instruction::decode(0x0000_0024_1030_7981, 0x000e_a200_0c1e_fd00).unwrap();
        assert!(matches!(
            strong_gpu.instruction,
            Instruction::LoadGlobal {
                dst: 48,
                second_destination: None,
                address: 16,
                descriptor: 36,
                offset: 0,
                width: 16,
                kind: LoadKind::Strong,
                signed: false
            }
        ));
    }

    #[test]
    fn warp_load_uses_each_mapping_when_adjacent_words_cross_a_page() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        for (slot, entry) in [(0x1008, 0x2002u64), (0x2000, 0x3001), (0x2008, 0x5001)] {
            bar.write_framebuffer(slot, &entry.to_le_bytes()).unwrap();
        }
        bar.write_framebuffer(0x3ffc, &42u32.to_le_bytes()).unwrap();
        bar.write_framebuffer(0x5000, &43u32.to_le_bytes()).unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        let mut grid = pending_load(&[0xffc, 0x1000], 4);
        assert!(!grid.step(&memory, &mut 2).unwrap());
        assert_eq!(grid.ctas[0].lanes[0].registers[4], 42);
        assert_eq!(grid.ctas[0].lanes[1].registers[4], 43);
    }

    #[test]
    fn wide_store_forwards_its_words_at_the_end_of_a_page() {
        let mut writes = StagedWrites::default();
        writes.stage_subword(0xffe, &9u16.to_le_bytes()).unwrap();
        assert_eq!(writes.read(0xffc), Some((9 << 16, 0xc)));
        writes.stage(0x1000, &[5]).unwrap();
        writes.stage(0xff0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(writes.read(0xff4), Some((2, 0xf)));
        writes.stage(0xff4, &[6]).unwrap();
        writes.stage_subword(0xffa, &5u16.to_le_bytes()).unwrap();

        assert_eq!(writes.read(0xfec), None);
        assert_eq!(writes.read(0xff0), Some((1, 0xf)));
        assert_eq!(writes.read(0xff4), Some((6, 0xf)));
        assert_eq!(writes.read(0xff8), Some(((5 << 16) | 3, 0xf)));
        assert_eq!(writes.read(0xffc), Some((4, 0xf)));
        assert_eq!(writes.read(0x1000), Some((5, 0xf)));
        assert_eq!(writes.read(0x1004), None);
    }

    #[test]
    fn uniform_multiply_add_preserves_product_halves_and_addends() {
        let framebuffer = allocate_framebuffer(Model::H100_SXM.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, Model::H100_SXM);
        let dma = DmaMappings::default();
        let memory = Memory::new(
            &bar,
            VirtualDirectory::new(0x1000, false, 21),
            &dma,
            Model::H100_SXM,
        )
        .unwrap();

        // UIMAD.WIDE.U32 UR4, UR4, 0x200, URZ from the Hopper and Blackwell CUB kernels.
        for high in [0x001f_cc00_0f8e_003f, 0x001f_c800_0f8e_00ff] {
            let instruction = Instruction::decode(0x0000_0200_0404_78a5, high).unwrap();
            let mut lane = Lane::default();
            lane.uniform[4] = 0x0080_0001;

            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();

            assert_eq!(&lane.uniform[4..6], &[0x200, 1]);
        }

        // The released sm_120 DeviceScan uses this URZ encoding and a larger
        // immediate for the same UIMAD.WIDE operation.
        let instruction =
            Instruction::decode(0x0000_1f80_0910_78a5, 0x000f_e200_0f8e_02ff).unwrap();
        let mut lane = Lane::default();
        lane.uniform[9] = 0x0080_0001;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        let expected = 0x0080_0001_u64 * 0x1f80;
        assert_eq!(
            &lane.uniform[16..18],
            &[expected as u32, (expected >> 32) as u32]
        );

        // The same scan also uses a uniform register pair as its addend.
        let instruction =
            Instruction::decode(0x0000_7e00_0912_78a5, 0x004f_e200_0f8e_0216).unwrap();
        let mut lane = Lane::default();
        lane.uniform[9] = 0x0080_0001;
        lane.uniform[22] = 5;
        lane.uniform[23] = 1;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        let expected = 0x0080_0001_u64 * 0x7e00 + 0x1_0000_0005;
        assert_eq!(
            &lane.uniform[18..20],
            &[expected as u32, (expected >> 32) as u32]
        );

        // The released device runtime uses a 16-bit immediate addend.
        let instruction =
            Instruction::decode(0x0000_5d1f_0404_74a4, 0x000f_c800_0f8e_0205).unwrap();
        let mut lane = Lane::default();
        lane.uniform[4] = 7;
        lane.uniform[5] = 9;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 7 * 9 + 0x5d1f);

        // CCCL launch_wrapper and vsmem use the same UIMAD form with a
        // 32-bit immediate addend. Check wraparound as well as operand order.
        let instruction =
            Instruction::decode(0x2695_f515_0505_74a4, 0x000f_c800_0f8e_0206).unwrap();
        let mut lane = Lane::default();
        lane.uniform[5] = 0xffff_fffe;
        lane.uniform[6] = 3;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(
            lane.uniform[5],
            0xffff_fffe_u32.wrapping_mul(3).wrapping_add(0x2695_f515)
        );

        // UIMAD UR4, UR10, 0xb, -UR4 from released CUB top-k.
        let instruction =
            Instruction::decode(0x0000_000b_0a04_78a4, 0x001f_e200_0f8e_0a04).unwrap();
        lane.uniform[10] = 10;
        lane.uniform[4] = 4;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 106);
        lane.uniform[10] = 0;
        lane.uniform[4] = 4;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], u32::MAX - 3);

        // UIMAD.HI.U32 UR4, UR5, UR15, UR4 from released CUB top-k.
        let instruction =
            Instruction::decode(0x0000_000f_0504_72a6, 0x000f_c800_0f8e_0004).unwrap();
        lane.uniform[5] = u32::MAX - 1;
        lane.uniform[15] = 3;
        lane.uniform[4] = 9;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        // UR5 is both the multiplier and the high word of the addend.
        assert_eq!(lane.uniform[4], 1);
        lane.uniform[5] = 0x8000_0000;
        lane.uniform[15] = 4;
        lane.uniform[4] = u32::MAX - 1;
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0x8000_0002);

        // CUB DeviceFindBound uses an immediate multiplier for the high half.
        let instruction =
            Instruction::decode(0x2492_4925_0707_78a6, 0x000f_c600_0f8e_0004).unwrap();
        lane.uniform[7] = u32::MAX;
        lane.uniform[4..6].copy_from_slice(&[0, 9]);
        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(
            lane.uniform[7],
            ((u64::from(u32::MAX) * 0x2492_4925) >> 32) as u32 + 9
        );
    }

    #[test]
    fn mixed_uniform_adds_can_negate_the_lane_source() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // IADD3 R34, -R19, UR5, RZ from the native NCCL Tests sm_90 kernel.
        let add = Instruction::decode(0x0000_0005_1322_7c10, 0x000f_e200_0fff_e1ff).unwrap();
        let mut lane = Lane::default();
        lane.registers[19] = 7;
        lane.uniform[5] = 3;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[34], 0xffff_fffc);
        assert_eq!(lane.registers[19], 7);
        assert_eq!(lane.uniform[5], 3);

        // UIADD3 UR46, UPT, UPT, UR4, -UR38, -UR5 from released CUB merge.
        let add = Instruction::decode(0x8000_0026_042e_7290, 0x000f_c800_0fff_e805).unwrap();
        lane.uniform[4] = 20;
        lane.uniform[38] = 3;
        lane.uniform[5] = 4;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[46], 13);

        // IADD R3, -R2, UR4 from the released SM120 CUB run-length decoder.
        let add = Instruction::decode(0x0000_0004_0203_7c35, 0x042f_e200_0f8e_0100).unwrap();
        lane.registers[2] = 7;
        lane.uniform[4] = 3;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[3], 0xffff_fffc);
        assert_eq!(lane.registers[2], 7);
        assert_eq!(lane.uniform[4], 3);

        // IADD3 R18, PT, PT, R15, UR4, R8 from the released SM120 CCCL mdspan case.
        let add = Instruction::decode(0x0000_0004_0f12_7c10, 0x000f_e200_0fff_e008).unwrap();
        lane.registers[15] = u32::MAX;
        lane.uniform[4] = 2;
        lane.registers[8] = 3;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[18], 4);
        assert_eq!(lane.registers[8], 3);
        assert_eq!(lane.uniform[4], 2);

        // IADD3 R31, PT, PT, R40, UR7, -R31 from the released SM120 PSTL case.
        let add = Instruction::decode(0x0000_0007_281f_7c10, 0x000f_ca00_0fff_e81f).unwrap();
        lane.registers[40] = 23;
        lane.uniform[7] = 19;
        lane.registers[31] = 7;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[31], 35);
        assert_eq!(lane.registers[40], 23);
        assert_eq!(lane.uniform[7], 19);

        // IADD3 R28, PT, PT, -R6, UR8, -R43 from the same released PSTL kernel.
        let add = Instruction::decode(0x0000_0008_061c_7c10, 0x000f_e200_0fff_e92b).unwrap();
        lane.registers[6] = 7;
        lane.uniform[8] = 30;
        lane.registers[43] = 4;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[28], 19);

        // The released CUB exclusive scan uses both carry outputs.
        let add = Instruction::decode(0x0000_0004_0202_6c10, 0x000f_e200_0f91_e003).unwrap();
        lane.registers[2] = u32::MAX;
        lane.uniform[4] = 1;
        lane.registers[3] = 0;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[2], 0);
        assert!(lane.predicates[0]);
        assert!(!lane.predicates[1]);

        lane.registers[2] = u32::MAX;
        lane.uniform[4] = u32::MAX;
        lane.registers[3] = u32::MAX;
        lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[2], u32::MAX - 2);
        assert!(lane.predicates[0]);
        assert!(lane.predicates[1]);

        // The same binary consumes both predicates in its next word.
        let extended = Instruction::decode(0x0000_0004_1303_6c10, 0x000f_c400_087e_241d).unwrap();
        lane.registers[19] = 4;
        lane.uniform[4] = 5;
        lane.registers[29] = 6;
        lane.execute_for_test(&extended, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[3], 17);
        lane.predicates[0] = false;
        lane.predicates[1] = false;
        lane.execute_for_test(&extended, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[3], 15);
    }

    #[test]
    fn released_cub_lea_handles_high_subtract_and_low_carry() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let instruction =
            Instruction::decode(0x8000_002d_0233_7211, 0x000f_e400_078f_60ff).unwrap();
        let mut lane = Lane::default();
        lane.registers[2] = 0x1234_5678;
        lane.registers[45] = 5;

        lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
            .unwrap();

        assert_eq!(lane.registers[51], 0x11e);
        assert_eq!(lane.registers[45], 5);

        // LEA R30, P0, R4, 0x2600, 0x2 in released segmented radix sort.
        let low = Instruction::decode(0x0000_2600_041e_7811, 0x000f_c800_0780_10ff).unwrap();
        lane.registers[4] = 5;
        lane.predicates[0] = true;
        lane.execute_for_test(&low, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[30], 0x2614);
        assert!(!lane.predicates[0]);

        lane.registers[4] = 0x3fff_f800;
        lane.execute_for_test(&low, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[30], 0x600);
        assert!(lane.predicates[0]);

        lane.registers[4] = 0x4000_0000;
        lane.execute_for_test(&low, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[30], 0x2600);
        // LEA.HI handles the shifted high bits separately; P0 only carries
        // the low-word addition.
        assert!(!lane.predicates[0]);

        // LEA R4, P1, R38, 0x1600, 1 in segmented_sort_keys.
        let low = Instruction::decode(0x0000_1600_2604_7811, 0x001f_c800_0782_08ff).unwrap();
        lane.registers[38] = 0x7fff_f800;
        lane.execute_for_test(&low, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[4], 0x600);
        assert!(lane.predicates[1]);
        assert!(!lane.predicates[0]);
    }

    #[test]
    fn nccl_allgather_funnel_shift_wraps_the_register_count() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // SHF.R.W.U32 R12, R12, R71, R15 from the stock NCCL AllGather kernel.
        let shift = Instruction::decode(0x0000_0047_0c0c_7219, 0x004f_c400_0000_1e0f).unwrap();
        let mut lane = Lane::default();
        lane.registers[12] = 0x1234_5678;
        lane.registers[15] = 0xf000_000f;
        lane.registers[71] = 36;
        lane.execute_for_test(&shift, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[12], 0xf123_4567);
    }

    #[test]
    fn rubin_nccl_integer_encodings_use_uniform_operands_and_full_pairs() {
        let model = Model::Gr100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();

        // Native NCCL Tests prepareInput2<int, ReduceSum> instructions.
        let subtract = Instruction::decode(0x8000_0004_0000_0c35, 0x000f_e200_0f8e_0000).unwrap();
        lane.registers[0] = 3;
        set_pair(&mut lane.uniform, 4, 5).unwrap();
        lane.execute_for_test(&subtract, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[0], u32::MAX - 1);

        let add = Instruction::decode(0x0000_0006_0404_7297, 0x004f_d000_0fff_e0ff).unwrap();
        set_pair(&mut lane.uniform, 6, 0xffff_fffc).unwrap();
        lane.execute_for_test(&add, &memory, &mut writes).unwrap();
        assert_eq!(pair(&lane.uniform, 4).unwrap(), 0x1_0000_0001);

        let minimum = Instruction::decode(0x0000_0006_0c04_7c17, 0x040f_e400_0bff_e600).unwrap();
        set_pair(&mut lane.registers, 12, 0x1_0000_0000).unwrap();
        set_pair(&mut lane.uniform, 6, u64::MAX - 1).unwrap();
        lane.execute_for_test(&minimum, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 4).unwrap(), u64::MAX - 1);

        let unsigned_minimum =
            Instruction::decode(0x0000_0016_0c16_7217, 0x000f_c600_03ff_e400).unwrap();
        set_pair(&mut lane.registers, 12, u64::MAX - 1).unwrap();
        set_pair(&mut lane.registers, 22, 0x1_0000_0000).unwrap();
        lane.execute_for_test(&unsigned_minimum, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 22).unwrap(), 0x1_0000_0000);

        let subtract_pair =
            Instruction::decode(0x8000_0006_ff04_7c35, 0x002f_e400_0f8e_0200).unwrap();
        lane.execute_for_test(&subtract_pair, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 4).unwrap(), 2);

        let select = Instruction::decode(0x0000_0001_ff0e_7407, 0x000f_c800_0000_0000).unwrap();
        lane.predicates[0] = false;
        lane.execute_for_test(&select, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 14).unwrap(), 1);
        lane.predicates[0] = true;
        lane.execute_for_test(&select, &memory, &mut writes)
            .unwrap();
        assert_eq!(pair(&lane.registers, 14).unwrap(), 0);
    }

    #[test]
    fn cub_setup_subtracts_the_block_start_from_the_output_length() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        // Hopper uses IADD3 with a uniform subtrahend followed by IADD3.X.
        let hopper_low = Instruction::decode(0x8000_0004_0605_7c10, 0x004f_e400_0ff1_e0ff).unwrap();
        let hopper_high =
            Instruction::decode(0x8000_0005_0706_7c10, 0x000f_e400_087f_e4ff).unwrap();
        // B200 and B300 emit UIADD3 and UIADD3.X. RTX 5090 emits UIADD3.64.
        let uniform_low =
            Instruction::decode(0x0000_0006_0406_7290, 0x002f_c800_0ff1_e1ff).unwrap();
        let uniform_high =
            Instruction::decode(0x0000_0007_0507_7290, 0x000f_e400_087f_e5ff).unwrap();
        let uniform_wide =
            Instruction::decode(0x0000_0006_0406_7297, 0x002f_c800_0fff_e1ff).unwrap();

        let block_start = 0x0000_0001_0000_0001;
        for output_length in [0x0000_0002_0000_0000, 0x0000_0002_0000_0003] {
            let remaining = output_length - block_start;
            let mut lane = Lane::default();
            let mut writes = StagedWrites::default();
            set_pair(&mut lane.uniform, 4, block_start).unwrap();
            set_pair(&mut lane.registers, 6, output_length).unwrap();
            for instruction in [hopper_low, hopper_high] {
                lane.execute_for_test(&instruction, &memory, &mut writes)
                    .unwrap();
            }
            assert_eq!(lane.registers[5], remaining as u32);
            assert_eq!(lane.registers[6], (remaining >> 32) as u32);

            for instructions in [&[uniform_low, uniform_high][..], &[uniform_wide][..]] {
                set_pair(&mut lane.uniform, 6, output_length).unwrap();
                for &instruction in instructions {
                    lane.execute_for_test(&instruction, &memory, &mut writes)
                        .unwrap();
                }
                assert_eq!(pair(&lane.uniform, 6).unwrap(), remaining);
            }
        }

        // The released CUB scan later adds three wide uniform operands
        // before issuing a global bulk copy. Preserve carry into bit 32.
        let three_way = Instruction::decode(0x0000_0006_0404_7297, 0x000f_e400_0fff_e008).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.uniform, 4, 0x0000_0001_ffff_fffe).unwrap();
        set_pair(&mut lane.uniform, 6, 3).unwrap();
        set_pair(&mut lane.uniform, 8, 5).unwrap();
        lane.execute_for_test(&three_way, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.uniform, 4).unwrap(), 0x0000_0002_0000_0006);
    }

    #[test]
    fn released_shared_atomics_return_previous_values_and_update_memory() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let decoded = Instruction::decode(0x0040_1004_0300_758d, 0x000e_2400_0184_0406).unwrap();
        let inputs = DispatchInputs {
            instruction: &decoded.instruction,
            constants: &Default::default(),
            memory: &memory,
            block_coordinates: [0; 3],
            block_dimensions: [1; 3],
            thread_local_memory: ThreadLocalLayout::default(),
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_rank: 0,
            cluster_ctas: 1,
            exited_lanes: 0,
        };
        let mut lane = Lane::default();
        lane.registers[3] = 0;
        set_pair(&mut lane.registers, 4, 5).unwrap();
        set_pair(&mut lane.registers, 6, 7).unwrap();
        let mut shared = vec![0; 0x4020];
        shared[0x4010..0x4018].copy_from_slice(&5u64.to_le_bytes());
        let mut writes = StagedWrites::default();
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert!(lane.predicates[2]);
        assert_eq!(
            u64::from_le_bytes(shared[0x4010..0x4018].try_into().unwrap()),
            7
        );

        set_pair(&mut lane.registers, 6, 9).unwrap();
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert!(!lane.predicates[2]);
        assert_eq!(
            u64::from_le_bytes(shared[0x4010..0x4018].try_into().unwrap()),
            7
        );

        let returned_wide_cas =
            Instruction::decode(0x0000_0004_0306_738d, 0x000e_2800_0000_0406).unwrap();
        let cas_inputs = DispatchInputs {
            instruction: &returned_wide_cas.instruction,
            ..inputs
        };
        lane.registers[3] = 0x4010;
        set_pair(&mut lane.registers, 4, 5).unwrap();
        set_pair(&mut lane.registers, 6, 9).unwrap();
        shared[0x4010..0x4018].copy_from_slice(&5u64.to_le_bytes());
        lane.execute(&cas_inputs, 0, &mut writes, &mut shared)
            .unwrap();
        assert_eq!(pair(&lane.registers, 6).unwrap(), 5);
        assert_eq!(
            u64::from_le_bytes(shared[0x4010..0x4018].try_into().unwrap()),
            9
        );

        // ATOMS.POPC.INC.32 RZ, [UR4+0x410] discards the previous value.
        let increment = Instruction::decode(0x0004_1000_ffff_7f8c, 0x000f_f400_0d80_0004).unwrap();
        let increment_inputs = DispatchInputs {
            instruction: &increment.instruction,
            ..inputs
        };
        lane.uniform[4] = 0x1000;
        lane.registers[usize::from(ZERO_REGISTER)] = 0x2000;
        shared[0x1410..0x1414].copy_from_slice(&7u32.to_le_bytes());
        lane.execute(&increment_inputs, 0, &mut writes, &mut shared)
            .unwrap();
        lane.execute(&increment_inputs, 0, &mut writes, &mut shared)
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(shared[0x1410..0x1414].try_into().unwrap()),
            9
        );
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);

        // The libcu++ small tests use returned signed extrema and exchange.
        let atomics = [
            (
                0x0000_0003_ff00_798c,
                0x000e_2800_0900_0204,
                -2i32,
                -5i32,
                -2i32,
            ),
            (0x0000_0003_ff00_798c, 0x000e_2800_0880_0204, -10, -2, -10),
            (0x0000_00ff_ff00_798c, 0x000e_2800_0c00_0004, 0, -10, 0),
        ];
        shared[0x1000..0x1004].copy_from_slice(&(-5i32).to_le_bytes());
        for (low, high, value, expected_previous, expected_shared) in atomics {
            let decoded = Instruction::decode(low, high).unwrap();
            let inputs = DispatchInputs {
                instruction: &decoded.instruction,
                ..inputs
            };
            lane.registers[3] = value as u32;
            lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
            assert_eq!(lane.registers[0] as i32, expected_previous);
            assert_eq!(
                i32::from_le_bytes(shared[0x1000..0x1004].try_into().unwrap()),
                expected_shared
            );
        }

        // Unsigned extrema must compare the same bit pattern differently.
        for (high, expected_shared) in [
            (0x000e_2800_0900_0004, u32::MAX - 1),
            (0x000e_2800_0880_0004, 3),
        ] {
            let decoded = Instruction::decode(0x0000_0003_ff00_798c, high).unwrap();
            let inputs = DispatchInputs {
                instruction: &decoded.instruction,
                ..inputs
            };
            shared[0x1000..0x1004].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
            lane.registers[3] = 3;
            lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
            assert_eq!(lane.registers[0], u32::MAX - 1);
            assert_eq!(
                u32::from_le_bytes(shared[0x1000..0x1004].try_into().unwrap()),
                expected_shared
            );
        }

        // A uniform-addressed exchange can return the old value in the
        // same registers as its replacement, including all four words.
        for (mode, width) in [(0x0c00_0404, 8), (0x0c00_0804, 16)] {
            let op = Instruction::decode(0x0000_0004_ff04_798c, mode).unwrap();
            let exchange = DispatchInputs {
                instruction: &op.instruction,
                ..inputs
            };
            let old = 0x11223344_55667788_99aabbcc_ddeeff00u128.to_le_bytes();
            let replacement = 0x01234567_89abcdef_12345678_76543210u128.to_le_bytes();
            shared[0x1000..0x1010].copy_from_slice(&old);
            load_register_bytes(&mut lane.registers[4..], &replacement, false);
            lane.uniform[4] = 0x1004;
            assert!(lane
                .execute(&exchange, 0, &mut writes, &mut shared)
                .is_err());
            assert_eq!(shared[0x1000..0x1010], old);
            lane.uniform[4] = 0x1000;
            lane.execute(&exchange, 0, &mut writes, &mut shared)
                .unwrap();
            let mut returned = [0; 16];
            store_register_bytes(&lane.registers, 4, &mut returned);
            assert_eq!(returned[..width], old[..width]);
            assert_eq!(returned[width..], replacement[width..]);
            assert_eq!(shared[0x1000..0x1000 + width], replacement[..width]);
            assert_eq!(shared[0x1000 + width..0x1010], old[width..]);
        }

        let and = Instruction::decode(0x0000_0003_04ff_038c, 0x0005_e200_0280_0000).unwrap();
        let inputs = DispatchInputs {
            instruction: &and.instruction,
            ..inputs
        };
        lane.registers[4] = 0x1000;
        lane.registers[3] = 0b1010;
        shared[0x1000..0x1004].copy_from_slice(&0b1100u32.to_le_bytes());
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert_eq!(lane.registers[usize::from(ZERO_REGISTER)], 0);
        assert_eq!(
            u32::from_le_bytes(shared[0x1000..0x1004].try_into().unwrap()),
            0b1000
        );
    }

    #[test]
    fn query_global_space_excludes_local_and_shared_windows() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let decoded = Instruction::decode(0x0000_0000_02ff_73aa, 0x000e_6200_0002_0100).unwrap();
        let inputs = DispatchInputs {
            instruction: &decoded.instruction,
            constants: &Default::default(),
            memory: &memory,
            block_coordinates: [0; 3],
            block_dimensions: [1; 3],
            thread_local_memory: ThreadLocalLayout {
                window: Some(0x2000),
                ..Default::default()
            },
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_rank: 0,
            cluster_ctas: 1,
            exited_lanes: 0,
        };
        let mut lane = Lane::default();
        let mut shared = vec![];
        let mut writes = StagedWrites::default();
        for (address, global) in [
            (0x1000u64, true),
            (0x2010, false),
            (0xffff_ffff_0000_0010, false),
        ] {
            set_pair(&mut lane.registers, 2, address).unwrap();
            lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
            assert_eq!(lane.predicates[1], global);
        }

        let decoded = Instruction::decode(0x0000_0000_10ff_73aa, 0x000f_6200_0000_0700).unwrap();
        let inputs = DispatchInputs {
            instruction: &decoded.instruction,
            cluster_ctas: 2,
            ..inputs
        };
        for (address, cluster_shared) in [
            (0xffff_ffff_0000_0010, true),
            (0xffff_ffff_0100_0010, true),
            (0xffff_ffff_0200_0010, false),
            (0x1000, false),
        ] {
            set_pair(&mut lane.registers, 16, address).unwrap();
            lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
            assert_eq!(lane.predicates[0], cluster_shared);
        }
    }

    #[test]
    fn released_topk_uniform_float_to_unsigned_truncates() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let decoded = Instruction::decode(0x0000_0004_0005_725c, 0x000f_c600_0821_f000).unwrap();
        let mut lane = Lane::default();
        lane.uniform[4] = 19.75f32.to_bits();
        lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[5], 19);
        lane.uniform[4] = 0.75f32.to_bits();
        lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[5], 0);
    }

    #[test]
    fn released_topk_uniform_logic_uses_the_uniform_bank() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // @!UP1 ULOP3.LUT UR6, URZ, UR17, URZ, 0x33, !UPT.
        let decoded = Instruction::decode(0x0000_0011_ff06_9292, 0x000f_c800_0f8e_33ff).unwrap();
        let mut lane = Lane::default();
        lane.uniform[17] = 1;
        lane.uniform_predicates[1] = true;
        lane.predicates[1] = false;
        assert!(!lane.enabled(decoded));
        assert_eq!(lane.uniform[6], 0);

        lane.uniform_predicates[1] = false;
        lane.predicates[1] = true;
        assert!(lane.enabled(decoded));
        lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[6], !1);

        // ULOP3.LUT UR4, UR4, 0x80000000, URZ, 0x3c, !UPT.
        let xor = Instruction::decode(0x8000_0000_0404_7892, 0x004f_c800_0f8e_3cff).unwrap();
        lane.uniform[4] = 0x1234_5678;
        lane.execute_for_test(&xor, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0x9234_5678);
        lane.execute_for_test(&xor, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0x1234_5678);

        // ULOP3.LUT UR4, UR4, UR9, URZ, 0xc0, !UPT.
        let and = Instruction::decode(0x0000_0009_0404_7292, 0x000f_e200_0f8e_c0ff).unwrap();
        lane.uniform[4] = 0xf0f0;
        lane.uniform[9] = 0x0ff0;
        lane.execute_for_test(&and, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0x00f0);

        // ULOP3.LUT UR4, UR4, 0x80000000, UR5, 0x60, !UPT.
        let and_xor = Instruction::decode(0x8000_0000_0404_7892, 0x004f_e200_0f8e_6005).unwrap();
        lane.uniform[4] = 0xf0f0_1234;
        lane.uniform[5] = 0x0f0f_ffff;
        lane.execute_for_test(&and_xor, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0x8000_1234);
    }

    #[test]
    fn released_merge_no_unroll_uniform_forms() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let decoded = Instruction::decode(0x0000_0009_2806_7292, 0x000f_e200_0f8e_c0ff).unwrap();
        let mut lane = Lane::default();
        for (left, right, expected) in [
            (0xf0f0_u32, 0x0ff0_u32, 0x00f0_u32),
            (u32::MAX, 0x8000_0001, 0x8000_0001),
            (0, u32::MAX, 0),
        ] {
            lane.uniform[40] = left;
            lane.uniform[9] = right;
            lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[6], expected);
        }

        let max_unsigned =
            Instruction::decode(0x0000_0007_0c09_724a, 0x000f_e200_0ffe_0000).unwrap();
        for (left, right, expected) in [(3u32, 7u32, 7u32), (u32::MAX, 1, u32::MAX)] {
            lane.uniform[12] = left;
            lane.uniform[7] = right;
            lane.execute_for_test(&max_unsigned, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[9], expected);
        }
    }

    #[test]
    fn released_reduce_nondeterministic_zero_high_shift() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let instruction =
            Instruction::decode(0x0000_0006_0909_7c19, 0x000f_e400_0801_02ff).unwrap();
        let mut lane = Lane::default();
        for (shift, expected) in [(0, 0), (8, 0x12), (32, 0x1234_5679), (63, 0x8000_0000)] {
            lane.registers[9] = 0x1234_5679;
            lane.uniform[6] = shift;
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[9], expected);
        }
    }

    #[test]
    fn bulk_copy_preserves_peer_writes_and_the_prefix_before_a_fault() {
        let model = Model::RTX_5090;
        let bar = Bar2::new(
            allocate_framebuffer(model.framebuffer_bytes()).unwrap(),
            model,
        );
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // Start 16 bytes before a page boundary. The prefix crosses a
        // completely clean page before reaching the page with staged data.
        let prefix = 2 * STAGING_PAGE_BYTES;
        let source = 0x1f_fff0 - prefix as u64;
        let mut grid =
            Grid::new(0, Default::default(), [1; 3], [1; 3], prefix + 32, [1; 3]).unwrap();
        let mut peer = grid.writes.share();
        let store = Instruction::decode(0x0000_0004_0800_73ba, 0x0800_0406).unwrap();
        let load = Instruction::decode(0x0000_0008_0400_73ba, 0x0800_0206).unwrap();

        // The first 16 bytes fit. The second unit must fail without wrapping.
        grid.ctas[0].shared.fill(0xab);
        let lane = &mut grid.ctas[0].lanes[0];
        set_pair(&mut lane.uniform, 4, u64::MAX - 15).unwrap();
        lane.uniform[6] = 2;
        grid.dispatch = Some((grid.ctas[0].dispatch().unwrap(), store));
        let error = grid.step(&memory, &mut 1).unwrap_err();
        assert_eq!(error.to_string(), "Bulk copy destination wraps");
        assert_eq!(peer.read(u64::MAX - 3), Some((0xabab_abab, 0xf)));
        assert_eq!(peer.read(0), None);

        // Retry across pages, then read a clean prefix and the staged tail.
        // The last 16 bytes have no backing mapping at all.
        let lane = &mut grid.ctas[0].lanes[0];
        set_pair(&mut lane.uniform, 4, 0x1f_fff0).unwrap();
        lane.uniform[6] = 257;
        grid.ctas[0].shared[4096..4112].fill(0xcd);
        assert!(!grid.step(&memory, &mut 1).unwrap());
        assert_eq!(peer.read(0x20_0ffc), Some((0xcdcd_cdcd, 0xf)));
        assert_eq!(peer.read(0x20_1000), None);
        peer.stage_subword(0x1f_ffff, &[0x12]).unwrap();
        memory.write(source, &vec![0x34; prefix]).unwrap();
        let lane = &mut grid.ctas[0].lanes[0];
        set_pair(&mut lane.uniform, 4, source).unwrap();
        lane.uniform[6] = ((prefix + 32) / 16) as u32;
        grid.dispatch = Some((grid.ctas[0].dispatch().unwrap(), load));
        assert!(!grid.step(&memory, &mut 1).unwrap());
        let shared = &grid.ctas[0].shared;
        assert!(shared[..prefix].iter().all(|&byte| byte == 0x34));
        assert_eq!(&shared[prefix..prefix + 15], &[0xab; 15]);
        assert_eq!(shared[prefix + 15], 0x12);
        assert_eq!(&shared[prefix + 16..], &[0xab; 16]);
        assert_eq!(grid.ctas[0].lanes[0].completed_bulk_copy_bytes, prefix + 32);
    }

    #[test]
    fn cub_masked_bulk_store_writes_only_selected_bytes() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let decoded = Instruction::decode(0x0000_0004_0600_73ba, 0x0005_e200_0810_0407).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.uniform, 4, 0x2000).unwrap();
        lane.uniform[6] = 16;
        lane.uniform[7] = 0x800f_0001;
        let mut shared = [0; 32];
        shared[16..32].copy_from_slice(b"abcdefghijklmnop");
        let inputs = DispatchInputs {
            instruction: &decoded.instruction,
            constants: &Default::default(),
            memory: &memory,
            block_coordinates: [0; 3],
            block_dimensions: [1; 3],
            thread_local_memory: ThreadLocalLayout::default(),
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_rank: 0,
            cluster_ctas: 1,
            exited_lanes: 0,
        };
        let mut writes = StagedWrites::default();
        lane.execute(&inputs, 0, &mut writes, &mut shared).unwrap();
        assert_eq!(
            writes.read(0x2000),
            Some((u32::from_le_bytes(*b"abcd"), 0xf))
        );
        assert_eq!(writes.read(0x2004), None);
        assert_eq!(writes.read(0x2008), None);
        assert_eq!(writes.read(0x200c), Some((u32::from(b'p') << 24, 0x8)));

        // The low half of the SASS control counts 16-byte chunks; the
        // byte mask in the high half applies to each chunk.
        set_pair(&mut lane.uniform, 4, 0x4000).unwrap();
        lane.uniform[6] = 0;
        lane.uniform[7] = 0x000f_0002;
        shared[..16].copy_from_slice(b"ABCDEFGHIJKLMNOP");
        let mut repeated = StagedWrites::default();
        lane.execute(&inputs, 0, &mut repeated, &mut shared)
            .unwrap();
        assert_eq!(
            repeated.read(0x4000),
            Some((u32::from_le_bytes(*b"ABCD"), 0xf))
        );
        assert_eq!(
            repeated.read(0x4010),
            Some((u32::from_le_bytes(*b"abcd"), 0xf))
        );
        assert_eq!(repeated.read(0x4004), None);

        let unmasked = Instruction::decode(0x0000_0006_0500_73ba, 0x0003_e200_0800_0404).unwrap();
        lane.uniform[4] = 2; // two 16-byte units
        lane.uniform[5] = 0;
        set_pair(&mut lane.uniform, 6, 0x3000).unwrap();
        shared[..16].copy_from_slice(b"ABCDEFGHIJKLMNOP");
        let inputs = DispatchInputs {
            instruction: &unmasked.instruction,
            constants: &Default::default(),
            memory: &memory,
            block_coordinates: [0; 3],
            block_dimensions: [1; 3],
            thread_local_memory: ThreadLocalLayout::default(),
            texture_headers: TexturePool::default(),
            texture_header_version: 0,
            cluster_rank: 0,
            cluster_ctas: 1,
            exited_lanes: 0,
        };
        let mut whole = StagedWrites::default();
        lane.execute(&inputs, 0, &mut whole, &mut shared).unwrap();
        assert_eq!(
            whole.read(0x3000),
            Some((u32::from_le_bytes(*b"ABCD"), 0xf))
        );
        assert_eq!(
            whole.read(0x301c),
            Some((u32::from_le_bytes(*b"mnop"), 0xf))
        );

        // The released CUB instruction at 0x7a50 is guarded by UP0. The
        // ordinary P0 intentionally disagrees in both cases.
        let program = 0x3000;
        let low = 0x0000_0006_0500_03bau64;
        let high = 0x0005_e200_0810_0404u64;
        memory.write(program, &low.to_le_bytes()).unwrap();
        memory.write(program + 8, &high.to_le_bytes()).unwrap();
        for enabled in [false, true] {
            let mut grid =
                Grid::new(program, Default::default(), [1; 3], [1; 3], 32, [1; 3]).unwrap();
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[4] = 0x000f_0001;
            lane.uniform[5] = 16;
            set_pair(&mut lane.uniform, 6, 0x2000).unwrap();
            lane.predicates[0] = !enabled;
            lane.uniform_predicates[0] = enabled;
            grid.ctas[0].shared[16..32].copy_from_slice(b"abcdefghijklmnop");
            assert!(!grid.step(&memory, &mut 1).unwrap());
            assert_eq!(grid.writes.read(0x2000).is_some(), enabled);
        }
    }

    #[test]
    fn gb202_cub_warp_scan_adds_immediate_to_uniform_pair() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        for (encoding, control, source, expected) in [
            // Exercise a carry into the high word with both stock-driver encodings.
            (
                0x0000_0040_2e04_7897,
                0x000f_e200_0fff_e0ff,
                46,
                0x0000_0002_0000_0020,
            ),
            (
                0x0000_0050_2e04_7897,
                0x000f_e200_0fff_e0ff,
                46,
                0x0000_0002_0000_0030,
            ),
            // The RTX 5090 probe sign-extends -1 before adding it in place.
            (
                0xffff_ffff_0404_7897,
                0x000f_c800_0fff_e0ff,
                4,
                0x0000_0001_ffff_ffdf,
            ),
            (
                0xffff_ffff_0404_7897,
                0x000f_c800_0fff_e1ff,
                4,
                0xffff_fffe_0000_001f,
            ),
        ] {
            let instruction = Instruction::decode(encoding, control).unwrap();
            let mut lane = Lane::default();
            set_pair(&mut lane.uniform, source, 0x0000_0001_ffff_ffe0).unwrap();
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.uniform, 4).unwrap(), expected);
        }

        // The segmented-reduce bounds check subtracts three and compares the
        // wrapped result with unsigned -2. Lanes can disagree even on UP1.
        let mut grid = Grid::new(0, Default::default(), [1; 3], [5, 1, 1], 0, [1; 3]).unwrap();
        for (index, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
            set_pair(&mut lane.uniform, 4, index as u64).unwrap();
            lane.uniform_predicates[1] = index != 2;
        }
        let add = Instruction::decode(0xffff_fffd_0408_1897, 0x001f_c800_0fff_e0ff).unwrap();
        let compare = Instruction::decode(0xffff_fffe_0800_788c, 0x000f_d200_0bf1_6070).unwrap();
        for instruction in [add, compare] {
            grid.dispatch = Some((grid.ctas[0].dispatch().unwrap(), instruction));
            assert!(!grid.step(&memory, &mut 2).unwrap());
            assert!(!grid.step(&memory, &mut 3).unwrap());
        }
        for (lane, expected) in grid.ctas[0]
            .lanes
            .iter()
            .zip([u64::MAX - 2, u64::MAX - 1, 0, 0, 1])
        {
            assert_eq!(pair(&lane.uniform, 8).unwrap(), expected);
            assert_eq!(lane.uniform_predicates[0], expected >= u64::MAX - 1);
            assert_eq!(lane.pc, 2);
        }
    }

    #[test]
    fn released_libcupp_hierarchy_preserves_uniform_conversion_and_multiply_rounding() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();

        let unsigned_zero =
            Instruction::decode(0x0000_0004_0005_725e, 0x004f_e200_0820_d000).unwrap();
        lane.uniform[4] = 0x8000_0001;
        lane.execute_for_test(&unsigned_zero, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[5], 2_147_483_648.0f32.to_bits());

        let unsigned_nearest =
            Instruction::decode(0x0000_0004_0006_725e, 0x002f_c800_0820_1000).unwrap();
        lane.uniform[4] = 0x0100_0003;
        lane.execute_for_test(&unsigned_nearest, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[6], 16_777_220.0f32.to_bits());

        let multiply = Instruction::decode(0x0000_0005_0304_7c20, 0x000f_cc00_0840_c000).unwrap();
        lane.registers[3] = 0x3f80_0001;
        lane.uniform[5] = 1.5f32.to_bits();
        lane.execute_for_test(&multiply, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.registers[4], 0x3fc0_0001);

        let uniform_multiply =
            Instruction::decode(0x0000_0006_0505_7256, 0x004f_e200_0840_0000).unwrap();
        lane.uniform[5] = 1.5f32.to_bits();
        lane.uniform[6] = 2.0f32.to_bits();
        lane.execute_for_test(&uniform_multiply, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[5], 3.0f32.to_bits());

        let float_to_unsigned =
            Instruction::decode(0x0000_0005_0005_725c, 0x000f_e200_0820_f000).unwrap();
        lane.uniform[5] = 3.75f32.to_bits();
        lane.execute_for_test(&float_to_unsigned, &memory, &mut writes)
            .unwrap();
        assert_eq!(lane.uniform[5], 3);
    }

    #[test]
    fn gb202_cub_warp_scan_compares_uniform_pairs_and_saves_predicates() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let mut writes = StagedWrites::default();

        let greater = Instruction::decode(0x0000_0004_0a00_728c, 0x000f_e200_0bf1_4070).unwrap();
        let less_or_equal =
            Instruction::decode(0x0000_0008_0c00_728c, 0x000f_e200_0c75_3470).unwrap();
        let save = Instruction::decode(0x0000_0004_ff30_7883, 0x000f_e200_0800_0000).unwrap();
        let not_equal = Instruction::decode(0xffff_fffc_2600_788c, 0x000f_e200_0bf1_5070).unwrap();

        let low_word_max = u64::from(u32::MAX);
        set_pair(&mut lane.uniform, 4, low_word_max).unwrap();
        set_pair(&mut lane.uniform, 8, low_word_max).unwrap();
        for (gt_left, le_left, expected) in [
            (1 << 32, 1 << 32, 0),
            (1 << 32, low_word_max, 4),
            (low_word_max, 1 << 32, 4),
        ] {
            set_pair(&mut lane.uniform, 10, gt_left).unwrap();
            set_pair(&mut lane.uniform, 12, le_left).unwrap();
            lane.uniform_predicates[1] = true;
            for instruction in [greater, less_or_equal, save] {
                lane.execute_for_test(&instruction, &memory, &mut writes)
                    .unwrap();
            }
            assert_eq!(lane.uniform[48], expected);
        }

        for (left, expected) in [(u64::MAX - 3, false), (low_word_max - 3, true)] {
            set_pair(&mut lane.uniform, 38, left).unwrap();
            lane.execute_for_test(&not_equal, &memory, &mut writes)
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }
    }

    #[test]
    fn cuda_sample_instruction_forms_execute_with_expected_values() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let float_or = Instruction::decode(0x0000_0007_0400_720b, 0x008f_e200_0072_1400).unwrap();
        for (left, right, incoming, expected) in [
            (1.0f32, 2.0f32, false, true),
            (2.0, 1.0, false, false),
            (2.0, 1.0, true, true),
            (f32::NAN, 1.0, false, false),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = left.to_bits();
            lane.registers[7] = right.to_bits();
            lane.predicates[0] = incoming;
            lane.execute_for_test(&float_or, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
        assert!(Instruction::decode(0x0000_0007_0400_720b, 0x008f_e200_0072_1401).is_err());

        let float_le_unordered =
            Instruction::decode(0x0000_0007_0400_720b, 0x000f_e200_00f2_b000).unwrap();
        for (left, right, incoming, expected) in [
            (1.0f32, 2.0f32, true, true),
            (2.0, 1.0, true, false),
            (f32::NAN, 1.0, true, true),
            (1.0, 2.0, false, false),
        ] {
            let mut lane = Lane::default();
            lane.registers[4] = left.to_bits();
            lane.registers[7] = right.to_bits();
            lane.predicates[1] = incoming;
            lane.execute_for_test(&float_le_unordered, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
        assert!(Instruction::decode(0x0000_0007_0400_720b, 0x000f_e200_00f2_b001).is_err());

        let predicates_from_byte =
            Instruction::decode(0x0000_0006_2700_7804, 0x000f_c600_0000_1000).unwrap();
        for (byte, first, second) in [(0x02u32, true, false), (0x04, false, true)] {
            let mut lane = Lane::default();
            lane.registers[39] = byte << 8;
            lane.predicates[0] = true;
            lane.predicates[3] = true;
            lane.execute_for_test(&predicates_from_byte, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], first);
            assert_eq!(lane.predicates[2], second);
            assert!(lane.predicates[0] && lane.predicates[3]);
        }
        let predicates_from_low_byte =
            Instruction::decode(0x0000_0006_2700_7804, 0x000f_c600_0000_0000).unwrap();
        let mut lane = Lane::default();
        lane.registers[39] = 0x06;
        lane.execute_for_test(
            &predicates_from_low_byte,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert!(lane.predicates[1] && lane.predicates[2]);
        for (byte, source) in [(2u32, 0x0006_0000), (3, 0x0600_0000)] {
            let instruction = Instruction::decode(
                0x0000_0006_0a00_7804,
                0x000f_e400_0000_0000 | (u64::from(byte) << 12),
            )
            .unwrap();
            let mut lane = Lane::default();
            lane.registers[10] = source;
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert!(lane.predicates[1] && lane.predicates[2]);
        }
        assert!(Instruction::decode(0x0000_0006_2700_7804, 0x000f_c600_0000_4000).is_err());

        let compare = (0x0000_00ff_0600_728c, 0x001f_d600_0bf0_6270);
        let minimum = (0x0000_0004_0808_0285, 0x002f_cc00_0bff_e400);
        for (value, enabled) in [(-1i32, false), (0, true), (1, true)] {
            let mut grid = Grid::new(0, Default::default(), [1; 3], [1; 3], 0, [1; 3]).unwrap();
            grid.entry_instructions[0] = Some(CachedInstruction::Encoded {
                low: compare.0,
                high: compare.1,
            });
            grid.entry_instructions[1] = Some(CachedInstruction::Encoded {
                low: minimum.0,
                high: minimum.1,
            });
            let lane = &mut grid.ctas[0].lanes[0];
            lane.uniform[6] = value as u32;
            set_pair(&mut lane.uniform, 8, 10).unwrap();
            set_pair(&mut lane.uniform, 4, 5).unwrap();
            lane.predicates[0] = !enabled;
            lane.uniform_predicates[0] = !enabled;
            grid.step(&memory, &mut 1).unwrap();
            assert_eq!(grid.ctas[0].lanes[0].uniform_predicates[0], enabled);
            grid.step(&memory, &mut 1).unwrap();
            assert_eq!(
                pair(&grid.ctas[0].lanes[0].uniform, 8).unwrap(),
                if enabled { 5 } else { 10 }
            );
        }

        let signed_shift =
            Instruction::decode(0x0000_0003_4a04_7819, 0x100f_e400_0000_104b).unwrap();
        for value in [i64::MIN, -1, 0, 0x1234_5678_9abc_def0] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 74, value as u64).unwrap();
            lane.execute_for_test(&signed_shift, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[4], (value >> 3) as u32);
        }

        let convert = Instruction::decode(0x0000_0020_0002_7312, 0x000e_2400_0030_1800).unwrap();
        let convert_uniform =
            Instruction::decode(0x0000_0004_0012_7d12, 0x010f_2200_0830_1800).unwrap();
        for (value, expected) in [
            (0u64, 0.0f64),
            ((1u64 << 53) + 1, (1u64 << 53) as f64),
            (u64::MAX, 18_446_744_073_709_551_616.0),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 32, value).unwrap();
            lane.execute_for_test(&convert, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 2).unwrap(), expected.to_bits());
            set_pair(&mut lane.uniform, 4, value).unwrap();
            lane.execute_for_test(&convert_uniform, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 18).unwrap(), expected.to_bits());
        }
        let convert_signed =
            Instruction::decode(0x0000_0052_0010_7312, 0x0000_2200_0030_1c00).unwrap();
        for value in [i64::MIN, -((1i64 << 53) + 1), -1, 0, i64::MAX] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 82, value as u64).unwrap();
            lane.execute_for_test(&convert_signed, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 16).unwrap(), (value as f64).to_bits());
        }

        let narrow = Instruction::decode(0x0000_0006_0006_7310, 0x001e_2400_0030_1000).unwrap();
        for (input, expected) in [
            (1.0f64 + 2.0f64.powi(-24), 1.0f32),
            (
                1.0f64 + 3.0f64 * 2.0f64.powi(-24),
                f32::from_bits(0x3f80_0002),
            ),
            (-2.5f64, -2.5f32),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 6, input.to_bits()).unwrap();
            lane.execute_for_test(&narrow, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[6], expected.to_bits());
        }

        for (low, high, expected) in [
            (0x4000_0019_1a0b_7209, 0x000f_c600_0780_0200, 3.0f32),
            (0x0000_0019_1a0b_7209, 0x000f_c600_0780_0000, -2.0f32),
        ] {
            let minmax = Instruction::decode(low, high).unwrap();
            let mut lane = Lane::default();
            lane.registers[26] = (-2.0f32).to_bits();
            lane.registers[25] = (-3.0f32).to_bits();
            lane.execute_for_test(&minmax, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[11], expected.to_bits());
        }

        let reciprocal = Instruction::decode(0x0000_0003_0005_7308, 0x000e_2400_0000_1800).unwrap();
        for (input, expected) in [(2.0f64, 0.5f64), (-4.0, -0.25)] {
            let mut lane = Lane::default();
            lane.registers[3] = (input.to_bits() >> 32) as u32;
            lane.execute_for_test(&reciprocal, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[5], (expected.to_bits() >> 32) as u32);
        }

        let immediate_fma =
            Instruction::decode(0x3ff0_0000_0206_742b, 0x001e_2400_0000_0104).unwrap();
        let register_fma =
            Instruction::decode(0x0000_0006_0606_722b, 0x001e_2400_0000_0006).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 2, 1.5f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 4, 0.5f64.to_bits()).unwrap();
        lane.execute_for_test(&immediate_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 6).unwrap(), 0.25f64.to_bits());
        lane.execute_for_test(&register_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 6).unwrap(), 0.3125f64.to_bits());
        // 1 + 2^-53 lies halfway between two doubles. Negative input
        // distinguishes round toward zero from round toward minus infinity.
        for (mode, up, down) in [(0, 0, 0), (0x4000, 0, 1), (0x8000, 1, 0), (0xc000, 0, 0)] {
            let fma = Instruction::decode(0x0000_0004_0804_722b, mode | 0x0c).unwrap();
            for (sign, extra) in [(1.0_f64, up), (-1.0, down)] {
                let mut inputs = Lane::default();
                set_pair(&mut inputs.registers, 8, (f64::EPSILON / 2.0).to_bits()).unwrap();
                for reg in [4, 12] {
                    set_pair(&mut inputs.registers, reg, sign.to_bits()).unwrap();
                }
                inputs
                    .execute_for_test(&fma, &memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(pair(&inputs.registers, 4).unwrap(), sign.to_bits() + extra);
            }
        }
        let wide_register_fma =
            Instruction::decode(0x0000_0044_0644_722b, 0x0010_6400_0000_0006).unwrap();
        set_pair(&mut lane.registers, 68, 2.0f64.to_bits()).unwrap();
        lane.execute_for_test(&wide_register_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 68).unwrap(), 0.9375f64.to_bits());

        let negative_register_fma =
            Instruction::decode(0x8000_0006_0808_722b, 0x0010_a400_0000_0062).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 8, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 6, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 98, 10.0f64.to_bits()).unwrap();
        lane.execute_for_test(
            &negative_register_fma,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert_eq!(pair(&lane.registers, 8).unwrap(), 4.0f64.to_bits());

        let immediate_multiply_negative_addend =
            Instruction::decode(0x4000_0000_0808_882b, 0x000e_2400_0000_0868).unwrap();
        assert_eq!(immediate_multiply_negative_addend.predicate, 0);
        assert!(immediate_multiply_negative_addend.inverted);
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 8, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 104, 5.0f64.to_bits()).unwrap();
        lane.execute_for_test(
            &immediate_multiply_negative_addend,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert_eq!(pair(&lane.registers, 8).unwrap(), 1.0f64.to_bits());

        let negative_immediate_fma =
            Instruction::decode(0x3ff0_0000_0608_742b, 0x008e_a400_0000_0816).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 6, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 22, 3.0f64.to_bits()).unwrap();
        lane.execute_for_test(
            &negative_immediate_fma,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert_eq!(pair(&lane.registers, 8).unwrap(), (-5.0f64).to_bits());

        let negative_addend_fma =
            Instruction::decode(0x0000_0014_060e_722b, 0x001e_2200_0000_080a).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 6, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 20, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 10, 4.0f64.to_bits()).unwrap();
        lane.execute_for_test(&negative_addend_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 14).unwrap(), 2.0f64.to_bits());

        let uniform_right_fma =
            Instruction::decode(0x0000_0004_0e62_7c2b, 0x001e_2200_0800_0062).unwrap();
        let uniform_addend_fma =
            Instruction::decode(0x0000_0004_5214_7e2b, 0x001e_2200_0800_000a).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 14, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 98, 4.0f64.to_bits()).unwrap();
        set_pair(&mut lane.uniform, 4, 3.0f64.to_bits()).unwrap();
        lane.execute_for_test(&uniform_right_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 98).unwrap(), 10.0f64.to_bits());
        set_pair(&mut lane.registers, 82, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 10, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.uniform, 4, 4.0f64.to_bits()).unwrap();
        lane.execute_for_test(&uniform_addend_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 20).unwrap(), 10.0f64.to_bits());

        let negative_uniform_fma =
            Instruction::decode(0x8000_0004_0408_7c2b, 0x002e_2400_0800_0006).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 4, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.uniform, 4, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 6, 10.0f64.to_bits()).unwrap();
        lane.execute_for_test(&negative_uniform_fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 8).unwrap(), 4.0f64.to_bits());

        let truncate = Instruction::decode(0x0000_0044_0038_7313, 0x0023_2200_0030_d800).unwrap();
        for (input, expected) in [(1.75f64, 1.0f64), (-1.75, -1.0), (-0.5, -0.0)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 68, input.to_bits()).unwrap();
            lane.execute_for_test(&truncate, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 56).unwrap(), expected.to_bits());
        }

        let scale = Instruction::decode(0x3bf0_0000_0202_7828, 0x001e_2400_0000_0000).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 2, 4.0f64.to_bits()).unwrap();
        lane.execute_for_test(&scale, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(
            pair(&lane.registers, 2).unwrap(),
            (2.0f64).powi(-62).to_bits()
        );
        let multiply = Instruction::decode(0x0000_000e_0806_7228, 0x001e_2400_0000_0000).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 8, 1.5f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 14, 2.0f64.to_bits()).unwrap();
        lane.execute_for_test(&multiply, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 6).unwrap(), 3.0f64.to_bits());

        let nonzero = Instruction::decode(0x0000_00ff_0200_722a, 0x001e_2400_03f2_5000).unwrap();
        for (value, expected) in [
            (0.0f64, false),
            (-0.0, false),
            (1.0, true),
            (f64::NAN, false),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, value.to_bits()).unwrap();
            lane.execute_for_test(&nonzero, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
        let finite = Instruction::decode(0x7ff0_0000_0a00_742a, 0x002f_e200_03f4_d200).unwrap();
        for (value, expected) in [(-3.0f64, true), (f64::INFINITY, false), (f64::NAN, true)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 10, value.to_bits()).unwrap();
            lane.execute_for_test(&finite, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[2], expected);
        }
        let gated_compare =
            Instruction::decode(0x3fe0_0000_1000_742a, 0x000e_e200_00f0_d200).unwrap();
        for (value, input_predicate, expected) in [
            (-0.75f64, false, false),
            (-0.75, true, true),
            (-0.5, true, false),
            (f64::NAN, true, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 16, value.to_bits()).unwrap();
            lane.predicates[1] = input_predicate;
            lane.execute_for_test(&gated_compare, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
        let not_equal = Instruction::decode(0x0000_0006_1000_722a, 0x001e_2600_03f2_d000).unwrap();
        for (left, right, expected) in [
            (1.0f64, 1.0f64, false),
            (1.0, 2.0, true),
            (f64::NAN, 1.0, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 16, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 6, right.to_bits()).unwrap();
            lane.execute_for_test(&not_equal, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
        let unordered_nonzero =
            Instruction::decode(0x0000_00ff_1000_722a, 0x000e_6400_03f2_d000).unwrap();
        for (value, expected) in [(0.0f64, false), (2.0, true), (f64::NAN, true)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 16, value.to_bits()).unwrap();
            lane.execute_for_test(&unordered_nonzero, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[1], expected);
        }
        let greater_unordered =
            Instruction::decode(0x0000_00ff_4400_722a, 0x001e_2400_03f0_c000).unwrap();
        for (value, expected) in [
            (-1.0f64, false),
            (0.0, false),
            (1.0, true),
            (f64::NAN, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 68, value.to_bits()).unwrap();
            lane.execute_for_test(&greater_unordered, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
        let greater_than_one_unordered =
            Instruction::decode(0x3ff0_0000_0200_742a, 0x008e_e400_03f0_c000).unwrap();
        for (value, expected) in [(0.0f64, false), (1.0, false), (2.0, true), (f64::NAN, true)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, value.to_bits()).unwrap();
            lane.execute_for_test(
                &greater_than_one_unordered,
                &memory,
                &mut StagedWrites::default(),
            )
            .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }

        let greater_register =
            Instruction::decode(0x0000_0052_0200_722a, 0x008e_e200_03f0_4000).unwrap();
        for (left, right, expected) in [
            (2.0f64, 1.0f64, true),
            (1.0, 1.0, false),
            (-1.0, 1.0, false),
            (f64::NAN, 1.0, false),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 82, right.to_bits()).unwrap();
            lane.execute_for_test(&greater_register, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }

        let is_nan = Instruction::decode(0x0000_000e_0e00_722a, 0x000e_a400_03f0_8000).unwrap();
        for (value, expected) in [(f64::NAN, true), (1.0, false), (f64::INFINITY, false)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 14, value.to_bits()).unwrap();
            lane.execute_for_test(&is_nan, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }

        let greater_or_equal =
            Instruction::decode(0x0000_005e_6400_722a, 0x008e_e400_03f0_6000).unwrap();
        let greater_or_equal_p2 =
            Instruction::decode(0x0000_005e_6400_722a, 0x0010_7400_03f4_6000).unwrap();
        for (left, right, expected) in [
            (2.0f64, 1.0f64, true),
            (1.0, 1.0, true),
            (-1.0, 1.0, false),
            (f64::NAN, 1.0, false),
        ] {
            for (instruction, target) in [(greater_or_equal, 0), (greater_or_equal_p2, 2)] {
                let mut lane = Lane::default();
                set_pair(&mut lane.registers, 100, left.to_bits()).unwrap();
                set_pair(&mut lane.registers, 94, right.to_bits()).unwrap();
                lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(lane.predicates[target], expected);
            }
        }

        let absolute = Instruction::decode(0x0000_0000_ff04_7229, 0x000e_2200_0000_0502).unwrap();
        for value in [-2.5f64, 2.5f64] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, value.to_bits()).unwrap();
            lane.execute_for_test(&absolute, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 4).unwrap(), 2.5f64.to_bits());
        }

        // The released sample kernel uses directed rounding for a double add.
        let round_zero = Instruction::decode(0x0000_0000_0210_7229, 0x0008_2a00_0000_c010).unwrap();
        for (left, right, expected) in [
            (
                1.0f64,
                3.0 * f64::EPSILON / 2.0,
                f64::from_bits(1.0f64.to_bits() + 1),
            ),
            (
                -1.0,
                -3.0 * f64::EPSILON / 2.0,
                f64::from_bits((-1.0f64).to_bits() + 1),
            ),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 16, right.to_bits()).unwrap();
            lane.execute_for_test(&round_zero, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 16).unwrap(), expected.to_bits());
        }

        let truncate = Instruction::decode(0x0000_0002_0002_7311, 0x010f_2400_0030_d900).unwrap();
        for (input, expected) in [
            (2.75f64, 2i64),
            (-2.75, -2),
            (f64::INFINITY, i64::MAX),
            (f64::NEG_INFINITY, i64::MIN),
            (f64::NAN, i64::MIN),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.registers, 2, input.to_bits()).unwrap();
            lane.execute_for_test(&truncate, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 2).unwrap(), expected as u64);
        }

        let subtract_uniform =
            Instruction::decode(0x8000_0004_0404_7e29, 0x000f_e200_0800_0000).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 4, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.uniform, 4, 1.0f64.to_bits()).unwrap();
        lane.execute_for_test(&subtract_uniform, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 4).unwrap(), 2.0f64.to_bits());

        let subtract_from_one =
            Instruction::decode(0x3ff0_0000_0202_7429, 0x000e_2200_0000_0100).unwrap();
        let mut lane = Lane::default();
        set_pair(&mut lane.registers, 2, 3.0f64.to_bits()).unwrap();
        lane.execute_for_test(&subtract_from_one, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 2).unwrap(), (-2.0f64).to_bits());

        let wide_multiply_with_carry =
            Instruction::decode(0xd2e7_470e_190a_7825, 0x000f_e200_008e_040a).unwrap();
        for (carry, expected) in [(false, 4u64), (true, 5)] {
            let mut lane = Lane::default();
            lane.registers[25] = 2;
            set_pair(&mut lane.registers, 10, 4).unwrap();
            lane.predicates[1] = carry;
            lane.execute_for_test(
                &wide_multiply_with_carry,
                &memory,
                &mut StagedWrites::default(),
            )
            .unwrap();
            assert_eq!(
                pair(&lane.registers, 10).unwrap(),
                2 * 0xd2e7_470e + expected
            );
        }

        let uniform_multiply_with_zero_addend =
            Instruction::decode(0x0000_000d_0b08_78a4, 0x000f_e200_0f8e_02ff).unwrap();
        let mut lane = Lane::default();
        lane.uniform[11] = 7;
        lane.execute_for_test(
            &uniform_multiply_with_zero_addend,
            &memory,
            &mut StagedWrites::default(),
        )
        .unwrap();
        assert_eq!(lane.uniform[8], 91);

        let wide_equal_or =
            Instruction::decode(0x0000_0001_0a00_788c, 0x000f_e200_0871_2470).unwrap();
        for (value, input, expected) in [(1u64, false, true), (2, false, false), (2, true, true)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.uniform, 10, value).unwrap();
            lane.uniform_predicates[0] = input;
            lane.execute_for_test(&wide_equal_or, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }

        let wide_multiply_carry_p1 =
            Instruction::decode(0xd2e7_470e_180a_7825, 0x040f_e200_0782_0006).unwrap();
        for (left, addend, expected_carry) in [(2u32, 4u64, false), (u32::MAX, u64::MAX, true)] {
            let mut lane = Lane::default();
            lane.registers[24] = left;
            lane.predicates[0] = true;
            set_pair(&mut lane.registers, 6, addend).unwrap();
            lane.execute_for_test(
                &wide_multiply_carry_p1,
                &memory,
                &mut StagedWrites::default(),
            )
            .unwrap();
            assert_eq!(
                pair(&lane.registers, 10).unwrap(),
                u64::from(left)
                    .wrapping_mul(0xd2e7_470e)
                    .wrapping_add(addend)
            );
            assert_eq!(lane.predicates[1], expected_carry);
            assert!(lane.predicates[0]);
        }

        let wide_multiply =
            Instruction::decode(0xd2e7_470e_0414_78a5, 0x000f_e200_0f82_000e).unwrap();
        let propagate_carry =
            Instruction::decode(0x0000_00ff_ff17_7290, 0x000f_e200_08ff_e4ff).unwrap();
        for (left, addend, expected_carry) in [(2u32, 4u64, false), (u32::MAX, u64::MAX, true)] {
            let mut lane = Lane::default();
            lane.uniform[4] = left;
            set_pair(&mut lane.uniform, 14, addend).unwrap();
            lane.execute_for_test(&wide_multiply, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.uniform, 20).unwrap(),
                u64::from(left)
                    .wrapping_mul(0xd2e7_470e)
                    .wrapping_add(addend)
            );
            assert_eq!(lane.uniform_predicates[1], expected_carry);
            lane.execute_for_test(&propagate_carry, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[23], u32::from(expected_carry));
        }

        let uniform_add =
            Instruction::decode(0x0000_0014_0d20_7290, 0x000f_e200_0ff3_e0ff).unwrap();
        for (left, right, expected, carry) in [(2u32, 3u32, 5u32, false), (u32::MAX, 1, 0, true)] {
            let mut lane = Lane::default();
            lane.uniform[13] = left;
            lane.uniform[20] = right;
            lane.execute_for_test(&uniform_add, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[32], expected);
            assert_eq!(lane.uniform_predicates[1], carry);
        }

        let extended_multiply =
            Instruction::decode(0xd2e7_470e_0514_78a5, 0x000f_e200_088e_0416).unwrap();
        for carry in [false, true] {
            let mut lane = Lane::default();
            lane.uniform[5] = 3;
            set_pair(&mut lane.uniform, 22, 4).unwrap();
            lane.uniform_predicates[1] = carry;
            lane.execute_for_test(&extended_multiply, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(
                pair(&lane.uniform, 20).unwrap(),
                3 * 0xd2e7_470e + 4 + u64::from(carry)
            );
        }

        let parity = Instruction::decode(0x0000_0015_0b1c_7292, 0x004f_e200_0f8e_961b).unwrap();
        let mut lane = Lane::default();
        lane.uniform[11] = 0xaaaa_0000;
        lane.uniform[21] = 0x0f0f_f0f0;
        lane.uniform[27] = 0x5555_ffff;
        lane.execute_for_test(&parity, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[28], 0xf0f0_0f0f);

        let invert = Instruction::decode(0x0000_000c_ff08_7292, 0x000f_e200_0f8e_33ff).unwrap();
        for (source, expected) in [(0u32, u32::MAX), (0x1234_5678, 0xedcb_a987)] {
            let mut lane = Lane::default();
            lane.uniform[12] = source;
            lane.execute_for_test(&invert, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[8], expected);
        }
        assert!(Instruction::decode(0x0000_000c_8008_7292, 0x000f_e200_0f8e_33ff).is_err());
        assert!(Instruction::decode(0x0000_010c_ff08_7292, 0x000f_e200_0f8e_32ff).is_err());

        let forward = Instruction::decode(0x0000_0018_1711_0216, 0x084f_e200_0000_0100).unwrap();
        for (selector, expected) in [
            (0u32, 0x3322_1100),
            (1, 0x4433_2211),
            (2, 0x5544_3322),
            (3, 0x6655_4433),
            (4, 0x3322_1100),
            (7, 0x6655_4433),
        ] {
            let mut lane = Lane::default();
            lane.registers[24] = selector;
            lane.registers[23] = 0x3322_1100;
            lane.registers[0] = 0x7766_5544;
            lane.execute_for_test(&forward, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[17], expected);
        }
        let in_place = Instruction::decode(0x0000_001c_1b1b_0216, 0x004f_e200_0000_011a).unwrap();
        let mut lane = Lane::default();
        lane.registers[28] = 2;
        lane.registers[27] = 0x3322_1100;
        lane.registers[26] = 0x7766_5544;
        lane.execute_for_test(&in_place, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.registers[27], 0x5544_3322);
        assert!(Instruction::decode(0x0000_0018_1711_0216, 0x084f_e200_0000_0200).is_err());

        assert!(matches!(
            Instruction::decode(0xf801_000c_0210_797f, 0x000f_e200_0f12_1806)
                .unwrap()
                .instruction,
            Instruction::StoreGlobal {
                src: 12,
                offset: 0x2000,
                width: 32,
                ..
            }
        ));

        let wide_compare =
            Instruction::decode(0x0000_0004_0c00_728c, 0x000f_d200_0bf1_6070).unwrap();
        let threshold = 0x0020_0000_0000_0001u64;
        for (value, expected) in [
            (threshold - 1, false),
            (threshold, true),
            (threshold + 1, true),
        ] {
            let mut lane = Lane::default();
            set_pair(&mut lane.uniform, 4, threshold).unwrap();
            set_pair(&mut lane.uniform, 12, value).unwrap();
            lane.execute_for_test(&wide_compare, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }
        let signed_wide_compare =
            Instruction::decode(0x0000_000a_0c00_728c, 0x020f_e200_0bf1_6270).unwrap();
        for (left, right, expected) in [(-1i64, 0i64, false), (0, 0, true), (2, 1, true)] {
            let mut lane = Lane::default();
            set_pair(&mut lane.uniform, 12, left as u64).unwrap();
            set_pair(&mut lane.uniform, 10, right as u64).unwrap();
            lane.execute_for_test(&signed_wide_compare, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform_predicates[0], expected);
        }
    }

    #[test]
    fn cub_setup_compares_unsigned_words_and_pairs_with_the_tile_size() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        // B200 and B300 compare the low word, then refine the predicate using the high word.
        let low = Instruction::decode(0x0000_0200_0600_788c, 0x000f_c800_0bf0_6070).unwrap();
        let high = Instruction::decode(0x0000_00ff_0700_728c, 0x000f_d200_0bf0_6100).unwrap();
        // RTX 5090 compares the whole pair in one instruction.
        let wide = Instruction::decode(0x0000_0200_0600_788c, 0x000f_d200_0bf1_6070).unwrap();

        for value in [0, 0x1ff, 0x200, 0x201, 1 << 32, 1 << 63, u64::MAX] {
            let mut lane = Lane::default();
            let mut writes = StagedWrites::default();
            set_pair(&mut lane.uniform, 6, value).unwrap();

            let low_expected = value as u32 >= 0x200;
            let expected = value >= 0x200;
            for (instruction, expected, reset) in [
                (low, low_expected, true),
                (high, expected, false),
                (wide, expected, true),
            ] {
                if reset {
                    lane.uniform_predicates[0] = !expected;
                }
                lane.execute_for_test(&instruction, &memory, &mut writes)
                    .unwrap();
                assert_eq!(lane.uniform_predicates[0], expected, "value {value:#x}");
            }
        }
    }

    #[test]
    fn an_instruction_skipped_by_one_warp_is_decoded_when_enabled() {
        let model = Model::Gb110;
        let backing = 0x20_0000u64;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        bar.write_framebuffer(0x1000, &(backing | 1).to_le_bytes())
            .unwrap();
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();
        let program = 0x3000;

        for (low, high, supported) in [(0x094du64, 0x0380_0000u64, true), (0, 0, false)] {
            memory.write(program, &low.to_le_bytes()).unwrap();
            memory.write(program + 8, &high.to_le_bytes()).unwrap();
            let mut grid =
                Grid::new(program, Default::default(), [1; 3], [64, 1, 1], 0, [1; 3]).unwrap();
            grid.ctas[0].lanes[32].predicates[0] = true;
            let first = grid.ctas[0].dispatch().unwrap();
            assert!(matches!(
                grid.instruction(&memory, first).unwrap().instruction,
                Instruction::Nop
            ));
            let second = grid.ctas[0].dispatch().unwrap();
            let active = grid.instruction(&memory, second);
            if supported {
                assert!(matches!(active.unwrap().instruction, Instruction::Exit(7)));
            } else {
                assert_eq!(active.err().unwrap().kind(), io::ErrorKind::InvalidData);
            }
        }
    }

    #[test]
    fn cub_uniform_branch_uses_the_uniform_predicate() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        for (encoding, inverted) in [
            (0x0000_0001_0028_7547, false),
            (0x0000_0001_0828_7547, true),
        ] {
            let branch = Instruction::decode(encoding, 0x004f_ea00_0b80_0000).unwrap();
            // The stock kernel's branch at 0x90 either falls through to
            // 0xa0 or jumps to 0x140. P0 is deliberately different from UP0.
            let mut grid =
                Grid::new(0x90, Default::default(), [1; 3], [2, 1, 1], 0, [1; 3]).unwrap();
            for (lane, condition) in grid.ctas[0].lanes.iter_mut().zip([false, true]) {
                lane.predicates[0] = !condition;
                lane.uniform_predicates[0] = condition;
            }
            grid.dispatch = Some((grid.ctas[0].dispatch().unwrap(), branch));
            assert!(!grid.step(&memory, &mut 2).unwrap());
            for (lane, condition) in grid.ctas[0].lanes.iter().zip([false, true]) {
                assert_eq!(lane.pc, if condition != inverted { 0x14 } else { 0xa });
            }
        }
    }

    #[test]
    fn cub_shuffle_uses_original_registers_across_slices_and_stays_in_its_warp() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        let threads = WARP_THREADS + 3;
        for (low, high, destination, register_form) in [
            (0x0420_0000_0400_7989, 0x0004_ec00_0000_00ff, 0, false),
            (0x0420_0000_0404_7989, 0x0004_ec00_0000_00ff, 4, false),
            (0x0400_000d_0e0c_7389, 0x0000_6400_0000_0010, 12, true),
        ] {
            let instructions = [
                (0x0000_0000_0006_7919, 0x000e_6200_0000_0000), // S2R R6, SR_LANEID
                (low, high),           // SHFL.UP with immediate or register operands
                (0x794d, 0x0380_0000), // EXIT
            ];
            let mut grid = Grid::new(
                0,
                Default::default(),
                [1; 3],
                [threads as u32, 1, 1],
                0,
                [1; 3],
            )
            .unwrap();
            for (slot, (low, high)) in grid.entry_instructions.iter_mut().zip(instructions) {
                *slot = Some(CachedInstruction::Encoded { low, high });
            }
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[4] = 100 + thread as u32;
                lane.registers[14] = 100 + thread as u32;
                lane.registers[13] = 2;
                lane.registers[16] = (24 << 8) | 2; // Four eight-lane segments, starting at lane two.
            }

            // A five-lane service slice must not consume already shuffled inputs.
            for _ in 0..(threads * instructions.len()).div_ceil(5) {
                grid.step(&memory, &mut 5).unwrap();
            }
            assert_eq!(grid.block, 1);
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let lane_id = thread % WARP_THREADS;
                let (valid, distance) = if register_form {
                    (lane_id % 8 >= 4, 2)
                } else {
                    (lane_id != 0, 1)
                };
                let source = if valid { thread - distance } else { thread };
                assert_eq!(lane.registers[6], lane_id as u32);
                assert_eq!(lane.registers[destination], 100 + source as u32);
                assert_eq!(lane.predicates[0], valid);
            }
        }

        // Released CCCL PSTL: SHFL.DOWN PT, R52, R31, 0x1, R42.
        let down = (0x0820_0000_1f34_7989, 0x001e_2200_000e_002a);
        for bound in [31u32, 3] {
            let mut grid = Grid::new(0, Default::default(), [1; 3], [32, 1, 1], 0, [1; 3]).unwrap();
            for (slot, (low, high)) in grid
                .entry_instructions
                .iter_mut()
                .zip([down, (0x794d, 0x0380_0000)])
            {
                *slot = Some(CachedInstruction::Encoded { low, high });
            }
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[31] = 100 + thread as u32;
                lane.registers[42] = bound;
            }
            let mut budget = 64;
            assert!(grid.step(&memory, &mut budget).unwrap());
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let source = if (thread as u32) < bound {
                    thread + 1
                } else {
                    thread
                };
                assert_eq!(lane.registers[52], 100 + source as u32);
            }
        }

        // Released PSTL scan: SHFL.DOWN P2, R52, R31, R51, R30.
        let register_down = (0x0800_0033_1f34_7389, 0x0000_6400_0004_001e);
        for bound in [31u32, 3] {
            let mut grid = Grid::new(0, Default::default(), [1; 3], [32, 1, 1], 0, [1; 3]).unwrap();
            for (slot, (low, high)) in grid
                .entry_instructions
                .iter_mut()
                .zip([register_down, (0x794d, 0x0380_0000)])
            {
                *slot = Some(CachedInstruction::Encoded { low, high });
            }
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[31] = 100 + thread as u32;
                lane.registers[51] = 2;
                lane.registers[30] = bound;
            }
            let mut budget = 64;
            assert!(grid.step(&memory, &mut budget).unwrap());
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let valid = (thread as u32) + 2 <= bound;
                assert_eq!(
                    lane.registers[52],
                    100 + thread as u32 + u32::from(valid) * 2
                );
                assert_eq!(lane.predicates[2], valid);
            }
        }

        // Released pstl_min_element: SHFL.DOWN PT, R8, R2, 0x1, 0x1f.
        // This encoding keeps both the distance and the bound in the word.
        for bound in [31u32, 3] {
            let mut grid = Grid::new(0, Default::default(), [1; 3], [64, 1, 1], 0, [1; 3]).unwrap();
            grid.entry_instructions[0] = Some(CachedInstruction::Encoded {
                low: 0x0820_0000_0208_7f89 | (u64::from(bound) << 40),
                high: 0x0002_a200_000e_0000,
            });
            grid.entry_instructions[1] = Some(CachedInstruction::Encoded {
                low: 0x794d,
                high: 0x0380_0000,
            });
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[2] = 100 + thread as u32;
            }
            let mut budget = 128;
            assert!(grid.step(&memory, &mut budget).unwrap());
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let valid = ((thread % WARP_THREADS) as u32) < bound;
                let source = thread + usize::from(valid);
                assert_eq!(lane.registers[8], 100 + source as u32);
            }
        }
    }

    #[test]
    fn released_cccl_vote_all_uses_each_warps_original_predicates() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        for missing in [None, Some(7)] {
            let mut grid = Grid::new(0, Default::default(), [1; 3], [64, 1, 1], 0, [1; 3]).unwrap();
            for (slot, (low, high)) in grid.entry_instructions.iter_mut().zip([
                (0x0000_0000_00ff_7806, 0x000f_e200_0000_0000), // Released CCCL VOTE.ALL P0, P0
                (0x794d, 0x0380_0000),
            ]) {
                *slot = Some(CachedInstruction::Encoded { low, high });
            }
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.predicates[0] = Some(thread) != missing;
            }
            let mut budget = 128;
            assert!(grid.step(&memory, &mut budget).unwrap());
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                assert_eq!(lane.predicates[0], missing.is_none() || thread >= 32);
            }
        }
    }

    #[test]
    fn integer_min_max_respects_signedness_and_selection() {
        let model = Model::Gb100;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        // CUB uses immediate operands. NCCL Tests uses register operands to select both bounds.
        for (low, high, src, dst, expected) in [
            (0x0000_0003_0707_7848, 0x000f_ca00_07fe_0100, 7, 7, 3),
            (0x0000_0003_0005_7848, 0x000f_ca00_07fe_0000, 0, 5, u32::MAX),
            (0x0000_0009_0200_7248, 0x0c4f_e400_03fe_0000, 2, 0, 3),
            (
                0x0000_0009_020b_7248,
                0x000f_ca00_07fe_0000,
                2,
                11,
                u32::MAX,
            ),
        ] {
            let instruction = Instruction::decode(low, high).unwrap();
            let mut lane = Lane::default();
            lane.registers[src] = u32::MAX;
            lane.registers[9] = 3;
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[dst], expected);
        }

        // Released CUB top-k selects signed max(0, UR4) with !UPT.
        let clamp = Instruction::decode(0x0000_0004_ff04_724a, 0x000f_e400_0ffe_0100).unwrap();
        for (input, expected) in [(-3i32, 0u32), (5, 5)] {
            let mut lane = Lane::default();
            lane.uniform[4] = input as u32;
            lane.execute_for_test(&clamp, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.uniform[4], expected);
        }

        // The partial-tile MergeSort path uses @!UP1 UVIMNMX to select its key count.
        let select_count =
            Instruction::decode(0x0000_000b_0905_924a, 0x000f_e200_0bfe_0000).unwrap();
        let mut lane = Lane::default();
        lane.uniform[9] = 64;
        lane.uniform[11] = 17;
        lane.uniform_predicates[1] = true;
        assert!(!lane.enabled(select_count));

        lane.uniform_predicates[1] = false;
        lane.predicates[1] = true;
        assert!(lane.enabled(select_count));
        lane.execute_for_test(&select_count, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[5], 17);
    }

    #[test]
    fn cub_unsigned_pair_less_uses_the_high_word_and_excludes_equality() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        // ISETP.LT.U64.AND P0, PT, R2, UR6, PT.
        let instruction =
            Instruction::decode(0x0000_0006_0200_7c0c, 0x001f_c600_0bf1_1070).unwrap();
        for (left, right, expected) in [
            (0xffff_ffff, 1 << 32, true),
            (1 << 32, 1 << 32, false),
            ((1 << 32) + 1, 1 << 32, false),
            (1 << 63, 0, false),
        ] {
            let mut lane = Lane::default();
            lane.predicates[0] = !expected;
            set_pair(&mut lane.registers, 2, left).unwrap();
            set_pair(&mut lane.uniform, 6, right).unwrap();
            lane.execute_for_test(&instruction, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[0], expected);
        }
    }

    #[test]
    fn cub_index_shuffle_reads_the_requested_lane_in_its_segment() {
        let model = Model::H100_SXM;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();

        // Native full-warp broadcast, in-place segment broadcasts, and an index past the clamp.
        let threads = 2 * WARP_THREADS;
        for (low, high, destination, index) in [
            (0x03e0_1f00_080d_7f89, 0x000e_2200_000e_0000, 13, 0),
            (0x00f8_0700_0808_7f89, 0x000e_2200_0000_0000, 8, 1),
            (0x03e0_0f00_0808_7f89, 0x000e_2200_0000_0000, 8, 2),
        ] {
            let mut grid = Grid::new(
                0,
                Default::default(),
                [1; 3],
                [threads as u32, 1, 1],
                0,
                [1; 3],
            )
            .unwrap();
            grid.entry_instructions[0] = Some(CachedInstruction::Encoded { low, high });
            grid.entry_instructions[1] = Some(CachedInstruction::Encoded {
                low: 0x794d,
                high: 0x0380_0000,
            });
            for (thread, lane) in grid.ctas[0].lanes.iter_mut().enumerate() {
                lane.registers[8] = 100 + thread as u32;
                lane.predicates[0] = index == 2;
            }
            for _ in 0..(threads * 2).div_ceil(5) {
                grid.step(&memory, &mut 5).unwrap();
            }
            assert_eq!(grid.block, 1);
            for (thread, lane) in grid.ctas[0].lanes.iter().enumerate() {
                let source = match index {
                    0 => thread / WARP_THREADS * WARP_THREADS + 31,
                    1 => thread / 8 * 8 + 7,
                    _ => thread,
                };
                assert_eq!(lane.registers[destination], 100 + source as u32);
                assert_eq!(lane.predicates[0], index == 1);
            }
        }
    }

    #[test]
    fn sample_uniform_address_and_arithmetic_keep_carry_and_negation() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        lane.uniform[6] = 16;
        lane.uniform[7] = 0;
        lane.uniform[8] = 0;
        lane.uniform[9] = u32::MAX;
        for (low, high) in [
            (0x0000_0006_0906_7291, 0x004f_c800_0f80_18ff),
            (0x0000_0007_0907_7291, 0x000f_e200_080f_1c08),
        ] {
            let decoded = Instruction::decode(low, high).unwrap();
            lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
                .unwrap();
        }
        assert_eq!(pair(&lane.uniform, 6).unwrap(), 0x0000_0008_0000_0008);
        assert!(lane.uniform_predicates[0]);

        lane.uniform[11] = 10;
        lane.uniform[4] = 3;
        lane.uniform[5] = 7;
        let subtract = Instruction::decode(0x8000_0004_0b05_7290, 0x000f_c600_0fff_e005).unwrap();
        lane.execute_for_test(&subtract, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[5], 14);
        // Cluster kernels encode -1 as a signed UIADD3 immediate, while the
        // register form above uses the high bit to negate its source.
        let signed_immediate =
            Instruction::decode(0xffff_ffff_0404_7890, 0x000f_e200_0fff_e03f).unwrap();
        lane.uniform[4] = 1;
        lane.execute_for_test(&signed_immediate, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[4], 0);
        let carry_only = Instruction::decode(0x0000_0006_0dff_7290, 0x000f_e400_0ff1_e0ff).unwrap();
        lane.uniform[13] = u32::MAX;
        lane.uniform[6] = 1;
        lane.execute_for_test(&carry_only, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(lane.uniform[UNIFORM_ZERO_REGISTER], 0);
        assert!(lane.uniform_predicates[0]);

        let wide = Instruction::decode(0x0000_0002_0630_7825, 0x000f_c800_0786_0004).unwrap();
        lane.registers[6] = u32::MAX;
        set_pair(&mut lane.registers, 4, u64::MAX).unwrap();
        lane.execute_for_test(&wide, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 48).unwrap(), 0x0000_0001_ffff_fffd);
        assert!(lane.predicates[3]);
    }

    #[test]
    fn released_simd_dot_accumulates_signed_and_unsigned_byte_products() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let signed = [0xff, 2, 0xfd, 4];
        let unsigned = [5, 6, 7, 8];
        let other_unsigned = [1, 255, 2, 3];
        let other_signed = [0xff, 2, 0xfd, 4];
        for (
            low,
            high,
            left_register,
            right_register,
            uniform_right,
            addend_register,
            left,
            right,
            addend,
            expected,
        ) in [
            (
                0x0000_0004_0000_7c26,
                0x000f_ca00_0800_0603,
                0,
                4,
                true,
                3,
                signed,
                [5, 0xfa, 7, 0xf8],
                100,
                30,
            ),
            (
                0x0000_0004_0400_7c26,
                0x002f_e200_0800_0007,
                4,
                4,
                true,
                7,
                other_unsigned,
                unsigned,
                10,
                1_583,
            ),
            (
                0x0000_0003_0200_7226,
                0x028f_ca00_0000_0000,
                2,
                3,
                false,
                0,
                other_unsigned,
                unsigned,
                u32::MAX,
                1_572,
            ),
            (
                0x0000_0004_0200_7c26,
                0x008f_c800_0800_0205,
                2,
                4,
                true,
                5,
                signed,
                unsigned,
                100,
                118,
            ),
            (
                0x0000_0003_2020_7226,
                0x030f_e400_0000_0400,
                32,
                3,
                false,
                0,
                other_unsigned,
                other_signed,
                0,
                515,
            ),
            (
                0x0000_0003_1a1a_7226,
                0x024f_ce00_0000_0204,
                26,
                3,
                false,
                4,
                signed,
                unsigned,
                100,
                118,
            ),
            (
                0x0000_0003_0202_7226,
                0x024f_d600_0000_02ff,
                2,
                3,
                false,
                255,
                signed,
                unsigned,
                0,
                18,
            ),
            (
                0x0000_0004_1212_7c26,
                0x000f_c400_0800_04ff,
                18,
                4,
                true,
                255,
                other_unsigned,
                other_signed,
                0,
                515,
            ),
        ] {
            let decoded = Instruction::decode(low, high).unwrap();
            let mut lane = Lane::default();
            lane.registers[left_register] = u32::from_le_bytes(left);
            if uniform_right {
                lane.uniform[right_register] = u32::from_le_bytes(right);
            } else {
                lane.registers[right_register] = u32::from_le_bytes(right);
            }
            lane.registers[addend_register] = addend;
            lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[((low >> 16) & 0xff) as usize], expected);
        }
    }

    #[test]
    fn released_simd_dot_selects_lower_and_upper_byte_pairs() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        for (low, high, left_register, right_register, uniform_right, right, expected) in [
            (
                0x0000_0005_0200_7226,
                0x000f_c800_0000_1600,
                2,
                5,
                false,
                [4, 0xfb, 6, 0xf9],
                (-13i32) as u32,
            ),
            (
                0x0000_0002_0700_7226,
                0x000f_c800_0000_3000,
                7,
                2,
                false,
                [1, 2, 4, 5],
                262_161,
            ),
            (
                0x0000_0004_0200_7c26,
                0x000f_e400_0800_1200,
                2,
                4,
                true,
                [4, 5, 6, 7],
                17,
            ),
            (
                0x0000_0004_0700_7c26,
                0x000f_c600_0800_3400,
                7,
                4,
                true,
                [1, 2, 0xfc, 5],
                (-262_111i32) as u32,
            ),
        ] {
            let decoded = Instruction::decode(low, high).unwrap();
            let mut lane = Lane::default();
            lane.registers[left_register] = 0x0003_fffe;
            if uniform_right {
                lane.uniform[right_register] = u32::from_le_bytes(right);
            } else {
                lane.registers[right_register] = u32::from_le_bytes(right);
            }
            lane.registers[0] = 10;
            lane.execute_for_test(&decoded, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.registers[0], expected);
        }
    }

    #[test]
    fn sample_double_arithmetic_and_comparisons_respect_rounding_and_nan() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let memory =
            Memory::new(&bar, VirtualDirectory::new(0x1000, false, 21), &dma, model).unwrap();
        let mut lane = Lane::default();
        let fma = Instruction::decode(0x0000_0004_3004_7e2b, 0x001e_2200_0800_0802).unwrap();
        set_pair(&mut lane.registers, 48, 3.0f64.to_bits()).unwrap();
        set_pair(&mut lane.registers, 2, 2.0f64.to_bits()).unwrap();
        set_pair(&mut lane.uniform, 4, 8.0f64.to_bits()).unwrap();
        lane.execute_for_test(&fma, &memory, &mut StagedWrites::default())
            .unwrap();
        assert_eq!(pair(&lane.registers, 4).unwrap(), 2.0f64.to_bits());

        // DADD R14, R10, R14 in the SM120 reproducible accumulator (#832).
        // Check ties, cancellation at the normal/subnormal boundary, and
        // the NaN payload that must survive arithmetic emulation.
        let add = Instruction::decode(0x0000_0000_0a0e_7229, 0x000e_2400_0000_000e).unwrap();
        for (left, right, expected) in [
            (1.0, f64::EPSILON / 2.0, 1.0),
            (
                f64::MIN_POSITIVE,
                -f64::from_bits(0x000f_ffff_ffff_ffff),
                f64::from_bits(1),
            ),
            (-0.0, -0.0, -0.0),
            (f64::MAX, f64::MAX, f64::INFINITY),
            (
                f64::from_bits(0x7ff0_0000_0000_1234),
                1.0,
                f64::from_bits(0x7ff8_0000_0000_1234),
            ),
        ] {
            set_pair(&mut lane.registers, 10, left.to_bits()).unwrap();
            set_pair(&mut lane.registers, 14, right.to_bits()).unwrap();
            lane.execute_for_test(&add, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(pair(&lane.registers, 14).unwrap(), expected.to_bits());
        }

        let just_above_one = f64::from_bits(1.0f64.to_bits() + 1);
        for (mode, positive, negative) in
            [(0, 2, 2), (0x4000, 2, 3), (0x8000, 3, 2), (0xc000, 2, 2)]
        {
            let multiply =
                Instruction::decode(0x0000_0008_0c08_7228, 0x000e_2400_0000_0000 | mode).unwrap();
            set_pair(&mut lane.registers, 12, just_above_one.to_bits()).unwrap();
            for (sign, extra) in [(1.0_f64, positive), (-1.0, negative)] {
                set_pair(&mut lane.registers, 8, (sign * just_above_one).to_bits()).unwrap();
                lane.execute_for_test(&multiply, &memory, &mut StagedWrites::default())
                    .unwrap();
                assert_eq!(pair(&lane.registers, 8).unwrap(), sign.to_bits() + extra);
            }
        }

        let unordered_ge =
            Instruction::decode(0x0000_00ff_0c00_722a, 0x000f_d800_03f4_e000).unwrap();
        for (value, expected) in [(-1.0f64, false), (0.0, true), (f64::NAN, true)] {
            set_pair(&mut lane.registers, 12, value.to_bits()).unwrap();
            lane.execute_for_test(&unordered_ge, &memory, &mut StagedWrites::default())
                .unwrap();
            assert_eq!(lane.predicates[2], expected);
        }
        let nan = Instruction::decode(0x4000_0012_0400_722a, 0x000e_6400_03f2_8200).unwrap();
        set_pair(&mut lane.registers, 4, (-1.0f64).to_bits()).unwrap();
        set_pair(&mut lane.registers, 18, f64::NAN.to_bits()).unwrap();
        lane.execute_for_test(&nan, &memory, &mut StagedWrites::default())
            .unwrap();
        assert!(lane.predicates[1]);
        set_pair(&mut lane.registers, 18, 2.0f64.to_bits()).unwrap();
        lane.execute_for_test(&nan, &memory, &mut StagedWrites::default())
            .unwrap();
        assert!(!lane.predicates[1]);
    }
}
