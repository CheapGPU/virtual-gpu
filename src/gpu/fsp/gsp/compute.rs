/* SPDX-License-Identifier: MIT */

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::Arc;

use crate::atomic_memory::AtomicOperation;
use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::{invalid, WorkSlice};

mod sass;

// NVIDIA clcbc0qmd.h and clcdc0qmd.h define the supported 384-byte descriptors.
pub(super) const QMD_BYTES: usize = 384;
const GRID_NULL: u64 = 1;
const GRID_QUEUE: u64 = 0;
const GRID_CTA: u64 = 2;
const GRID_GPC_CGA: u64 = 3;
const GRID_GPU_CGA: u64 = 4;
const GRID_GPU_GPC_CGA: u64 = 5;
const MAX_DEPENDENT_GRIDS: usize = 32;
// SM120 radix sort retires 35 device launches before its parent's next
// dependent (#827). Bound all grids across resumptions separately from
// the 32-grid chain limit, which still stops cycles without a parent.
const MAX_GRIDS_PER_EXECUTION: usize = 64;
// Eight-rank R620 NCCL initialization retains more than 32 independent
// QMDs on one channel. This queue has a separate bound from chain depth.
// The driver can retain dependency descriptors across many sequential launches.
const MAX_PENDING_GRIDS: usize = 4096;
// A completed latch may be consumed by a later QMD submission on the same channel.
// Eviction rejects an old wait rather than treating an untracked latch as complete.
const MAX_COMPLETED_LATCHES: usize = 4096;
// QMD 5.0 latch fields in NVIDIA clcdc0qmd.h.
const QMD5_ARRIVE_LATCH_ID: usize = 640;
const QMD5_WAIT_LATCH_ID: usize = 672;
const QMD5_ARRIVE_LATCH_VALID: usize = 730;
type ConstantBanks = [Vec<u8>; 8];

#[derive(Debug, PartialEq, Eq)]
struct QmdLayout {
    version: u8,
    version_bits: usize,
    grid_control: usize,
    wait_on_latch: usize,
    release_control: usize,
    release_addresses: [usize; 3],
    dependent_control: usize,
    dependent_stride: usize,
    dependent_address: usize,
    self_copy_on_completion: Option<usize>,
    sass_version: usize,
    program: (usize, usize, u8),
    grid_dimensions: usize,
    thread_dimensions: usize,
    thread_depth_bits: usize,
    shared_memory: (usize, usize, u8),
    thread_local_memory: ([usize; 2], usize, u8),
    cluster_dimensions: usize,
    gpu_cluster_dimensions: usize,
    large_cluster_dimensions: bool,
    constant_valid: usize,
    constant_address: usize,
}

const QMD_4_1: QmdLayout = QmdLayout {
    version: 0x41,
    version_bits: 576,
    grid_control: 0,
    wait_on_latch: 29,
    release_control: 320,
    release_addresses: [640, 768, 896],
    dependent_control: 368,
    dependent_stride: 5,
    dependent_address: 448,
    self_copy_on_completion: Some(378),
    sass_version: 536,
    program: (1216, 57, 0),
    grid_dimensions: 1024,
    thread_dimensions: 1152,
    thread_depth_bits: 8,
    shared_memory: (584, 18, 0),
    thread_local_memory: ([512, 544], 24, 0),
    cluster_dimensions: 2144,
    gpu_cluster_dimensions: 2208,
    large_cluster_dimensions: true,
    constant_valid: 416,
    constant_address: 1536,
};

const QMD_4_0: QmdLayout = QmdLayout {
    version: 0x40,
    thread_depth_bits: 16,
    large_cluster_dimensions: false,
    ..QMD_4_1
};

const QMD_5_0: QmdLayout = QmdLayout {
    version: 0x50,
    version_bits: 464,
    grid_control: 128,
    wait_on_latch: 731,
    release_control: 288,
    release_addresses: [480, 768, 896],
    dependent_control: 336,
    dependent_stride: 8,
    dependent_address: 384,
    self_copy_on_completion: None,
    sass_version: 448,
    program: (1024, 53, 4),
    grid_dimensions: 1248,
    thread_dimensions: 1088,
    thread_depth_bits: 8,
    shared_memory: (1152, 11, 7),
    thread_local_memory: ([1184, 1200], 16, 4),
    cluster_dimensions: 2048,
    gpu_cluster_dimensions: 2112,
    large_cluster_dimensions: true,
    constant_valid: 1856,
    constant_address: 1344,
};

#[derive(Clone, Copy)]
struct Memory<'a> {
    bar: &'a Bar2,
    directory: VirtualDirectory,
    dma: &'a DmaMappings,
    sass_version: u8,
    layout: &'static QmdLayout,
    model: Model,
}

impl<'a> Memory<'a> {
    fn new(
        bar: &'a Bar2,
        directory: VirtualDirectory,
        dma: &'a DmaMappings,
        model: Model,
    ) -> io::Result<Self> {
        let (major, minor) = model
            .compute_capability()
            .ok_or_else(|| invalid("Unsupported compute model"))?;
        let (layout, sass_version) = match model {
            // Blackwell B's QMD SASS field uses an ISA identifier, and CUDA
            // 580 uses 0xa4 for this model's sm_120 code.
            Model::Gb202(_) => (&QMD_5_0, 0xa4),
            Model::Gh100(_) => (&QMD_4_0, major << 4 | minor),
            Model::Gb100 | Model::Gb110 => (&QMD_4_1, major << 4 | minor),
            // R620 encodes the sm_107 ISA as 0xa5 in the QMD v4.1 SASS field.
            Model::Gr100 => (&QMD_4_1, 0xa5),
        };
        Ok(Self {
            bar,
            directory,
            dma,
            sass_version,
            layout,
            model,
        })
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> io::Result<()> {
        self.bar
            .read_virtual(self.directory, address, bytes, self.dma)
    }

    fn read_local_loads(&self, address: u64, bytes: &mut [u8]) -> io::Result<bool> {
        self.bar
            .read_virtual_framebuffer(self.directory, address, bytes, self.dma)
    }

    fn check_write(&self, address: u64, length: usize) -> io::Result<()> {
        self.bar
            .check_virtual_write(self.directory, address, length, self.dma)
    }

    fn write(&self, address: u64, bytes: &[u8]) -> io::Result<()> {
        self.bar
            .write_virtual(self.directory, address, bytes, self.dma)
    }

    fn add_global_u64(&self, address: u64, value: u64) -> io::Result<Option<u64>> {
        self.bar
            .add_virtual_u64(self.directory, address, value, self.dma)
    }

    fn worker_atomic(&self, address: u64, operation: AtomicOperation) -> io::Result<u128> {
        self.bar
            .worker_atomic(self.directory, address, operation, self.dma)
    }

    fn system_atomic(&self, address: u64, operation: AtomicOperation) -> io::Result<u128> {
        self.bar
            .system_atomic(self.directory, address, operation, self.dma)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Qmd {
    data: [u8; QMD_BYTES],
    layout: &'static QmdLayout,
}

impl Qmd {
    fn read(memory: &Memory, address: u64) -> io::Result<Self> {
        let mut data = [0; QMD_BYTES];
        memory.read(address, &mut data)?;
        Self::decode(data, memory.layout)
    }

    fn decode(data: [u8; QMD_BYTES], layout: &'static QmdLayout) -> io::Result<Self> {
        let qmd = Self { data, layout };
        if qmd.bits(layout.version_bits, 8) != u64::from(layout.version) {
            return Err(invalid("Unsupported QMD version"));
        }
        Ok(qmd)
    }

    fn grid_type(&self) -> u64 {
        self.bits(self.layout.grid_control + 23, 3)
    }

    fn raster_dimensions(&self) -> [u32; 3] {
        let start = self.layout.grid_dimensions;
        [
            self.bits(start, 32) as u32,
            self.bits(start + 32, 16) as u32,
            self.bits(start + 64, 16) as u32,
        ]
    }

    fn bits(&self, first: usize, width: usize) -> u64 {
        let start = first / 8;
        let shift = first % 8;
        let count = (shift + width).div_ceil(8);
        let mut bytes = [0; 16];
        bytes[..count].copy_from_slice(&self.data[start..start + count]);
        ((u128::from_le_bytes(bytes) >> shift) & ((1u128 << width) - 1)) as u64
    }

    fn releases(&self, memory: &Memory) -> io::Result<[Option<Release>; 3]> {
        let mut releases = [None; 3];
        for (index, (slot, start)) in releases
            .iter_mut()
            .zip(self.layout.release_addresses)
            .enumerate()
        {
            let flags = self.bits(self.layout.release_control + index * 16, 16);
            if flags & 1 == 0 {
                continue;
            }
            // Released CCCL device launches use one-word RED_ADD and RED_OR releases.
            // Previously supported forms remain plain stores with an optional system barrier.
            let add32 = self.layout.version == QMD_5_0.version && flags == 0x0013;
            let or32 = self.layout.version == QMD_5_0.version && flags == 0x00d3;
            if flags & !0x100f != 0 && !add32 && !or32 {
                return Err(invalid("Unsupported QMD semaphore flags"));
            }
            let size = match (flags >> 1) & 3 {
                1 if flags & 0x1000 == 0 => 4,
                2 if flags & 0x1000 != 0 => 8,
                _ => return Err(invalid("Unsupported QMD semaphore size")),
            };
            let address = self.bits(start, 57);
            if !address.is_multiple_of(size as u64) {
                return Err(invalid("Unaligned QMD semaphore"));
            }
            memory.check_write(address, size)?;
            *slot = Some(if add32 {
                Release::Add32(address, self.bits(start + 64, 32) as u32)
            } else if or32 {
                Release::Or32(address, self.bits(start + 64, 32) as u32)
            } else {
                Release::Store(address, self.bits(start + 64, 64), size)
            });
        }
        Ok(releases)
    }

    fn cluster_dimensions(&self) -> io::Result<[u32; 3]> {
        let start = self.layout.cluster_dimensions;
        if self.layout.large_cluster_dimensions && self.bits(start + 24, 8) != 0 {
            return Err(invalid("Unsupported large QMD cluster dimensions"));
        }
        Ok(std::array::from_fn(|axis| {
            self.bits(start + 8 * axis, 6) as u32
        }))
    }

    fn gpu_cluster_dimensions(&self) -> [u32; 3] {
        let start = self.layout.gpu_cluster_dimensions;
        std::array::from_fn(|axis| self.bits(start + 16 * axis, 16) as u32)
    }

    fn prepare_ctas(
        &self,
        memory: &Memory,
        cluster_dimensions: [u32; 3],
        grid_scale: [u32; 3],
        raster_override: Option<[u32; 3]>,
        queue: &ComputeQueue,
    ) -> io::Result<sass::Grid> {
        let layout = self.layout;
        let (program_address, program_width, program_shift) = layout.program;
        let program = self.bits(program_address, program_width) << program_shift;
        // CGA raster dimensions count clusters. Shader CTA coordinates still
        // span every block in each cluster.
        let raster = raster_override.unwrap_or_else(|| self.raster_dimensions());
        let mut grid = raster;
        for axis in 0..3 {
            grid[axis] = raster[axis]
                .checked_mul(grid_scale[axis])
                .ok_or_else(|| invalid("QMD grid dimensions overflow"))?;
        }
        let block = [
            self.bits(layout.thread_dimensions, 16) as u32,
            self.bits(layout.thread_dimensions + 16, 16) as u32,
            self.bits(layout.thread_dimensions + 32, layout.thread_depth_bits) as u32,
        ];
        if self.bits(layout.sass_version, 8) != u64::from(memory.sass_version)
            || !program.is_multiple_of(16)
        {
            return Err(invalid("Unsupported QMD grid"));
        }

        let mut constants = ConstantBanks::default();
        for (bank, buffer) in constants.iter_mut().enumerate() {
            if self.bits(layout.constant_valid + 4 * bank, 1) == 0 {
                continue;
            }
            let descriptor = layout.constant_address + 64 * bank;
            let address = self.bits(descriptor, 51) << 6;
            let length = (self.bits(descriptor + 51, 13) << 4) as usize;
            buffer.resize(length, 0);
            if length != 0 {
                memory.read(address, buffer)?;
            }
        }
        if constants[0].is_empty() {
            return Err(invalid("QMD has no constant bank zero"));
        }
        // GB202's launch ABI supplies the generic local base in c[0][0x2f8].
        // Other models use the channel's SET_LOCAL_MEMORY_WINDOW methods.
        let local_memory_window = if memory.model.is_gb202() {
            constants[0]
                .get(0x2f8..0x300)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
                .filter(|&address| address != 0)
        } else {
            queue.local_memory_window
        };
        let (shared_start, shared_width, shared_shift) = layout.shared_memory;
        let shared = (self.bits(shared_start, shared_width) as usize) << shared_shift;
        let (local_fields, local_width, local_shift) = layout.thread_local_memory;
        let local =
            local_fields.map(|start| (self.bits(start, local_width) as usize) << local_shift);
        sass::Grid::new(program, constants, grid, block, shared, cluster_dimensions)?
            .with_thread_local_memory(local, local_memory_window)
            .map(|grid| {
                grid.with_texture_headers(queue.texture_headers, queue.texture_header_version)
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WaitingGrid {
    remaining: u16,
    qmd: Arc<Qmd>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ComputeQueue {
    pub(super) local_memory_window: Option<u64>,
    pub(super) texture_headers: TexturePool,
    pub(super) texture_header_version: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TexturePool {
    pub(super) address: u64,
    pub(super) maximum_index: u32,
}

// QMD dependencies and latches belong to the address space, so submissions on
// different channels can satisfy the same pending grid.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SharedCompute {
    waiting: HashMap<u64, WaitingGrid>,
    device_queues: HashSet<u64>,
    completed_latches: HashSet<u32>,
    latch_order: VecDeque<u32>,
}

impl SharedCompute {
    fn arrive_latch(&mut self, id: u32) {
        if !self.completed_latches.insert(id) {
            self.latch_order.retain(|&existing| existing != id);
        }
        self.latch_order.push_back(id);
        if self.latch_order.len() > MAX_COMPLETED_LATCHES {
            let oldest = self.latch_order.pop_front().unwrap();
            self.completed_latches.remove(&oldest);
        }
    }
}

enum Task {
    Schedule(u64),
    Submit(u64, Box<Qmd>),
    Queue(u64),
    Decrement(u64),
    Finish(Box<Completion>, usize),
    Resume(Box<Completion>, usize),
}

struct Completion {
    grid: Option<sass::Grid>,
    stores_validated: bool,
    launched_slots: HashSet<u64>,
    releases: [Option<Release>; 3],
    dependents: [Option<(u64, u64)>; 2],
    self_copy: Option<(u64, WaitingGrid)>,
    arrive_latch: Option<u32>,
    queue_get: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
enum Release {
    Store(u64, u64, usize),
    Add32(u64, u32),
    Or32(u64, u32),
}

pub(super) struct Execution {
    tasks: Vec<Task>,
    active: Option<Completion>,
    chain_remaining: usize,
    total_remaining: usize,
    scheduled_by_pcas: Vec<u64>,
}

impl Execution {
    pub(super) fn scheduled(address: u64) -> Self {
        Self::new(vec![Task::Schedule(address)])
    }

    pub(super) fn decrementing(address: u64, scheduled_by_pcas: &[u64]) -> Self {
        let mut execution = Self::new(vec![Task::Decrement(address)]);
        execution
            .scheduled_by_pcas
            .extend_from_slice(scheduled_by_pcas);
        execution
    }

    pub(super) fn inline(
        bar: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        address: u64,
        data: &[u8],
        model: Model,
    ) -> io::Result<Self> {
        let memory = Memory::new(bar, directory, dma, model)?;
        let data = data
            .try_into()
            .map_err(|_| invalid("Incomplete inline QMD"))?;
        let qmd = Qmd::decode(data, memory.layout)?;
        memory.write(address, &qmd.data)?;
        // Inline data schedules the QMD unless it asks for a separate PCAS.
        if qmd.bits(memory.layout.grid_control + 30, 1) == 0 {
            Ok(Self::new(vec![Task::Submit(address, Box::new(qmd))]))
        } else {
            Ok(Self::new(Vec::new()))
        }
    }

    fn new(tasks: Vec<Task>) -> Self {
        Self {
            tasks,
            active: None,
            chain_remaining: MAX_DEPENDENT_GRIDS,
            total_remaining: MAX_GRIDS_PER_EXECUTION,
            scheduled_by_pcas: Vec::new(),
        }
    }

    fn queued_child(
        memory: &Memory,
        shared: &SharedCompute,
        queue_address: u64,
        slot: u64,
    ) -> io::Result<Option<Qmd>> {
        let mut data = [0; QMD_BYTES];
        memory.read(slot, &mut data)?;
        if data[memory.layout.version_bits / 8] != memory.layout.version {
            return Ok(None);
        }
        let qmd = Qmd::decode(data, memory.layout)?;
        let flags = qmd.bits(qmd.layout.dependent_control, 5);
        if flags & 1 == 0 || (flags >> 1) & 7 != 0 {
            return Ok(None);
        }
        let target = qmd.bits(qmd.layout.dependent_address, 32) << 8;
        if target != queue_address || !shared.device_queues.contains(&queue_address) {
            return Err(invalid("Device launch references an unscheduled queue"));
        }
        if Qmd::read(memory, queue_address)?.grid_type() != GRID_QUEUE {
            return Err(invalid("Device launch queue changed type"));
        }
        if qmd.grid_type() == GRID_QUEUE {
            return Err(invalid("Invalid device-launched grid type"));
        }
        Ok(Some(qmd))
    }

    pub(super) fn step(
        &mut self,
        bar: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        model: Model,
        queues: (&mut ComputeQueue, &mut SharedCompute),
        slice: &mut WorkSlice<'_>,
    ) -> io::Result<bool> {
        let (queue, shared) = queues;
        let memory = Memory::new(bar, directory, dma, model)?;
        while slice.remaining != 0 {
            if let Some(active) = &mut self.active {
                let mut child_slots = Vec::new();
                let mut sked_qmds = Vec::new();
                let mut grid_done = true;
                if let Some(grid) = &mut active.grid {
                    grid_done = !grid.has_sked_qmd();
                    if !active.stores_validated {
                        grid_done = grid.service(&memory, slice)?;
                        if !grid_done && !grid.has_sked_qmd() {
                            return Ok(false);
                        }
                        if !grid.validate_writes(&memory, &mut slice.remaining)? {
                            return Ok(false);
                        }
                        active.stores_validated = true;
                    }
                    if !grid.publish(&memory, &mut slice.remaining)? {
                        return Ok(false);
                    }
                    sked_qmds = grid.take_sked_qmds();
                    // Queue workers update launch slots while acknowledging an
                    // already scheduled child. Their stores are not new launches.
                    if grid_done && active.queue_get.is_none() {
                        child_slots = grid.take_launch_slots();
                    }
                }
                if !sked_qmds.is_empty() {
                    active.launched_slots.extend(sked_qmds.iter().copied());
                    active.stores_validated = false;
                    let parent = self.active.take().unwrap();
                    self.tasks
                        .push(Task::Resume(Box::new(parent), self.chain_remaining));
                    for address in sked_qmds.into_iter().rev() {
                        self.tasks.push(Task::Schedule(address));
                    }
                    continue;
                }
                if !grid_done {
                    return Ok(false);
                }
                let mut children = Vec::new();
                for (queue_address, slot) in child_slots {
                    if active.launched_slots.contains(&slot) {
                        continue;
                    }
                    if let Some(qmd) = Self::queued_child(&memory, shared, queue_address, slot)? {
                        children.push((slot, qmd));
                    }
                }
                if !children.is_empty() {
                    // CUDA completes child grids before the parent grid's releases.
                    let parent = self.active.take().unwrap();
                    self.tasks
                        .push(Task::Finish(Box::new(parent), self.chain_remaining));
                    for (address, qmd) in children.into_iter().rev() {
                        self.tasks.push(Task::Submit(address, Box::new(qmd)));
                    }
                    continue;
                }
                self.complete(&memory, shared)?;
                if slice.remaining == 0 {
                    return Ok(self.tasks.is_empty());
                }
            }
            let Some(task) = self.tasks.pop() else {
                return Ok(true);
            };
            slice.remaining -= 1;
            match task {
                Task::Schedule(address) => {
                    self.schedule(
                        &memory,
                        queue,
                        shared,
                        address,
                        Qmd::read(&memory, address)?,
                    )?;
                }
                Task::Submit(address, qmd) => {
                    self.schedule(&memory, queue, shared, address, *qmd)?
                }
                Task::Queue(address) => {
                    let qmd = Qmd::read(&memory, address)?;
                    if qmd.grid_type() != GRID_QUEUE || !shared.device_queues.contains(&address) {
                        return Err(invalid("Device queue changed before worker dispatch"));
                    }
                    let grid = qmd.prepare_ctas(&memory, [1; 3], [1; 3], Some([1; 3]), queue)?;
                    self.active = Some(Completion {
                        grid: Some(grid),
                        stores_validated: false,
                        launched_slots: HashSet::new(),
                        releases: [None; 3],
                        dependents: [None; 2],
                        self_copy: None,
                        arrive_latch: None,
                        queue_get: Some(address),
                    });
                }
                // A retired child is no longer on the parent's dependency
                // chain. Never restore the execution-wide work allowance.
                Task::Finish(parent, remaining) => {
                    self.chain_remaining = remaining;
                    self.finish(&memory, shared, *parent)?;
                }
                Task::Resume(parent, remaining) => {
                    self.chain_remaining = remaining;
                    self.active = Some(*parent);
                }
                Task::Decrement(address) => {
                    if !shared.waiting.contains_key(&address) {
                        // A CUDA graph can signal a resident QMD before a PCAS.
                        // QMD 5.0 graphs can target the CTA itself (#826).
                        let target = Qmd::read(&memory, address)?;
                        let pending = target.bits(target.layout.grid_control, 16) as u16;
                        let supported = target.grid_type() == GRID_NULL
                            || (target.layout.version == QMD_5_0.version
                                && target.grid_type() == GRID_CTA);
                        if !supported || pending == 0 {
                            return Err(invalid("QMD dependency was not scheduled"));
                        }
                        if shared.waiting.len() >= MAX_PENDING_GRIDS {
                            return Err(invalid("Too many pending grids"));
                        }
                        shared.waiting.insert(
                            address,
                            WaitingGrid {
                                remaining: pending,
                                qmd: Arc::new(target),
                            },
                        );
                    }
                    let waiting = shared
                        .waiting
                        .get_mut(&address)
                        .ok_or_else(|| invalid("QMD dependency was not scheduled"))?;
                    waiting.remaining -= 1;
                    if waiting.remaining == 0 {
                        let mut waiting = shared.waiting.remove(&address).unwrap();
                        self.begin(&memory, queue, shared, &waiting.qmd)?;
                        let qmd = &waiting.qmd;
                        if qmd
                            .layout
                            .self_copy_on_completion
                            .is_some_and(|bit| qmd.bits(bit, 1) != 0)
                        {
                            waiting.remaining = qmd.bits(qmd.layout.grid_control, 16) as u16;
                            self.active.as_mut().unwrap().self_copy = Some((address, waiting));
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    fn schedule(
        &mut self,
        memory: &Memory,
        queue: &mut ComputeQueue,
        shared: &mut SharedCompute,
        address: u64,
        qmd: Qmd,
    ) -> io::Result<()> {
        let pending = qmd.bits(qmd.layout.grid_control, 16) as u16;
        if qmd.grid_type() == GRID_NULL && pending != 0 {
            if shared.waiting.len() >= MAX_PENDING_GRIDS && !shared.waiting.contains_key(&address) {
                return Err(invalid("Too many pending grids"));
            }
            // Scheduling captures the descriptor. The driver can reuse its
            // storage while this grid is still waiting on its dependencies.
            shared.waiting.insert(
                address,
                WaitingGrid {
                    remaining: pending,
                    qmd: Arc::new(qmd),
                },
            );
            return Ok(());
        }
        if pending != 0 {
            return Err(invalid("Unsupported compute grid dependencies"));
        }
        if qmd.grid_type() == GRID_QUEUE {
            let (program_start, program_width, _) = qmd.layout.program;
            let circular_size = qmd.bits(160, 25);
            if qmd.layout.version != QMD_5_0.version
                || qmd.bits(qmd.layout.sass_version, 8) != u64::from(memory.sass_version)
                || qmd.bits(program_start, program_width) == 0
                || qmd.bits(qmd.layout.constant_valid + 4, 1) == 0
                || circular_size == 0
                || !circular_size.is_power_of_two()
                || shared.device_queues.len() >= 64 && !shared.device_queues.contains(&address)
            {
                return Err(invalid("Unsupported device launch queue"));
            }
            shared.device_queues.insert(address);
            return Ok(());
        }
        self.begin(memory, queue, shared, &qmd)
    }

    fn begin(
        &mut self,
        memory: &Memory,
        queue: &ComputeQueue,
        shared: &SharedCompute,
        qmd: &Qmd,
    ) -> io::Result<()> {
        // Bound the total work, including cycles in dependent QMDs.
        let wait_on_latch = qmd.bits(qmd.layout.wait_on_latch, 1);
        let latch_ready = qmd.layout.version == QMD_5_0.version
            && shared
                .completed_latches
                .contains(&(qmd.bits(QMD5_WAIT_LATCH_ID, 32) as u32));
        if self.chain_remaining == 0
            || self.total_remaining == 0
            || (wait_on_latch != 0 && !latch_ready)
        {
            return Err(invalid("Unsupported QMD dependency chain"));
        }
        self.chain_remaining -= 1;
        self.total_remaining -= 1;
        let releases = qmd.releases(memory)?;
        let mut dependents = [None; 2];
        for (index, slot) in dependents.iter_mut().enumerate() {
            let flags = qmd.bits(
                qmd.layout.dependent_control + index * qmd.layout.dependent_stride,
                5,
            );
            if flags & 1 == 0 {
                continue;
            }
            let action = (flags >> 1) & 7;
            let address = qmd.bits(qmd.layout.dependent_address + index * 32, 32) << 8;
            if !matches!(action, 1 | 4) && !(action == 0 && shared.device_queues.contains(&address))
                || address == 0
            {
                return Err(invalid("Unsupported QMD dependent action"));
            }
            *slot = Some((action, address));
        }

        let grid = match qmd.grid_type() {
            // Batched copy clears all three axes. R620 radix sort leaves the
            // unused axes at one. Both still signal releases and dependents.
            GRID_CTA
                if qmd.layout.version == QMD_5_0.version
                    && qmd.bits(qmd.layout.program.0, qmd.layout.program.1) == 0
                    && matches!(qmd.raster_dimensions(), [0, 0, 0] | [0, 1, 1]) =>
            {
                None
            }
            GRID_CTA => Some(qmd.prepare_ctas(memory, [1; 3], [1; 3], None, queue)?),
            GRID_GPC_CGA => {
                Some(qmd.prepare_ctas(memory, qmd.cluster_dimensions()?, [1; 3], None, queue)?)
            }
            GRID_GPU_CGA => {
                Some(qmd.prepare_ctas(memory, qmd.gpu_cluster_dimensions(), [1; 3], None, queue)?)
            }
            GRID_GPU_GPC_CGA => Some(qmd.prepare_ctas(
                memory,
                qmd.cluster_dimensions()?,
                qmd.gpu_cluster_dimensions(),
                None,
                queue,
            )?),
            GRID_NULL => None,
            grid_type => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported QMD grid type {grid_type}"),
                ));
            }
        };
        self.active = Some(Completion {
            grid,
            stores_validated: false,
            launched_slots: HashSet::new(),
            releases,
            dependents,
            self_copy: None,
            // The next dependent may wait for this QMD's completed work.
            arrive_latch: (qmd.layout.version == QMD_5_0.version
                && qmd.bits(QMD5_ARRIVE_LATCH_VALID, 1) != 0)
                .then(|| qmd.bits(QMD5_ARRIVE_LATCH_ID, 32) as u32),
            queue_get: None,
        });
        Ok(())
    }

    fn complete(&mut self, memory: &Memory, shared: &mut SharedCompute) -> io::Result<()> {
        let active = self.active.take().unwrap();
        self.finish(memory, shared, active)
    }

    fn increment_queue_put(
        memory: &Memory,
        shared: &SharedCompute,
        address: u64,
    ) -> io::Result<()> {
        if !shared.device_queues.contains(&address) {
            return Err(invalid("Device launch queue was not scheduled"));
        }
        let qmd = Qmd::read(memory, address)?;
        if qmd.grid_type() != GRID_QUEUE {
            return Err(invalid("Device launch queue changed type"));
        }
        // QMD v5 stores INNER_PUT in the low 31 bits of word three.
        let word = u32::from_le_bytes(qmd.data[12..16].try_into().unwrap());
        let next = (word & 0x7fff_ffff)
            .checked_add(1)
            .filter(|&value| value < 1 << 31)
            .ok_or_else(|| invalid("Device launch queue put overflow"))?;
        memory.write(address + 12, &((word & 0x8000_0000) | next).to_le_bytes())
    }

    fn finish(
        &mut self,
        memory: &Memory,
        shared: &mut SharedCompute,
        active: Completion,
    ) -> io::Result<()> {
        if let Some(address) = active.queue_get {
            let qmd = Qmd::read(memory, address)?;
            let get = qmd.bits(64, 31);
            let put = qmd.bits(96, 31);
            if get >= put {
                return Err(invalid("Device queue worker has no pending entry"));
            }
            let next = (get + 1) as u32;
            memory.write(address + 8, &next.to_le_bytes())?;
        }
        for release in active.releases.into_iter().flatten() {
            match release {
                Release::Store(address, value, width) => {
                    memory.write(address, &value.to_le_bytes()[..width])?;
                }
                Release::Add32(address, value) => {
                    memory.system_atomic(address, AtomicOperation::Add32(value))?;
                }
                Release::Or32(address, value) => {
                    memory.system_atomic(address, AtomicOperation::Or32(value))?;
                }
            }
        }
        if let Some(latch) = active.arrive_latch {
            shared.arrive_latch(latch);
        }
        // A self-copy puts the NULL QMD back into its initial dependency state.
        if let Some((address, waiting)) = active.self_copy {
            shared.waiting.insert(address, waiting);
        }
        // A dependent and its descendants retire before the next dependent.
        for (action, address) in active.dependents.into_iter().rev().flatten() {
            if action == 0 {
                Self::increment_queue_put(memory, shared, address)?;
                self.tasks.push(Task::Queue(address));
                continue;
            }
            // A dependent SCHEDULE and a PCAS in the same command group can
            // request the same launch. The interpreter has already run the PCAS.
            if action == 1 && self.scheduled_by_pcas.contains(&address) {
                continue;
            }
            self.tasks.push(if action == 1 {
                Task::Schedule(address)
            } else {
                Task::Decrement(address)
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use rustix::fs::{fcntl_add_seals, memfd_create, MemfdFlags, SealFlags};

    use super::super::put_word;
    use crate::gpu::bar2::allocate_framebuffer;

    use super::*;

    #[test]
    fn cluster_qmd_raster_counts_clusters_and_resumes_a_sliced_barrier() {
        let mut program = [
            (0x0000_0000_0000_7919u64, 0x2500u64), // S2R R0, SR_CTAID for the tested axis
            (0x0000_0000_0006_7919, 0x8800),       // S2R R6, SR_CgaCtaId
            (0x0100_0000_ff04_7b82, 0x0a00),       // LDC.64 R4, c[4][0]
            (0x0000_0004_0002_7825, 0x078e_0004),  // IMAD.WIDE.U32 R2, R0, 4, R4
            (0x79c7, 0x0800_0000),                 // UCGABAR_ARV
            (0x7dc7, 0x0800_0000),                 // UCGABAR_WAIT
            (0x79c7, 0x0800_0000),
            (0x7dc7, 0x0800_0000),
            (0x0000_0006_0200_7986, 0x0c10_193f), // STG.E [R2], R6
            (0x794d, 0x0380_0000),                // EXIT
        ];
        for (model, axis, grid_type) in [
            (Model::H100_SXM, 0, GRID_GPC_CGA),
            (Model::Gr100, 1, GRID_GPC_CGA),
            (Model::RTX_5090, 2, GRID_GPC_CGA),
            (Model::RTX_5090, 2, GRID_GPU_CGA),
            (Model::RTX_5090, 2, GRID_GPU_GPC_CGA),
        ] {
            program[0].1 = 0x2500 + axis as u64 * 0x100;
            let shader: Vec<_> = program
                .into_iter()
                .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
                .collect();
            let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
            let bar = Bar2::new(framebuffer, model);
            let dma = DmaMappings::default();
            let directory = VirtualDirectory::new(0x1000, false, 21);
            bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
                .unwrap();
            let memory = Memory::new(&bar, directory, &dma, model).unwrap();
            let layout = memory.layout;
            let mut data = [0; QMD_BYTES];
            let mut set = |bit: usize, value: u32| {
                assert!(bit.is_multiple_of(8));
                for (dst, byte) in data[bit / 8..].iter_mut().zip(value.to_le_bytes()) {
                    *dst |= byte;
                }
            };
            set(layout.version_bits, u32::from(layout.version));
            set(layout.grid_control, (grid_type as u32) << 23);
            for dimension in 0..3 {
                set(
                    layout.grid_dimensions + dimension * 32,
                    1 + u32::from(grid_type != GRID_GPU_GPC_CGA && dimension == axis),
                );
            }
            set(layout.thread_dimensions, 0x0001_0001);
            set(layout.thread_dimensions + 32, 1);
            if grid_type == GRID_GPU_GPC_CGA {
                set(layout.cluster_dimensions, 0x01_01_01 + (1 << (axis * 8)));
                for dimension in 0..3 {
                    set(
                        layout.gpu_cluster_dimensions + dimension * 16,
                        1 + u32::from(dimension == axis),
                    );
                }
            } else if grid_type == GRID_GPU_CGA {
                for dimension in 0..3 {
                    set(
                        layout.gpu_cluster_dimensions + dimension * 16,
                        1 + u32::from(dimension == axis),
                    );
                }
            } else {
                set(layout.cluster_dimensions, 0x01_01_01 + (1 << (axis * 8)));
            }
            set(layout.sass_version, u32::from(memory.sass_version));
            set(layout.program.0, 0x5000 >> layout.program.2);
            set(layout.constant_valid, 1 | 1 << 16);
            set(layout.constant_address, 0x6000 >> 6);
            set(layout.constant_address + 48, 1 << 3);
            let bank_four = layout.constant_address + 64 * 4;
            set(bank_four, 0x6100 >> 6);
            set(bank_four + 48, 1 << 3); // 16-byte constant bank.
            memory.write(0x3000, &data).unwrap();
            memory.write(0x5000, &shader).unwrap();
            memory.write(0x6000, &0x7010u64.to_le_bytes()).unwrap();
            memory.write(0x6100, &0x7000u64.to_le_bytes()).unwrap();
            memory.write(0x7000, &[0xff; 32]).unwrap();

            let mut queue = ComputeQueue::default();
            let mut shared = SharedCompute::default();
            let mut execution = Execution::scheduled(0x3000);
            assert!((0..100).any(|_| execution
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(1)
                )
                .unwrap()));
            let mut result = [0; 16];
            memory.read(0x7000, &mut result).unwrap();
            let ranks: Vec<_> = result
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            assert_eq!(ranks, [0, 1, 0, 1], "{model:?} grid type {grid_type}");
            memory.read(0x7010, &mut result).unwrap();
            assert_eq!(result, [0xff; 16], "{model:?}");
        }
    }

    #[test]
    fn self_copy_rearms_a_null_qmd_and_coalesces_its_same_group_launch() {
        let model = Model::Gb110;
        let backing = 0x20_0000;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &(backing | 1u64).to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();
        let null_qmd = |pending| {
            let mut qmd = [0; QMD_BYTES];
            put_word(&mut qmd, 0, (GRID_NULL as u32) << 23 | pending);
            qmd[72] = QMD_4_1.version;
            qmd
        };

        let mut gate = null_qmd(1);
        gate[46] = 3; // Enable dependent SCHEDULE.
        gate[47] = 4; // SELF_COPY_ON_COMPLETION.
        put_word(&mut gate, 56, 0x3200 >> 8);
        memory.write(0x3000, &gate).unwrap();

        let mut target = null_qmd(0);
        target[46] = 9; // Enable dependent DECREMENT_DEPENDENCE.
        put_word(&mut target, 56, 0x3400 >> 8);
        memory.write(0x3200, &target).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        let mut execute = |mut work: Execution| {
            assert!(work
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(32)
                )
                .unwrap());
        };
        execute(Execution::scheduled(0x3000));
        for (payload, explicit_pcas) in [(1, true), (2, false), (3, true)] {
            let mut signal = null_qmd(1);
            put_word(&mut signal, 40, 3); // Release a single word.
            put_word(&mut signal, 80, 0x7000);
            put_word(&mut signal, 88, payload);
            memory.write(0x3400, &signal).unwrap();

            execute(Execution::scheduled(0x3400));
            if explicit_pcas {
                execute(Execution::scheduled(0x3200));
                execute(Execution::decrementing(0x3000, &[0x3200]));
            } else {
                execute(Execution::decrementing(0x3000, &[]));
            }
            let mut bytes = [0; 4];
            memory.read(0x7000, &mut bytes).unwrap();
            assert_eq!(u32::from_le_bytes(bytes), payload);
        }
    }

    #[test]
    fn qmd5_dependent_wait_requires_a_completed_matching_latch() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();

        let null_qmd = || {
            let mut data = [0; QMD_BYTES];
            put_word(&mut data, 16, (GRID_NULL as u32) << 23);
            data[58] = QMD_5_0.version;
            data
        };
        let mut child = null_qmd();
        put_word(&mut child, 84, 0x3b); // WAIT_ON_LATCH_ID.
        put_word(&mut child, 88, 1 << 27); // WAIT_ON_LATCH_VALID.
        memory.write(0x3200, &child).unwrap();

        let mut parent = null_qmd();
        parent[42] = 3; // Enable dependent SCHEDULE.
        put_word(&mut parent, 48, 0x3200 >> 8);
        put_word(&mut parent, 80, 0x3b); // ARRIVE_AT_LATCH_ID.
        put_word(&mut parent, 88, 1 << 26); // ARRIVE_AT_LATCH_VALID.
        memory.write(0x3000, &parent).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        assert_eq!(
            Execution::scheduled(0x3200)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(32)
                )
                .unwrap_err()
                .to_string(),
            "Unsupported QMD dependency chain"
        );
        let mut independent = parent;
        independent[42] = 0;
        memory.write(0x3000, &independent).unwrap();
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());
        assert!(Execution::scheduled(0x3200)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());

        memory.write(0x3000, &parent).unwrap();
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());

        put_word(&mut child, 84, 0x3c);
        memory.write(0x3200, &child).unwrap();
        assert_eq!(
            Execution::scheduled(0x3000)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(32)
                )
                .unwrap_err()
                .to_string(),
            "Unsupported QMD dependency chain"
        );
    }

    // Write the pointer in constant bank zero to its own address.
    fn write_store_shader(memory: &Memory) {
        let shader: Vec<_> = [
            (0x0000_0000_ff02_7b82u64, 0x000e_2200_0000_0a00u64), // LDC.64 R2, c[0][0].
            (0x0000_0002_0200_7986, 0x000f_e200_0c10_193f),       // STG.E [R2], R2.
            (0x794d, 0x0380_0000),                                // EXIT.
        ]
        .into_iter()
        .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
        .collect();
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x4440u64.to_le_bytes()).unwrap();
    }

    #[test]
    fn qmd5_decrements_resident_grids_before_explicit_schedule() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();

        let mut target = [0; QMD_BYTES];
        target[58] = QMD_5_0.version;
        put_word(&mut target, 36, 3); // Release one word on completion.
        put_word(&mut target, 60, 0x7000);
        put_word(&mut target, 68, 42);

        let mut parent = [0; QMD_BYTES];
        put_word(&mut parent, 16, (GRID_NULL as u32) << 23);
        parent[58] = QMD_5_0.version;
        parent[42] = 9; // Dependent DECREMENT_DEPENDENCE.
        put_word(&mut parent, 48, 0x3200 >> 8);
        memory.write(0x3000, &parent).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        let mut execute = |mut execution: Execution| {
            execution.step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            )
        };
        for kind in [GRID_NULL, GRID_CTA] {
            // Inline upload without an implicit schedule.
            put_word(&mut target, 16, 1 << 30 | (kind as u32) << 23 | 2);
            if kind == GRID_CTA {
                // CUDA graph launches use a resident CTA with two incoming edges.
                target[56] = memory.sass_version;
                put_word(&mut target, 128, 0x5000 >> 4);
                put_word(&mut target, 136, 0x0001_0001);
                put_word(&mut target, 140, 1);
                for offset in [156, 160, 164] {
                    put_word(&mut target, offset, 1);
                }
                put_word(&mut target, 168, 0x6000 >> 6);
                target[174] = 0x08;
                target[232] = 1;
                write_store_shader(&memory);
            }
            memory.write(0x7000, &[0; 4]).unwrap();
            let upload = Execution::inline(&bar, directory, &dma, 0x3200, &target, model).unwrap();
            assert!(execute(upload).unwrap());
            assert!(execute(Execution::scheduled(0x3000)).unwrap());
            let mut released = [0; 4];
            memory.read(0x7000, &mut released).unwrap();
            assert_eq!(u32::from_le_bytes(released), 0);
            let mut stored = [0; 4];
            memory.read(0x4440, &mut stored).unwrap();
            assert_eq!(u32::from_le_bytes(stored), 0);

            // The PCAS decrement must use the descriptor captured by the first signal.
            memory.write(0x3200, &[0; QMD_BYTES]).unwrap();
            assert!(execute(Execution::decrementing(0x3200, &[])).unwrap());
            memory.read(0x7000, &mut released).unwrap();
            assert_eq!(u32::from_le_bytes(released), 42);
            memory.read(0x4440, &mut stored).unwrap();
            assert_eq!(
                u32::from_le_bytes(stored),
                if kind == GRID_CTA { 0x4440 } else { 0 }
            );
        }
        for (kind, count) in [(GRID_CTA, 0), (GRID_QUEUE, 2), (7, 2)] {
            put_word(&mut target, 16, (kind as u32) << 23 | count);
            memory.write(0x3200, &target).unwrap();
            assert_eq!(
                execute(Execution::scheduled(0x3000))
                    .unwrap_err()
                    .to_string(),
                "QMD dependency was not scheduled"
            );
        }
    }

    #[test]
    fn qmd5_zero_work_ctas_complete_dependents_and_releases() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();

        let mut child = [0; QMD_BYTES];
        put_word(&mut child, 16, (GRID_NULL as u32) << 23);
        child[58] = QMD_5_0.version;
        put_word(&mut child, 36, 3); // Release one word on completion.
        put_word(&mut child, 60, 0x7000);
        put_word(&mut child, 68, 42);
        memory.write(0x3200, &child).unwrap();

        let mut parent = [0; QMD_BYTES];
        put_word(&mut parent, 16, (GRID_CTA as u32) << 23);
        parent[56] = memory.sass_version;
        parent[58] = QMD_5_0.version;
        parent[42] = 0x13; // Dependent SCHEDULE with prefetch.
        put_word(&mut parent, 48, 0x3200 >> 8);
        put_word(&mut parent, 136, 0x0001_0001); // One thread, no shader.
        put_word(&mut parent, 140, 1);
        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        let mut submit = |data: &[u8; QMD_BYTES]| {
            memory.write(0x3000, data).unwrap();
            Execution::scheduled(0x3000).step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            )
        };
        assert!(submit(&parent).unwrap());
        let mut released = [0; 4];
        memory.read(0x7000, &mut released).unwrap();
        assert_eq!(u32::from_le_bytes(released), 42);

        put_word(&mut parent, 156, 1); // Nonzero width requires a real shader.
        assert_eq!(
            submit(&parent).unwrap_err().to_string(),
            "QMD has no constant bank zero"
        );

        // R620 radix sort emits a [0, 1, 1] CTA with a RED_ADD release (#861).
        let mut empty = [0; QMD_BYTES];
        put_word(&mut empty, 16, (GRID_CTA as u32) << 23);
        empty[56] = memory.sass_version;
        empty[58] = QMD_5_0.version;
        put_word(&mut empty, 36, 0x13);
        put_word(&mut empty, 60, 0x7000);
        put_word(&mut empty, 68, 1);
        put_word(&mut empty, 136, 0x0001_0100); // 256 threads per block.
        put_word(&mut empty, 140, 1);
        put_word(&mut empty, 160, 1);
        put_word(&mut empty, 164, 1);
        assert!(submit(&empty).unwrap());
        memory.read(0x7000, &mut released).unwrap();
        assert_eq!(u32::from_le_bytes(released), 43);

        put_word(&mut empty, 128, 1); // A program still needs its constant bank.
        assert_eq!(
            submit(&empty).unwrap_err().to_string(),
            "QMD has no constant bank zero"
        );
    }

    #[test]
    fn cyclic_qmd_stops_at_the_chain_limit_across_work_slices() {
        let model = Model::RTX_5090;
        let framebuffer = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();
        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 16, (GRID_NULL as u32) << 23);
        qmd[58] = QMD_5_0.version;
        put_word(&mut qmd, 36, 0x13); // Add one per completion.
        put_word(&mut qmd, 60, 0x7000);
        put_word(&mut qmd, 68, 1);
        qmd[42] = 3; // Schedule the same QMD again.
        put_word(&mut qmd, 48, 0x3000 >> 8);
        memory.write(0x3000, &qmd).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        let mut execution = Execution::scheduled(0x3000);
        let mut step = || {
            execution.step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(1),
            )
        };
        for _ in 0..MAX_DEPENDENT_GRIDS {
            assert!(!step().unwrap());
        }
        assert_eq!(
            step().unwrap_err().to_string(),
            "Unsupported QMD dependency chain"
        );
        let mut value = [0; 4];
        memory.read(0x7000, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value) as usize, MAX_DEPENDENT_GRIDS);
    }

    #[test]
    fn qmd5_release_reductions_preserve_add_and_or_without_other_operations() {
        let model = Model::RTX_5090;
        let framebuffer = File::from(
            memfd_create(
                "gpu-qmd-release-add",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        );
        framebuffer.set_len(model.framebuffer_bytes()).unwrap();
        fcntl_add_seals(&framebuffer, SealFlags::SHRINK).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();
        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 16, (GRID_NULL as u32) << 23);
        qmd[58] = QMD_5_0.version;
        put_word(&mut qmd, 36, 0x13); // One-word unsigned RED_ADD release.
        put_word(&mut qmd, 60, 0x7000);
        put_word(&mut qmd, 68, 7);
        memory.write(0x3000, &qmd).unwrap();
        memory.write(0x7000, &5u32.to_le_bytes()).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        for expected in [12, 19] {
            assert!(Execution::scheduled(0x3000)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(32),
                )
                .unwrap());
            let mut value = [0; 4];
            memory.read(0x7000, &mut value).unwrap();
            assert_eq!(u32::from_le_bytes(value), expected);
        }

        put_word(&mut qmd, 36, 0xd3); // One-word unsigned RED_OR release.
        put_word(&mut qmd, 68, 0x20);
        memory.write(0x3000, &qmd).unwrap();
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            )
            .unwrap());
        let mut value = [0; 4];
        memory.read(0x7000, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 19 | 0x20);

        put_word(&mut qmd, 36, 0x33); // A different reduction operation.
        assert_eq!(
            Qmd::decode(qmd, &QMD_5_0)
                .unwrap()
                .releases(&memory)
                .unwrap_err()
                .to_string(),
            "Unsupported QMD semaphore flags"
        );
    }

    #[test]
    fn device_launched_grid_releases_before_incrementing_its_scheduled_queue() {
        let model = Model::RTX_5090;
        let framebuffer = File::from(
            memfd_create(
                "gpu-device-queue",
                MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
            )
            .unwrap(),
        );
        framebuffer.set_len(model.framebuffer_bytes()).unwrap();
        fcntl_add_seals(&framebuffer, SealFlags::SHRINK).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &0x20_0001u64.to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();

        let mut device_queue = [0; QMD_BYTES];
        put_word(&mut device_queue, 20, 1 << 20); // Circular queue size.
        device_queue[56] = memory.sass_version;
        device_queue[58] = QMD_5_0.version;
        put_word(&mut device_queue, 128, 0x5000 >> 4);
        device_queue[136] = 1; // One thread per queue worker CTA.
        device_queue[138] = 1;
        device_queue[140] = 1;
        put_word(&mut device_queue, 168, 0x6000 >> 6);
        device_queue[174] = 0x08; // Sixteen-byte constant bank zero.
        let bank_one = (0x8000u64 >> 6) | ((0x1c0u64 >> 4) << 51);
        device_queue[176..184].copy_from_slice(&bank_one.to_le_bytes());
        device_queue[232] = 0x11; // Constant banks zero and one are valid.
        memory.write(0x3000, &device_queue).unwrap();
        write_store_shader(&memory);
        let mut bank_one = [0u8; 0x1c0];
        bank_one[0x138..0x140].copy_from_slice(&0x4000u64.to_le_bytes());
        bank_one[0x150..0x154].copy_from_slice(&1u32.to_le_bytes());
        bank_one[0x154..0x158].copy_from_slice(&0x800u32.to_le_bytes());
        bank_one[0x1b8..0x1c0].copy_from_slice(&0x3000u64.to_le_bytes());
        memory.write(0x8000, &bank_one).unwrap();

        let mut child = [0; QMD_BYTES];
        put_word(&mut child, 16, (GRID_NULL as u32) << 23);
        child[58] = QMD_5_0.version;
        put_word(&mut child, 36, 0xd3); // RED_OR one word.
        put_word(&mut child, 60, 0x7000);
        put_word(&mut child, 68, 1);
        child[42] = 1; // Increment the queue put on completion.
        put_word(&mut child, 48, 0x3000 >> 8);
        memory.write(0x3200, &child).unwrap();
        memory.write(0x7000, &0x10u32.to_le_bytes()).unwrap();
        // The worker acknowledges an existing slot. Its write must not
        // resubmit this second child QMD as a new launch.
        put_word(&mut child, 60, 0x7100);
        memory.write(0x4000, &child).unwrap();
        memory.write(0x7100, &0x10u32.to_le_bytes()).unwrap();

        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        assert_eq!(
            Execution::scheduled(0x3200)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(32),
                )
                .unwrap_err()
                .to_string(),
            "Unsupported QMD dependent action"
        );
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            )
            .unwrap());
        assert!(Execution::scheduled(0x3200)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            )
            .unwrap());
        let mut value = [0; 4];
        memory.read(0x7000, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 0x11);
        memory.read(0x3000 + 12, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 1);
        memory.read(0x3000 + 8, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 1);
        memory.read(0x7100, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 0x10);
        memory.read(0x4440, &mut value).unwrap();
        assert_eq!(u32::from_le_bytes(value), 0x4440);

        // A reflected launch pauses its parent until the child has released.
        // The parent's dependent still runs if the child used the last chain
        // slot, but not if it used the last slot of the entire submission.
        child[42] = 0;
        memory.write(0x3400, &child).unwrap();
        for total_remaining in [2, 1] {
            memory.write(0x7000, &0x10u32.to_le_bytes()).unwrap();
            memory.write(0x7100, &0x10u32.to_le_bytes()).unwrap();
            let parent = Completion {
                grid: None,
                stores_validated: false,
                launched_slots: HashSet::new(),
                releases: [Some(Release::Store(0x7000, 0x20, 4)), None, None],
                dependents: [Some((1, 0x3400)), None],
                self_copy: None,
                arrive_latch: None,
                queue_get: None,
            };
            let mut execution = Execution::new(vec![
                Task::Resume(Box::new(parent), 1),
                Task::Schedule(0x3200),
            ]);
            execution.chain_remaining = 1;
            execution.total_remaining = total_remaining;
            let result = execution.step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32),
            );
            if total_remaining == 2 {
                assert!(result.unwrap());
            } else {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "Unsupported QMD dependency chain"
                );
            }
            memory.read(0x7000, &mut value).unwrap();
            assert_eq!(u32::from_le_bytes(value), 0x20);
            memory.read(0x7100, &mut value).unwrap();
            assert_eq!(
                u32::from_le_bytes(value),
                if total_remaining == 2 { 0x11 } else { 0x10 }
            );
        }
    }

    #[test]
    fn resumable_shader_validates_and_orders_stores_and_releases() {
        for model in [Model::H100_SXM, Model::Gb110] {
            check_resumable_shader(model);
        }
    }

    fn check_resumable_shader(model: Model) {
        let backing = 0x20_0000;
        let framebuffer = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar = Bar2::new(framebuffer, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &(backing | 1u64).to_le_bytes())
            .unwrap();
        let memory = Memory::new(&bar, directory, &dma, model).unwrap();

        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 0, (GRID_CTA as u32) << 23);
        put_word(&mut qmd, 40, 3); // Release a single word.
        put_word(&mut qmd, 52, 1); // Constant bank zero is valid.
        qmd[67] = memory.sass_version;
        qmd[72] = memory.layout.version;
        put_word(&mut qmd, 80, 0x8000);
        put_word(&mut qmd, 88, 7);
        for offset in [128, 132, 136, 148] {
            put_word(&mut qmd, offset, 1);
        }
        put_word(&mut qmd, 144, 0x0001_0001);
        put_word(&mut qmd, 152, 0x5000);
        put_word(&mut qmd, 192, 0x6000 >> 6);
        put_word(&mut qmd, 196, 2 << 19);
        memory.write(0x3000, &qmd).unwrap();

        let mut shader = Vec::new();
        for (low, high) in [
            (0x0000_0000_ff02_7b82u64, 0x0a00u64), // Load the first pointer.
            (0x0000_0200_ff04_7b82, 0x0a00),       // Load the second pointer.
            (0x0000_0400_ff09_7b82, 0x0800),       // Load the two words to store.
            (0x0000_0500_ff0a_7b82, 0x0800),
            (0x0000_0009_0200_7986, 0x0c10_1900),
            (0x0000_000a_0400_7986, 0x0c10_1900),
            (0x794d, 0x0380_0000),
        ] {
            shader.extend_from_slice(&low.to_le_bytes());
            shader.extend_from_slice(&high.to_le_bytes());
        }
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7000u64.to_le_bytes()).unwrap();
        memory.write(0x6008, &0x20_0000u64.to_le_bytes()).unwrap();
        memory.write(0x6010, &92u32.to_le_bytes()).unwrap();
        memory.write(0x6014, &93u32.to_le_bytes()).unwrap();
        let mut queue = ComputeQueue::default();
        let mut shared = SharedCompute::default();

        let read_word = |address| {
            let mut bytes = [0; 4];
            memory.read(address, &mut bytes).unwrap();
            u32::from_le_bytes(bytes)
        };
        let mut rejected = Execution::scheduled(0x3000);
        assert!(!rejected
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(8)
            )
            .unwrap());
        assert_eq!(read_word(0x7000), 0);
        assert!(rejected
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(3)
            )
            .is_err());
        assert_eq!(read_word(0x7000), 0);
        assert_eq!(read_word(0x8000), 0);

        memory.write(0x6008, &0x7004u64.to_le_bytes()).unwrap();
        put_word(&mut qmd, 0, (GRID_GPC_CGA as u32) << 23);
        put_word(&mut qmd, 268, 0x01_01_00);
        memory.write(0x3000, &qmd).unwrap();
        assert_eq!(
            Execution::scheduled(0x3000)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut queue, &mut shared),
                    &mut WorkSlice::fixed(128)
                )
                .unwrap_err()
                .to_string(),
            "Unsupported QMD cluster dimensions"
        );
        assert_eq!(read_word(0x7000), 0);
        assert_eq!(read_word(0x8000), 0);

        put_word(&mut qmd, 268, 0x01_01_01);
        memory.write(0x3000, &qmd).unwrap();
        let mut valid = Execution::scheduled(0x3000);
        assert!(!valid
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(8)
            )
            .unwrap());
        assert_eq!(read_word(0x7000), 0);
        assert_eq!(read_word(0x8000), 0);
        assert!(!valid
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(2)
            )
            .unwrap());
        assert_eq!(read_word(0x7000), 0);
        assert_eq!(read_word(0x8000), 0);
        assert!(!valid
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(1)
            )
            .unwrap());
        assert_eq!(read_word(0x7000), 92);
        assert_eq!(read_word(0x7004), 0);
        assert_eq!(read_word(0x8000), 0);
        assert!(valid
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(1)
            )
            .unwrap());
        assert_eq!(read_word(0x7000), 92);
        assert_eq!(read_word(0x7004), 93);
        assert_eq!(read_word(0x8000), 7);

        // A system-scope store becomes visible while the grid is still
        // executing. Ordinary stores remain staged until it can retire.
        shader[4 * 16 + 8..4 * 16 + 12].copy_from_slice(&0x0c11_5900u32.to_le_bytes());
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7008u64.to_le_bytes()).unwrap();
        memory.write(0x6008, &0x700cu64.to_le_bytes()).unwrap();
        memory.write(0x8000, &0u32.to_le_bytes()).unwrap();
        let mut visible = Execution::scheduled(0x3000);
        assert!(!visible
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(6)
            )
            .unwrap());
        assert_eq!(read_word(0x7008), 0);
        assert!(!visible
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(1)
            )
            .unwrap());
        assert!(!visible
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(2)
            )
            .unwrap());
        assert_eq!(read_word(0x7008), 92);
        assert_eq!(read_word(0x700c), 0);
        assert_eq!(read_word(0x8000), 0);
        assert!(visible
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());
        assert_eq!(read_word(0x700c), 93);
        assert_eq!(read_word(0x8000), 7);

        // REDG observes a prior ordinary store to the same local address.
        let store = 4 * 16;
        let reduction = 5 * 16;
        shader[store + 8..store + 12].copy_from_slice(&0x0c10_1900u32.to_le_bytes());
        shader[reduction..reduction + 8].copy_from_slice(&0x0000_000a_0400_798eu64.to_le_bytes());
        shader[reduction + 8..reduction + 16].copy_from_slice(&0x0c12_e500u64.to_le_bytes());
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7010u64.to_le_bytes()).unwrap();
        memory.write(0x6008, &0x7010u64.to_le_bytes()).unwrap();
        memory.write(0x8000, &0u32.to_le_bytes()).unwrap();
        let mut atomic = Execution::scheduled(0x3000);
        assert!(atomic
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());
        assert_eq!(read_word(0x7010), 185);
        assert_eq!(read_word(0x8000), 7);

        // CAS sees the staged store, returns the old value, and preserves
        // memory when the next comparison fails.
        let cas = [
            (0x0000_0000_ff02_7b82u64, 0x0a00u64), // Load the destination address.
            (0x0000_005c_0004_7802, 0x0f00),       // MOV R4, 92.
            (0x0000_0061_0005_7802, 0x0f00),       // MOV R5, 97.
            (0x0000_0004_0200_7986, 0x0c10_1900),  // STG [R2], R4.
            (0x0000_0004_0206_738b, 0x001e_a105),  // CAS R6, [R2], R4, R5.
            (0x0000_0004_0207_738b, 0x001e_a104),  // CAS R7, [R2], R4, R4.
            (0x0000_0406_0200_7986, 0x0c10_1900),  // STG [R2+4], R6.
            (0x0000_0807_0200_7986, 0x0c10_1900),  // STG [R2+8], R7.
            (0x794d, 0x0380_0000),
        ];
        let cas_code: Vec<_> = cas
            .into_iter()
            .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
            .collect();
        memory.write(0x5000, &cas_code).unwrap();
        memory.write(0x6000, &0x7010u64.to_le_bytes()).unwrap();
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());
        assert_eq!(read_word(0x7010), 97);
        assert_eq!(read_word(0x7014), 92);
        assert_eq!(read_word(0x7018), 97);

        // The native integer-division sequence uses IMAD.HI with a
        // register pair as the addend.
        let multiply = [
            (0x0000_0000_ff02_7b82u64, 0x0a00u64),
            (0x0000_0200_ff04_7b82, 0x0a00),
            (0xffff_ffff_0006_7802, 0x0f00),
            (0x0000_0002_0007_7802, 0x0f00),
            (0x0000_0007_0608_7227, 0x078e_0004),
            (0x0000_0008_0200_7986, 0x0c10_1900),
            (0x794d, 0x0380_0000),
        ];
        for (index, (low, high)) in multiply.into_iter().enumerate() {
            shader[index * 16..index * 16 + 8].copy_from_slice(&low.to_le_bytes());
            shader[index * 16 + 8..index * 16 + 16].copy_from_slice(&high.to_le_bytes());
        }
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7020u64.to_le_bytes()).unwrap();
        memory
            .write(0x6008, &0x0000_0009_0000_0005u64.to_le_bytes())
            .unwrap();
        assert!(Execution::scheduled(0x3000)
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(32)
            )
            .unwrap());
        assert_eq!(read_word(0x7020), 11);

        // Each lane writes its index to a different word after a yield. Split
        // the first dispatch across work slices and check every lane on resume.
        put_word(&mut qmd, 144, 0x0001_0004);
        memory.write(0x3000, &qmd).unwrap();
        shader.clear();
        for (low, high) in [
            (0x0000_0000_ff02_7b82u64, 0x0a00u64), // Load the base pointer.
            (0x0000_0000_0007_7919, 0x2100),       // Read the thread index.
            (0x0000_0004_0702_7825, 0x078e_0002),  // Index a word from the base.
            (0x7946, 0x0380_0000),                 // Yield to peer work.
            (0x0000_0007_0200_7986, 0x0c10_1900),
            (0x794d, 0x0380_0000),
        ] {
            shader.extend_from_slice(&low.to_le_bytes());
            shader.extend_from_slice(&high.to_le_bytes());
        }
        memory.write(0x5000, &shader).unwrap();
        memory.write(0x6000, &0x7040u64.to_le_bytes()).unwrap();
        memory.write(0x7040, &[0xff; 16]).unwrap();
        let mut batched = Execution::scheduled(0x3000);
        assert!(!batched
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(3)
            )
            .unwrap());
        assert!(!batched
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(128)
            )
            .unwrap());
        assert_eq!(read_word(0x7040), u32::MAX);
        assert!(batched
            .step(
                &bar,
                directory,
                &dma,
                model,
                (&mut queue, &mut shared),
                &mut WorkSlice::fixed(128)
            )
            .unwrap());
        for lane in 0..4 {
            assert_eq!(read_word(0x7040 + 4 * lane), lane as u32);
        }
    }
}
