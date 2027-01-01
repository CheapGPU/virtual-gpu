/* SPDX-License-Identifier: MIT */

use std::sync::atomic::{AtomicU64, Ordering};
use std::{fmt, io};

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::compute::{ComputeQueue, Execution, SharedCompute, TexturePool, QMD_BYTES};
use super::{
    double_word, gpu_time_ns, word, WorkSlice, GMMU_V3_VA_SIZE, NV_ERR_INVALID_ADDRESS,
    NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED, PAGE,
};

mod mme;
mod rectangle;

use rectangle::{BlockLinearRegisters, Rectangle, Surface};

pub(super) const PARAMS_SIZE: usize = 368;
pub(super) const COPY_OBJECT_PARAMS_SIZE: usize = 8;
pub(super) const ENGINE_TYPE: u32 = 13;
pub(super) const GP100_UVM_SW: u32 = 0xc076;
// NV2080_ENGINE_TYPE_COPY(0) for the GR0 runlist.
pub(super) const GRAPHICS_COPY_ENGINE_TYPE: u32 = 9;
// GB100 and GB110 reserve the first two local copy IDs for GR copy engines.
const BLACKWELL_FIRST_ASYNC_ENGINE_TYPE: u32 = 11;
pub(super) const RUNLIST_ID: u32 = 1;
const BOOT_CHANNEL_COUNT: u32 = 8;
// Stock libcuda opens several graphics channels for a single context.
const COMPUTE_CHANNEL_COUNT: u32 = 32;

const GP_ENTRY_SIZE: u64 = 8;
const GP_ENTRIES_MAX: u32 = 4096;
const USERD_SIZE: u64 = 512;
const USERD_GP_GET: u64 = 34 * 4;
const USERD_GP_PUT: u64 = 35 * 4;
const FAST_SCRUB_SEGMENT_SIZE: usize = 0x94;
// NVC96F_GP_ENTRY1_LENGTH is a 21-bit count of DWORDs. It includes
// packet headers and method arguments around an inline transfer.
const GP_ENTRY_LENGTH_MASK: usize = (1 << 21) - 1;
const MAX_COPY_PUSHBUFFER_BYTES: usize = GP_ENTRY_LENGTH_MASK * size_of::<u32>();
const MAX_COPY_BYTES_PER_PUSHBUFFER: usize = 16 * 1024 * 1024;
const NOTIFIER_SIZE: u64 = 16;
const NOTIFIER_STATUS_OFFSET: usize = 14;
// nverror.h and cl2080_notification.h define the fault and engine IDs.
const GR_EXCEPTION: u32 = 13;
const PBDMA_ERROR: u32 = 32;
const GRAPHICS_ENGINE: u16 = 1;
const ADDRESS_SPACE_SYSTEM: u32 = 1;
const ADDRESS_SPACE_FB: u32 = 2;
const CLEAR_FAULTED_A: u32 = 0x110;
const CLEAR_FAULTED_B: u32 = 0x114;
const CLEAR_ENGINE_FAULTED: u32 = 1 << 2;

#[derive(Debug)]
pub(super) struct CopyPageFault {
    pub(super) fault: super::PageFault,
    pub(super) engine: super::fault_buffer::CopyEngine,
}

impl fmt::Display for CopyPageFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fault.fmt(formatter)
    }
}

impl std::error::Error for CopyPageFault {}

// R620 adds hHandleVASpace and alignment padding before the u64 userdOffset array.
fn channel_descriptor_shift(params: &[u8]) -> usize {
    params.len() - PARAMS_SIZE
}

pub(super) fn params_size(r620: bool) -> usize {
    PARAMS_SIZE + usize::from(r620) * 8
}

pub(super) fn engine_type(params: &[u8]) -> u32 {
    word(params, 128 + channel_descriptor_shift(params))
}

pub(super) fn mig_copy_engine_type(model: Model) -> u32 {
    match model {
        Model::Gh100(_) => GRAPHICS_COPY_ENGINE_TYPE,
        Model::Gb100 | Model::Gb110 => BLACKWELL_FIRST_ASYNC_ENGINE_TYPE,
        _ => ENGINE_TYPE,
    }
}

pub(super) fn channel_count(model: Model, runlist: u32) -> u32 {
    match runlist {
        // The driver allocates channels for both UVM and CUDA contexts.
        super::rm_alloc::GRAPHICS_RUNLIST_ID | RUNLIST_ID if model.has_compute_channels() => {
            COMPUTE_CHANNEL_COUNT
        }
        _ => BOOT_CHANNEL_COUNT,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GpfifoChannel {
    pub(super) handle: u32,
    pub(super) generation: u64,
    pub(super) id: u32,
    pub(super) runlist: u32,
    pub(super) instance: u64,
    pub(super) ve_id: u16,
    fault_replayed: bool,
    copy_fault_clears: Vec<u64>,
    pub(super) fifo_va: u64,
    pub(super) entries: u32,
    pub(super) userd: u64,
    pub(super) object: Option<u32>,
    pub(super) paired_copy: Option<u32>,
    pub(super) uvm_object: Option<u32>,
    pub(super) enabled: bool,
    error_notifier: Option<u64>,
    model: Model,
    scrub: bool,
    pub(super) scrub_vaspace: Option<u32>,
    copy: CopyState,
    get: u32,
}

impl GpfifoChannel {
    pub(super) fn from_params(
        handle: u32,
        params: &[u8],
        dma: &DmaMappings,
        model: Model,
        scrub_vaspace: Option<u32>,
    ) -> Result<Self, u32> {
        let mut channel = Self::parse(handle, params, dma, model, RUNLIST_ID)?;
        channel.scrub_vaspace = scrub_vaspace;
        if engine_type(params) != channel.scrub_engine_type() {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        channel.scrub = true;
        Ok(channel)
    }

    pub(super) fn scrub_engine_type(&self) -> u32 {
        if self.scrub_vaspace.is_some() {
            mig_copy_engine_type(self.model)
        } else {
            ENGINE_TYPE
        }
    }

    pub(super) fn parse(
        handle: u32,
        params: &[u8],
        dma: &DmaMappings,
        model: Model,
        runlist: u32,
    ) -> Result<Self, u32> {
        let descriptor = 248 + channel_descriptor_shift(params);
        let notifier = double_word(params, descriptor);
        if word(params, descriptor + 16) != ADDRESS_SPACE_SYSTEM
            || double_word(params, descriptor + 8) < 2 * NOTIFIER_SIZE
            || !notifier.is_multiple_of(NOTIFIER_SIZE)
            || dma
                .check_write(notifier, (2 * NOTIFIER_SIZE) as usize)
                .is_err()
        {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
        let mut channel = Self::parse_ring(handle, params, model, runlist)?;
        channel.error_notifier = Some(notifier);
        Ok(channel)
    }

    pub(super) fn parse_initialization(
        handle: u32,
        params: &[u8],
        dma: &DmaMappings,
        model: Model,
    ) -> Result<Self, u32> {
        // The stock graphics initialization channel deliberately has no
        // command ring address, subcontext, or error notifier descriptor.
        let shift = channel_descriptor_shift(params);
        if double_word(params, 8) != 0
            || word(params, 24) != 0
            || params[248 + shift..272 + shift]
                .iter()
                .any(|&byte| byte != 0)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let ramfc = framebuffer_descriptor(params, 192 + shift, USERD_SIZE, model)?;
        let method = double_word(params, 216 + shift);
        let method_size = double_word(params, 224 + shift);
        if !ramfc.is_multiple_of(USERD_SIZE)
            || word(params, 232 + shift) != ADDRESS_SPACE_SYSTEM
            || method_size < PAGE as u64
            || !method.is_multiple_of(PAGE as u64)
            || usize::try_from(method_size)
                .ok()
                .is_none_or(|size| dma.check_write(method, size).is_err())
        {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
        Self::parse_ring(handle, params, model, super::rm_alloc::GRAPHICS_RUNLIST_ID)
    }

    fn parse_ring(handle: u32, params: &[u8], model: Model, runlist: u32) -> Result<Self, u32> {
        // 580.196.07 alloc_channel.h and kernel_channel.c encode the
        // CPU-RM-assigned channel ID in the fixed USERD page and index fields.
        let flags = word(params, 20);
        let page = (flags >> 12) & 0x1ff;
        let index = (flags >> 8) & 7;
        let id = page * 8 + index;
        let fifo_va = double_word(params, 8);
        let entries = word(params, 16);
        if flags & (1 << 21) == 0
            || id >= channel_count(model, runlist)
            || !entries.is_power_of_two()
            || entries > GP_ENTRIES_MAX
            || !fifo_va.is_multiple_of(GP_ENTRY_SIZE)
            || !fifo_va
                .checked_add(u64::from(entries) * GP_ENTRY_SIZE)
                .is_some_and(|end| end <= GMMU_V3_VA_SIZE)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let shift = channel_descriptor_shift(params);
        let instance = framebuffer_descriptor(params, 144 + shift, PAGE as u64, model)?;
        let userd = framebuffer_descriptor(params, 168 + shift, USERD_SIZE, model)?;
        if !instance.is_multiple_of(PAGE as u64) || !userd.is_multiple_of(USERD_SIZE) {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
        static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            handle,
            generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
            id,
            runlist,
            instance,
            ve_id: 0,
            fault_replayed: false,
            copy_fault_clears: Vec::new(),
            fifo_va,
            entries,
            userd,
            object: None,
            paired_copy: None,
            uvm_object: None,
            enabled: false,
            error_notifier: None,
            model,
            scrub: false,
            scrub_vaspace: None,
            copy: CopyState::default(),
            get: 0,
        })
    }

    pub(super) fn token(&self) -> u32 {
        // GB100 and GB110 use the GB100 kernel HAL token format.
        // GB202 and GR100 set the runlist-doorbell enable bit.
        let esched = u32::from(matches!(self.model, Model::Gb202(_) | Model::Gr100)) << 30;
        esched | (self.runlist << 16) | self.id
    }

    pub(super) fn take_fault_replay(&mut self) -> bool {
        std::mem::take(&mut self.fault_replayed)
    }

    pub(super) fn take_copy_fault_clears(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.copy_fault_clears)
    }

    fn attribute_fault(&self, command: &CopyCommand, error: io::Error) -> io::Error {
        if !self.model.is_gb202()
            || !matches!(
                command,
                CopyCommand::Rectangle(_) | CopyCommand::Transfer { .. } | CopyCommand::Fill { .. }
            )
        {
            return error;
        }
        let engine = if self.runlist == RUNLIST_ID {
            super::fault_buffer::CopyEngine::Dedicated
        } else if self.paired_copy.is_some() {
            super::fault_buffer::CopyEngine::Paired
        } else {
            return error;
        };
        match error.get_ref().and_then(|inner| inner.downcast_ref()) {
            Some(fault) => io::Error::other(CopyPageFault {
                fault: *fault,
                engine,
            }),
            None => error,
        }
    }

    pub(super) fn report_error(&mut self, dma: &DmaMappings) -> io::Result<()> {
        self.enabled = false;
        let Some(address) = self.error_notifier else {
            return Ok(());
        };
        let (fault, engine) = if self.runlist == super::rm_alloc::GRAPHICS_RUNLIST_ID {
            (GR_EXCEPTION, GRAPHICS_ENGINE)
        } else {
            (PBDMA_ERROR, ENGINE_TYPE as u16)
        };
        let mut fields = [0; NOTIFIER_STATUS_OFFSET];
        fields[..8].copy_from_slice(&gpu_time_ns().to_le_bytes());
        fields[8..12].copy_from_slice(&fault.to_le_bytes());
        fields[12..].copy_from_slice(&engine.to_le_bytes());

        // NvNotification publishes its status last. NVIDIA's robust-channel
        // handler uses 0xffff to mark the failed channel.
        dma.check_write(address, NOTIFIER_SIZE as usize)?;
        dma.write_all(address, &fields)?;
        dma.write_all(
            address + NOTIFIER_STATUS_OFFSET as u64,
            &u16::MAX.to_le_bytes(),
        )
    }

    pub(super) fn service(
        &mut self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        shared: &mut SharedCompute,
        work: &mut Option<PushWork>,
        slice: &mut WorkSlice<'_>,
    ) -> io::Result<bool> {
        let mut put_bytes = [0; 4];
        bar2.read_framebuffer(self.userd + USERD_GP_PUT, &mut put_bytes)?;
        let put = u32::from_le_bytes(put_bytes);
        if put >= self.entries {
            return Err(invalid("Copy channel put index is outside its ring"));
        }
        if !self.scrub {
            return self.service_copy(bar2, directory, dma, shared, put, (work, slice));
        }
        let pushbuffer = self
            .fifo_va
            .checked_sub(u64::from(self.entries) * FAST_SCRUB_SEGMENT_SIZE as u64)
            .ok_or_else(|| invalid("Copy channel pushbuffer range underflows"))?;
        let host_semaphore = self.fifo_va + u64::from(self.entries) * GP_ENTRY_SIZE;
        while self.get != put && slice.remaining != 0 {
            slice.remaining -= 1;
            let next = (self.get + 1) & (self.entries - 1);
            // channelFillGpFifo writes into the current ring entry
            // and points it at the next method block. The host semaphore
            // carries that same next index.
            let mut entry = [0; 8];
            let address = self.fifo_va + u64::from(self.get) * GP_ENTRY_SIZE;
            bar2.read_virtual(directory, address, &mut entry, dma)?;
            let lo = word(&entry, 0);
            let hi = word(&entry, 4);
            let bytes = (((hi >> 10) & 0x1f_ffff) as usize) * 4;
            let address = (u64::from(hi & 0xff) << 32) | u64::from(lo);
            let expected = pushbuffer + u64::from(next) * FAST_SCRUB_SEGMENT_SIZE as u64;
            if hi & (1 << 9) != 0
                || address != expected
                || !(4..=FAST_SCRUB_SEGMENT_SIZE).contains(&bytes)
            {
                return Err(invalid("Invalid scrub pushbuffer entry"));
            }
            let mut segment = [0; FAST_SCRUB_SEGMENT_SIZE];
            bar2.read_virtual(directory, address, &mut segment[..bytes], dma)?;
            let transfer = Transfer::decode(&segment[..bytes], host_semaphore, next, self.model)?;
            transfer.execute(bar2, directory, dma)?;
            bar2.write_framebuffer(self.userd + USERD_GP_GET, &next.to_le_bytes())?;
            self.get = next;
        }
        Ok(self.get == put)
    }

    fn service_copy(
        &mut self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        shared: &mut SharedCompute,
        put: u32,
        progress: (&mut Option<PushWork>, &mut WorkSlice<'_>),
    ) -> io::Result<bool> {
        let (work, slice) = progress;
        while self.get != put && slice.remaining != 0 {
            if work.is_none() {
                *work = Some(self.decode_pushbuffer(bar2, directory, dma)?);
            }
            let push = work.as_mut().unwrap();
            if let Some(compute) = &mut push.compute {
                if !compute.step(
                    bar2,
                    directory,
                    dma,
                    self.model,
                    (&mut push.state.compute.queue, shared),
                    slice,
                )? {
                    return Ok(false);
                }
                push.compute = None;
                if slice.remaining == 0 {
                    return Ok(false);
                }
            }
            // Poll at the acquire's position in the pushbuffer. A retry must
            // keep that command pending and preserve preceding work.
            if let Some(CopyCommand::Acquire(semaphore)) = push.commands.as_slice().first() {
                let result = semaphore.wait(bar2, directory, dma);
                push.waiting_for_acquire =
                    matches!(&result, Err(e) if e.kind() == io::ErrorKind::WouldBlock);
                result?;
            }
            if let Some(command) = push.commands.as_slice().first() {
                slice.remaining -= 1;
                push.compute = command
                    .execute(bar2, directory, dma, self.model, &push.scheduled_by_pcas)
                    .map_err(|error| self.attribute_fault(command, error))?;
                match command {
                    CopyCommand::ScheduleQmd(address) => push.scheduled_by_pcas.push(*address),
                    CopyCommand::DecrementQmdDependency(_) => (),
                    _ => push.scheduled_by_pcas.clear(),
                }
                match command {
                    CopyCommand::ReplayFaults => self.fault_replayed = true,
                    CopyCommand::ClearCopyFault(instance) => self.copy_fault_clears.push(*instance),
                    _ => (),
                }
                push.commands.next();
            } else {
                let next = (self.get + 1) & (self.entries - 1);
                bar2.write_framebuffer(self.userd + USERD_GP_GET, &next.to_le_bytes())?;
                log::trace!(
                    "GPU channel {}:{} consumed copy queue entry {}",
                    self.runlist,
                    self.id,
                    self.get
                );
                std::mem::swap(&mut self.copy, &mut push.state);
                self.get = next;
                *work = None;
            }
        }
        Ok(self.get == put && work.is_none())
    }

    fn decode_pushbuffer(
        &self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<PushWork> {
        let mut entry = [0; 8];
        let ring_address = self.fifo_va + u64::from(self.get) * GP_ENTRY_SIZE;
        bar2.read_virtual(directory, ring_address, &mut entry, dma)?;
        let low = word(&entry, 0);
        let high = word(&entry, 4);
        let bytes = ((high >> 10) as usize & GP_ENTRY_LENGTH_MASK) * size_of::<u32>();
        let mut state = self.copy.clone();
        if bytes == 0 {
            // clc96f.h defines NOP and SET_PB_SEGMENT_EXTENDED_BASE control entries.
            match high {
                0 if low == 0 => {}
                4 if low & !0x01ff_ff00 == 0 => state.pushbuffer_base = u64::from(low >> 8) << 40,
                _ => return Err(invalid("Unsupported GPFIFO control entry")),
            }
            return Ok(PushWork {
                state,
                commands: Vec::new().into_iter(),
                compute: None,
                waiting_for_acquire: false,
                scheduled_by_pcas: Vec::new(),
            });
        }
        // A subroutine entry also supplies a bounded fetch address and length.
        // Waiting for earlier entries is implicit because the queue retires in order.
        if low & 3 != 0 || high & 0x100 != 0 {
            log::trace!(
                "Copy FIFO entry runlist={} channel={} index={} low_flags={:#x} high_flags={:#x} bytes={bytes}",
                self.runlist,
                self.id,
                self.get,
                low & 3,
                high & 0x8000_0300
            );
            return Err(invalid("Unsupported copy pushbuffer entry"));
        }
        let address = state.pushbuffer_base | (u64::from(high & 0xff) << 32) | u64::from(low);
        let mut methods = vec![0; bytes];
        bar2.read_virtual(directory, address, &mut methods, dma)?;
        state.uvm_allowed = self.uvm_object.is_some();
        let compute = self.runlist == super::rm_alloc::GRAPHICS_RUNLIST_ID;
        let copy_class =
            (!compute || self.paired_copy.is_some()).then_some(self.model.copy_object_class());
        let compute_class = self.model.compute_object_class().filter(|_| compute);
        let commands = state.decode(&methods, copy_class, compute_class)?;
        for command in &commands {
            command
                .validate(bar2, directory, dma, self.model)
                .map_err(|error| self.attribute_fault(command, error))?;
        }
        Ok(PushWork {
            state,
            commands: commands.into_iter(),
            compute: None,
            waiting_for_acquire: false,
            scheduled_by_pcas: Vec::new(),
        })
    }
}

pub(super) struct PushWork {
    state: CopyState,
    commands: std::vec::IntoIter<CopyCommand>,
    compute: Option<Execution>,
    // Set only after the channel actually polls an unsatisfied acquire.
    waiting_for_acquire: bool,
    // A group is confined to consecutive PCAS commands in this pushbuffer.
    scheduled_by_pcas: Vec<u64>,
}

impl PushWork {
    // An undecoded peer must get a turn before we can classify it as waiting.
    pub(super) fn needs_slice(work: Option<&Self>) -> bool {
        work.is_none_or(|work| !work.waiting_for_acquire)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Semaphore {
    address: u64,
    payload: u32,
}

impl Semaphore {
    fn wait(self, bar2: &Bar2, directory: VirtualDirectory, dma: &DmaMappings) -> io::Result<()> {
        let mut value = [0; 4];
        bar2.read_virtual(directory, self.address, &mut value, dma)?;
        if u32::from_le_bytes(value).wrapping_sub(self.payload) < (1 << 31) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "GPU acquire is waiting",
            ))
        }
    }

    fn release(self, timestamp: bool) -> io::Result<CopyCommand> {
        let width = if timestamp { 16 } else { 4 };
        if self.address == 0 || !self.address.is_multiple_of(width) {
            return Err(invalid("Invalid copy semaphore address"));
        }
        Ok(CopyCommand::Release {
            semaphore: self,
            timestamp,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CopyState {
    subchannels: [u16; 8],
    source: u64,
    destination: u64,
    source_target: u32,
    destination_target: u32,
    source_pitch: u32,
    destination_pitch: u32,
    source_block: BlockLinearRegisters,
    destination_block: BlockLinearRegisters,
    line_length: u32,
    line_count: u32,
    copy_semaphore: Semaphore,
    host_semaphore: Semaphore,
    mem_op_c: u32,
    remap_const_a: u32,
    remap_const_b: u32,
    remap_components: u32,
    compute: ComputeState,
    uvm_allowed: bool,
    clear_faulted_low: Option<u32>,
    pushbuffer_base: u64,
}

// The first packet starts at CALL. Adjacent packets may supply more words
// to its DATA method on the same subchannel. Stop at any other method so
// the interpreter still detects missing and unused arguments.
fn macro_parameters<'a>(
    methods: &'a [u8],
    cursor: &'a mut usize,
    call: u32,
    mut remaining: usize,
) -> impl Iterator<Item = u32> + 'a {
    let data_method = (call & 0xffff) + 1;
    std::iter::from_fn(move || {
        if remaining == 0 {
            let header = methods
                .get(*cursor..*cursor + 4)
                .map(|bytes| word(bytes, 0))?;
            let count = ((header >> 16) & 0x1fff) as usize;
            // Incrementing packets can write DATA only once.
            if header & 0xffff != data_method
                || !matches!((header >> 29, count), (1 | 5, 1) | (3, 1..))
                || count > (methods.len() - *cursor - 4) / 4
            {
                return None;
            }
            *cursor += 4;
            remaining = count;
        }
        let value = word(methods, *cursor);
        *cursor += 4;
        remaining -= 1;
        Some(value)
    })
}

impl CopyState {
    fn decode(
        &mut self,
        methods: &[u8],
        copy_class: Option<u32>,
        compute_class: Option<u32>,
    ) -> io::Result<Vec<CopyCommand>> {
        let mut commands = Vec::new();
        let mut cursor = 0;
        let mut macro_steps = mme::STEPS_PER_PUSHBUFFER;
        while cursor < methods.len() {
            let header = word(methods, cursor);
            cursor += 4;
            if header == 0 {
                continue; // NV906F_DMA_NOP.
            }
            let opcode = header >> 29;
            let count_or_data = ((header >> 16) & 0x1fff) as usize;
            let subchannel = ((header >> 13) & 7) as usize;
            let mut method = (header & 0xfff) * 4;
            // cl906f.h defines incrementing, non-incrementing, immediate,
            // and increment-once method formats.
            if opcode == 4 {
                self.method(
                    subchannel,
                    method,
                    count_or_data as u32,
                    copy_class,
                    compute_class,
                    &mut commands,
                )?;
                continue;
            }
            if opcode == 3 && method == 0x008 && count_or_data <= (methods.len() - cursor) / 4 {
                // The UVM driver embeds page table data as the arguments of a host NOP.
                cursor += count_or_data * 4;
                continue;
            }
            if !matches!(opcode, 1 | 3 | 5)
                || count_or_data == 0
                || count_or_data > (methods.len() - cursor) / 4
            {
                return Err(invalid("Unsupported copy method packet"));
            }
            if mme::ProgramRam::is_call(method)
                && compute_class == Some(u32::from(self.subchannels[subchannel]))
            {
                if (opcode == 1 && count_or_data > 2) || (opcode == 3 && count_or_data > 1) {
                    return Err(invalid("Unsupported MME argument packet"));
                }
                let parameters = macro_parameters(methods, &mut cursor, header, count_or_data);
                let program = self.compute.macro_program;
                let read = program.run(method, parameters, &mut macro_steps, |method, value| {
                    self.compute.method(method, value, &mut commands)
                })?;
                if let Some(read) = read {
                    let Some(CopyCommand::InlineWrite {
                        destination,
                        expected,
                        bytes,
                    }) = commands.pop()
                    else {
                        return Err(invalid("MME FIFO read requires an inline DMA launch"));
                    };
                    // The FIFO supplies full words even when only part of the
                    // last one belongs to the inline DMA row (#828).
                    if !bytes.is_empty() || read.words != expected.div_ceil(size_of::<u32>()) {
                        return Err(invalid(
                            "MME FIFO read does not match the inline DMA length",
                        ));
                    }
                    commands.push(CopyCommand::Transfer {
                        source: CopyEndpoint::Virtual(read.address),
                        destination: CopyEndpoint::Virtual(destination),
                        length: expected,
                    });
                }
                continue;
            }
            for index in 0..count_or_data {
                let value = word(methods, cursor);
                cursor += 4;
                self.method(
                    subchannel,
                    method,
                    value,
                    copy_class,
                    compute_class,
                    &mut commands,
                )?;
                if opcode == 1 || (opcode == 5 && index == 0) {
                    method += 4;
                }
            }
        }
        let length: u64 = commands
            .iter()
            .map(|command| match command {
                CopyCommand::Transfer { length, .. }
                | CopyCommand::Fill { length, .. }
                | CopyCommand::Clear { length, .. } => *length as u64,
                CopyCommand::Rectangle(copy) => copy.byte_count(),
                CopyCommand::InlineWrite { expected, .. } => *expected as u64,
                CopyCommand::InlineQmd { .. } => QMD_BYTES as u64,
                CopyCommand::Acquire(_)
                | CopyCommand::ReplayFaults
                | CopyCommand::Release { .. }
                | CopyCommand::ScheduleQmd(_)
                | CopyCommand::DecrementQmdDependency(_)
                | CopyCommand::ClearCopyFault(_) => 0,
            })
            .sum();
        if length > MAX_COPY_BYTES_PER_PUSHBUFFER as u64 {
            return Err(invalid("DMA copy exceeds the pushbuffer transfer limit"));
        }
        Ok(commands)
    }

    fn method(
        &mut self,
        subchannel: usize,
        method: u32,
        value: u32,
        copy_class: Option<u32>,
        compute_class: Option<u32>,
        commands: &mut Vec<CopyCommand>,
    ) -> io::Result<()> {
        match method {
            0 if Some(value) == copy_class
                || Some(value) == compute_class
                || (self.uvm_allowed && value == GP100_UVM_SW) =>
            {
                self.subchannels[subchannel] = value as u16;
                if self.uvm_allowed && subchannel == 0 && Some(value) == copy_class {
                    // UVM binds the dedicated CE through the host subchannel
                    // during initialization and issues CE methods on subchannel 4.
                    self.subchannels[4] = value as u16;
                }
                return Ok(());
            }
            0x008 => return Ok(()), // NV906F_NOP.
            // Host barriers and TLB invalidations retire in queue order.
            // The software MMU walks current page tables and has no cached translations.
            0x078 if self.uvm_allowed && subchannel == 0 && value <= 1 => return Ok(()), // WFI.
            0x028 | 0x02c if self.uvm_allowed && subchannel == 0 => return Ok(()),
            0x030 if self.uvm_allowed && subchannel == 0 => self.mem_op_c = value,
            0x034 if self.uvm_allowed && subchannel == 0 => {
                let replay = (self.mem_op_c >> 2) & 7;
                let supported = match value >> 27 {
                    5 => self.mem_op_c <= 1, // MEMBAR.
                    9 => replay == 0,        // MMU_TLB_INVALIDATE.
                    // The driver asks to replay when enabling an empty fault queue.
                    10 => replay <= 2,    // MMU_TLB_INVALIDATE_TARGETED.
                    14 | 16 | 17 => true, // L2 flush or system-memory invalidation.
                    _ => false,
                };
                if !supported {
                    log::debug!(
                        "Unsupported UVM memory operation operand={:#010x} command={value:#010x}",
                        self.mem_op_c
                    );
                    return Err(invalid("Unsupported UVM memory operation"));
                }
                if value >> 27 == 10 && replay != 0 {
                    commands.push(CopyCommand::ReplayFaults);
                }
            }
            0x05c => self.host_semaphore.address = set_low(self.host_semaphore.address, value),
            0x060 if value < (1 << 25) => {
                self.host_semaphore.address = set_high(self.host_semaphore.address, value)
            }
            0x064 => self.host_semaphore.payload = value,
            0x068 if value == 0 => {}
            // The host class defines bit 12 as the optional TSG switch.
            0x06c if matches!(value, 0x0003 | 0x1003) => {
                if self.host_semaphore.address == 0
                    || !self.host_semaphore.address.is_multiple_of(4)
                {
                    return Err(invalid("Invalid GPU acquire address"));
                }
                commands.push(CopyCommand::Acquire(self.host_semaphore));
            }
            0x06c if matches!(value, 1 | 0x0010_0001) => {
                commands.push(self.host_semaphore.release(false)?)
            }
            _ if Some(u32::from(self.subchannels[subchannel])) == copy_class => match method {
                0x100 => (), // NVC7B5_NOP, retained by Blackwell copy classes.
                0x240 if value < (1 << 25) => {
                    self.copy_semaphore.address = set_high(self.copy_semaphore.address, value)
                }
                0x244 => self.copy_semaphore.address = set_low(self.copy_semaphore.address, value),
                0x248 => self.copy_semaphore.payload = value,
                0x260 if self.uvm_allowed && value <= 2 => self.source_target = value,
                0x264 if self.uvm_allowed && value <= 2 => self.destination_target = value,
                0x400 if value < (1 << 25) => self.source = set_high(self.source, value),
                0x404 => self.source = set_low(self.source, value),
                0x408 if value < (1 << 25) => self.destination = set_high(self.destination, value),
                0x40c => self.destination = set_low(self.destination, value),
                0x410 => self.source_pitch = value,
                0x414 => self.destination_pitch = value,
                0x418 => self.line_length = value,
                0x41c => self.line_count = value,
                0x6fc if self.uvm_allowed && value == 0 => (), // Non-discardable scrub.
                0x700 => self.remap_const_a = value,
                0x704 if self.uvm_allowed => self.remap_const_b = value,
                0x708
                    if value == 0x0003_0004
                        || (self.uvm_allowed
                            && matches!(value, 0x0000_0005 | 0x0003_0005 | 0x0103_0054)) =>
                {
                    self.remap_components = value;
                }
                0x70c => self.destination_block.block_size = value,
                0x710 => self.destination_block.width = value,
                0x714 => self.destination_block.height = value,
                0x718 => self.destination_block.depth = value,
                0x71c => self.destination_block.layer = value,
                0x720 => self.destination_block.set_origin(value),
                0x728 => self.source_block.block_size = value,
                0x72c => self.source_block.width = value,
                0x730 => self.source_block.height = value,
                0x734 => self.source_block.depth = value,
                0x738 => self.source_block.layer = value,
                0x73c => self.source_block.set_origin(value),
                0x744 => self.source_block.x = value,
                0x748 => self.source_block.y = value,
                0x74c => self.destination_block.x = value,
                0x750 => self.destination_block.y = value,
                0x300 => self.launch(value, commands)?,
                _ => {
                    log::debug!(
                        "Unsupported DMA copy method {method:#06x}={value:#010x} on subchannel {subchannel}"
                    );
                    return Err(invalid("Unsupported DMA copy method"));
                }
            },
            _ if Some(u32::from(self.subchannels[subchannel])) == compute_class => {
                self.compute.method(method, value, commands)?;
            }
            0x100
                if self.uvm_allowed && u32::from(self.subchannels[subchannel]) == GP100_UVM_SW =>
            {
                return Ok(()); // NVC076_NO_OPERATION.
            }
            CLEAR_FAULTED_A
                if self.uvm_allowed
                    && u32::from(self.subchannels[subchannel]) == GP100_UVM_SW
                    && value & 0xfff == CLEAR_ENGINE_FAULTED =>
            {
                self.clear_faulted_low = Some(value & !0xfff);
            }
            CLEAR_FAULTED_B
                if self.uvm_allowed && u32::from(self.subchannels[subchannel]) == GP100_UVM_SW =>
            {
                let low = self
                    .clear_faulted_low
                    .take()
                    .ok_or_else(|| invalid("Copy fault clear has no instance address"))?;
                let instance = u64::from(value) << 32 | u64::from(low);
                if instance == 0 {
                    return Err(invalid("Invalid copy fault clear instance address"));
                }
                commands.push(CopyCommand::ClearCopyFault(instance));
            }
            _ => {
                log::debug!(
                    "Unsupported GPU channel method {method:#06x}={value:#010x} on subchannel {subchannel}"
                );
                return Err(invalid("Unsupported channel method"));
            }
        }
        Ok(())
    }

    fn launch(&self, flags: u32, commands: &mut Vec<CopyCommand>) -> io::Result<()> {
        // clc8b5.h and clc9b5.h define memory layouts and semaphore releases.
        const SOURCE_PITCH: u32 = 1 << 7;
        const DESTINATION_PITCH: u32 = 1 << 8;
        const LINEAR: u32 = SOURCE_PITCH | DESTINATION_PITCH;
        const MULTI_LINE: u32 = 1 << 9;
        const TRANSFER: u32 = 3;
        const SEMAPHORE_TYPE: u32 = 3 << 3;
        const RELEASE_WORD: u32 = 1 << 3;
        const RELEASE_TIMESTAMP: u32 = 2 << 3;
        const NON_BLOCKING_INTERRUPT: u32 = 2 << 5;
        const FLUSH: u32 = (1 << 2) | (1 << 25);
        const DISABLE_PLC: u32 = 1 << 26;
        const REMAP: u32 = 1 << 10;
        const SRC_PHYSICAL: u32 = 1 << 12;
        const DST_PHYSICAL: u32 = 1 << 13;
        const FAST_SCRUB: u32 = 1 << 23;
        let physical = if self.uvm_allowed && flags & (LINEAR | MULTI_LINE) == LINEAR {
            SRC_PHYSICAL | DST_PHYSICAL | FAST_SCRUB
        } else {
            0
        };
        let release = flags & SEMAPHORE_TYPE;
        if flags
            & !(TRANSFER
                | LINEAR
                | MULTI_LINE
                | SEMAPHORE_TYPE
                | NON_BLOCKING_INTERRUPT
                | FLUSH
                | DISABLE_PLC
                | REMAP
                | physical)
            != 0
            || !matches!(release, 0 | RELEASE_WORD | RELEASE_TIMESTAMP)
        {
            log::debug!("Unsupported DMA copy launch flags={flags:#010x}");
            return Err(invalid("Unsupported DMA copy launch flags"));
        }
        match flags & TRANSFER {
            0 if release != 0 => {}
            1 | 2 if flags & (LINEAR | MULTI_LINE) == LINEAR && self.line_length != 0 => {
                let length = self.line_length as usize;
                let destination = CopyEndpoint::new(
                    self.destination,
                    self.destination_target,
                    flags & DST_PHYSICAL != 0,
                )?;
                if flags & FAST_SCRUB != 0 {
                    let CopyEndpoint::Physical(CopyAddress::Framebuffer(offset)) = destination
                    else {
                        return Err(invalid("DMA scrub requires a physical framebuffer address"));
                    };
                    if flags & (SRC_PHYSICAL | REMAP) != 0
                        || !offset.is_multiple_of(PAGE as u64)
                        || !length.is_multiple_of(PAGE)
                    {
                        return Err(invalid("Invalid DMA scrub range or flags"));
                    }
                    commands.push(CopyCommand::Clear { offset, length });
                } else if flags & REMAP == 0 {
                    commands.push(CopyCommand::Transfer {
                        source: CopyEndpoint::new(
                            self.source,
                            self.source_target,
                            flags & SRC_PHYSICAL != 0,
                        )?,
                        destination,
                        length,
                    });
                } else {
                    let (pattern, width) = match self.remap_components {
                        0x0003_0004 => (u64::from(self.remap_const_a), 4),
                        0x0000_0005 => (u64::from(self.remap_const_b), 1),
                        0x0003_0005 => (u64::from(self.remap_const_b), 4),
                        0x0103_0054 => (
                            u64::from(self.remap_const_a) | u64::from(self.remap_const_b) << 32,
                            8,
                        ),
                        _ => return Err(invalid("Unsupported DMA remap mode")),
                    };
                    if flags & SRC_PHYSICAL != 0 || !self.destination.is_multiple_of(width as u64) {
                        return Err(invalid("Invalid DMA fill alignment or source type"));
                    }
                    let length = length
                        .checked_mul(width)
                        .ok_or_else(|| invalid("DMA fill is too large"))?;
                    commands.push(CopyCommand::Fill {
                        destination,
                        pattern,
                        width,
                        length,
                    });
                }
            }
            1 | 2 if flags & REMAP == 0 => {
                let width = self.line_length;
                let rows = if flags & MULTI_LINE == 0 {
                    1
                } else {
                    self.line_count
                };
                let source = if flags & SOURCE_PITCH == 0 {
                    self.source_block.surface(self.source, width, rows)?
                } else {
                    Surface::Pitched {
                        base: self.source,
                        pitch: self.source_pitch,
                    }
                };
                let destination = if flags & DESTINATION_PITCH == 0 {
                    self.destination_block
                        .surface(self.destination, width, rows)?
                } else {
                    Surface::Pitched {
                        base: self.destination,
                        pitch: self.destination_pitch,
                    }
                };
                commands.push(CopyCommand::Rectangle(Box::new(Rectangle::new(
                    source,
                    destination,
                    width,
                    rows,
                )?)));
            }
            _ => return Err(invalid("Unsupported DMA copy launch")),
        }
        if release != 0 {
            commands.push(self.copy_semaphore.release(release == RELEASE_TIMESTAMP)?);
        }
        Ok(())
    }
}

// The channel retains the compute initialization state sent by libcuda.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ComputeState {
    shared_memory_window: u64,
    pcas_qmd: u64,
    queue: ComputeQueue,
    local_memory: u64,
    shader_local_memory_size: u64,
    spa_version: u16,
    qmd_version: u32,
    reference_counts: [u16; 64],
    software_method_07: u32,
    span_overflow_address: u64,
    span_overflow_size: u32,
    local_memory_limits: u32,
    macro_program: mme::ProgramRam,
    texture_samplers: TexturePool,
    report: Semaphore,
    trap_handler: u64,
    falcon04: u32,
    macro_shadow_scratch: [u32; 3],
    inline_destination: u64,
    inline_length: usize,
    inline_qmd_upper: Option<u32>,
    inline_lines: u32,
}

impl Default for ComputeState {
    fn default() -> Self {
        Self {
            shared_memory_window: 0,
            pcas_qmd: 0,
            queue: ComputeQueue::default(),
            local_memory: 0,
            shader_local_memory_size: 0,
            spa_version: 0,
            qmd_version: 0,
            reference_counts: [0; 64],
            software_method_07: 0,
            span_overflow_address: 0,
            span_overflow_size: 0,
            local_memory_limits: 0,
            macro_program: mme::ProgramRam::default(),
            texture_samplers: TexturePool::default(),
            report: Semaphore::default(),
            trap_handler: 0,
            falcon04: 0,
            macro_shadow_scratch: [0; 3],
            inline_destination: 0,
            inline_length: 0,
            inline_qmd_upper: None,
            inline_lines: 0,
        }
    }
}

impl ComputeState {
    fn method(
        &mut self,
        method: u32,
        value: u32,
        commands: &mut Vec<CopyCommand>,
    ) -> io::Result<()> {
        // NVIDIA clcbc0.h, clcdc0.h, and clcec0.h define these compute methods.
        const INLINE_QMD_DATA: u32 = 0x0320;
        const INLINE_QMD_LAST: u32 = INLINE_QMD_DATA + QMD_BYTES as u32 - 4;
        match method {
            0x0100 => {} // NO_OPERATION.
            0x0114 => self.macro_program.set_word_pointer(value)?,
            0x0118 => self.macro_program.upload_word(value)?,
            0x011c => self.macro_program.set_entry_pointer(value)?,
            0x0120 => self.macro_program.upload_entry(value)?,
            0x0180 => self.inline_length = value as usize,
            0x0184 => self.inline_lines = value,
            0x0188 if value < (1 << 25) => {
                self.inline_destination = set_high(self.inline_destination, value);
            }
            0x018c => self.inline_destination = set_low(self.inline_destination, value),
            0x01b0 if value == 0x41 => {
                // One pitched row with inline data and a separate completion
                // method. The packet supplies all data before it can retire.
                if self.inline_lines != 1
                    || self.inline_length == 0
                    || self.inline_length > MAX_COPY_PUSHBUFFER_BYTES
                {
                    return Err(invalid("Invalid compute inline DMA range"));
                }
                commands.push(CopyCommand::InlineWrite {
                    destination: self.inline_destination,
                    expected: self.inline_length,
                    bytes: Vec::new(),
                });
            }
            0x01b4 => match commands.last_mut() {
                Some(CopyCommand::InlineWrite {
                    bytes, expected, ..
                }) if bytes.len() < *expected => {
                    // The FIFO carries DWORDs even when the row ends
                    // partway through the last word.
                    let count = (*expected - bytes.len()).min(4);
                    bytes.extend_from_slice(&value.to_le_bytes()[..count]);
                }
                _ => return Err(invalid("Inline data exceeds the compute DMA launch")),
            },
            0x0200 if value <= 0xff => {
                self.span_overflow_address = set_high(self.span_overflow_address, value)
            }
            0x0204 => self.span_overflow_address = set_low(self.span_overflow_address, value),
            0x0208 => self.span_overflow_size = value,
            // INVALIDATE_SHADER_CACHES. Coherent backing performs writes
            // immediately, and the model has no shader caches or cache locks.
            0x021c if value & !0x1017 == 0 => {}
            0x023c => self.software_method_07 = value,
            0x0248 if value & !0x00ff_ff3f == 0 => {
                self.reference_counts[(value & 0x3f) as usize] = (value >> 8) as u16;
            }
            0x0288 => self.qmd_version = value,
            0x02a0 if value < (1 << 17) => {
                self.shared_memory_window = set_high(self.shared_memory_window, value)
            }
            0x02a4 => self.shared_memory_window = set_low(self.shared_memory_window, value),
            0x02b4 => self.pcas_qmd = u64::from(value) << 8,
            // SEND_SIGNALING_PCAS2_B. The software scheduler reads the QMD
            // from coherent memory, so invalidate, prefetch and copy need no
            // separate cache operation before scheduling.
            0x02c0 if matches!(value, 0x02 | 0x03 | 0x0a) && self.pcas_qmd != 0 => {
                commands.push(CopyCommand::ScheduleQmd(self.pcas_qmd));
            }
            0x02c0 if value == 0x07 && self.pcas_qmd != 0 => {
                commands.push(CopyCommand::DecrementQmdDependency(self.pcas_qmd));
            }
            0x02c0 if value == 0x08 && self.pcas_qmd != 0 => {} // PREFETCH only.
            0x02e4 if value <= 0xff => {
                self.shader_local_memory_size = set_high(self.shader_local_memory_size, value);
            }
            0x02e8 => self.shader_local_memory_size = set_low(self.shader_local_memory_size, value),
            0x02ec if value & !0xffff_01ff == 0 => self.local_memory_limits = value,
            0x0310 if value <= 0xffff => self.spa_version = value as u16,
            // SET_INLINE_QMD_ADDRESS_A selects a 384-byte payload and
            // supplies the high nine bits of the address in 256-byte units.
            0x0318 if value & !0x1ff == 1 << 30 => {
                self.inline_qmd_upper = Some(value & 0x1ff);
            }
            0x031c => {
                let upper = self
                    .inline_qmd_upper
                    .take()
                    .ok_or_else(|| invalid("Inline QMD is missing its high address word"))?;
                let destination = (u64::from(upper) << 32 | u64::from(value)) << 8;
                commands.push(CopyCommand::InlineQmd {
                    destination,
                    bytes: Vec::with_capacity(QMD_BYTES),
                });
            }
            INLINE_QMD_DATA..=INLINE_QMD_LAST => match commands.last_mut() {
                Some(CopyCommand::InlineQmd { bytes, .. })
                    if bytes.len() == (method - INLINE_QMD_DATA) as usize =>
                {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                _ => return Err(invalid("Inline QMD words are out of order")),
            },
            0x0510 => self.falcon04 = value,
            0x0790 if value < (1 << 25) => {
                self.local_memory = set_high(self.local_memory, value);
            }
            0x0794 => self.local_memory = set_low(self.local_memory, value),
            0x07ac if value <= 0xff => {
                self.queue.texture_header_version = value as u8;
            }
            0x07b0 if value < (1 << 17) => {
                let window = self.queue.local_memory_window.get_or_insert(0);
                *window = set_high(*window, value);
            }
            0x07b4 => {
                let window = self.queue.local_memory_window.get_or_insert(0);
                *window = set_low(*window, value);
            }
            // INVALIDATE_TEXTURE_DATA_CACHE selects all lines or one tag.
            // Texture data has no cache separate from coherent GPU memory.
            0x1338 if value & !0x03ff_fff1 == 0 => {}
            0x155c if value < (1 << 25) => {
                self.texture_samplers.address = set_high(self.texture_samplers.address, value)
            }
            0x1560 => self.texture_samplers.address = set_low(self.texture_samplers.address, value),
            0x1564 => self.texture_samplers.maximum_index = value,
            0x1574 if value < (1 << 25) => {
                self.queue.texture_headers.address =
                    set_high(self.queue.texture_headers.address, value);
            }
            0x1578 => {
                self.queue.texture_headers.address =
                    set_low(self.queue.texture_headers.address, value);
            }
            0x157c => {
                self.queue.texture_headers.maximum_index = value;
            }
            // Instruction, global-data, and constant caches are coherent in
            // the software model, so none retain data across this invalidation.
            0x1698 if value & !0x1011 == 0 => {}
            0x1b00 if value < (1 << 25) => {
                self.report.address = set_high(self.report.address, value)
            }
            0x1b04 => self.report.address = set_low(self.report.address, value),
            0x1b08 => self.report.payload = value,
            // FLUSH_DISABLE can be set because writes use coherent backing.
            0x1b0c if value & !0x1000_0004 == 0 => {
                commands.push(self.report.release(value & 0x1000_0000 == 0)?);
            }
            // NVC7C0 defines operation 3 as TRAP. It does not write the
            // report semaphore, so there is no memory command to queue.
            0x1b0c if value == 3 => {}
            0x25f8 if value < (1 << 25) => {
                self.trap_handler = set_high(self.trap_handler, value);
            }
            0x25fc => self.trap_handler = set_low(self.trap_handler, value),
            0x3400 | 0x3404 | 0x3408 => {
                self.macro_shadow_scratch[((method - 0x3400) / 4) as usize] = value;
            }
            _ => {
                log::debug!("Unsupported compute method {method:#x}");
                return Err(invalid("Unsupported compute method"));
            }
        }
        Ok(())
    }
}

fn set_low(address: u64, value: u32) -> u64 {
    (address & !u64::from(u32::MAX)) | u64::from(value)
}

fn set_high(address: u64, value: u32) -> u64 {
    (address & u64::from(u32::MAX)) | (u64::from(value) << 32)
}

enum CopyCommand {
    Acquire(Semaphore),
    ReplayFaults,
    ClearCopyFault(u64),
    ScheduleQmd(u64),
    DecrementQmdDependency(u64),
    Clear {
        offset: u64,
        length: usize,
    },
    Rectangle(Box<Rectangle>),
    Transfer {
        source: CopyEndpoint,
        destination: CopyEndpoint,
        length: usize,
    },
    Fill {
        destination: CopyEndpoint,
        pattern: u64,
        width: usize,
        length: usize,
    },
    InlineWrite {
        destination: u64,
        expected: usize,
        bytes: Vec<u8>,
    },
    InlineQmd {
        destination: u64,
        bytes: Vec<u8>,
    },
    Release {
        semaphore: Semaphore,
        timestamp: bool,
    },
}

impl CopyCommand {
    fn validate(
        &self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        model: Model,
    ) -> io::Result<()> {
        match *self {
            Self::ReplayFaults | Self::ClearCopyFault(_) => Ok(()),
            Self::ScheduleQmd(address) | Self::DecrementQmdDependency(address) => {
                bar2.check_virtual_read(directory, address, QMD_BYTES, dma)
            }
            Self::Acquire(semaphore) => {
                bar2.check_virtual_read(directory, semaphore.address, 4, dma)
            }
            Self::Clear { offset, length } => Bar2::check_clear_range(model, offset, length as u64),
            Self::Rectangle(ref copy) => copy.validate(bar2, directory, dma),
            Self::Transfer {
                source,
                destination,
                length,
            } => {
                source.check(bar2, directory, length, false, dma, model)?;
                destination.check(bar2, directory, length, true, dma, model)
            }
            Self::Fill {
                destination,
                length,
                ..
            } => destination.check(bar2, directory, length, true, dma, model),
            Self::InlineWrite {
                destination,
                expected,
                ref bytes,
            } => {
                if bytes.len() != expected {
                    return Err(invalid("Compute inline DMA is missing data"));
                }
                bar2.check_virtual_write(directory, destination, expected, dma)
            }
            Self::InlineQmd {
                destination,
                ref bytes,
            } => {
                if bytes.len() != QMD_BYTES {
                    return Err(invalid("Incomplete inline QMD"));
                }
                bar2.check_virtual_write(directory, destination, QMD_BYTES, dma)
            }
            Self::Release {
                semaphore,
                timestamp,
            } => bar2.check_virtual_write(
                directory,
                semaphore.address,
                if timestamp { 16 } else { 4 },
                dma,
            ),
        }
    }

    fn execute(
        &self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
        model: Model,
        scheduled_by_pcas: &[u64],
    ) -> io::Result<Option<Execution>> {
        match *self {
            Self::Acquire(_) | Self::ReplayFaults | Self::ClearCopyFault(_) => Ok(()),
            Self::ScheduleQmd(address) => return Ok(Some(Execution::scheduled(address))),
            Self::DecrementQmdDependency(address) => {
                return Ok(Some(Execution::decrementing(address, scheduled_by_pcas)));
            }
            Self::InlineQmd {
                destination,
                ref bytes,
            } => {
                return Execution::inline(bar2, directory, dma, destination, bytes, model)
                    .map(Some);
            }
            Self::Clear { offset, length } => bar2.clear_framebuffer(offset, length as u64),
            Self::Rectangle(ref copy) => copy.execute(bar2, directory, dma),
            Self::Transfer {
                source,
                destination,
                length,
            } => {
                if let (CopyEndpoint::Virtual(source), CopyEndpoint::Virtual(destination)) =
                    (source, destination)
                {
                    bar2.copy_virtual(directory, source, destination, length, dma)
                } else {
                    let mut bytes = Vec::new();
                    bytes.try_reserve_exact(length).map_err(io::Error::other)?;
                    bytes.resize(length, 0);
                    source.read(bar2, directory, &mut bytes, dma)?;
                    destination.write(bar2, directory, 0, &bytes, dma)
                }
            }
            Self::Fill {
                destination,
                pattern,
                width,
                length,
            } => {
                let pattern = pattern.to_le_bytes();
                let mut bytes = [0; 4096];
                for word in bytes.chunks_exact_mut(width) {
                    word.copy_from_slice(&pattern[..width]);
                }
                for offset in (0..length).step_by(bytes.len()) {
                    destination.write(
                        bar2,
                        directory,
                        offset as u64,
                        &bytes[..(length - offset).min(bytes.len())],
                        dma,
                    )?;
                }
                Ok(())
            }
            Self::InlineWrite {
                destination,
                ref bytes,
                ..
            } => bar2.write_virtual(directory, destination, bytes, dma),
            Self::Release {
                semaphore,
                timestamp,
            } => {
                if timestamp {
                    // Publish the timer before the payload that makes completion visible.
                    let nanoseconds = gpu_time_ns();
                    let mut tail = [0; 12];
                    tail[4..].copy_from_slice(&nanoseconds.to_le_bytes());
                    bar2.write_virtual(directory, semaphore.address + 4, &tail, dma)?;
                }
                bar2.write_virtual(
                    directory,
                    semaphore.address,
                    &semaphore.payload.to_le_bytes(),
                    dma,
                )
            }
        }?;
        Ok(None)
    }
}

#[derive(Clone, Copy)]
enum CopyEndpoint {
    Virtual(u64),
    Physical(CopyAddress),
}

impl CopyEndpoint {
    fn new(address: u64, target: u32, physical: bool) -> io::Result<Self> {
        if physical {
            Ok(Self::Physical(CopyAddress::physical(target, address)?))
        } else {
            Ok(Self::Virtual(address))
        }
    }

    fn check(
        self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        length: usize,
        write: bool,
        dma: &DmaMappings,
        model: Model,
    ) -> io::Result<()> {
        match self {
            Self::Virtual(address) if write => {
                bar2.check_virtual_write(directory, address, length, dma)
            }
            Self::Virtual(address) => bar2.check_virtual_read(directory, address, length, dma),
            Self::Physical(address) => address.check(length, write, dma, model),
        }
    }

    fn read(
        self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        bytes: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        match self {
            Self::Virtual(address) => bar2.read_virtual(directory, address, bytes, dma),
            Self::Physical(CopyAddress::Framebuffer(address)) => {
                bar2.read_framebuffer(address, bytes)
            }
            Self::Physical(CopyAddress::System(address)) => dma.read_exact(address, bytes),
        }
    }

    fn write(
        self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        offset: u64,
        bytes: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        match self {
            Self::Virtual(address) => bar2.write_virtual(directory, address + offset, bytes, dma),
            Self::Physical(CopyAddress::Framebuffer(address)) => {
                bar2.write_framebuffer(address + offset, bytes)
            }
            Self::Physical(CopyAddress::System(address)) => dma.write_all(address + offset, bytes),
        }
    }
}

#[derive(Clone, Copy)]
enum CopyAddress {
    Framebuffer(u64),
    System(u64),
}

impl CopyAddress {
    fn physical(target: u32, address: u64) -> io::Result<Self> {
        match target {
            0 => Ok(Self::Framebuffer(address)),
            1 | 2 => Ok(Self::System(address)),
            _ => Err(invalid("Unsupported copy aperture")),
        }
    }

    fn check(self, length: usize, write: bool, dma: &DmaMappings, model: Model) -> io::Result<()> {
        match self {
            Self::Framebuffer(offset) => Bar2::check_clear_range(model, offset, length as u64),
            Self::System(offset) if write => dma.check_write(offset, length),
            Self::System(offset) => dma.check_read(offset, length),
        }
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Clear(u64),
    Copy(CopyAddress, CopyAddress),
}

#[derive(Clone, Copy)]
struct Transfer {
    operation: Operation,
    size: u64,
    host_semaphore: u64,
    index: u32,
    payload: Option<u32>,
}

impl Transfer {
    fn decode(segment: &[u8], semaphore: u64, index: u32, model: Model) -> io::Result<Self> {
        let mut source = 0u64;
        let mut source_present = false;
        let mut source_target = 0;
        let mut destination = 0u64;
        let mut destination_present = false;
        let mut destination_target = 0;
        let mut remap_zero = false;
        let mut size = 0;
        let mut finish_semaphore = 0u64;
        let mut payload = None;
        let mut host_address = 0u64;
        let mut host_index = None;
        let mut object = false;
        let mut operation = None;
        let mut legacy_semaphore = false;
        let mut release = false;
        let mut cursor = 0;
        while cursor < segment.len() {
            // NVIDIA cl906f.h defines incrementing method headers.
            let header = word(segment, cursor);
            cursor += 4;
            let mut method = (header & 0xfff) * 4;
            let count = ((header >> 16) & 0x1fff) as usize;
            if header >> 29 != 1
                || header & (7 << 13) != 0
                || count == 0
                || count > (segment.len() - cursor) / 4
            {
                return Err(invalid("Unsupported copy method packet"));
            }
            for _ in 0..count {
                let value = word(segment, cursor);
                cursor += 4;
                if operation.is_some() && !matches!(method, 0x010..=0x01c | 0x05c..=0x06c) {
                    return Err(invalid("Copy methods must precede the launch"));
                }
                match method {
                    0x000 if value & 0xffff == model.copy_object_class() => object = true,
                    0x260 if model.is_gh100() && value <= 2 => source_target = value,
                    0x264 if value == 0 || (model.is_gh100() && value <= 2) => {
                        destination_target = value;
                    }
                    0x6fc | 0x700 | 0x704 if value == 0 => {}
                    0x708 if matches!(value, 4 | 5) => remap_zero = value == 4,
                    0x400 if model.is_gh100() => {
                        source = (source & u64::from(u32::MAX)) | (u64::from(value) << 32);
                    }
                    0x404 if model.is_gh100() => {
                        source = (source & !u64::from(u32::MAX)) | u64::from(value);
                        source_present = true;
                    }
                    0x408 => {
                        destination =
                            (destination & u64::from(u32::MAX)) | (u64::from(value) << 32);
                    }
                    0x40c => {
                        destination = (destination & !u64::from(u32::MAX)) | u64::from(value);
                        destination_present = true;
                    }
                    0x418 => size = u64::from(value),
                    0x240 => finish_semaphore = u64::from(value) << 32,
                    0x244 => finish_semaphore |= u64::from(value),
                    0x248 => payload = Some(value),
                    0x300 if object && destination_present => {
                        // clc8b5.h and clcab5.h share the pitch, semaphore,
                        // physical addressing, remap, and scrub launch fields.
                        const PITCH: u32 = 3 << 7;
                        const SOURCE_PHYSICAL: u32 = 1 << 12;
                        const DESTINATION_PHYSICAL: u32 = 1 << 13;
                        const REMAP: u32 = 1 << 10;
                        const FAST_SCRUB: u32 = 1 << 23;
                        const OPTIONAL: u32 = (1 << 26) | 0xf;
                        if value & PITCH != PITCH
                            || !matches!(value & 3, 1 | 2)
                            || (value & 8 != 0
                                && (finish_semaphore != semaphore + 4 || payload.is_none()))
                        {
                            return Err(invalid("Unsupported copy launch"));
                        }
                        let mode = value & !(OPTIONAL | PITCH);
                        operation = Some(match (mode, destination_target) {
                            (mode, 0)
                                if mode == FAST_SCRUB | SOURCE_PHYSICAL | DESTINATION_PHYSICAL =>
                            {
                                Bar2::check_clear_range(model, destination, size)?;
                                Operation::Clear(destination)
                            }
                            (mode, 0)
                                if model.is_gh100()
                                    && mode == REMAP | DESTINATION_PHYSICAL
                                    && remap_zero =>
                            {
                                Bar2::check_clear_range(model, destination, size)?;
                                legacy_semaphore = true;
                                Operation::Clear(destination)
                            }
                            (mode, _)
                                if model.is_gh100()
                                    && mode == SOURCE_PHYSICAL | DESTINATION_PHYSICAL
                                    && source_present
                                    && (source_target == 0 || destination_target == 0)
                                    && size != 0 =>
                            {
                                legacy_semaphore = true;
                                Operation::Copy(
                                    CopyAddress::physical(source_target, source)?,
                                    CopyAddress::physical(destination_target, destination)?,
                                )
                            }
                            _ => return Err(invalid("Unsupported copy launch mode")),
                        });
                        if value & 8 == 0 {
                            payload = None;
                        }
                    }
                    0x05c if !legacy_semaphore => host_address = u64::from(value),
                    0x060 if !legacy_semaphore => host_address |= u64::from(value) << 32,
                    0x064 if !legacy_semaphore => host_index = Some(value),
                    0x068 if !legacy_semaphore && value == 0 => {}
                    0x010 if legacy_semaphore => host_address = u64::from(value) << 32,
                    0x014 if legacy_semaphore => host_address |= u64::from(value),
                    0x018 if legacy_semaphore => host_index = Some(value),
                    0x06c | 0x01c
                        if operation.is_some()
                            && !release
                            && ((method, value, legacy_semaphore) == (0x06c, 1, false)
                                || (method, value, legacy_semaphore)
                                    == (0x01c, 0x0110_0002, true)) =>
                    {
                        if host_address != semaphore
                            || host_index != Some(index)
                            || cursor != segment.len()
                        {
                            return Err(invalid("Invalid host semaphore release"));
                        }
                        release = true;
                    }
                    _ => return Err(invalid("Unsupported copy method")),
                }
                method += 4;
            }
        }
        let operation = operation
            .filter(|_| release)
            .ok_or_else(|| invalid("Copy command has no launch or completion"))?;
        Ok(Self {
            operation,
            size,
            host_semaphore: semaphore,
            index,
            payload,
        })
    }

    fn execute(
        self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let semaphore_size = if self.payload.is_some() { 8 } else { 4 };
        bar2.check_virtual_write(directory, self.host_semaphore, semaphore_size, dma)?;
        match self.operation {
            Operation::Clear(destination) => bar2.clear_framebuffer(destination, self.size)?,
            Operation::Copy(source, destination) => {
                copy_physical(bar2, dma, source, destination, self.size as usize)?;
            }
        }
        if let Some(payload) = self.payload {
            bar2.write_virtual(
                directory,
                self.host_semaphore + 4,
                &payload.to_le_bytes(),
                dma,
            )?;
        }
        bar2.write_virtual(
            directory,
            self.host_semaphore,
            &self.index.to_le_bytes(),
            dma,
        )
    }
}

fn copy_physical(
    bar2: &Bar2,
    dma: &DmaMappings,
    source: CopyAddress,
    destination: CopyAddress,
    length: usize,
) -> io::Result<()> {
    source.check(length, false, dma, bar2.model())?;
    destination.check(length, true, dma, bar2.model())?;
    let backward = matches!(
        (source, destination),
        (CopyAddress::Framebuffer(source), CopyAddress::Framebuffer(destination))
            if destination > source && destination - source < length as u64
    );
    let mut buffer = [0; 4096];
    let mut copied = 0;
    while copied < length {
        let count = (length - copied).min(buffer.len());
        let offset = if backward {
            length - copied - count
        } else {
            copied
        } as u64;
        let bytes = &mut buffer[..count];
        match source {
            CopyAddress::Framebuffer(base) => bar2.read_framebuffer(base + offset, bytes)?,
            CopyAddress::System(base) => dma.read_exact(base + offset, bytes)?,
        }
        match destination {
            CopyAddress::Framebuffer(base) => bar2.write_framebuffer(base + offset, bytes)?,
            CopyAddress::System(base) => dma.write_all(base + offset, bytes)?,
        }
        copied += count;
    }
    Ok(())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn framebuffer_descriptor(
    params: &[u8],
    offset: usize,
    minimum: u64,
    model: Model,
) -> Result<u64, u32> {
    let base = double_word(params, offset);
    let size = double_word(params, offset + 8);
    if word(params, offset + 16) != ADDRESS_SPACE_FB
        || size < minimum
        || !base
            .checked_add(size)
            .is_some_and(|end| end <= model.usable_framebuffer_bytes())
    {
        return Err(NV_ERR_INVALID_ADDRESS);
    }
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::super::put_word;
    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use crate::gpu::bar2::allocate_framebuffer;

    use super::*;

    #[test]
    fn bound_copy_engine_nop_preserves_the_command_stream() {
        let mut state = CopyState::default();
        let mut commands = Vec::new();
        let copy_class = Model::RTX_5090.copy_object_class();
        state
            .method(4, 0, copy_class, Some(copy_class), None, &mut commands)
            .unwrap();
        state
            .method(4, 0x100, 0, Some(copy_class), None, &mut commands)
            .unwrap();
        assert!(commands.is_empty());
    }

    #[test]
    fn copy_release_with_nonblocking_interrupt_retains_timestamp_release() {
        let mut state = CopyState::default();
        state.copy_semaphore.address = 0x1000;
        state.copy_semaphore.payload = 0x1234;
        let mut commands = Vec::new();
        state.launch(0x50, &mut commands).unwrap();
        assert!(matches!(
            commands.as_slice(),
            [CopyCommand::Release {
                timestamp: true,
                ..
            }]
        ));
    }

    #[test]
    fn compute_trap_keeps_preceding_work_without_writing_a_report_semaphore() {
        let mut compute = ComputeState::default();
        let mut commands = vec![CopyCommand::ScheduleQmd(0x1000)];
        // A TRAP has no report address requirement and must not turn into a
        // RELEASE that overwrites the stream's completion value.
        compute.method(0x1b0c, 3, &mut commands).unwrap();
        assert!(matches!(
            commands.as_slice(),
            [CopyCommand::ScheduleQmd(0x1000)]
        ));
        assert!(compute.method(0x1b0c, 7, &mut commands).is_err());
    }

    #[test]
    fn uvm_replay_is_ordered_after_prior_push_commands() {
        let mut state = CopyState {
            uvm_allowed: true,
            ..Default::default()
        };
        let mut commands = vec![CopyCommand::ScheduleQmd(0x1000)];
        state
            .method(0, 0x030, 1 << 2, None, None, &mut commands)
            .unwrap();
        state
            .method(0, 0x034, 10 << 27, None, None, &mut commands)
            .unwrap();
        assert!(matches!(
            commands.as_slice(),
            [CopyCommand::ScheduleQmd(0x1000), CopyCommand::ReplayFaults]
        ));
    }

    #[test]
    fn uvm_copy_fault_clear_queues_only_a_complete_video_memory_instance() {
        let mut state = CopyState {
            uvm_allowed: true,
            ..Default::default()
        };
        let mut commands = vec![CopyCommand::ScheduleQmd(0x1000)];
        state
            .method(3, 0, GP100_UVM_SW, None, None, &mut commands)
            .unwrap();
        assert!(state
            .method(3, CLEAR_FAULTED_B, 0x12, None, None, &mut commands)
            .is_err());
        state
            .method(3, CLEAR_FAULTED_A, 0x3456_7004, None, None, &mut commands)
            .unwrap();
        assert!(matches!(
            commands.as_slice(),
            [CopyCommand::ScheduleQmd(0x1000)]
        ));
        state
            .method(3, CLEAR_FAULTED_B, 0x12, None, None, &mut commands)
            .unwrap();
        assert!(matches!(
            commands.as_slice(),
            [
                CopyCommand::ScheduleQmd(0x1000),
                CopyCommand::ClearCopyFault(0x12_3456_7000)
            ]
        ));
        assert!(state
            .method(3, CLEAR_FAULTED_B, 0x12, None, None, &mut commands)
            .is_err());
    }

    #[test]
    fn invalidate_copy_schedule_submits_the_selected_qmd() {
        let mut compute = ComputeState::default();
        let mut commands = Vec::new();
        assert!(compute.method(0x02c0, 0x03, &mut commands).is_err());
        compute.method(0x02b4, 0x1234, &mut commands).unwrap();
        compute.method(0x02c0, 0x03, &mut commands).unwrap();
        assert!(matches!(
            commands.as_slice(),
            [CopyCommand::ScheduleQmd(0x123400)]
        ));
    }

    #[test]
    fn prefetch_does_not_schedule_a_qmd() {
        let mut compute = ComputeState::default();
        let mut commands = Vec::new();
        assert!(compute.method(0x02c0, 0x08, &mut commands).is_err());
        compute.method(0x02b4, 0x1234, &mut commands).unwrap();
        compute.method(0x02c0, 0x08, &mut commands).unwrap();
        assert!(commands.is_empty());
    }

    #[test]
    fn pcas_decrement_completes_the_selected_qmd_across_channels_in_a_large_pending_queue() {
        let backing = 0x20_0000;
        let first_qmd = 0x3000;
        let qmd_address = first_qmd + 63 * 0x200;
        let semaphore = 0xc000;
        let model = Model::Gb110;
        let file = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar = Bar2::new(file, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        bar.write_framebuffer(0x1000, &(backing | 1u64).to_le_bytes())
            .unwrap();

        let mut qmd = [0; QMD_BYTES];
        put_word(&mut qmd, 0, (1 << 23) | 2); // Null grid with two dependencies.
        put_word(&mut qmd, 40, 3); // Release a single word.
        qmd[72] = 0x41;
        put_word(&mut qmd, 80, semaphore);
        put_word(&mut qmd, 88, 42);

        let mut scheduled_channel = ComputeQueue::default();
        let mut other_channel = ComputeQueue::default();
        let mut shared = SharedCompute::default();
        for address in (first_qmd..=qmd_address).step_by(0x200) {
            bar.write_framebuffer(backing + address, &qmd).unwrap();
            assert!(Execution::scheduled(address)
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (&mut scheduled_channel, &mut shared),
                    &mut WorkSlice::fixed(32),
                )
                .unwrap());
        }
        bar.write_framebuffer(backing + qmd_address, &[0; QMD_BYTES])
            .unwrap();

        let mut compute = ComputeState::default();
        let mut commands = Vec::new();
        compute
            .method(0x02b4, (qmd_address >> 8) as u32, &mut commands)
            .unwrap();
        for (expected, queue) in [(0, &mut scheduled_channel), (42, &mut other_channel)] {
            compute.method(0x02c0, 0x07, &mut commands).unwrap();
            let command = commands.pop().unwrap();
            command.validate(&bar, directory, &dma, model).unwrap();
            let mut execution = command
                .execute(&bar, directory, &dma, model, &[])
                .unwrap()
                .unwrap();
            assert!(execution
                .step(
                    &bar,
                    directory,
                    &dma,
                    model,
                    (queue, &mut shared),
                    &mut WorkSlice::fixed(32)
                )
                .unwrap());
            let mut value = [0; 4];
            bar.read_framebuffer(backing + u64::from(semaphore), &mut value)
                .unwrap();
            assert_eq!(u32::from_le_bytes(value), expected);
        }
    }

    #[test]
    fn clears_only_the_requested_bytes_before_reporting_completion() {
        for model in [Model::RTX_5090, Model::H100_SXM, Model::Gb100, Model::Gb110] {
            check_scrub(model);
        }
    }

    #[test]
    fn requires_a_writable_guest_mapping_for_framebuffer_copies() {
        let file = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(file, Model::Gb110);
        bar2.write_framebuffer(0, b"copy").unwrap();

        let file = File::from(memfd_create("copy-guest", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(8192).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ,
            0,
            0x1000,
            4096,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            4096,
            0x2000,
            4096,
            Some(file),
        )
        .unwrap();
        let source = CopyAddress::Framebuffer(0);
        assert!(copy_physical(&bar2, &dma, source, CopyAddress::System(0x1000), 4).is_err());
        assert!(copy_physical(&bar2, &dma, source, CopyAddress::System(0x2ffe), 4).is_err());

        let mut bytes = [0; 4];
        dma.read_exact(0x1000, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 4]);
        copy_physical(&bar2, &dma, source, CopyAddress::System(0x2000), 4).unwrap();
        dma.read_exact(0x2000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"copy");
    }

    #[test]
    fn failed_graphics_submission_marks_only_its_error_notifier() {
        let file = File::from(memfd_create("channel-notifier", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(PAGE as u64).unwrap();
        let address = PAGE as u64;
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            address,
            PAGE as u64,
            Some(file),
        )
        .unwrap();

        let mut params = [0; PARAMS_SIZE];
        put_word(&mut params, 16, 1);
        put_word(&mut params, 20, 1 << 21);
        for offset in [144, 168] {
            put_word(&mut params, offset + 8, PAGE as u32);
            put_word(&mut params, offset + 16, ADDRESS_SPACE_FB);
        }
        put_word(&mut params, 248, address as u32);
        put_word(&mut params, 256, 32);
        put_word(&mut params, 264, ADDRESS_SPACE_SYSTEM);
        let mut channel = GpfifoChannel::parse(
            3,
            &params,
            &dma,
            Model::H100_SXM,
            super::super::rm_alloc::GRAPHICS_RUNLIST_ID,
        )
        .unwrap();
        channel.enabled = true;

        channel.report_error(&dma).unwrap();

        let mut entries = [0; 32];
        dma.read_exact(address, &mut entries).unwrap();
        assert!(!channel.enabled);
        assert_eq!(word(&entries, 8), GR_EXCEPTION);
        assert_eq!(entries[12..14], GRAPHICS_ENGINE.to_le_bytes());
        assert_eq!(entries[14..16], u16::MAX.to_le_bytes());
        assert_eq!(entries[16..], [0; 16]);
    }

    #[test]
    fn copies_pitched_rows_across_array_tiles_without_overwriting_padding() {
        let backing = 0x0020_0000;
        let root = 0x1000;
        let source = 0x4000;
        let array = 0x5000;
        let destination = 0x6000;
        let directory = VirtualDirectory::new(root, false, 21);
        let dma = DmaMappings::default();
        let source_rows: Vec<u8> = (1..=56).collect();
        let cases: &[(Model, _, &[(usize, usize)])] = &[
            (
                Model::H100_SXM,
                0,
                &[
                    (1020, 4),
                    (1712, 16),
                    (1776, 8),
                    (2892, 4),
                    (3584, 16),
                    (3648, 8),
                ],
            ),
            (
                Model::RTX_5090,
                1,
                &[
                    (1020, 4),
                    (1592, 8),
                    (1656, 8),
                    (1720, 8),
                    (3012, 4),
                    (3584, 8),
                    (3648, 8),
                    (3712, 8),
                ],
            ),
            (
                Model::RTX_5090,
                2,
                &[
                    (1020, 4),
                    (1648, 16),
                    (1776, 8),
                    (2956, 4),
                    (3584, 16),
                    (3712, 8),
                ],
            ),
        ];
        for &(model, kind, array_spans) in cases {
            let file = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
            let bar2 = Bar2::new(file, model);
            bar2.write_framebuffer(root, &(backing | 1u64).to_le_bytes())
                .unwrap();
            let class = model.copy_object_class();
            let mut state = CopyState::default();
            let mut submit = |methods: &[(u32, u32)]| -> io::Result<()> {
                let mut packets = Vec::new();
                for &(method, value) in methods {
                    let header = 0x2001_8000 | (method / 4);
                    packets.extend_from_slice(&header.to_le_bytes());
                    packets.extend_from_slice(&value.to_le_bytes());
                }
                let commands = state.decode(&packets, Some(class), None)?;
                for command in &commands {
                    command.validate(&bar2, directory, &dma, model)?;
                }
                for command in commands {
                    command.execute(&bar2, directory, &dma, model, &[])?;
                }
                Ok(())
            };
            bar2.write_virtual(directory, u64::from(source), &source_rows[..28], &dma)
                .unwrap();
            bar2.write_virtual(directory, u64::from(source) + 32, &source_rows[28..], &dma)
                .unwrap();
            let padding = 0xa5;
            bar2.write_virtual(directory, u64::from(array), &[padding; PAGE], &dma)
                .unwrap();
            bar2.write_virtual(directory, u64::from(destination), &[padding; 72], &dma)
                .unwrap();

            // Two rows straddle the x=64 and y=8 GOB boundaries on layer 1.
            let block_size = (kind << 16) | 0x1100;
            let origin = (7 << 16) | 60;
            let to_array = [
                (0x000, class),
                (0x404, source),
                (0x40c, array),
                (0x410, 32),
                (0x418, 28),
                (0x41c, 2),
                (0x70c, block_size),
                (0x710, 96),
                (0x714, 9),
                (0x718, 2),
                (0x71c, 1),
                (0x720, origin),
                (0x300, 0x282),
            ];
            submit(&to_array).unwrap();
            let mut actual = [0; PAGE];
            bar2.read_virtual(directory, u64::from(array), &mut actual, &dma)
                .unwrap();
            let mut expected = [padding; PAGE];
            let mut bytes = source_rows.as_slice();
            // Check raw framebuffer bytes against known sector offsets so a
            // matching error in both directions cannot pass the test.
            for &(offset, length) in array_spans {
                expected[offset..offset + length].copy_from_slice(&bytes[..length]);
                bytes = &bytes[length..];
            }
            assert!(bytes.is_empty());
            assert!(
                actual == expected,
                "wrong array layout for {model:?} kind {kind}"
            );

            submit(&[
                (0x404, array),
                (0x40c, destination),
                (0x414, 36),
                (0x728, block_size),
                (0x72c, 96),
                (0x730, 9),
                (0x734, 2),
                (0x738, 1),
                (0x73c, origin),
                (0x300, 0x302),
            ])
            .unwrap();
            let mut result = [0; 72];
            bar2.read_virtual(directory, u64::from(destination), &mut result, &dma)
                .unwrap();
            assert_eq!(result[..28], source_rows[..28]);
            assert_eq!(result[36..64], source_rows[28..]);
            assert_eq!(result[28..36], [padding; 8]);
            assert_eq!(result[64..72], [padding; 8]);

            // Reject a rectangle extending past the declared array height.
            assert!(submit(&[(0x41c, 3), (0x300, 0x302)]).is_err());
        }
    }

    #[test]
    fn retires_copy_and_semaphore_commands_in_pushbuffer_order() {
        let mut shared = SharedCompute::default();
        let backing = 0x0020_0000u64;
        let system_address = 0x0040_0000u64;
        let framebuffer = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(framebuffer, Model::Gb110);
        let system = File::from(memfd_create("copy-system", MemfdFlags::CLOEXEC).unwrap());
        system.set_len(PAGE as u64).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            system_address,
            PAGE as u64,
            Some(system),
        )
        .unwrap();

        let root = 0x1000;
        let directory = VirtualDirectory::new(root, false, 21);
        bar2.write_framebuffer(root, &(backing | 1).to_le_bytes())
            .unwrap();
        bar2.write_framebuffer(root + 16, &(system_address | 0x25).to_le_bytes())
            .unwrap();
        let mut channel = GpfifoChannel {
            handle: 1,
            generation: 1,
            id: 0,
            runlist: super::super::rm_alloc::GRAPHICS_RUNLIST_ID,
            instance: 0,
            ve_id: 0,
            fault_replayed: false,
            copy_fault_clears: Vec::new(),
            fifo_va: 0x4000,
            entries: 4,
            userd: 0x8000,
            object: Some(2),
            paired_copy: Some(3),
            uvm_object: None,
            enabled: true,
            error_notifier: None,
            model: Model::Gb110,
            scrub: false,
            scrub_vaspace: None,
            copy: CopyState::default(),
            get: 0,
        };
        let push = 0x6000u64;
        let source = 0x7000u64;
        let destination = 0x0020_0000u64;
        let semaphore = 0x5000u64;
        let acquire = semaphore + 4;
        let completion = semaphore + 8;
        let fill = 0x7100u64;
        let pattern = 0x7856_3412u32;
        let mut program = Vec::new();
        for (method, value) in [
            (0x000, channel.model.copy_object_class()),
            (0x700, pattern),
            (0x708, 0x0003_0004),
            (0x408, 0),
            (0x40c, fill as u32),
            (0x418, 2),
            (0x300, 0x582),
            (0x400, 0),
            (0x404, source as u32),
            (0x408, 0),
            (0x40c, destination as u32),
            (0x418, 4),
            (0x240, 0),
            (0x244, semaphore as u32),
            (0x248, 7),
            (0x300, 0x18a),
            (0x05c, acquire as u32),
            (0x064, 1),
            (0x06c, 3),
            (0x05c, completion as u32),
            (0x064, 2),
            (0x06c, 1),
        ] {
            let header = 0x2001_8000u32 | (method / 4);
            program.extend_from_slice(&header.to_le_bytes());
            program.extend_from_slice(&value.to_le_bytes());
        }
        let entry = push | (1 << 41) | (((program.len() / 4) as u64) << 42);
        bar2.write_virtual(directory, channel.fifo_va, &entry.to_le_bytes(), &dma)
            .unwrap();
        bar2.write_virtual(directory, push, &program, &dma).unwrap();
        bar2.write_virtual(directory, source, b"copy", &dma)
            .unwrap();
        bar2.write_framebuffer(channel.userd + USERD_GP_PUT, &1u32.to_le_bytes())
            .unwrap();

        assert_eq!(
            channel
                .service(
                    &bar2,
                    directory,
                    &dma,
                    &mut shared,
                    &mut None,
                    &mut WorkSlice::fixed(usize::MAX)
                )
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        let mut result = [0; 4];
        bar2.read_virtual(directory, semaphore, &mut result, &dma)
            .unwrap();
        assert_eq!(result, [0; 4]);
        let mut filled = [0; 12];
        bar2.read_virtual(directory, fill, &mut filled, &dma)
            .unwrap();
        assert_eq!(filled, [0; 12]);
        assert_eq!(channel.get, 0);
        dma.read_exact(system_address, &mut result).unwrap();
        assert_eq!(result, [0; 4]);

        bar2.write_framebuffer(root + 16, &(system_address | 5).to_le_bytes())
            .unwrap();
        let mut pending = None;
        assert!(PushWork::needs_slice(pending.as_ref()));
        assert_eq!(
            channel
                .service(
                    &bar2,
                    directory,
                    &dma,
                    &mut shared,
                    &mut pending,
                    &mut WorkSlice::fixed(usize::MAX)
                )
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        dma.read_exact(system_address, &mut result).unwrap();
        assert_eq!(&result, b"copy");
        bar2.read_virtual(directory, semaphore, &mut result, &dma)
            .unwrap();
        assert_eq!(result, 7u32.to_le_bytes());
        bar2.read_virtual(directory, fill, &mut filled, &dma)
            .unwrap();
        assert_eq!(&filled[..4], &pattern.to_le_bytes());
        assert_eq!(&filled[4..8], &pattern.to_le_bytes());
        assert_eq!(filled[8..], [0; 4]);
        bar2.read_virtual(directory, completion, &mut result, &dma)
            .unwrap();
        assert_eq!(result, [0; 4]);
        assert_eq!(channel.get, 0);

        assert!(!PushWork::needs_slice(pending.as_ref()));
        bar2.write_virtual(directory, source, b"next", &dma)
            .unwrap();
        bar2.write_virtual(directory, acquire, &1u32.to_le_bytes(), &dma)
            .unwrap();
        // Retiring the acquire makes this peer runnable immediately,
        // even if the release after it has to wait for the next turn.
        assert!(!channel
            .service(
                &bar2,
                directory,
                &dma,
                &mut shared,
                &mut pending,
                &mut WorkSlice::fixed(1)
            )
            .unwrap());
        assert!(PushWork::needs_slice(pending.as_ref()));
        assert_eq!(channel.get, 0);
        assert!(channel
            .service(
                &bar2,
                directory,
                &dma,
                &mut shared,
                &mut pending,
                &mut WorkSlice::fixed(usize::MAX)
            )
            .unwrap());
        dma.read_exact(system_address, &mut result).unwrap();
        assert_eq!(&result, b"copy");
        bar2.read_virtual(directory, completion, &mut result, &dma)
            .unwrap();
        assert_eq!(result, 2u32.to_le_bytes());
        assert_eq!(channel.get, 1);
    }

    #[test]
    fn compute_inline_dma_preserves_bytes_after_a_partial_final_word() {
        let file = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let model = Model::Gb110;
        let bar2 = Bar2::new(file, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        let backing = 0x0020_0000u64;
        bar2.write_framebuffer(0x1000, &(backing | 1).to_le_bytes())
            .unwrap();
        bar2.write_framebuffer(backing + 0x4000, &[0xa5; 9])
            .unwrap();

        let mut methods = Vec::new();
        for (method, value) in [
            (0x000, 0xcdc0),
            (0x180, 7),
            (0x184, 1),
            (0x188, 0),
            (0x18c, 0x4001),
            (0x1b0, 0x41),
            (0x1b4, u32::from_le_bytes(*b"0123")),
            (0x1b4, u32::from_le_bytes(*b"456P")),
        ] {
            let packet = 0x2001_2000u32 | (method / 4);
            methods.extend_from_slice(&packet.to_le_bytes());
            methods.extend_from_slice(&value.to_le_bytes());
        }
        let incomplete = CopyState::default()
            .decode(&methods[..methods.len() - 8], None, Some(0xcdc0))
            .unwrap();
        assert!(incomplete[0]
            .validate(&bar2, directory, &dma, model)
            .is_err());

        let commands = CopyState::default()
            .decode(&methods, None, Some(0xcdc0))
            .unwrap();
        for command in commands {
            command.validate(&bar2, directory, &dma, model).unwrap();
            command
                .execute(&bar2, directory, &dma, Model::Gb110, &[])
                .unwrap();
        }
        let mut output = [0; 9];
        bar2.read_framebuffer(backing + 0x4000, &mut output)
            .unwrap();
        assert_eq!(&output, b"\xa50123456\xa5");
    }

    // Two ADD slots reading and writing ZERO.
    const MME_NOP: u128 =
        (24 << 15) | (24 << 20) | (24 << 25) | (24 << 51) | (24 << 56) | (24 << 61);

    fn decode_inline_macro(
        program: &[u128],
        length: u32,
        call: &[u32],
    ) -> io::Result<Vec<CopyCommand>> {
        let mut words = vec![
            0x2001_2000,
            0xcdc0, // Bind the compute subchannel.
            0x2001_2045,
            0, // Instruction RAM pointer.
            0x6000_2046 | ((program.len() as u32 * 3) << 16),
        ];
        for &bits in program {
            words.extend([(bits >> 64) as u32, (bits >> 32) as u32, bits as u32]);
        }
        words.extend([
            0x2002_2047,
            0,
            0, // Bind macro 0 to the uploaded entry.
            0x2004_2060,
            length,
            1,
            0,
            0x4000, // One row.
            0x2001_206c,
            0x41, // Launch the inline transfer.
        ]);
        words.extend_from_slice(call);
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        CopyState::default().decode(&bytes, None, Some(0xcdc0))
    }

    #[test]
    fn compute_macro_repeats_inline_data_and_respects_the_dma_length() {
        let nop = MME_NOP;
        let select_inline_method = nop | (0x6d << 30) | (5 << 82);
        // LOOP reads its iteration count, then LOAD0 on the body consumes
        // one argument per iteration and forwards it to LOAD_INLINE_DATA.
        let loop_once_per_word = (nop & !(31 << 20)) | (23 << 10) | (28 << 20) | (2 << 30);
        let emit_data = nop | (3 << 85);
        let program = [
            select_inline_method,
            loop_once_per_word,
            emit_data,
            nop | 1,
            nop,
        ];
        let decode = |words: &[u32]| decode_inline_macro(&program, 7, words);
        let first = u32::from_le_bytes(*b"0123");
        let last = u32::from_le_bytes(*b"456Z");
        let check = |words: &[u32]| {
            let commands = decode(words).unwrap();
            let [CopyCommand::InlineWrite {
                destination,
                expected,
                bytes,
            }] = commands.as_slice()
            else {
                panic!("expected an inline transfer from the compute macro");
            };
            assert_eq!(
                (*destination, *expected, bytes.as_slice()),
                (0x4000, 7, &b"0123456"[..])
            );
        };
        check(&[0xa003_2e00, 2, first, last]);
        // The driver can send DATA for the same macro in a separate packet.
        check(&[0x2002_2e00, 2, first, 0x2001_2e01, last]);
        check(&[0x2001_2e00, 2, 0x6002_2e01, first, last]);
        for wrong in [
            0x2001_4e01, // Another subchannel.
            0x2001_2e03, // Another macro.
            0x6002_2e01, // Truncated payload.
            0x2001_2e00, // Another call.
        ] {
            assert!(decode(&[0x2002_2e00, 2, first, wrong, last]).is_err());
        }
        assert!(decode(&[0x2002_2e00, 2, first]).is_err());
        // A third emission would exceed the row length.
        assert!(decode(&[0xa004_2e00, 3, first, last, 0]).is_err());
    }

    #[test]
    fn compute_macro_reads_fifo_data_in_gpu_order() {
        // The two slots at word 3 replace R0 with the count while emitting
        // the previous R0 as the high address. Word 6 emits the low half and
        // requests the read. After EXTENDED, each LOAD0 supplies one DMA word.
        let slot = |op: u128, dst: u128, x: u128, y: u128, imm: u128| {
            (op << 10) | (dst << 15) | (x << 20) | (y << 25) | (imm << 30)
        };
        let program = [
            slot(0, 0, 28, 24, 0) | (slot(0, 1, 29, 24, 0) << 36),
            slot(0, 0, 28, 24, 0x1154) | (slot(0, 24, 0, 24, 0) << 36) | (5 << 82) | (2 << 85),
            slot(0, 24, 1, 24, 0x158)
                | (slot(0, 24, 0, 24, 0) << 36)
                | (1 << 85)
                | (5 << 89)
                | (2 << 92),
            slot(7, 24, 25, 26, 0x1000) | (slot(0, 24, 24, 24, 1) << 36),
            slot(23, 24, 0, 24, 2) | (slot(0, 24, 24, 24, 0x6d) << 36) | (6 << 82),
            MME_NOP | (3 << 85),
            MME_NOP | 1,
            MME_NOP,
        ];
        let call = [0x2002_2e00, 0, 0x3000, 0x2001_2e01, 2];
        let commands = decode_inline_macro(&program, 7, &call).unwrap();
        let model = Model::RTX_5090;
        let file = allocate_framebuffer(model.framebuffer_bytes()).unwrap();
        let bar = Bar2::new(file, model);
        let dma = DmaMappings::default();
        let directory = VirtualDirectory::new(0x1000, false, 21);
        let backing = 0x20_0000u64;
        bar.write_framebuffer(0x1000, &(backing | 1).to_le_bytes())
            .unwrap();
        for command in &commands {
            command.validate(&bar, directory, &dma, model).unwrap();
        }
        // A prior command can publish data after validation.
        bar.write_framebuffer(backing + 0x4000, &[0xa5; 8]).unwrap();
        bar.write_framebuffer(backing + 0x3000, b"abcdefgh")
            .unwrap();
        for command in commands {
            command.execute(&bar, directory, &dma, model, &[]).unwrap();
        }
        let mut output = [0; 8];
        bar.read_framebuffer(backing + 0x4000, &mut output).unwrap();
        assert_eq!(&output, b"abcdefg\xa5");

        let mut no_barrier = program;
        no_barrier[3] = MME_NOP;
        assert!(decode_inline_macro(&no_barrier, 8, &call).is_err());
        assert!(decode_inline_macro(&program, 4, &call).is_err());
        assert!(decode_inline_macro(&program, 9, &call).is_err());
        // A FIFO load cannot be used as a computed operand or redirected
        // to another register while we are deferring the copy.
        let mut arithmetic = program;
        arithmetic[5] = slot(0, 0, 28, 24, 0) | (slot(0, 24, 24, 24, 0) << 36) | (1 << 85);
        assert!(decode_inline_macro(&arithmetic, 8, &call).is_err());
        let mut redirected = program;
        redirected[4] ^= 1 << 66;
        assert!(decode_inline_macro(&redirected, 8, &call).is_err());
        let mut missing_data = call;
        missing_data[4] = 0;
        assert!(decode_inline_macro(&program, 8, &missing_data).is_err());
        let mut bad_address = call;
        bad_address[1] = 1 << 25;
        assert!(decode_inline_macro(&program, 8, &bad_address).is_err());
    }

    fn check_scrub(model: Model) {
        let mut shared = SharedCompute::default();
        let slot = 1u32;
        let file = allocate_framebuffer(crate::pci::NVIDIA_FRAMEBUFFER_SIZE).unwrap();
        let bar2 = Bar2::new(file, Model::Gb110);
        let dma = DmaMappings::default();
        let root = 0x1000;
        let directory = VirtualDirectory::new(root, false, 21);
        let backing = 0x0020_0000u64;
        bar2.write_framebuffer(root, &(backing | 1).to_le_bytes())
            .unwrap();
        let mut channel = GpfifoChannel {
            handle: 1,
            generation: 1,
            id: 0,
            runlist: RUNLIST_ID,
            instance: 0,
            ve_id: 0,
            fault_replayed: false,
            copy_fault_clears: Vec::new(),
            fifo_va: 0x4000,
            entries: 4,
            userd: 0x8000,
            object: Some(2),
            paired_copy: None,
            uvm_object: None,
            enabled: true,
            error_notifier: None,
            model,
            scrub: true,
            scrub_vaspace: None,
            copy: CopyState::default(),
            get: 0,
        };

        let push_va =
            channel.fifo_va - u64::from(channel.entries - slot) * FAST_SCRUB_SEGMENT_SIZE as u64;
        let semaphore = channel.fifo_va + u64::from(channel.entries) * GP_ENTRY_SIZE;
        let destination = 0x0040_0000u64;
        let mut program = Vec::new();
        for (method, value) in [
            (0x000, channel.model.copy_object_class()),
            (0x264, 0),
            (0x408, 0),
            (0x40c, destination as u32 + 16),
            (0x418, 32),
            (0x240, 0),
            (0x244, semaphore as u32 + 4),
            (0x248, 7),
            (0x300, 0x0080_318d),
            (0x05c, semaphore as u32),
            (0x060, 0),
            (0x064, slot),
            (0x068, 0),
            (0x06c, 1),
        ] {
            let header = 0x2001_0000u32 | (method / 4);
            program.extend_from_slice(&header.to_le_bytes());
            program.extend_from_slice(&value.to_le_bytes());
        }
        let mut entry = [0; 8];
        entry[..4].copy_from_slice(&(push_va as u32).to_le_bytes());
        entry[4..].copy_from_slice(&(((program.len() / 4) as u32) << 10).to_le_bytes());
        bar2.write_framebuffer(backing + channel.fifo_va, &entry)
            .unwrap();
        bar2.write_framebuffer(backing + semaphore, &[0xff; 8])
            .unwrap();
        bar2.write_framebuffer(destination, &[0xa5; 64]).unwrap();
        bar2.write_framebuffer(channel.userd + USERD_GP_PUT, &1u32.to_le_bytes())
            .unwrap();

        // A malformed final packet never acknowledges or applies the scrub.
        let last_byte = program.len() - 4;
        program[last_byte] = 0;
        bar2.write_framebuffer(backing + push_va, &program).unwrap();
        assert!(channel
            .service(
                &bar2,
                directory,
                &dma,
                &mut shared,
                &mut None,
                &mut WorkSlice::fixed(usize::MAX)
            )
            .is_err());
        let mut region = [0; 64];
        bar2.read_framebuffer(destination, &mut region).unwrap();
        assert_eq!(region, [0xa5; 64]);
        let mut completion = [0; 8];
        bar2.read_framebuffer(backing + semaphore, &mut completion)
            .unwrap();
        assert_eq!(completion, [0xff; 8]);

        program[last_byte] = 1;
        bar2.write_framebuffer(backing + push_va, &program).unwrap();
        channel
            .service(
                &bar2,
                directory,
                &dma,
                &mut shared,
                &mut None,
                &mut WorkSlice::fixed(usize::MAX),
            )
            .unwrap();
        bar2.read_framebuffer(destination, &mut region).unwrap();
        assert_eq!(&region[..16], &[0xa5; 16]);
        assert_eq!(&region[16..48], &[0; 32]);
        assert_eq!(&region[48..], &[0xa5; 16]);
        bar2.read_framebuffer(backing + semaphore, &mut completion)
            .unwrap();
        assert_eq!(word(&completion, 0), slot);
        assert_eq!(word(&completion, 4), 7);
        let mut get = [0; 4];
        bar2.read_framebuffer(channel.userd + USERD_GP_GET, &mut get)
            .unwrap();
        assert_eq!(u32::from_le_bytes(get), 1);
    }
}
