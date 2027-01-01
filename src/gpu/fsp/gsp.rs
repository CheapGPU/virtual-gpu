/* SPDX-License-Identifier: MIT */

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, ErrorKind};
use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;
use std::time::Instant;

use crate::dma::DmaMappings;
use crate::fabric::GpuEndpoint;
use crate::gpu::bar2::{Bar2, PageFault, VirtualDirectory, DIRECTORY_SHIFT, RPC_BAR_TYPE};
use crate::gpu::Model;
use crate::pci::PciIdentity;

mod compute;
mod copy_channel;
mod fault_buffer;
mod global_va;
mod msgq;
mod nvlink;
mod rm_alloc;
mod rm_control;
mod static_info;
use compute::SharedCompute;
use static_info::StaticInfo;

fn gpu_time_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

const PAGE: usize = 4096;
const COT_GSP_RM_BOOT: usize = 36;
const COT_RM_TARGET: usize = 40;
const COT_LIBOS_ADDRESS: usize = 48;
const DMA_COHERENT_SYSTEM: u32 = 1;
const DMA_NONCOHERENT_SYSTEM: u32 = 2;
const LIBOS_ENTRY_SIZE: usize = 32;
const RMARGS_ID: u64 = u64::from_be_bytes(*b"\0\0RMARGS");
const RM_INIT_ARGS_SIZE: usize = 44;
const TX_HEADER_SIZE: usize = 32;
const TX_WRITE_INDEX: usize = 16;
const RX_HEADER_OFFSET: usize = 32;
const TX_SWAP_RX: u32 = 1;
const RPC_OFFSET: usize = 48;
const RPC_HEADER_SIZE: usize = 32;
const RPC_RESULT: usize = RPC_OFFSET + 16;
const RPC_RESULT_PRIVATE: usize = RPC_OFFSET + 20;
const RPC_SEQUENCE: usize = RPC_OFFSET + 24;
const RPC_HEADER_VERSION: u32 = 0x0300_0000;
const RPC_SIGNATURE: u32 = 0x4350_5256;
const MAX_RPC_PAGES: usize = 16;
const SET_GUEST_SYSTEM_INFO: u32 = 1;
const FREE: u32 = 10;
const DUP_OBJECT: u32 = 21;
const UNLOADING_GUEST_DRIVER: u32 = 47;
const GET_GSP_STATIC_INFO: u32 = 65;
const UPDATE_BAR_PDE: u32 = 70;
const GSP_SET_SYSTEM_INFO: u32 = 72;
const SET_REGISTRY: u32 = 73;
const GSP_RM_CONTROL: u32 = 76;
const CONTINUATION_RECORD: u32 = 71;
const ALLOC_MEMORY: u32 = 4;
const GSP_RM_ALLOC: u32 = 103;
const INIT_GSP_TRACE_CRASH_BUFFER: u32 = 228;
const GSP_INIT_DONE: u32 = 0x1001;

// NVIDIA 580.196.07's rpc_set_guest_system_info_v03_00 has six u32 fields and
// three 256-byte strings. vgpu_version.h gives the supported VGX version pair.
const GUEST_SYSTEM_INFO_SIZE: usize = 6 * size_of::<u32>() + 3 * 256;
// rpc_init_gsp_trace_crash_buffer_v03_00 has an aligned u64 address, a
// u32 size, and four bytes of trailing padding.
const TRACE_CRASH_BUFFER_REQUEST_SIZE: usize = 16;
// UpdateBarPde_v15_00 packs the type before two aligned u64s.
const UPDATE_BAR_PDE_SIZE: usize = 24;
// rpc_unloading_guest_driver_v1F_07 holds two NvBool flags and an aligned level.
const UNLOAD_PARAMS_SIZE: usize = 8;
const FAST_UNLOAD: u32 = 1 << 6;
const FORCE_GSP_UNLOAD: u32 = 1 << 7;
const VGX_VERSION: (u32, u32) = (0x2b, 0x13);
const GMMU_V3_VA_SIZE: u64 = 1 << 57;
const NV_OK: u32 = 0;
const NV_ERR_BUFFER_TOO_SMALL: u32 = 0x02;
const NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const NV_ERR_INVALID_ADDRESS: u32 = 0x1e;
const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
const NV_ERR_INVALID_CLIENT: u32 = 0x23;
const NV_ERR_INVALID_DATA: u32 = 0x25;
const NV_ERR_INVALID_STATE: u32 = 0x40;
const NV_ERR_INVALID_OBJECT_HANDLE: u32 = 0x33;
const NV_ERR_NOT_SUPPORTED: u32 = 0x56;
// Fixture-local handles in the NVIDIA internal client namespace.
const INTERNAL_CLIENT: u32 = 0xc1e0_0000;
const INTERNAL_DEVICE: u32 = 0xabcd_0080;
const INTERNAL_SUBDEVICE: u32 = 0xabcd_2080;

// The GB202 HAL uses the GSP Falcon and RISC-V register windows from the
// published dev_gsp.h, dev_falcon_v4.h and dev_riscv_pri.h.
const FALCON_OS: u64 = 0x110080;
const FALCON_IRQSCLR: u64 = 0x110004;
const FALCON_IRQSTAT: u64 = 0x110008;
const FALCON_IRQMASK: u64 = 0x110018;
const FALCON_IRQDEST: u64 = 0x11001c;
const RISCV_IRQMASK: u64 = 0x111528;
const RISCV_IRQDEST: u64 = 0x11152c;
const GSP_SWGEN0: u32 = 1 << 6;
const FALCON_MAILBOX0: u64 = 0x110040;
const PROCESSOR_SUSPENDED: u32 = 0x8000_0000;
const FALCON_HWCFG2: u64 = 0x1100f4;
const RISCV_ENABLED: u32 = 1 << 10;
const RISCV_CPUCTL: u64 = 0x111388;
const CPUCTL_ACTIVE: u32 = 1 << 7;
const CPUCTL_HALTED: u32 = 1 << 4;
const COMMAND_QUEUE_HEAD: u64 = 0x110c00;
const COMMAND_QUEUE_TAIL: u64 = 0x110c04;
const STATUS_QUEUE_HEAD: u64 = 0x110c80;
const STATUS_QUEUE_TAIL: u64 = 0x110c84;
// NV_CE_GRCE_MASK in GB202 dev_ce.h identifies copy engines on graphics runlists.
const GB202_CE_GRCE_MASK: u64 = 0x0010_40d8;
// GB202 and the GH100 driver's GA100 HAL use NV_VIRTUAL_FUNCTION_DOORBELL.
const USERMODE_DOORBELL: u64 = 0x00b8_0000 + 0x0003_0090;

fn put_word(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason)
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

fn double_word(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

struct Queues {
    pages: Vec<u64>,
    command_page: usize,
    status_page: usize,
    msgq: Option<msgq::Registers>,
}

impl Queues {
    fn read(args: &[u8], dma: &DmaMappings) -> io::Result<Self> {
        // Boot and queue wire layouts from the corresponding driver's gspifpub.h
        // and gsp_init_args.h. Both carry a LibOS system-memory RMARGS entry.
        let msgq_v2 = args.len() == 256;
        let (boot, target, libos_address, rm_init_args_size) = if msgq_v2 {
            if args.len() != 256 || &args[..4] != b"FMC " {
                return Err(invalid("Invalid R620 FMC boot arguments"));
            }
            (92, 128, 136, 200)
        } else {
            (
                COT_GSP_RM_BOOT,
                COT_RM_TARGET,
                COT_LIBOS_ADDRESS,
                RM_INIT_ARGS_SIZE,
            )
        };
        if args[boot] != 1 {
            return Err(invalid("COT arguments must request GSP-RM boot"));
        }
        if !matches!(
            word(args, target),
            DMA_COHERENT_SYSTEM | DMA_NONCOHERENT_SYSTEM
        ) {
            return Err(invalid("GSP LibOS arguments must be in system memory"));
        }
        let mut libos = [0; PAGE];
        dma.read_exact(double_word(args, libos_address), &mut libos)?;
        let rm_args = libos
            .chunks_exact(LIBOS_ENTRY_SIZE)
            .take_while(|entry| entry[24] != 0)
            .find(|entry| double_word(entry, 0) == RMARGS_ID)
            .filter(|entry| {
                entry[24] == 1
                    && entry[25] == 1
                    && double_word(entry, 16) >= rm_init_args_size as u64
            })
            .ok_or_else(|| invalid("Missing contiguous system-memory RMARGS entry"))?;

        // MESSAGE_QUEUE_INIT_ARGUMENTS and bInPMTransition from gsp_init_args.h.
        let mut queue_args = vec![0; rm_init_args_size];
        dma.read_exact(double_word(rm_args, 8), &mut queue_args)?;
        let (table, count, command, status) = if msgq_v2 {
            if &queue_args[..4] != b"GSP "
                || double_word(&queue_args, 8) & 1 != 0
                || double_word(&queue_args, 16) & 1 != 0
            {
                return Err(invalid("Invalid R620 cold boot queue arguments"));
            }
            (
                double_word(&queue_args, 24),
                word(&queue_args, 68) as usize,
                double_word(&queue_args, 32),
                double_word(&queue_args, 40),
            )
        } else {
            if queue_args[40] != 0 {
                return Err(invalid("GSP boot queues require a cold boot"));
            }
            (
                double_word(&queue_args, 0),
                word(&queue_args, 8) as usize,
                double_word(&queue_args, 16),
                double_word(&queue_args, 24),
            )
        };
        if !table.is_multiple_of(PAGE as u64)
            || !command.is_multiple_of(PAGE as u64)
            || !status.is_multiple_of(PAGE as u64)
            || !(8..=PAGE / size_of::<u64>()).contains(&count)
            || command != PAGE as u64
            || status < command + 4 * PAGE as u64
            || status > (count - 3) as u64 * PAGE as u64
        {
            return Err(invalid("Invalid GSP queue page table layout"));
        }

        let mut entries = vec![0; count * size_of::<u64>()];
        dma.read_exact(table, &mut entries)?;
        let pages: Vec<_> = entries
            .chunks_exact(size_of::<u64>())
            .map(|entry| double_word(entry, 0))
            .collect();
        let mut seen = HashSet::with_capacity(count);
        if pages[0] != table
            || pages
                .iter()
                .any(|p| *p == 0 || !p.is_multiple_of(PAGE as u64) || !seen.insert(*p))
        {
            return Err(invalid("Invalid GSP queue page addresses"));
        }
        Ok(Self {
            pages,
            command_page: command as usize / PAGE,
            status_page: status as usize / PAGE,
            msgq: msgq_v2.then(msgq::Registers::default),
        })
    }

    fn command_write_index(&self, dma: &DmaMappings) -> io::Result<usize> {
        if let Some(registers) = &self.msgq {
            return Ok(registers.command_head as usize);
        }
        // msgq_priv.h and message_queue_priv.h define the two headers.
        let mut header = [0; TX_HEADER_SIZE];
        dma.read_exact(self.pages[self.command_page], &mut header)?;
        let entry_count = self.command_entries().len();
        let write_index = word(&header, TX_WRITE_INDEX) as usize;
        if word(&header, 0) != 0
            || word(&header, 4) as usize != (entry_count + 1) * PAGE
            || word(&header, 8) as usize != PAGE
            || word(&header, 12) as usize != entry_count
            || word(&header, 20) != TX_SWAP_RX
            || word(&header, 24) as usize != RX_HEADER_OFFSET
            || word(&header, 28) as usize != PAGE
            || write_index >= entry_count
        {
            return Err(invalid("Invalid GSP command queue header"));
        }

        Ok(write_index)
    }

    fn command_entries(&self) -> &[u64] {
        &self.pages[self.command_page + 1..self.status_page]
    }

    fn status_entries(&self) -> &[u64] {
        &self.pages[self.status_page + 1..]
    }

    fn read_command(
        &self,
        dma: &DmaMappings,
        read_index: usize,
        write_index: usize,
        sequence: u32,
    ) -> io::Result<Rpc> {
        let entries = self.command_entries();
        let available = (write_index + entries.len() - read_index) % entries.len();
        read_rpc(dma, entries, read_index, available, sequence)
    }

    fn read_boot_commands(&self, dma: &DmaMappings) -> io::Result<(usize, StaticInfo)> {
        let write_index = self.command_write_index(dma)?;
        let system = self.read_command(dma, 0, write_index, 0)?;
        let registry = self.read_command(dma, system.pages(), write_index, 1)?;
        if system.function() != GSP_SET_SYSTEM_INFO || registry.function() != SET_REGISTRY {
            return Err(invalid("Unexpected GSP boot RPC function"));
        }
        if system.pages() + registry.pages() != write_index {
            return Err(invalid(
                "Unexpected extra RPCs in the GSP boot command queue",
            ));
        }
        Ok((write_index, StaticInfo::from_system_info(system.payload())?))
    }

    fn status_read_index(&self, dma: &DmaMappings) -> io::Result<usize> {
        // With MSGQ_FLAGS_SWAP_RX, the driver's read index for the status
        // queue lives in the command queue's RX header.
        let mut read_index = [0; 4];
        dma.read_exact(
            self.pages[self.command_page] + RX_HEADER_OFFSET as u64,
            &mut read_index,
        )?;
        let index = word(&read_index, 0) as usize;
        if index >= self.status_entries().len() {
            return Err(invalid("Invalid GSP status queue read index"));
        }
        Ok(index)
    }

    fn publish_status(
        &mut self,
        dma: &DmaMappings,
        slot: usize,
        command_read_index: usize,
        record: &[u8],
        memory_update: Option<(&Bar2, MemoryUpdate)>,
    ) -> io::Result<usize> {
        if self.msgq.is_some() {
            return self.publish_msgq(
                dma,
                command_read_index as u32,
                &msgq::rpc_frame(record),
                memory_update,
            );
        }
        let header = self.pages[self.status_page];
        let entries = self.status_entries();
        let pages = record.len() / PAGE;
        let read_index = self.status_read_index(dma)?;
        let available = (read_index + entries.len() - slot - 1) % entries.len();
        if pages > available {
            return Err(io::Error::new(
                ErrorKind::WouldBlock,
                "GSP status queue is full",
            ));
        }
        let next = (slot + pages) % entries.len();
        let slots = entries.iter().cycle().skip(slot).take(pages);
        for &address in slots.clone() {
            dma.check_write(address, PAGE)?;
        }
        dma.check_write(header, TX_HEADER_SIZE + size_of::<u32>())?;

        // The model owns both headers on the status page. Publish both
        // indices in one header write after every page of the record is available.
        for (&address, page) in slots.zip(record.chunks_exact(PAGE)) {
            dma.write_all(address, page)?;
        }
        let mut tx = [0; TX_HEADER_SIZE + size_of::<u32>()];
        put_word(&mut tx, 4, ((entries.len() + 1) * PAGE) as u32);
        put_word(&mut tx, 8, PAGE as u32);
        put_word(&mut tx, 12, entries.len() as u32);
        put_word(&mut tx, TX_WRITE_INDEX, next as u32);
        put_word(&mut tx, 20, TX_SWAP_RX);
        put_word(&mut tx, 24, RX_HEADER_OFFSET as u32);
        put_word(&mut tx, 28, PAGE as u32);
        put_word(&mut tx, RX_HEADER_OFFSET, command_read_index as u32);
        let rollback = memory_update
            .map(|(bar2, update)| update.apply(bar2, dma).map(|previous| (bar2, previous)))
            .transpose()?;
        if let Err(error) = dma.write_all(header, &tx) {
            if let Some((bar2, previous)) = rollback {
                previous.apply(bar2, dma)?;
            }
            return Err(error);
        }
        Ok(next)
    }
    fn publish_msgq(
        &mut self,
        dma: &DmaMappings,
        consumed: u32,
        record: &[u8],
        memory_update: Option<(&Bar2, MemoryUpdate)>,
    ) -> io::Result<usize> {
        let registers = self.msgq.as_ref().unwrap();
        let entries = self.status_entries();
        let pages = record.len() / PAGE;
        let outstanding = registers.status_head.wrapping_sub(registers.status_tail) as usize;
        if outstanding > entries.len() || pages > entries.len() - outstanding {
            return Err(io::Error::new(
                ErrorKind::WouldBlock,
                "MSGQ 2.0 status ring is full",
            ));
        }
        let start = registers.status_head;
        for (i, page) in record.chunks_exact(PAGE).enumerate() {
            let slot = start.wrapping_add(i as u32) as usize % entries.len();
            dma.write_all(entries[slot], page)?;
        }
        if let Some((bar2, update)) = memory_update {
            update.apply(bar2, dma)?;
        }
        let registers = self.msgq.as_mut().unwrap();
        registers.command_tail = consumed;
        registers.status_head = start.wrapping_add(pages as u32);
        Ok(registers.status_head as usize)
    }
}

enum MemoryUpdate {
    Bar2Root(u64),
    DirectoryRoot(VirtualDirectory, u64),
}

impl MemoryUpdate {
    fn apply(self, bar2: &Bar2, dma: &DmaMappings) -> io::Result<Self> {
        match self {
            Self::Bar2Root(entry) => {
                let previous = bar2.root()?;
                bar2.write_root(entry)?;
                Ok(Self::Bar2Root(previous))
            }
            Self::DirectoryRoot(directory, entry) => {
                let previous = bar2.directory_root_entry(directory, dma)?;
                bar2.write_directory_root_entry(directory, entry, dma)?;
                Ok(Self::DirectoryRoot(directory, previous))
            }
        }
    }
}

// Base allowance for SASS operations, staged writes and FIFO commands.
// Only parallel SASS can spend this allowance per worker while uncontended.
const GPU_WORK_SLICE: usize = 8192;

struct WorkSlice<'a> {
    remaining: usize,
    // Only a lone channel can keep its parallel workers running. Borrow
    // the endpoint signal for this turn, never across a queue rotation.
    parallel_until_request: Option<&'a AtomicBool>,
}

impl<'a> WorkSlice<'a> {
    fn for_channel(request_pending: &'a AtomicBool, has_peers: bool) -> Self {
        Self {
            remaining: GPU_WORK_SLICE,
            parallel_until_request: (!has_peers).then_some(request_pending),
        }
    }

    #[cfg(test)]
    fn fixed(remaining: usize) -> Self {
        Self {
            remaining,
            parallel_until_request: None,
        }
    }
}

struct ScheduledChannel {
    client: u32,
    token: u32,
    generation: u64,
    work: Option<copy_channel::PushWork>,
    faulted_page: Option<(u64, u64)>,
    group_generation: Option<u32>,
    copy_fault_instance: Option<u64>,
}

pub(super) struct Gsp {
    model: Model,
    queues: Queues,
    static_info: StaticInfo,
    pci_identity: PciIdentity,
    bar2: Bar2,
    root_clients: HashMap<u32, rm_alloc::RootClient>,
    controls: rm_control::State,
    command_read_index: usize,
    command_sequence: u32,
    status_write_index: usize,
    status_sequence: u32,
    os_version: u32,
    running: bool,
    pending_inband: Option<Vec<u8>>,
    scheduled: VecDeque<ScheduledChannel>,
    // QMD dependency state is shared by channels using the same virtual
    // address space. Channel-local compute registers stay on each channel.
    shared_compute: HashMap<(u32, VirtualDirectory), SharedCompute>,
    fault_buffer: fault_buffer::FaultBuffer,
    replay_epoch: u64,
    pending_copy_fault_event: bool,
    status_interrupt_pending: bool,
}

impl Gsp {
    pub(super) fn boot(
        args: &[u8],
        dma: &DmaMappings,
        model: Model,
        pci_identity: PciIdentity,
        bar2: Bar2,
    ) -> io::Result<Self> {
        let mut queues = Queues::read(args, dma)?;
        let (consumed_commands, static_info, status_write_index) = if queues.msgq.is_some() {
            msgq::initialize(
                dma,
                queues.pages[queues.command_page],
                queues.pages[queues.status_page],
                queues.command_entries().len(),
                queues.status_entries().len(),
            )?;
            log::debug!("GSP MSGQ 2.0 initialized");
            (
                0,
                StaticInfo {
                    pci_address: 0,
                    bar_offsets: [0; 3],
                },
                0,
            )
        } else {
            let (consumed_commands, static_info) = queues.read_boot_commands(dma)?;
            log::debug!(
            "GSP boot RPCs validated: GSP_SET_SYSTEM_INFO, SET_REGISTRY ({consumed_commands} queue pages)"
        );
            let mut event = [0; PAGE];
            put_word(&mut event, RPC_OFFSET, RPC_HEADER_VERSION);
            put_word(&mut event, RPC_OFFSET + 4, RPC_SIGNATURE);
            put_word(&mut event, RPC_OFFSET + 8, RPC_HEADER_SIZE as u32);
            put_word(&mut event, RPC_OFFSET + 12, GSP_INIT_DONE);
            prepare_status_record(&mut event, RPC_HEADER_SIZE, 0);
            let status_write_index =
                queues.publish_status(dma, 0, consumed_commands, &event, None)?;
            (consumed_commands, static_info, status_write_index)
        };
        let mut controls = rm_control::State::with_wire_layout(model, args.len() == 256);
        controls.set_mig_gpu_uuid(static_info.gid(model));
        Ok(Self {
            model,
            queues,
            static_info,
            pci_identity,
            bar2,
            root_clients: HashMap::new(),
            controls,
            command_read_index: consumed_commands,
            command_sequence: 2,
            status_write_index,
            status_sequence: 1,
            os_version: 0,
            running: true,
            pending_inband: None,
            scheduled: VecDeque::new(),
            shared_compute: HashMap::new(),
            fault_buffer: fault_buffer::FaultBuffer::default(),
            replay_epoch: 0,
            pending_copy_fault_event: false,
            status_interrupt_pending: false,
        })
    }

    pub(super) fn connect_fabric(&mut self, endpoint: GpuEndpoint) {
        self.bar2.connect_fabric(endpoint.clone());
        self.controls.fabric_endpoint = Some(endpoint);
    }

    pub(super) fn read(&self, offset: u64) -> Option<u32> {
        if let Some(value) = self.fault_buffer.read(offset) {
            return Some(value);
        }
        if self.model.is_gb202() {
            if let Some(value) = self.read_chram(offset) {
                return Some(value);
            }
        }
        if let Some(registers) = &self.queues.msgq {
            match offset {
                COMMAND_QUEUE_HEAD => return Some(registers.command_head),
                COMMAND_QUEUE_TAIL => return Some(registers.command_tail),
                STATUS_QUEUE_HEAD => return Some(registers.status_head),
                STATUS_QUEUE_TAIL => return Some(registers.status_tail),
                _ => {}
            }
        }
        match offset {
            GB202_CE_GRCE_MASK if self.model.is_gb202() => {
                Some(rm_control::GRAPHICS_COPY_ENGINE_MASK)
            }
            FALCON_OS => Some(self.os_version),
            FALCON_IRQSTAT => Some(u32::from(self.status_interrupt_pending) * GSP_SWGEN0),
            FALCON_IRQMASK | FALCON_IRQDEST | RISCV_IRQMASK | RISCV_IRQDEST => {
                Some(u32::from(self.running) * GSP_SWGEN0)
            }
            FALCON_HWCFG2 => Some(RISCV_ENABLED),
            RISCV_CPUCTL => Some(if self.running {
                CPUCTL_ACTIVE
            } else {
                CPUCTL_HALTED
            }),
            FALCON_MAILBOX0 => Some(if self.running { 0 } else { PROCESSOR_SUSPENDED }),
            _ => None,
        }
    }

    pub(super) fn bar2(&self) -> &Bar2 {
        &self.bar2
    }

    pub(super) fn is_running(&self) -> bool {
        self.running
    }

    pub(super) fn write(&mut self, offset: u64, value: u32, dma: &DmaMappings) -> bool {
        if self.fault_buffer.write(offset, value) {
            return true;
        }
        if self.model.is_gb202() && self.clear_chram_fault(offset, value) {
            return true;
        }
        match offset {
            FALCON_OS => self.os_version = value,
            FALCON_IRQSCLR => {
                if value & GSP_SWGEN0 != 0 {
                    self.status_interrupt_pending = false;
                }
            }
            STATUS_QUEUE_TAIL if self.queues.msgq.is_some() => {
                self.queues.msgq.as_mut().unwrap().status_tail = value;
            }
            COMMAND_QUEUE_HEAD => {
                if let Some(registers) = &mut self.queues.msgq {
                    registers.command_head = value;
                }
                if let Err(error) = self.service_commands(dma) {
                    log::debug!("GSP command queue unavailable: {error}");
                }
            }
            USERMODE_DOORBELL => self.submit_channel(value),
            _ => return false,
        }
        true
    }

    pub(super) fn write_bar1(
        &mut self,
        offset: u64,
        buffer: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        if let Some(token) = self.bar2.write_bar1(offset, buffer, dma)? {
            self.submit_channel(token);
        }
        Ok(())
    }

    pub(super) fn submit_channel(&mut self, token: u32) {
        let Some((client, generation, group_generation)) =
            self.root_clients.iter_mut().find_map(|(&client, root)| {
                let (channel, _, group_generation) = root.channel_for_token(token)?;
                channel
                    .enabled
                    .then_some((client, channel.generation, group_generation))
            })
        else {
            return;
        };
        if let Some(previous) = self.scheduled.iter().position(|job| job.token == token) {
            if self.scheduled[previous].generation == generation {
                return;
            }
            self.scheduled.remove(previous);
        }
        self.scheduled.push_back(ScheduledChannel {
            client,
            token,
            generation,
            work: None,
            faulted_page: None,
            group_generation,
            copy_fault_instance: None,
        });
    }

    pub(super) fn has_gpu_work(&self) -> bool {
        !self.scheduled.is_empty() || self.pending_copy_fault_event
    }

    pub(super) fn scheduled_job_count(&self) -> usize {
        self.scheduled.len()
    }

    pub(super) fn take_replayable_fault_interrupt(&mut self) -> bool {
        self.fault_buffer.take_interrupt()
    }

    pub(super) fn status_interrupt_pending(&self) -> bool {
        self.status_interrupt_pending
    }

    fn chram_channel(&self, offset: u64) -> Option<&copy_channel::GpfifoChannel> {
        let (base, runlist) = if (u64::from(rm_control::COPY_CHRAM_PRI_BASE)
            ..u64::from(rm_control::COPY_CHRAM_PRI_BASE) + 2048 * 4)
            .contains(&offset)
        {
            (
                u64::from(rm_control::COPY_CHRAM_PRI_BASE),
                copy_channel::RUNLIST_ID,
            )
        } else if (u64::from(rm_control::GRAPHICS_CHRAM_PRI_BASE)
            ..u64::from(rm_control::GRAPHICS_CHRAM_PRI_BASE) + 2048 * 4)
            .contains(&offset)
        {
            (
                u64::from(rm_control::GRAPHICS_CHRAM_PRI_BASE),
                rm_alloc::GRAPHICS_RUNLIST_ID,
            )
        } else {
            return None;
        };
        if !(offset - base).is_multiple_of(4) {
            return None;
        }
        let id = ((offset - base) / 4) as u32;
        self.root_clients
            .values()
            .flat_map(rm_alloc::RootClient::fifo_channels)
            .find(|channel| channel.runlist == runlist && channel.id == id)
    }

    fn read_chram(&self, offset: u64) -> Option<u32> {
        let channel = self.chram_channel(offset)?;
        let faulted = self
            .scheduled
            .iter()
            .any(|job| job.copy_fault_instance == Some(channel.instance));
        Some((u32::from(channel.enabled) << 1) | (u32::from(faulted) << 5))
    }

    fn clear_chram_fault(&mut self, offset: u64, value: u32) -> bool {
        if value != 0x21 {
            return false;
        }
        let Some(instance) = self.chram_channel(offset).map(|channel| channel.instance) else {
            return false;
        };
        if let Some(job) = self
            .scheduled
            .iter_mut()
            .find(|job| job.copy_fault_instance == Some(instance))
        {
            job.copy_fault_instance = None;
            log::debug!("Guest cleared copy-engine fault for instance {instance:#x} through CHRAM");
        }
        true
    }

    pub(super) fn step_gpu_work(
        &mut self,
        dma: &DmaMappings,
        request_pending: &AtomicBool,
    ) -> bool {
        if self.pending_copy_fault_event {
            match self.publish_copy_fault_event(dma) {
                Ok(()) => {
                    self.pending_copy_fault_event = false;
                    self.status_interrupt_pending = true;
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => (),
                Err(error) => {
                    log::debug!("Copy fault event unavailable: {error}");
                    return false;
                }
            }
        }
        let Some(mut job) = self.scheduled.pop_front() else {
            return false;
        };
        let Some((channel, directory, _)) = self
            .root_clients
            .get_mut(&job.client)
            .and_then(|root| root.channel_for_token(job.token))
            .filter(|(channel, _, _)| channel.generation == job.generation)
        else {
            return true;
        };
        if !channel.enabled {
            self.scheduled.push_back(job);
            return false;
        }
        // A non-replayable fault stalls its TSG until UVM clears the channel.
        if job.copy_fault_instance.is_some()
            || job.group_generation.is_some()
                && self.scheduled.iter().any(|other| {
                    other.client == job.client
                        && other.group_generation == job.group_generation
                        && other.copy_fault_instance.is_some()
                })
        {
            self.scheduled.push_back(job);
            return false;
        }
        // A replayable fault stalls the channel until UVM orders a replay.
        // Retrying the same instruction before that point cannot observe a
        // newly mapped page and can monopolize the GPU worker.
        if job
            .faulted_page
            .is_some_and(|(_, epoch)| epoch == self.replay_epoch)
        {
            self.scheduled.push_back(job);
            return false;
        }

        // A peer waiting for a semaphore still gets its next turn to
        // poll. Until then it has no runnable work to share this slice
        // with (#832). New submissions and pending faults stay competing.
        let has_peers = self.pending_copy_fault_event
            || self
                .scheduled
                .iter()
                .any(|peer| copy_channel::PushWork::needs_slice(peer.work.as_ref()));
        let mut slice = WorkSlice::for_channel(request_pending, has_peers);
        let shared = self
            .shared_compute
            .entry((job.client, directory))
            .or_default();
        let result = channel.service(
            &self.bar2,
            directory,
            dma,
            shared,
            &mut job.work,
            &mut slice,
        );
        if channel.take_fault_replay() {
            self.replay_epoch = self.replay_epoch.wrapping_add(1);
        }
        for instance in channel.take_copy_fault_clears() {
            if let Some(blocked) = self
                .scheduled
                .iter_mut()
                .find(|blocked| blocked.copy_fault_instance == Some(instance))
            {
                blocked.copy_fault_instance = None;
                log::debug!("Guest cleared copy-engine fault for instance {instance:#x}");
            }
        }
        match result {
            Ok(true) => true,
            Ok(false) => {
                job.faulted_page = None;
                self.scheduled.push_back(job);
                true
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                self.scheduled.push_back(job);
                false
            }
            Err(error)
                if job.group_generation.is_some()
                    && self.controls.non_replayable_shadow_queue().is_some()
                    && error.get_ref().is_some_and(|inner| {
                        inner
                            .downcast_ref::<copy_channel::CopyPageFault>()
                            .is_some()
                    }) =>
            {
                let queue = self.controls.non_replayable_shadow_queue().unwrap();
                let fault = error
                    .get_ref()
                    .unwrap()
                    .downcast_ref::<copy_channel::CopyPageFault>()
                    .unwrap();
                match fault_buffer::emit_copy_fault(
                    queue,
                    channel.instance,
                    fault.fault,
                    fault.engine,
                    dma,
                ) {
                    Ok(true) => {
                        job.copy_fault_instance = Some(channel.instance);
                        self.pending_copy_fault_event = true;
                        log::debug!(
                            "Queued copy-engine fault channel={:#x} address={:#x}",
                            job.token,
                            fault.fault.address
                        );
                    }
                    Ok(false) => (),
                    Err(error) => {
                        log::debug!("Copy fault shadow queue unavailable: {error}");
                        let _ = channel.report_error(dma);
                        return true;
                    }
                }
                self.scheduled.push_back(job);
                false
            }
            Err(error)
                if error
                    .get_ref()
                    .and_then(|inner| inner.downcast_ref::<PageFault>())
                    .is_some()
                    && self.model.is_gb202()
                    && self.controls.replayable_fault_page().is_some() =>
            {
                let fault = *error
                    .get_ref()
                    .and_then(|inner| inner.downcast_ref::<PageFault>())
                    .unwrap();
                let page = fault.address & !0xfff;
                if job.faulted_page != Some((page, self.replay_epoch)) {
                    log::debug!(
                        "GPU fault channel={:#x} instance={:#x} address={:#x}",
                        job.token,
                        channel.instance,
                        fault.address,
                    );
                    let ring_page = self.controls.replayable_fault_page().unwrap();
                    match self.fault_buffer.emit(
                        ring_page,
                        channel.instance,
                        channel.ve_id,
                        fault,
                        dma,
                    ) {
                        Ok(true) => job.faulted_page = Some((page, self.replay_epoch)),
                        Ok(false) => {
                            self.scheduled.push_back(job);
                            return false;
                        }
                        Err(error) => {
                            log::debug!("Replayable fault buffer unavailable: {error}");
                            let _ = channel.report_error(dma);
                            return true;
                        }
                    }
                }
                self.scheduled.push_back(job);
                false
            }
            Err(error) => {
                // Recoverable GPU page faults are handled above. Only a
                // terminal submission failure should be logged as an error.
                log::error!("GPU channel {:#x} rejected submission: {error}", job.token);
                if let Err(error) = channel.report_error(dma) {
                    log::debug!(
                        "GPU channel {:#x} error notifier write failed: {error}",
                        job.token
                    );
                }
                true
            }
        }
    }

    fn service_commands(&mut self, dma: &DmaMappings) -> io::Result<()> {
        if !self.running {
            return Ok(());
        }
        self.publish_inband(dma)?;
        self.publish_nvlink_error(dma)?;
        let write_index = self.queues.command_write_index(dma)?;
        while self.command_read_index != write_index {
            let (rpc, packet_pages) = if self.queues.msgq.is_some() {
                let packet = msgq::read(
                    dma,
                    self.queues.command_entries(),
                    self.command_read_index as u32,
                    write_index as u32,
                )?;
                if packet.kind == msgq::GMCAPI {
                    self.service_gmc_command(dma, packet)?;
                    if !self.running {
                        break;
                    }
                    continue;
                }
                if packet.kind != msgq::RM_RPC {
                    return Err(invalid("Unsupported MSGQ 2.0 packet type"));
                }
                let Some(rpc) = msgq::rpc(
                    dma,
                    self.queues.command_entries(),
                    self.command_read_index as u32,
                    write_index as u32,
                    packet,
                )?
                else {
                    break;
                };
                rpc
            } else {
                let rpc = self.queues.read_command(
                    dma,
                    self.command_read_index,
                    write_index,
                    self.command_sequence,
                )?;
                let pages = rpc.pages();
                (rpc, pages)
            };
            let function = rpc.function();
            let rpc_sequence = word(&rpc.data, RPC_SEQUENCE);
            let context_control = (function == GSP_RM_CONTROL && self.controls.has_uvm())
                .then(|| rm_control::context_control_clients(&rpc))
                .flatten();
            let client_handle = match function {
                GSP_RM_ALLOC | GSP_RM_CONTROL | ALLOC_MEMORY | FREE | DUP_OBJECT => {
                    rpc.payload().get(..4).map(|handle| word(handle, 0))
                }
                _ => None,
            };
            let client_handle = context_control.map(|(_, owner)| owner).or(client_handle);
            let previous_root =
                client_handle.and_then(|handle| self.root_clients.get(&handle).cloned());
            let mut root_client = previous_root.clone();
            let mut controls = self.controls.clone();
            let mut memory_update = None;
            let mut unload = false;
            let (reply, result) = match function {
                SET_GUEST_SYSTEM_INFO => rpc.guest_system_info_reply(self.status_sequence),
                GET_GSP_STATIC_INFO if self.queues.msgq.is_none() => {
                    let (body, result) = if rpc.payload().len() == static_info::SIZE {
                        (
                            Some(self.static_info.encode(self.model, controls.supports_mig())),
                            NV_OK,
                        )
                    } else {
                        (None, NV_ERR_INVALID_DATA)
                    };
                    let body = body.as_ref().map_or(&[][..], |data| &data[..]);
                    (rpc.reply(body, result, self.status_sequence), result)
                }
                INIT_GSP_TRACE_CRASH_BUFFER => {
                    let result = rpc.trace_crash_buffer_status(dma, self.queues.msgq.is_some());
                    (rpc.reply(&[], result, self.status_sequence), result)
                }
                UPDATE_BAR_PDE => {
                    let result = self.bar2_entry(rpc.payload(), dma);
                    let status = match result {
                        Ok(entry) => {
                            memory_update = Some((&self.bar2, MemoryUpdate::Bar2Root(entry)));
                            NV_OK
                        }
                        Err(status) => status,
                    };
                    (rpc.reply(&[], status, self.status_sequence), status)
                }
                GSP_RM_CONTROL if context_control.is_some() => {
                    let (requester, _) = context_control.unwrap();
                    rm_control::context_control_reply(
                        &rpc,
                        self.root_clients.get(&requester),
                        root_client.as_mut(),
                        self.status_sequence,
                    )
                }
                GSP_RM_CONTROL
                    if self.controls.has_uvm() && rm_control::is_page_directory_control(&rpc) =>
                {
                    let (reply, status, update) = rm_control::page_directory_reply(
                        &rpc,
                        &self.bar2,
                        dma,
                        &mut root_client,
                        self.model,
                        self.status_sequence,
                    );
                    if status == NV_OK {
                        memory_update = update.map(|update| (&self.bar2, update));
                    } else {
                        root_client = previous_root.clone();
                    }
                    (reply, status)
                }
                GSP_RM_CONTROL => {
                    let Some(response) = rm_control::reply(
                        &rpc,
                        self.pci_identity,
                        self.static_info.bar_offsets,
                        dma,
                        &mut root_client,
                        &mut controls,
                        self.status_sequence,
                    ) else {
                        return Ok(());
                    };
                    response
                }
                ALLOC_MEMORY if self.queues.msgq.is_some() => rm_alloc::register_memory(
                    &rpc,
                    &mut root_client,
                    dma,
                    self.model,
                    self.status_sequence,
                ),
                GSP_RM_ALLOC => {
                    let Some((reply, status, client)) = rm_alloc::reply(
                        &rpc,
                        previous_root.clone(),
                        &self.root_clients,
                        dma,
                        &controls,
                        self.status_sequence,
                    ) else {
                        return Ok(());
                    };
                    let duplicate_channel = client.as_ref().is_some_and(|new_client| {
                        self.root_clients
                            .values()
                            .filter(|existing| existing.handle != new_client.handle)
                            .flat_map(rm_alloc::RootClient::fifo_channels)
                            .any(|current| {
                                new_client.fifo_channels().any(|channel| {
                                    current.runlist == channel.runlist && current.id == channel.id
                                })
                            })
                    });
                    let no_client_capacity = client.is_some()
                        && previous_root.is_none()
                        && self.root_clients.try_reserve(1).is_err();
                    if duplicate_channel || no_client_capacity {
                        let status = NV_ERR_INSUFFICIENT_RESOURCES;
                        (rpc.reply(&[], status, self.status_sequence), status)
                    } else {
                        if client.is_some() {
                            root_client = client;
                        }
                        (reply, status)
                    }
                }
                DUP_OBJECT if self.controls.has_uvm() => rm_alloc::duplicate_object(
                    &rpc,
                    &mut root_client,
                    rpc.payload()
                        .get(12..16)
                        .and_then(|handle| self.root_clients.get(&word(handle, 0))),
                    &controls,
                    self.status_sequence,
                ),
                FREE => {
                    let object = rpc.payload().get(8..12).map(|bytes| word(bytes, 0));
                    let directory = object.and_then(|handle| {
                        root_client.as_ref()?.compute_directory_for_vaspace(handle)
                    });
                    let (reply, status) =
                        rm_alloc::free(&rpc, &mut root_client, self.status_sequence);
                    if status == NV_OK {
                        if let Some(client) = client_handle {
                            if let Some(directory) = directory {
                                if !root_client.as_ref().is_some_and(|root| {
                                    root.compute_directory_is_present(directory)
                                }) {
                                    self.shared_compute.remove(&(client, directory));
                                }
                            }
                            if root_client
                                .as_ref()
                                .is_none_or(|root| !root.device_is_present())
                            {
                                self.shared_compute.retain(|(owner, _), _| *owner != client);
                            }
                        }
                    }
                    (reply, status)
                }
                UNLOADING_GUEST_DRIVER => {
                    let params = rpc.payload();
                    let status = if params.len() != UNLOAD_PARAMS_SIZE {
                        NV_ERR_INVALID_DATA
                    } else if params[..2] != [0; 2]
                        || word(params, 4) & !(FAST_UNLOAD | FORCE_GSP_UNLOAD) != 0
                    {
                        NV_ERR_NOT_SUPPORTED
                    } else {
                        unload = true;
                        memory_update = Some((&self.bar2, MemoryUpdate::Bar2Root(0)));
                        NV_OK
                    };
                    (rpc.reply(&[], status, self.status_sequence), status)
                }
                _ => {
                    log::debug!("GSP awaiting handler for RPC {function}, sequence {rpc_sequence}");

                    return Ok(());
                }
            };
            let next_command = if self.queues.msgq.is_some() {
                (self.command_read_index as u32).wrapping_add(packet_pages as u32) as usize
            } else {
                (self.command_read_index + packet_pages) % self.queues.command_entries().len()
            };
            self.status_write_index = self.queues.publish_status(
                dma,
                self.status_write_index,
                next_command,
                &reply,
                memory_update,
            )?;
            if let Some(handle) = client_handle.filter(|_| root_client != previous_root) {
                if let Some(root) = root_client {
                    if function == GSP_RM_CONTROL && self.controls.has_uvm() {
                        for (&other, alias) in &mut self.root_clients {
                            if other != handle {
                                alias.update_vaspace_aliases(&root);
                            }
                        }
                    }
                    self.root_clients.insert(handle, root);
                } else {
                    self.root_clients.remove(&handle);
                }
            }
            let active_peer_ids = controls.active_peer_ids();
            if active_peer_ids != self.controls.active_peer_ids() {
                if let Some(endpoint) = &controls.fabric_endpoint {
                    endpoint.set_active_peer_ids(active_peer_ids);
                }
            }
            self.controls = controls;
            self.fault_buffer
                .sync_page(self.controls.replayable_fault_page());
            self.command_read_index = next_command;
            self.command_sequence = self.command_sequence.wrapping_add(1);
            self.status_sequence = self.status_sequence.wrapping_add(1);
            if let Some(endpoint) = &self.controls.fabric_endpoint {
                if self.controls.probe_stopped || unload {
                    endpoint.stop_probe();
                    self.pending_inband = None;
                }
                if unload {
                    endpoint.enable_links(0);
                    endpoint.set_traffic_links(None);
                }
                if let Some(send) = self.controls.multicast_to_send.take() {
                    endpoint.publish_multicast_send(send);
                }
                if let Some(bw_mode) = self.controls.probe_to_start {
                    if endpoint.start_probe(
                        self.static_info.pci_address,
                        self.static_info.gid(self.model),
                        bw_mode,
                    ) {
                        self.controls.probe_to_start = None;
                        self.controls.probe_count = self.controls.probe_count.saturating_add(1);
                    }
                }
            }
            log::debug!(
                "GSP replied to RPC {function}, sequence {rpc_sequence}, status {result:#x}"
            );
            if unload {
                self.root_clients.clear();
                self.controls =
                    rm_control::State::with_wire_layout(self.model, self.queues.msgq.is_some());
                self.fault_buffer.sync_page(None);
                self.pending_copy_fault_event = false;
                self.status_interrupt_pending = false;
                self.running = false;
                return Ok(());
            }
        }
        Ok(())
    }

    fn service_gmc_command(&mut self, dma: &DmaMappings, packet: msgq::Packet) -> io::Result<()> {
        let request = &packet.payload[..packet.length];
        let (command, body) = msgq::gmc_request(request)?;
        log::debug!("GMCAPI command {command:#x}, {} bytes", body.len());
        let next = (self.command_read_index as u32).wrapping_add(packet.pages as u32);
        if command == msgq::GSP_SUSPEND {
            if body.len() != size_of::<u64>() || double_word(body, 0) & !msgq::GSP_UNLOAD_FLAGS != 0
            {
                return Err(invalid("Unsupported GMCAPI suspend request"));
            }
            self.queues.msgq.as_mut().unwrap().command_tail = next;
            self.command_read_index = next as usize;
            self.root_clients.clear();
            self.scheduled.clear();
            self.controls = rm_control::State::with_wire_layout(self.model, true);
            self.pending_copy_fault_event = false;
            self.status_interrupt_pending = false;
            self.running = false;
            return Ok(());
        }
        let mut static_info = None;
        let response = if command == msgq::GSP_INIT {
            let info = msgq::system_info(body)?;
            let config = msgq::static_config(&info, self.model, self.controls.supports_mig());
            if config.len() > word(request, 16) as usize {
                msgq::gmc_reply(request, NV_ERR_BUFFER_TOO_SMALL, &[])
            } else {
                static_info = Some(info);
                msgq::gmc_reply(request, NV_OK, &config)
            }
        } else {
            msgq::unsupported(request)
        };
        self.status_write_index = self.queues.publish_msgq(dma, next, &response, None)?;
        if let Some(info) = static_info {
            self.controls.set_mig_gpu_uuid(info.gid(self.model));
            self.static_info = info;
        }
        self.command_read_index = next as usize;
        Ok(())
    }

    fn publish_inband(&mut self, dma: &DmaMappings) -> io::Result<()> {
        let Some(endpoint) = &self.controls.fabric_endpoint else {
            return Ok(());
        };
        if self.pending_inband.is_none() {
            self.pending_inband = endpoint.take_inband_response();
        }
        let Some(packet) = self.pending_inband.as_ref() else {
            return Ok(());
        };

        // NVLINK_INBAND_RECEIVED_DATA_256, defined in rpc_global_enums.h.
        let module = endpoint.module();
        let mut payload = [0; 4 + 256];
        put_word(&mut payload, 0, packet.len() as u32);
        payload[4..4 + packet.len()].copy_from_slice(packet);
        self.publish_event(dma, 0x1013, &payload)?;
        self.pending_inband = None;
        log::debug!("GSP published an in-band response for GPU {}", module + 1);
        Ok(())
    }

    fn publish_nvlink_error(&mut self, dma: &DmaMappings) -> io::Result<()> {
        let Some(endpoint) = self
            .controls
            .fabric_endpoint
            .clone()
            .filter(GpuEndpoint::nvlink_error_pending)
        else {
            return Ok(());
        };
        let Some((client, callback)) = self
            .root_clients
            .values()
            .find_map(|root| Some((root.handle, root.active_nvlink_error_event()?)))
        else {
            return Ok(());
        };
        // POST_EVENT and rpc_post_event_v17_00 from NVIDIA's RPC headers.
        // RM resolves the notifier list from a registered event and delivers
        // the GPU notification to the matching callbacks on that list.
        let mut payload = [0; 32];
        put_word(&mut payload, 0, client);
        put_word(&mut payload, 4, callback);
        put_word(
            &mut payload,
            8,
            rm_alloc::NV2080_NOTIFIERS_NVLINK_UNCONTAINED_ERROR,
        );
        payload[28] = 1; // bNotifyList
        self.publish_event(dma, 0x1003, &payload)?;
        endpoint.clear_nvlink_error();
        Ok(())
    }

    fn publish_event(
        &mut self,
        dma: &DmaMappings,
        function: u32,
        payload: &[u8],
    ) -> io::Result<()> {
        let mut event = [0; PAGE];
        let length = RPC_HEADER_SIZE + payload.len();
        put_word(&mut event, RPC_OFFSET, RPC_HEADER_VERSION);
        put_word(&mut event, RPC_OFFSET + 4, RPC_SIGNATURE);
        put_word(&mut event, RPC_OFFSET + 8, length as u32);
        put_word(&mut event, RPC_OFFSET + 12, function);
        let payload_offset = RPC_OFFSET + RPC_HEADER_SIZE;
        event[payload_offset..payload_offset + payload.len()].copy_from_slice(payload);
        prepare_status_record(&mut event, length, self.status_sequence);
        self.status_write_index = self.queues.publish_status(
            dma,
            self.status_write_index,
            self.command_read_index,
            &event,
            None,
        )?;
        self.status_sequence = self.status_sequence.wrapping_add(1);
        Ok(())
    }

    fn publish_copy_fault_event(&mut self, dma: &DmaMappings) -> io::Result<()> {
        if self.queues.msgq.is_some() {
            self.status_write_index = self.queues.publish_msgq(
                dma,
                self.command_read_index as u32,
                &msgq::mmu_fault_queued(),
                None,
            )?;
            Ok(())
        } else {
            // NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED in the R580 RPC ABI.
            self.publish_event(dma, 0x1005, &[])
        }
    }

    fn bar2_entry(&self, params: &[u8], dma: &DmaMappings) -> Result<u64, u32> {
        if params.len() != UPDATE_BAR_PDE_SIZE {
            return Err(NV_ERR_INVALID_DATA);
        }
        if word(params, 0) != RPC_BAR_TYPE || double_word(params, 16) != DIRECTORY_SHIFT {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let entry = double_word(params, 8);
        self.bar2
            .validate_root(entry, dma)
            .map_err(|_| NV_ERR_INVALID_ADDRESS)?;
        Ok(entry)
    }
}

struct Rpc {
    data: Vec<u8>,
    length: usize,
}

impl Rpc {
    fn from_msgq(payload: &[u8], length: usize) -> io::Result<Self> {
        if length < RPC_HEADER_SIZE
            || word(payload, 4) != RPC_SIGNATURE
            || word(payload, 8) as usize != length
        {
            return Err(invalid("Invalid MSGQ 2.0 GSP RPC header"));
        }
        // Allocation RPCs carry their parameters after the declared RPC length
        // in the remaining bytes of the last queue element.
        let mut data = vec![0; RPC_OFFSET + payload.len()];
        data[RPC_OFFSET..].copy_from_slice(payload);
        Ok(Self { data, length })
    }

    fn pages(&self) -> usize {
        self.data.len() / PAGE
    }

    fn function(&self) -> u32 {
        word(&self.data, RPC_OFFSET + 12)
    }

    fn payload(&self) -> &[u8] {
        &self.data[RPC_OFFSET + RPC_HEADER_SIZE..RPC_OFFSET + self.length]
    }

    fn guest_system_info_reply(&self, status_sequence: u32) -> (Vec<u8>, u32) {
        let payload = self.payload();
        let (body, status) = if payload.len() != GUEST_SYSTEM_INFO_SIZE {
            (&[][..], NV_ERR_INVALID_DATA)
        } else {
            let version = (word(payload, 0), word(payload, 4));
            let status = if version == VGX_VERSION {
                NV_OK
            } else {
                NV_ERR_NOT_SUPPORTED
            };
            (payload, status)
        };
        (self.reply(body, status, status_sequence), status)
    }

    fn trace_crash_buffer_status(&self, dma: &DmaMappings, r620: bool) -> u32 {
        let payload = self.payload();
        let (size, buffers) = if r620 {
            (32, 2)
        } else {
            (TRACE_CRASH_BUFFER_REQUEST_SIZE, 1)
        };
        if payload.len() != size {
            return NV_ERR_INVALID_DATA;
        }
        for buffer in 0..buffers {
            let offset = buffer * 16;
            let address = double_word(payload, offset);
            let size = word(payload, offset + 8) as usize;
            if size == 0 {
                return NV_ERR_INVALID_DATA;
            }
            if !address.is_multiple_of(PAGE as u64) || dma.check_write(address, size).is_err() {
                return NV_ERR_INVALID_ADDRESS;
            }
        }

        // The driver clears its telemetry buffers before registration.
        NV_OK
    }

    fn reply(&self, body: &[u8], status: u32, status_sequence: u32) -> Vec<u8> {
        // Keep the driver's function and RPC sequence. The status ring uses
        // its own sequence, including the startup event.
        let payload = RPC_OFFSET + RPC_HEADER_SIZE;
        let length = RPC_HEADER_SIZE + body.len();
        let mut reply = vec![0; (RPC_OFFSET + length).next_multiple_of(PAGE)];
        reply[RPC_OFFSET..payload].copy_from_slice(&self.data[RPC_OFFSET..payload]);
        reply[payload..RPC_OFFSET + length].copy_from_slice(body);
        put_word(&mut reply, RPC_OFFSET + 8, length as u32);
        put_word(&mut reply, RPC_RESULT, status);
        put_word(&mut reply, RPC_RESULT_PRIVATE, status);
        prepare_status_record(&mut reply, length, status_sequence);
        reply
    }
}

fn prepare_status_record(record: &mut [u8], length: usize, sequence: u32) {
    let pages = record.len() / PAGE;
    put_word(record, 36, sequence);
    put_word(record, 40, pages as u32);
    let sum = checksum(&record[..(RPC_OFFSET + length).next_multiple_of(8)]);
    put_word(record, 32, sum);
}

fn checksum(data: &[u8]) -> u32 {
    // NVIDIA's queue checksum XORs all 32-bit words up to the next 8-byte boundary.
    data.chunks_exact(4)
        .fold(0, |sum, bytes| sum ^ word(bytes, 0))
}

fn read_rpc(
    dma: &DmaMappings,
    entries: &[u64],
    start: usize,
    available: usize,
    sequence: u32,
) -> io::Result<Rpc> {
    if available == 0 {
        return Err(invalid("Missing GSP command RPC"));
    }
    let mut first = [0; PAGE];
    dma.read_exact(entries[start], &mut first)?;
    let length = word(&first, RPC_OFFSET + 8) as usize;
    let pages = word(&first, 40) as usize;
    if word(&first, 36) != sequence
        || !(RPC_HEADER_SIZE..=MAX_RPC_PAGES * PAGE - RPC_OFFSET).contains(&length)
        || pages != (RPC_OFFSET + length).div_ceil(PAGE)
        || pages > available
        || word(&first, RPC_OFFSET) != RPC_HEADER_VERSION
        || word(&first, RPC_OFFSET + 4) != RPC_SIGNATURE
    {
        return Err(invalid("Invalid GSP command RPC header"));
    }

    let mut data = vec![0; pages * PAGE];
    data[..PAGE].copy_from_slice(&first);
    for (index, page) in data.chunks_exact_mut(PAGE).enumerate().skip(1) {
        dma.read_exact(entries[(start + index) % entries.len()], page)?;
    }
    if checksum(&data[..(RPC_OFFSET + length).next_multiple_of(8)]) != 0 {
        return Err(invalid("Invalid GSP command RPC checksum"));
    }
    Ok(Rpc { data, length })
}

#[cfg(test)]
mod tests {
    pub(super) mod info_queries;
    mod nvle_lids;
    mod nvlink_peers;
    mod queue;
    mod uvm_directory;

    pub(super) mod clock_controls;

    use std::fs::File;
    use std::os::unix::fs::FileExt;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use crate::gpu::bar2::allocate_framebuffer;

    use super::*;

    pub(super) mod access_counters;

    const BASE: u64 = 0x1_0020_0000;
    const PAGES: usize = 10;
    const LIBOS: usize = 0;
    const RMARGS: usize = PAGE;
    const TABLE: usize = 2 * PAGE;
    const COMMAND: usize = 3 * PAGE;
    const STATUS: usize = 7 * PAGE;
    const GUEST_BAR_OFFSETS: [u64; 3] = [0xc100_0000, 0x8_0000_0000, 0x8_1000_0000];

    pub(super) mod initialization;

    fn boot_test_gsp(
        args: &[u8; 88],
        dma: &DmaMappings,
        pci_identity: PciIdentity,
    ) -> io::Result<Gsp> {
        let framebuffer = allocate_framebuffer(Model::RTX_5090.framebuffer_bytes())?;
        Gsp::boot(
            args,
            dma,
            Model::RTX_5090,
            pci_identity,
            Bar2::new(framebuffer, Model::RTX_5090),
        )
    }

    fn rpc(function: u32, sequence: u32) -> [u8; PAGE] {
        let mut bytes = [0; PAGE];
        put_word(&mut bytes, 36, sequence);
        put_word(&mut bytes, 40, 1);
        put_word(&mut bytes, 48, RPC_HEADER_VERSION);
        put_word(&mut bytes, 52, RPC_SIGNATURE);
        put_word(&mut bytes, 56, 32);
        put_word(&mut bytes, 60, function);
        let checksum = sequence ^ 1 ^ RPC_HEADER_VERSION ^ RPC_SIGNATURE ^ 32 ^ function;
        put_word(&mut bytes, 32, checksum);
        bytes
    }

    fn boot_memory(status_access: DmaMapFlags) -> ([u8; 88], File, DmaMappings) {
        let file = File::from(memfd_create("gsp-boot-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len((PAGES * PAGE) as u64).unwrap();
        let mut args = [0; 88];
        args[36] = 1;
        args[40..44].copy_from_slice(&2u32.to_le_bytes());
        args[48..56].copy_from_slice(&(BASE + LIBOS as u64).to_le_bytes());
        let mut libos = [0; 32];
        libos[0..8].copy_from_slice(&0x524d_4152_4753u64.to_le_bytes());
        libos[8..16].copy_from_slice(&(BASE + RMARGS as u64).to_le_bytes());
        libos[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
        libos[24..26].copy_from_slice(&[1, 1]);
        file.write_all_at(&libos, LIBOS as u64).unwrap();

        let mut rm_args = [0; 44];
        rm_args[0..8].copy_from_slice(&(BASE + TABLE as u64).to_le_bytes());
        put_word(&mut rm_args, 8, 8);
        rm_args[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
        rm_args[24..32].copy_from_slice(&(5 * PAGE as u64).to_le_bytes());
        file.write_all_at(&rm_args, RMARGS as u64).unwrap();

        // Deliberately put the second RPC before the first RPC in physical memory.
        for (slot, page) in [2usize, 3, 5, 4, 6, 7, 8, 9].into_iter().enumerate() {
            let address = BASE + (page * PAGE) as u64;
            file.write_all_at(&address.to_le_bytes(), (TABLE + slot * 8) as u64)
                .unwrap();
        }
        let mut header = [0; 32];
        for (index, value) in [0, 16384, 4096, 3, 2, 1, 32, 4096].into_iter().enumerate() {
            put_word(&mut header, index * 4, value);
        }
        file.write_all_at(&header, COMMAND as u64).unwrap();
        let mut system = rpc(72, 0);
        put_word(&mut system, 32, 0);
        put_word(&mut system, 56, 32 + 936);
        for (bytes, offset) in system[80..104].chunks_exact_mut(8).zip(GUEST_BAR_OFFSETS) {
            bytes.copy_from_slice(&offset.to_le_bytes());
        }
        system[112..120].copy_from_slice(&0x0100u64.to_le_bytes());
        let sum = checksum(&system[..1016]);
        put_word(&mut system, 32, sum);
        file.write_all_at(&system, (5 * PAGE) as u64).unwrap();
        file.write_all_at(&rpc(73, 1), (4 * PAGE) as u64).unwrap();

        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ,
            0,
            BASE,
            STATUS as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        dma.map(
            status_access,
            STATUS as u64,
            BASE + STATUS as u64,
            (3 * PAGE) as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        (args, file, dma)
    }

    #[test]
    fn reads_r620_allocation_parameters_after_the_frame_length() {
        let (_, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut request = rpc(GSP_RM_ALLOC, 1);
        let length = RPC_HEADER_SIZE + 32;
        put_word(&mut request, RPC_OFFSET + 8, length as u32);
        let mut frame = msgq::frame(msgq::RM_RPC, &request[RPC_OFFSET..RPC_OFFSET + length]);
        let parameters = [0xde, 0xad, 0xbe, 0xef];
        let offset = msgq::FRAME_HEADER + length;
        frame[offset..offset + parameters.len()].copy_from_slice(&parameters);
        file.write_all_at(&frame, (5 * PAGE) as u64).unwrap();

        let entries = [BASE + (5 * PAGE) as u64];
        let packet = msgq::read(&dma, &entries, 0, 1).unwrap();
        let (request, pages) = msgq::rpc(&dma, &entries, 0, 1, packet).unwrap().unwrap();

        assert_eq!(pages, 1);
        assert_eq!(request.payload().len(), 32);
        let offset = RPC_OFFSET + length;
        assert_eq!(
            &request.data[offset..offset + parameters.len()],
            &parameters
        );
    }

    #[test]
    fn publishes_the_gsp_status_queue_with_a_valid_init_event() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        assert_eq!(gsp.read(0x1100f4), Some(0x400));
        assert_eq!(gsp.read(0x111388), Some(0x80));

        let mut header = [0; 36];
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        let words: Vec<_> = header.chunks_exact(4).map(|bytes| word(bytes, 0)).collect();
        assert_eq!(words, [0, 12288, 4096, 2, 1, 1, 32, 4096, 2]);

        let mut event = [0; 80];
        file.read_exact_at(&mut event, (STATUS + PAGE) as u64)
            .unwrap();
        assert_eq!(word(&event, 60), 0x1001);
        assert_eq!(word(&event, 56), 32);
        assert_eq!(word(&event, 36), 0);
        assert_eq!(word(&event, 40), 1);
        assert_eq!(checksum(&event), 0);
    }

    fn enqueue_guest_system_info(file: &File, major: u32) {
        let mut request = rpc(1, 2);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 824);
        put_word(&mut request, 64, u32::MAX);
        put_word(&mut request, 68, u32::MAX);
        put_word(&mut request, 72, 7);
        put_word(&mut request, 80, major);
        put_word(&mut request, 84, 0x13);
        let sum = checksum(&request[..872]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
        // The two boot commands occupy slots 0 and 1. Slot 2 wraps the writer to 0.
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();
    }

    #[test]
    fn answers_guest_system_info_after_the_driver_makes_room_for_the_reply() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        enqueue_guest_system_info(&file, 0x2b);

        let mut header = [0; 36];
        let mut reply = [0xff; 872];
        gsp.write(0x110c00, 0, &dma);
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        assert_eq!(word(&header, 16), 1);
        assert_eq!(word(&header, 32), 2);
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(reply, [0; 872]);

        // The driver's status read index advances after consuming INIT_DONE.
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.write(0x110c00, 0, &dma);
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        assert_eq!(word(&header, 16), 0);
        assert_eq!(word(&header, 32), 0);
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 36), 1);
        assert_eq!(word(&reply, 56), 824);
        assert_eq!(word(&reply, 60), 1);
        assert_eq!(word(&reply, 64), 0);
        assert_eq!(word(&reply, 68), 0);
        assert_eq!(word(&reply, 72), 7);
        assert_eq!((word(&reply, 80), word(&reply, 84)), (0x2b, 0x13));
        assert_eq!(checksum(&reply), 0);

        gsp.write(0x110c00, 0, &dma);
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        assert_eq!(word(&header, 16), 0);
    }

    #[test]
    fn guest_system_info_rejects_an_unsupported_version() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        enqueue_guest_system_info(&file, 0x2c);
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.write(0x110c00, 0, &dma);

        let mut reply = [0; 872];
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 64), 0x56);
        assert_eq!(word(&reply, 72), 7);
        assert_eq!(checksum(&reply), 0);
    }

    #[test]
    fn returns_the_gb202_static_info_through_the_status_queue() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();

        // Consume INIT_DONE, complete SET_GUEST_SYSTEM_INFO, then consume its reply.
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        enqueue_guest_system_info(&file, 0x2b);
        gsp.write(0x110c00, 0, &dma);
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();

        let mut request = rpc(65, 3);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 1824);
        put_word(&mut request, 72, 1);
        let sum = checksum(&request[..1872]);
        put_word(&mut request, 32, sum);
        // The command ring wrapped to its first slot, at physical page 5.
        file.write_all_at(&request, (5 * PAGE) as u64).unwrap();
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();
        gsp.write(0x110c00, 0, &dma);

        let mut reply = [0; 1872];
        file.read_exact_at(&mut reply, (STATUS + PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 36), 2);
        assert_eq!(word(&reply, 56), 1824);
        assert_eq!(word(&reply, 60), 65);
        assert_eq!(word(&reply, 64), 0);
        assert_eq!(word(&reply, 72), 1);
        assert_eq!(checksum(&reply), 0);

        let info = &reply[80..];
        assert_eq!(word(info, 344), 2);
        assert_eq!(double_word(info, 360), crate::gpu::bar2::DIRECTORY_BASE - 1);
        assert_eq!(info[381], 1);
        assert_eq!(double_word(info, 408), crate::gpu::bar2::DIRECTORY_BASE);
        assert_eq!(double_word(info, 416), 4 * 1024 * 1024 * 1024 - 1);
        assert_eq!(double_word(info, 424), crate::gpu::bar2::RESERVED_SIZE);
        assert_eq!(double_word(info, 1352), 4 * 1024 * 1024 * 1024);
        assert_eq!(double_word(info, 1672), crate::gpu::bar2::DIRECTORY_BASE);
        assert_eq!(&info[1388..1412], b"NVIDIA GeForce RTX 5090\0");
        assert_eq!(word(info, 32), 16);
        assert_ne!(&info[36..52], &[0; 16]);
        assert_eq!(info[1680], 0); // No VBIOS in the fixture.

        let mut header = [0; 36];
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        assert_eq!(word(&header, 16), 1);
        assert_eq!(word(&header, 32), 1);
    }

    #[test]
    fn reports_pci_bar_sizes_and_guest_offsets_in_rm_order() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();

        let mut request = rpc(76, 2);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 272);
        put_word(&mut request, 72, 2);
        put_word(&mut request, 80, INTERNAL_CLIENT);
        put_word(&mut request, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request, 88, 0x2080_1803);
        put_word(&mut request, 96, 200);
        request[120..320].fill(0xff);
        let sum = checksum(&request[..320]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();
        gsp.write(COMMAND_QUEUE_HEAD, 0, &dma);

        let mut reply = [0; 320];
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 56), 272);
        assert_eq!(word(&reply, 64), NV_OK);
        assert_eq!(word(&reply, 88), 0x2080_1803);
        assert_eq!(word(&reply, 92), NV_OK);
        assert_eq!(checksum(&reply), 0);
        let params = &reply[120..];
        assert_eq!(word(params, 0), 3);
        assert_eq!(word(params, 4), 0);
        let rows = params[8..80].chunks_exact(24);
        for (row, (mib, offset)) in rows.zip([16u32, 4096, 32].into_iter().zip(GUEST_BAR_OFFSETS)) {
            assert_eq!(word(row, 0), 0);
            assert_eq!(word(row, 4), mib);
            assert_eq!(double_word(row, 8), u64::from(mib) << 20);
            assert_eq!(double_word(row, 16), offset);
        }
        assert!(params[80..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn tracks_distinct_root_clients_only_after_publishing_their_replies() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        let client = 0xc123_0001;
        let mut request = rpc(103, 2);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 64);
        put_word(&mut request, 72, 2);
        put_word(&mut request, 80, client);
        put_word(&mut request, 100, 120);
        let sum = checksum(&request[..112]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();

        // INIT_DONE fills the available status slot until the driver consumes it.
        assert_eq!(
            gsp.service_commands(&dma).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        assert!(gsp.root_clients.is_empty());
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.service_commands(&dma).unwrap();
        assert!(gsp.root_clients.contains_key(&client));

        let mut reply = [0; 232];
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 56), 184);
        assert_eq!(word(&reply, 60), 103);
        assert_eq!(word(&reply, 64), 0);
        assert_eq!(word(&reply, 72), 2);
        assert_eq!(word(&reply, 96), 0);
        assert_eq!(word(&reply, 100), 120);
        assert_eq!(word(&reply, 112), client);
        assert!(reply[116..].iter().all(|&byte| byte == 0));
        assert_eq!(checksum(&reply), 0);

        let second_client = client + 1;
        put_word(&mut request, 32, 0);
        put_word(&mut request, 36, 3);
        put_word(&mut request, 72, 3);
        put_word(&mut request, 80, second_client);
        let sum = checksum(&request[..112]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (5 * PAGE) as u64).unwrap();
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.service_commands(&dma).unwrap();
        assert_eq!(gsp.root_clients.len(), 2);
        assert!(gsp.root_clients.contains_key(&client));
        assert!(gsp.root_clients.contains_key(&second_client));
    }

    #[test]
    fn commits_the_bar2_directory_when_its_reply_has_queue_space() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
        let entry = 0x1002u64;
        let mut request = rpc(70, 2);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 56);
        put_word(&mut request, 72, 2);
        put_word(&mut request, 80, 1);
        request[88..96].copy_from_slice(&entry.to_le_bytes());
        request[96..104].copy_from_slice(&56u64.to_le_bytes());
        let sum = checksum(&request[..104]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();

        assert_eq!(
            gsp.service_commands(&dma).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        assert_eq!(gsp.bar2.root().unwrap(), 0);
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.service_commands(&dma).unwrap();
        assert_eq!(gsp.bar2.root().unwrap(), entry);
        let mut reply = [0; 80];
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 60), 70);
        assert_eq!(word(&reply, 64), NV_OK);
        assert_eq!(checksum(&reply), 0);

        let mut unload = rpc(47, 3);
        put_word(&mut unload, 32, 0);
        put_word(&mut unload, 56, 40);
        put_word(&mut unload, 72, 3);
        let sum = checksum(&unload[..88]);
        put_word(&mut unload, 32, sum);
        file.write_all_at(&unload, (5 * PAGE) as u64).unwrap();
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();

        assert_eq!(
            gsp.service_commands(&dma).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        assert!(gsp.is_running());
        assert_eq!(gsp.bar2.root().unwrap(), entry);
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        gsp.service_commands(&dma).unwrap();
        assert!(!gsp.is_running());
        assert_eq!(gsp.bar2.root().unwrap(), 0);
        assert_eq!(gsp.read(FALCON_MAILBOX0), Some(PROCESSOR_SUSPENDED));
        assert_eq!(gsp.read(RISCV_CPUCTL), Some(CPUCTL_HALTED));
    }

    #[test]
    fn acknowledges_only_writable_trace_crash_buffers() {
        let buffer = BASE + (PAGES * PAGE) as u64;
        let cases = [
            (buffer, PAGE as u32, 16, DmaMapFlags::WRITE, 0),
            (buffer, PAGE as u32, 16, DmaMapFlags::READ, 0x1e),
            (buffer, PAGE as u32 + 1, 16, DmaMapFlags::WRITE, 0x1e),
            (buffer + 1, 128, 16, DmaMapFlags::WRITE, 0x1e),
            (buffer, 0, 16, DmaMapFlags::WRITE, 0x25),
            (buffer, PAGE as u32, 12, DmaMapFlags::WRITE, 0x25),
        ];
        for (address, size, payload_size, access, status) in cases {
            let (args, file, mut dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
            let buffer_offset = (PAGES * PAGE) as u64;
            file.set_len(buffer_offset + PAGE as u64).unwrap();
            dma.map(
                access,
                buffer_offset,
                buffer,
                PAGE as u64,
                Some(file.try_clone().unwrap()),
            )
            .unwrap();
            let mut gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
            file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
                .unwrap();

            let mut request = rpc(228, 2);
            put_word(&mut request, 32, 0);
            put_word(&mut request, 56, 32 + payload_size);
            request[80..88].copy_from_slice(&address.to_le_bytes());
            put_word(&mut request, 88, size);
            let sum = checksum(&request[..96]);
            put_word(&mut request, 32, sum);
            file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
            file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
                .unwrap();
            gsp.write(0x110c00, 0, &dma);

            let mut reply = [0; 80];
            file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
                .unwrap();
            assert_eq!(word(&reply, 56), 32);
            assert_eq!(word(&reply, 60), 228);
            assert_eq!(
                word(&reply, 64),
                status,
                "case {address:#x}, {size}, {payload_size}, {access:?}"
            );
            assert_eq!(checksum(&reply), 0);
        }
    }

    #[test]
    fn returns_chip_info_for_the_internal_subdevice() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let pci_identity = PciIdentity {
            device: 0x1234,
            ..PciIdentity::GB202
        };
        let mut gsp = boot_test_gsp(&args, &dma, pci_identity).unwrap();
        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();

        let mut request = rpc(76, 2);
        put_word(&mut request, 32, 0);
        put_word(&mut request, 56, 160);
        put_word(&mut request, 72, 5);
        put_word(&mut request, 80, 0xc1e0_0000);
        put_word(&mut request, 84, 0xabcd_2080);
        put_word(&mut request, 88, 0x2080_0a36);
        put_word(&mut request, 96, 88);
        let sum = checksum(&request[..208]);
        put_word(&mut request, 32, sum);
        file.write_all_at(&request, (6 * PAGE) as u64).unwrap();
        file.write_all_at(&0u32.to_le_bytes(), (COMMAND + 16) as u64)
            .unwrap();
        gsp.write(0x110c00, 0, &dma);

        let mut reply = [0; 208];
        file.read_exact_at(&mut reply, (STATUS + 2 * PAGE) as u64)
            .unwrap();
        assert_eq!(word(&reply, 56), 160);
        assert_eq!(word(&reply, 60), 76);
        assert_eq!(word(&reply, 64), 0);
        assert_eq!(word(&reply, 72), 5);
        assert_eq!(word(&reply, 88), 0x2080_0a36);
        assert_eq!(word(&reply, 92), 0);
        assert_eq!(word(&reply, 96), 88);
        assert_eq!(word(&reply, 132), 0x1234_10de);
        assert_eq!(word(&reply, 136), 0x1234_10de);
        assert_eq!(word(&reply, 140), 0);
        assert_eq!(&reply[144..160], &[0xff; 16]);
        assert_eq!(word(&reply, 160), 0x00bb_0000);
        assert_eq!(&reply[164..], &[0xff; 44]);
        assert_eq!(checksum(&reply), 0);
    }

    #[test]
    fn publishes_the_register_access_map_across_the_status_ring_boundary() {
        let (args, file, mut dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        let offset = (PAGES * PAGE) as u64;
        file.set_len(offset + (2 * PAGE) as u64).unwrap();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            offset,
            BASE + offset,
            (2 * PAGE) as u64,
            Some(file.try_clone().unwrap()),
        )
        .unwrap();
        let mut queues = Queues::read(&args, &dma).unwrap();
        queues
            .pages
            .extend([BASE + offset, BASE + offset + PAGE as u64]);

        let mut request = Rpc {
            data: vec![0; 3 * PAGE],
            length: 8276,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 10);
        put_word(&mut request.data, 80, INTERNAL_CLIENT);
        put_word(&mut request.data, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request.data, 88, 0x2080_0a41);
        put_word(&mut request.data, 96, 8204);
        let (reply, status) = rm_control::reply(
            &request,
            PciIdentity::GB202,
            GUEST_BAR_OFFSETS,
            &dma,
            &mut None,
            &mut rm_control::State::new(Model::RTX_5090),
            7,
        )
        .unwrap();
        assert_eq!(status, 0);

        file.write_all_at(&1u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        assert!(
            matches!(queues.publish_status(&dma, 3, 1, &reply, None), Err(err) if err.kind() == ErrorKind::WouldBlock)
        );
        let mut flags = [0xff; 44];
        file.read_exact_at(&mut flags, offset + PAGE as u64)
            .unwrap();
        assert_eq!(flags, [0; 44]);

        file.write_all_at(&3u32.to_le_bytes(), (COMMAND + 32) as u64)
            .unwrap();
        assert_eq!(queues.publish_status(&dma, 3, 1, &reply, None).unwrap(), 2);
        let mut header = [0; 36];
        file.read_exact_at(&mut header, STATUS as u64).unwrap();
        assert_eq!(word(&header, 16), 2);
        assert_eq!(word(&header, 32), 1);
        let mut wire = vec![0; 3 * PAGE];
        for (page, physical_page) in wire.chunks_exact_mut(PAGE).zip([11, 8, 9]) {
            file.read_exact_at(page, (physical_page * PAGE) as u64)
                .unwrap();
        }
        assert_eq!(word(&wire, 36), 7);
        assert_eq!(word(&wire, 40), 3);
        assert_eq!(word(&wire, 72), 10);
        assert_eq!(checksum(&wire[..8328]), 0);
        let params = RPC_OFFSET + RPC_HEADER_SIZE + rm_control::HEADER_SIZE;
        let end = RPC_OFFSET + word(&wire, RPC_OFFSET + 8) as usize;
        assert_eq!(word(&wire, RPC_OFFSET + RPC_HEADER_SIZE + 16), 8204);
        initialization::verify_register_map(&wire[params..end], 8204);
    }

    #[test]
    fn rejects_a_read_only_status_queue_without_publishing_state() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ);
        assert!(
            matches!(boot_test_gsp(&args, &dma, PciIdentity::GB202), Err(e) if e.kind() == ErrorKind::PermissionDenied)
        );
        let mut status = [0xff; 2 * PAGE];
        file.read_exact_at(&mut status, STATUS as u64).unwrap();
        assert_eq!(status, [0; 2 * PAGE]);
    }

    #[test]
    fn rejects_a_damaged_boot_rpc_without_publishing_state() {
        let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
        file.write_all_at(&1u32.to_le_bytes(), (5 * PAGE + 32) as u64)
            .unwrap();
        assert!(
            matches!(boot_test_gsp(&args, &dma, PciIdentity::GB202), Err(e) if e.kind() == ErrorKind::InvalidData)
        );
        let mut status = [0xff; 2 * PAGE];
        file.read_exact_at(&mut status, STATUS as u64).unwrap();
        assert_eq!(status, [0; 2 * PAGE]);
    }
}
