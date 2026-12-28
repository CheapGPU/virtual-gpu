/* SPDX-License-Identifier: MIT */

use std::collections::{HashMap, HashSet};

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;

use super::copy_channel::{self, GpfifoChannel};
use super::global_va::GlobalDirectory;
use super::rm_control;
use super::{
    double_word, put_word, word, Rpc, GMMU_V3_VA_SIZE, INTERNAL_CLIENT, INTERNAL_DEVICE,
    INTERNAL_SUBDEVICE, NV_ERR_INSUFFICIENT_RESOURCES, NV_ERR_INVALID_ADDRESS,
    NV_ERR_INVALID_ARGUMENT, NV_ERR_INVALID_CLIENT, NV_ERR_INVALID_DATA,
    NV_ERR_INVALID_OBJECT_HANDLE, NV_ERR_INVALID_STATE, NV_OK, PAGE, RPC_SEQUENCE,
};

// NVIDIA 580.196.07's rpc_gsp_rm_alloc_v03_00 and the RM class headers.
const HEADER_SIZE: usize = 32;
const CLIENT: usize = 0;
const PARENT: usize = 4;
const OBJECT: usize = 8;
const CLASS: usize = 12;
const STATUS: usize = 16;
const PARAMS_SIZE: usize = 20;
const FLAGS: usize = 24;
// rpc_free_v03_00 uses an NVOS00_PARAMETERS body.
const FREE_PARAMS_SIZE: usize = 16;
const FREE_STATUS: usize = 12;
const NV01_ROOT: u32 = 0;
const NV01_MEMORY_VIRTUAL: u32 = 0x70;
const VIRTUAL_MEMORY_PARAMS_SIZE: usize = 24;
const NV04_DISPLAY_COMMON: u32 = 0x73;
const NV01_EVENT_OS_EVENT: u32 = 0x79;
const NV_EVENT_BUFFER: u32 = 0x90cd;
const EVENT_BUFFER_PARAMS_SIZE: usize = 72;
const NV01_EVENT_KERNEL_CALLBACK_EX: u32 = 0x7e;
const NV01_DEVICE_0: u32 = 0x80;
const NV20_SUBDEVICE_0: u32 = 0x2080;
const GF100_SUBDEVICE_MASTER: u32 = 0x90e6;
const NV2081_BINAPI: u32 = 0x2081;
const NV40_I2C: u32 = 0x402c;
const GT200_DEBUGGER: u32 = 0x83de;
const DEBUGGER_PARAMS_SIZE: usize = 12;
// NV83DE_CTRL_DEBUG_SET_EXCEPTION_MASK_ALL in ctrl83dedebug.h.
const DEBUG_EXCEPTION_MASK_ALL: u32 = 0xffff;
const FERMI_CONTEXT_SHARE_A: u32 = 0x9067;
const CONTEXT_SHARE_PARAMS_SIZE: usize = 12;
pub(super) const SUBCONTEXT_COUNT: usize = 2;
const KEPLER_CHANNEL_GROUP_A: u32 = 0xa06c;
const UVM_CHANNEL_RETAINER: u32 = 0xc574;
const UVM_CHANNEL_RETAINER_PARAMS_SIZE: usize = 8;
// R620 uses HOPPER_MMU_VIDMEM_ACCESS_BIT_BUFFER with the nvos.h output record.
const VIDMEM_ACCESS_BIT_BUFFER: u32 = 0xc863;
const VIDMEM_ACCESS_BIT_PARAMS_SIZE: usize = 528;
const CHANNEL_GROUP_PARAMS_SIZE: usize = 20;
// The kernel uses the default Volta runlist setting (timeout 128, scale 3).
const DEFAULT_GROUP_TIMESLICE_US: u64 = 128 << 3;
const FAULT_BUFFER_SLOTS: usize = 2;
const FAULT_BUFFER_DESCRIPTOR_SIZE: usize = 32;
pub(super) const FAULT_BUFFER_PARAMS_SIZE: usize = 88;
const MEMORY_DESCRIPTOR_SYSTEM: u32 = 1;
const MEMORY_DESCRIPTOR_FRAMEBUFFER: u32 = 2;
const GRAPHICS_ENGINE_TYPE: u32 = 1;
pub(super) const PROMOTE_CONTEXT_PARAMS_SIZE: usize = 48 + 16 * 32;
const CONTEXT_ENTRY_SIZE: usize = 32;
const CONTEXT_BUFFER_MAIN: u16 = 0;
const CONTEXT_BUFFER_PM: u16 = 1;
const CONTEXT_BUFFER_PATCH: u16 = 2;
const CONTEXT_FB_UNCACHED: u32 = 4;
pub(super) const GRAPHICS_RUNLIST_ID: u32 = 0;
const FERMI_VASPACE_A: u32 = 0x90f1;
const ROOT_PARAMS_SIZE: usize = 120;
const DEVICE_PARAMS_SIZE: usize = 56;
const SUBDEVICE_PARAMS_SIZE: usize = 4;
const DEVICE_SHARE_CLIENT: usize = 4;
const EVENT_PARAMS_SIZE: usize = 24;
const VASPACE_PARAMS_SIZE: usize = 56;
// nvos.h defines ownership and faulting together for a CUDA UVM address space.
const VASPACE_SHARED_MANAGEMENT: u32 = 1 << 2;
const VASPACE_EXTERNALLY_OWNED: u32 = 1 << 3;
const VASPACE_ENABLE_PAGE_FAULTING: u32 = 1 << 6;
const VASPACE_UVM: u32 = VASPACE_EXTERNALLY_OWNED | VASPACE_ENABLE_PAGE_FAULTING;
const VASPACE_ALLOW_ZERO_ADDRESS: u32 = 1 << 8;
const VASPACE_SKIP_SCRUB_MEMPOOL: u32 = 1 << 10;
const VASPACE_OPTIMIZE_PAGE_TABLE_MEMPOOL: u32 = 1 << 11;
const VASPACE_MIG_SCRUBBER: u32 =
    VASPACE_ALLOW_ZERO_ADDRESS | VASPACE_SKIP_SCRUB_MEMPOOL | VASPACE_OPTIMIZE_PAGE_TABLE_MEMPOOL;
const VASPACE_HEAP_MANAGED_PAGE_TABLES: u32 = 1 << 13;
const VASPACE_INDEX_GPU_NEW: u32 = 0;
const VASPACE_INDEX_GPU_DEVICE: u32 = 3;
const EVENT_CLASS: usize = 8;
const EVENT_NOTIFY_INDEX: usize = 12;
const NV01_EVENT_CLIENT_RM: u32 = 0x0400_0000;
pub(super) const NV2080_NOTIFIERS_NVLINK_UNCONTAINED_ERROR: u32 = 190;
const NV2080_NOTIFIERS_POWER_RESUME: u32 = 194;
const NV2080_NOTIFIERS_FIFO_EVENT: u32 = 35;
const NV2080_NOTIFIERS_GRAPHICS: u32 = 12;
const NV2080_NOTIFIERS_CE4: u32 = 27;
const NV01_EVENT_SUBDEVICE_SPECIFIC: u32 = 0x2000_0000;
const NV01_EVENT_WITHOUT_EVENT_DATA: u32 = 0x1000_0000;
const NV01_EVENT_NONSTALL_INTR: u32 = 0x0800_0000;
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_INVALID_LIMIT: u32 = 0x2e;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const NV_ERR_INVALID_OBJECT_PARENT: u32 = 0x36;
const NV_ERR_INVALID_OFFSET: u32 = 0x37;
const NV_ERR_INVALID_CLASS: u32 = 0x22;
const VOLTA_CHANNEL_GPFIFO_A: u32 = 0xc36f;
const GR_ALLOCATION_PARAMS_SIZE: usize = 16;
const COMPUTE_EVENT_COUNT: usize = 4;
const GPU_INSTANCE_REF: u32 = 0xc637;
const COMPUTE_INSTANCE_REF: u32 = 0xc638;
const INSTANCE_REF_PARAMS_SIZE: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RootClient {
    pub(super) handle: u32,
    device: Option<Device>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Device {
    handle: u32,
    subdevice: Option<Subdevice>,
    vaspace: Option<u32>,
    private_vaspaces: HashMap<u32, PrivateVaspace>,
    channel_groups: HashMap<u32, ChannelGroup>,
    server_directory: Option<GlobalDirectory>,
    copy_channel: Option<GpfifoChannel>,
    initialization_channel: Option<DeviceChannel>,
    virtual_memory: Option<VirtualMemory>,
    registered_memory: HashSet<u32>,
    uvm_references: HashMap<u32, UvmReference>,
    mig_references: HashMap<u32, MigReference>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrivateVaspace {
    generation: u32,
    base: u64,
    size: u64,
    directory: Option<GlobalDirectory>,
    external_directory: Option<VirtualDirectory>,
    uvm: bool,
    mig_scrubber: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ChannelGroup {
    generation: u32,
    address_space: u32,
    engine: u32,
    timeslice_us: u64,
    compute_preemption: ComputePreemption,
    fault_buffers: [Option<FaultMethodBuffer>; FAULT_BUFFER_SLOTS],
    subcontexts: [Option<ContextShare>; SUBCONTEXT_COUNT],
    channels: HashMap<u32, DeviceChannel>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MigReference {
    Gpu([u8; 16]),
    Compute { parent: u32, uuid: [u8; 16] },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UvmReference {
    Group {
        client: u32,
        group: u32,
        generation: u32,
    },
    Channel {
        parent: u32,
        client: u32,
        channel: u32,
        generation: u64,
    },
    Child {
        parent: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DeviceChannel {
    fifo: GpfifoChannel,
    address_space: u32,
    subcontext: Option<u32>,
    context: Option<ContextBuffers>,
    compute_preemption: ComputePreemption,
    debugger: Option<DebuggerSession>,
    compute_events: [Option<RegisteredEvent>; COMPUTE_EVENT_COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ComputePreemption {
    WaitForIdle,
    Instruction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DebuggerSession {
    handle: u32,
    exception_mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContextBuffer {
    physical_address: u64,
    virtual_address: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContextBuffers {
    main: ContextBuffer,
    patch: ContextBuffer,
    pm: Option<ContextBuffer>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContextShare {
    handle: u32,
    address_space: u32,
    context: Option<ContextBuffers>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultMethodBuffer {
    System(u64),
    Framebuffer(u64),
}

impl DeviceChannel {
    fn owns(&self, handle: u32) -> bool {
        self.fifo.handle == handle
            || self.fifo.object == Some(handle)
            || self.fifo.paired_copy == Some(handle)
            || self.fifo.uvm_object == Some(handle)
            || self
                .debugger
                .is_some_and(|session| session.handle == handle)
            || self
                .compute_events
                .iter()
                .flatten()
                .any(|event| event.handle == handle)
    }

    fn remove_child(&mut self, handle: u32) -> bool {
        if self.fifo.object == Some(handle) {
            self.fifo.object = None;
            self.fifo.enabled = false;
            self.debugger = None;
            self.compute_events.fill(None);
        } else if self.fifo.paired_copy == Some(handle) {
            self.fifo.paired_copy = None;
        } else if self.fifo.uvm_object == Some(handle) {
            self.fifo.uvm_object = None;
        } else if self
            .debugger
            .is_some_and(|session| session.handle == handle)
        {
            self.debugger = None;
        } else if let Some(slot) = self
            .compute_events
            .iter_mut()
            .find(|slot| slot.is_some_and(|event| event.handle == handle))
        {
            *slot = None;
        } else {
            return false;
        }
        true
    }
}

fn graphics_channel_mut<'a>(
    initialization_channel: &'a mut Option<DeviceChannel>,
    channel_groups: &'a mut HashMap<u32, ChannelGroup>,
    handle: u32,
) -> Option<&'a mut DeviceChannel> {
    initialization_channel
        .as_mut()
        .filter(|channel| channel.fifo.handle == handle)
        .or_else(|| {
            channel_groups
                .values_mut()
                .find_map(|group| group.channels.get_mut(&handle))
        })
}

impl Device {
    fn device_channels_mut(&mut self) -> impl Iterator<Item = &mut DeviceChannel> {
        self.initialization_channel.iter_mut().chain(
            self.channel_groups
                .values_mut()
                .flat_map(|group| group.channels.values_mut()),
        )
    }

    fn device_channels(&self) -> impl Iterator<Item = &DeviceChannel> {
        self.initialization_channel.iter().chain(
            self.channel_groups
                .values()
                .flat_map(|group| group.channels.values()),
        )
    }

    fn graphics_context_mut(&mut self, channel_handle: u32) -> Option<&mut Option<ContextBuffers>> {
        if let Some(channel) = self
            .initialization_channel
            .as_mut()
            .filter(|channel| channel.fifo.handle == channel_handle)
        {
            return Some(&mut channel.context);
        }
        // CPU-RM promotes one context for all channels using the subcontext.
        let group = self
            .channel_groups
            .values_mut()
            .find(|group| group.channels.contains_key(&channel_handle))?;
        let subcontext = group.channels[&channel_handle].subcontext?;
        group
            .subcontexts
            .iter_mut()
            .flatten()
            .find(|entry| entry.handle == subcontext)
            .map(|entry| &mut entry.context)
    }

    fn owns_context_resource(&self, handle: u32) -> bool {
        self.owns_vaspace(handle)
            || self.uvm_references.contains_key(&handle)
            || self.mig_references.contains_key(&handle)
            || self
                .initialization_channel
                .as_ref()
                .is_some_and(|channel| channel.owns(handle))
            || self.channel_groups.contains_key(&handle)
            || self.channel_groups.values().any(|group| {
                group.channels.values().any(|channel| channel.owns(handle))
                    || group
                        .subcontexts
                        .iter()
                        .flatten()
                        .any(|context| context.handle == handle)
            })
    }

    fn owns_vaspace(&self, handle: u32) -> bool {
        self.vaspace == Some(handle) || self.private_vaspaces.contains_key(&handle)
    }

    fn has_virtual_memory(&self, handle: u32) -> bool {
        self.virtual_memory
            .is_some_and(|memory| memory.handle == handle)
    }

    fn owns(&self, handle: u32) -> bool {
        self.handle == handle
            || self.has_virtual_memory(handle)
            || self.owns_context_resource(handle)
            || self.registered_memory.contains(&handle)
            || self
                .subdevice
                .is_some_and(|subdevice| subdevice.owns(handle))
            || self
                .copy_channel
                .as_ref()
                .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VirtualMemory {
    handle: u32,
    start: u64,
    limit: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Subdevice {
    handle: u32,
    callback_event: Option<RegisteredEvent>,
    nvlink_error_event: Option<RegisteredEvent>,
    graphics_event: Option<RegisteredEvent>,
    copy_event: Option<RegisteredEvent>,
    binary_api: Option<u32>,
    access_bit_buffer: Option<u32>,
    master: Option<u32>,
}

impl Subdevice {
    fn owns(self, handle: u32) -> bool {
        self.handle == handle
            || self.binary_api == Some(handle)
            || self.access_bit_buffer == Some(handle)
            || self.master == Some(handle)
            || [
                self.callback_event,
                self.graphics_event,
                self.copy_event,
                self.nvlink_error_event,
            ]
            .into_iter()
            .flatten()
            .any(|event| event.handle == handle)
    }

    fn event_slot(&mut self, notifier: u32) -> &mut Option<RegisteredEvent> {
        match notifier {
            NV2080_NOTIFIERS_GRAPHICS => &mut self.graphics_event,
            NV2080_NOTIFIERS_CE4 => &mut self.copy_event,
            NV2080_NOTIFIERS_NVLINK_UNCONTAINED_ERROR => &mut self.nvlink_error_event,
            _ => &mut self.callback_event,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegisteredEvent {
    handle: u32,
    notification: NotificationAction,
    notifier: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NotificationAction {
    Disabled,
    Single,
    Repeat,
}

impl RootClient {
    pub(super) fn active_nvlink_error_event(&self) -> Option<u32> {
        self.device
            .as_ref()?
            .subdevice?
            .nvlink_error_event
            .filter(|event| event.notification != NotificationAction::Disabled)
            .map(|event| event.handle)
    }

    pub(super) fn has_subdevice_master(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .and_then(|device| device.subdevice)
            .is_some_and(|subdevice| subdevice.master == Some(handle))
    }

    pub(super) fn has_device(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .is_some_and(|device| device.handle == handle)
    }

    pub(super) fn has_binary_api(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .and_then(|device| device.subdevice)
            .is_some_and(|subdevice| subdevice.binary_api == Some(handle))
    }

    pub(super) fn has_subdevice(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .and_then(|device| device.subdevice)
            .is_some_and(|subdevice| subdevice.handle == handle)
    }

    pub(super) fn has_mig_partition(&self, handle: u32, uuid: Option<[u8; 16]>) -> bool {
        uuid.is_some_and(|uuid| {
            self.device.as_ref().is_some_and(|device| {
                device.mig_references.get(&handle) == Some(&MigReference::Gpu(uuid))
            })
        })
    }

    pub(super) fn has_mig_subscription(&self, uuid: Option<[u8; 16]>) -> bool {
        uuid.is_some_and(|uuid| {
            self.device.as_ref().is_some_and(|device| {
                device
                    .mig_references
                    .values()
                    .any(|r| *r == MigReference::Gpu(uuid))
            })
        })
    }

    pub(super) fn has_access_bit_buffer(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .and_then(|device| device.subdevice)
            .is_some_and(|subdevice| subdevice.access_bit_buffer == Some(handle))
    }

    fn remove_child(&mut self, handle: u32) -> Result<(), u32> {
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if device.handle == handle {
            self.device = None;
            return Ok(());
        }
        if device.has_virtual_memory(handle) {
            device.virtual_memory = None;
            return Ok(());
        }
        if device.mig_references.remove(&handle).is_some() {
            device.mig_references.retain(|_, reference| {
                !matches!(reference, MigReference::Compute { parent, .. } if *parent == handle)
            });
            return Ok(());
        }
        if device.uvm_references.remove(&handle).is_some() {
            device
                .uvm_references
                .retain(|_, reference| match reference {
                    UvmReference::Child { parent } | UvmReference::Channel { parent, .. } => {
                        *parent != handle
                    }
                    UvmReference::Group { .. } => true,
                });
            return Ok(());
        }
        if device.registered_memory.remove(&handle) {
            return Ok(());
        }
        if device.vaspace == Some(handle) {
            device.vaspace = None;
            return Ok(());
        }
        if device.channel_groups.remove(&handle).is_some() {
            return Ok(());
        }
        if device
            .channel_groups
            .values_mut()
            .any(|group| group.channels.remove(&handle).is_some())
        {
            return Ok(());
        }
        if device
            .device_channels_mut()
            .any(|channel| channel.remove_child(handle))
        {
            return Ok(());
        }
        if device.channel_groups.values().any(|group| {
            group
                .channels
                .values()
                .any(|channel| channel.subcontext == Some(handle))
        }) {
            return Err(NV_ERR_IN_USE);
        }
        if let Some(slot) = device
            .channel_groups
            .values_mut()
            .flat_map(|group| group.subcontexts.iter_mut())
            .find(|slot| slot.is_some_and(|context| context.handle == handle))
        {
            *slot = None;
            return Ok(());
        }
        if device
            .initialization_channel
            .as_ref()
            .is_some_and(|channel| channel.fifo.handle == handle)
        {
            device.initialization_channel = None;
            return Ok(());
        }
        if device.private_vaspaces.contains_key(&handle) {
            if device
                .copy_channel
                .as_ref()
                .is_some_and(|channel| channel.scrub_vaspace == Some(handle))
                || device
                    .initialization_channel
                    .as_ref()
                    .is_some_and(|channel| channel.address_space == handle)
                || device.channel_groups.values().any(|group| {
                    group.address_space == handle
                        || group
                            .subcontexts
                            .iter()
                            .flatten()
                            .any(|context| context.address_space == handle)
                })
            {
                return Err(NV_ERR_IN_USE);
            }
            device.private_vaspaces.remove(&handle);
            return Ok(());
        }
        if let Some(channel) = device.copy_channel.as_mut() {
            if channel.handle == handle {
                device.copy_channel = None;
                return Ok(());
            }
            if channel.object == Some(handle) {
                channel.object = None;
                channel.enabled = false;
                return Ok(());
            }
        }
        let subdevice = device
            .subdevice
            .as_mut()
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if subdevice.handle == handle {
            device.subdevice = None;
            device.mig_references.clear();
            return Ok(());
        }
        for slot in [
            &mut subdevice.binary_api,
            &mut subdevice.access_bit_buffer,
            &mut subdevice.master,
        ] {
            if *slot == Some(handle) {
                *slot = None;
                return Ok(());
            }
        }
        for slot in [
            &mut subdevice.callback_event,
            &mut subdevice.graphics_event,
            &mut subdevice.copy_event,
            &mut subdevice.nvlink_error_event,
        ] {
            if slot.is_some_and(|event| event.handle == handle) {
                *slot = None;
                return Ok(());
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    pub(super) fn fifo_channels(&self) -> impl Iterator<Item = &GpfifoChannel> {
        self.device.iter().flat_map(|device| {
            device
                .copy_channel
                .iter()
                .chain(device.device_channels().map(|channel| &channel.fifo))
        })
    }

    pub(super) fn channel_for_token(
        &mut self,
        token: u32,
    ) -> Option<(&mut GpfifoChannel, VirtualDirectory, Option<u32>)> {
        let device = self.device.as_mut()?;
        if let Some(channel) = device
            .copy_channel
            .as_mut()
            .filter(|channel| channel.token() == token)
        {
            let directory = if let Some(handle) = channel.scrub_vaspace {
                let space = device.private_vaspaces.get(&handle)?;
                space.directory?.root()?
            } else {
                device.server_directory?.root()?
            };
            return Some((channel, directory, None));
        }
        let (channel, group_generation) = device.channel_groups.values_mut().find_map(|group| {
            let channel = group
                .channels
                .values_mut()
                .find(|channel| channel.fifo.object.is_some() && channel.fifo.token() == token)?;
            Some((channel, group.generation))
        })?;
        let space = device.private_vaspaces.get(&channel.address_space)?;
        let directory = space
            .external_directory
            .or_else(|| space.directory?.root())?;
        Some((&mut channel.fifo, directory, Some(group_generation)))
    }

    pub(super) fn compute_directory_for_vaspace(&self, handle: u32) -> Option<VirtualDirectory> {
        let space = self.device.as_ref()?.private_vaspaces.get(&handle)?;
        space.external_directory.or_else(|| space.directory?.root())
    }

    pub(super) fn compute_directory_is_present(&self, directory: VirtualDirectory) -> bool {
        self.device.as_ref().is_some_and(|device| {
            device.private_vaspaces.values().any(|space| {
                space
                    .external_directory
                    .or_else(|| space.directory.and_then(|d| d.root()))
                    == Some(directory)
            }) || (device.copy_channel.is_some()
                && device.server_directory.and_then(|d| d.root()) == Some(directory))
        })
    }

    pub(super) fn device_is_present(&self) -> bool {
        self.device.is_some()
    }

    pub(super) fn channel_mut(&mut self, handle: u32) -> Result<&mut GpfifoChannel, u32> {
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if let Some(channel) = device
            .copy_channel
            .as_mut()
            .filter(|channel| channel.handle == handle)
        {
            return Ok(channel);
        }
        graphics_channel_mut(
            &mut device.initialization_channel,
            &mut device.channel_groups,
            handle,
        )
        .map(|channel| &mut channel.fifo)
        .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    pub(super) fn set_vaspace_directory(
        &mut self,
        handle: u32,
        directory: GlobalDirectory,
    ) -> Result<(), u32> {
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if device.vaspace == Some(handle) {
            // CPU-RM releases its alias after the device VA handoff.
            device.server_directory = Some(directory);
            return Ok(());
        }
        let generation = device
            .private_vaspaces
            .get(&handle)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?
            .generation;
        for space in device
            .private_vaspaces
            .values_mut()
            .filter(|space| space.generation == generation)
        {
            space.directory = Some(directory);
        }
        Ok(())
    }

    pub(super) fn update_vaspace_aliases(&mut self, source: &Self) {
        if let (Some(device), Some(source)) = (&mut self.device, &source.device) {
            for space in device
                .private_vaspaces
                .values_mut()
                .filter(|space| space.uvm)
            {
                if let Some(updated) = source
                    .private_vaspaces
                    .values()
                    .find(|updated| updated.generation == space.generation)
                {
                    *space = *updated;
                }
            }
        }
    }

    pub(super) fn replace_uvm_directory(
        &mut self,
        device: u32,
        handle: u32,
        directory: Option<VirtualDirectory>,
    ) -> Result<Option<VirtualDirectory>, u32> {
        let device = self
            .device
            .as_mut()
            .filter(|existing| existing.handle == device)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let space = *device
            .private_vaspaces
            .get(&handle)
            .filter(|space| space.uvm)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if space.external_directory.is_some() == directory.is_some() {
            return Err(NV_ERR_INVALID_STATE);
        }
        for alias in device
            .private_vaspaces
            .values_mut()
            .filter(|alias| alias.generation == space.generation)
        {
            alias.external_directory = directory;
        }
        Ok(space.directory.and_then(GlobalDirectory::root))
    }

    pub(super) fn promote_graphics_context(
        &mut self,
        params: &[u8],
        model: Model,
    ) -> Result<(), u32> {
        let count = word(params, 40) as usize;
        if word(params, 0) != GRAPHICS_ENGINE_TYPE
            || word(params, 12) != self.handle
            || [4, 8, 20, 24, 28, 32, 36]
                .iter()
                .any(|&offset| word(params, offset) != 0)
            || !matches!(count, 2 | 3)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let channel_handle = word(params, 16);
        let channel = device
            .device_channels()
            .find(|channel| channel.fifo.handle == channel_handle)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let space = device
            .private_vaspaces
            .get(&channel.address_space)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;

        let mut buffers: [Option<ContextBuffer>; 3] = [None; 3];
        for entry in params[48..48 + count * CONTEXT_ENTRY_SIZE].chunks_exact(CONTEXT_ENTRY_SIZE) {
            let slot = match u16::from_le_bytes(entry[28..30].try_into().unwrap()) {
                CONTEXT_BUFFER_MAIN => 0,
                CONTEXT_BUFFER_PATCH => 1,
                CONTEXT_BUFFER_PM if space.uvm => 2,
                _ => return Err(NV_ERR_INVALID_ARGUMENT),
            };
            if double_word(entry, 16) != PAGE as u64
                || word(entry, 24) != CONTEXT_FB_UNCACHED
                || buffers[slot].is_some()
            {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            let physical_address = double_word(entry, 0);
            let address = double_word(entry, 8);
            let virtual_address = match entry[30..32] {
                [1, 0]
                    if address.is_multiple_of(PAGE as u64)
                        && address
                            .checked_sub(space.base)
                            .is_some_and(|offset| offset <= space.size - PAGE as u64) =>
                {
                    Some(address)
                }
                // UVM owns the mappings for externally managed contexts.
                [1, 1] if address == 0 && space.uvm => None,
                _ => return Err(NV_ERR_INVALID_ARGUMENT),
            };
            if !physical_address.is_multiple_of(PAGE as u64)
                || Bar2::check_clear_range(model, physical_address, PAGE as u64).is_err()
            {
                return Err(super::NV_ERR_INVALID_ADDRESS);
            }
            if buffers.iter().flatten().any(|buffer| {
                buffer.physical_address == physical_address
                    || (virtual_address.is_some() && buffer.virtual_address == virtual_address)
            }) {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            buffers[slot] = Some(ContextBuffer {
                physical_address,
                virtual_address,
            });
        }

        let [Some(main), Some(patch), pm] = buffers else {
            return Err(NV_ERR_INVALID_ARGUMENT);
        };
        *device
            .graphics_context_mut(channel_handle)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)? = Some(ContextBuffers { main, patch, pm });
        Ok(())
    }

    pub(super) fn retained_channel_generation(&self, client: u32, channel: u32) -> Option<u64> {
        self.device
            .as_ref()?
            .uvm_references
            .values()
            .find_map(|reference| match *reference {
                UvmReference::Channel {
                    client: origin,
                    channel: handle,
                    generation,
                    ..
                } if origin == client && handle == channel => Some(generation),
                _ => None,
            })
    }

    pub(super) fn bind_graphics_context(
        &mut self,
        params: &[u8],
        generation: u64,
    ) -> Result<(), u32> {
        let count = word(params, 40) as usize;
        if word(params, 0) != GRAPHICS_ENGINE_TYPE
            || !matches!(count, 2 | 3)
            || [4, 8, 20, 24, 28, 32, 36]
                .iter()
                .any(|&offset| word(params, offset) != 0)
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let handle = word(params, 16);
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let channel = device
            .device_channels()
            .find(|channel| channel.fifo.handle == handle && channel.fifo.generation == generation)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let space = *device
            .private_vaspaces
            .get(&channel.address_space)
            .filter(|space| space.uvm)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let context = device
            .graphics_context_mut(handle)
            .and_then(Option::as_mut)
            .ok_or(NV_ERR_INVALID_STATE)?;
        let mut addresses = [None; 3];
        for entry in params[48..48 + CONTEXT_ENTRY_SIZE * count].chunks_exact(CONTEXT_ENTRY_SIZE) {
            let buffer = u16::from_le_bytes(entry[28..30].try_into().unwrap());
            let address = double_word(entry, 8);
            let slot = match buffer {
                CONTEXT_BUFFER_MAIN => 0,
                CONTEXT_BUFFER_PATCH => 1,
                CONTEXT_BUFFER_PM if context.pm.is_some() => 2,
                _ => return Err(NV_ERR_INVALID_ARGUMENT),
            };
            if double_word(entry, 0) != 0
                || double_word(entry, 16) != 0
                || word(entry, 24) != 0
                || entry[30..32] != [0, 0]
                || addresses[slot].is_some()
                || addresses.contains(&Some(address))
            {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            if !address.is_multiple_of(PAGE as u64)
                || !address
                    .checked_sub(space.base)
                    .is_some_and(|offset| offset <= space.size - PAGE as u64)
            {
                return Err(NV_ERR_INVALID_ADDRESS);
            }
            addresses[slot] = Some(address);
        }
        if addresses[0].is_none()
            || addresses[1].is_none()
            || addresses[2].is_some() != context.pm.is_some()
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        context.main.virtual_address = addresses[0];
        context.patch.virtual_address = addresses[1];
        if let Some(pm) = &mut context.pm {
            pm.virtual_address = addresses[2];
        }
        Ok(())
    }

    pub(super) fn evict_graphics_context(
        &mut self,
        params: &[u8],
        generation: u64,
    ) -> Result<(), u32> {
        if word(params, 0) != GRAPHICS_ENGINE_TYPE || word(params, 8) != 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let handle = word(params, 16);
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let channel = device
            .device_channels()
            .find(|channel| channel.fifo.handle == handle && channel.fifo.generation == generation)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if channel.fifo.enabled {
            return Err(NV_ERR_INVALID_STATE);
        }
        if channel.subcontext.is_some_and(|subcontext| {
            device
                .device_channels()
                .any(|other| other.subcontext == Some(subcontext) && other.fifo.enabled)
        }) {
            return Ok(());
        }
        let context = device
            .graphics_context_mut(handle)
            .and_then(Option::as_mut)
            .ok_or(NV_ERR_INVALID_STATE)?;
        context.main.virtual_address = None;
        context.patch.virtual_address = None;
        if let Some(pm) = &mut context.pm {
            pm.virtual_address = None;
        }
        Ok(())
    }

    pub(super) fn has_channel_group(&self, handle: u32) -> bool {
        self.device
            .as_ref()
            .is_some_and(|device| device.channel_groups.contains_key(&handle))
    }

    pub(super) fn set_compute_preemption(
        &mut self,
        handle: u32,
        mode: Option<ComputePreemption>,
    ) -> Result<(), u32> {
        let device = self.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let current_mode = if let Some(group) =
            device.channel_groups.iter_mut().find_map(|(id, group)| {
                (group.engine == GRAPHICS_ENGINE_TYPE
                    && (*id == handle || group.channels.contains_key(&handle)))
                .then_some(group)
            }) {
            &mut group.compute_preemption
        } else {
            &mut device
                .initialization_channel
                .as_mut()
                .filter(|channel| channel.fifo.handle == handle)
                .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?
                .compute_preemption
        };
        if let Some(mode) = mode {
            // The executor completes every supported method stream inline.
            // No shader instruction stream is resident while this control runs.
            *current_mode = mode;
        }
        Ok(())
    }

    pub(super) fn group_timeslice(
        &mut self,
        handle: u32,
        requested: Option<u64>,
    ) -> Result<u64, u32> {
        let group = self
            .device
            .as_mut()
            .and_then(|device| device.channel_groups.get_mut(&handle))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if let Some(requested) = requested {
            group.timeslice_us = requested;
        }
        Ok(group.timeslice_us)
    }

    pub(super) fn schedule_group(&mut self, handle: u32, enable: bool) -> Result<(), u32> {
        let group = self
            .device
            .as_mut()
            .and_then(|device| device.channel_groups.get_mut(&handle))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if enable
            && (group.channels.is_empty()
                || group
                    .channels
                    .values()
                    .any(|channel| channel.fifo.object.is_none()))
        {
            return Err(NV_ERR_INVALID_STATE);
        }
        for channel in group.channels.values_mut() {
            channel.fifo.enabled = enable;
        }
        Ok(())
    }

    pub(super) fn set_group_fault_buffers(
        &mut self,
        handle: u32,
        params: &[u8],
        dma: &DmaMappings,
        model: Model,
    ) -> Result<(), u32> {
        let group = self
            .device
            .as_mut()
            .and_then(|device| device.channel_groups.get_mut(&handle))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let count = word(params, 80) as usize;
        if count > FAULT_BUFFER_SLOTS {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let mut buffers = group.fault_buffers;
        for (index, slot) in buffers.iter_mut().enumerate().take(count) {
            let offset = index * FAULT_BUFFER_DESCRIPTOR_SIZE;
            let base = double_word(params, offset);
            let size = double_word(params, offset + 8);
            if size == 0 {
                *slot = None;
                continue;
            }
            if size != PAGE as u64 || double_word(params, 64 + index * 8) != 0 {
                return Err(super::NV_ERR_NOT_SUPPORTED);
            }
            if !base.is_multiple_of(PAGE as u64) {
                return Err(super::NV_ERR_INVALID_ADDRESS);
            }
            *slot = Some(match word(params, offset + 24) {
                MEMORY_DESCRIPTOR_SYSTEM => {
                    dma.check_write(base, PAGE)
                        .map_err(|_| super::NV_ERR_INVALID_ADDRESS)?;
                    FaultMethodBuffer::System(base)
                }
                MEMORY_DESCRIPTOR_FRAMEBUFFER => {
                    Bar2::check_clear_range(model, base, size)
                        .map_err(|_| super::NV_ERR_INVALID_ADDRESS)?;
                    FaultMethodBuffer::Framebuffer(base)
                }
                _ => return Err(super::NV_ERR_NOT_SUPPORTED),
            });
        }
        group.fault_buffers = buffers;
        Ok(())
    }

    pub(super) fn set_notification(
        &mut self,
        subdevice: u32,
        notifier: u32,
        action: u32,
    ) -> Result<(), u32> {
        let subdevice = self
            .device
            .as_mut()
            .and_then(|device| device.subdevice.as_mut())
            .filter(|object| object.handle == subdevice)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let slot = subdevice.event_slot(notifier);
        let event = slot.as_mut().ok_or(NV_ERR_INVALID_STATE)?;
        if notifier != event.notifier {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }

        // NVIDIA's subdevice control can enable only a disabled notifier.
        event.notification = match (action, event.notification) {
            (0, _) => NotificationAction::Disabled,
            (1, NotificationAction::Disabled) => NotificationAction::Single,
            (2, NotificationAction::Disabled) => NotificationAction::Repeat,
            (1 | 2, _) => return Err(NV_ERR_INVALID_STATE),
            _ => return Err(NV_ERR_INVALID_ARGUMENT),
        };
        Ok(())
    }

    pub(super) fn check_sm_debugger_channel(
        &self,
        debugger: u32,
        target_channel: u32,
    ) -> Result<(), u32> {
        let channel = self
            .device
            .iter()
            .flat_map(Device::device_channels)
            .find(|channel| {
                channel
                    .debugger
                    .is_some_and(|session| session.handle == debugger)
            })
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if channel.fifo.handle != target_channel {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }

        Ok(())
    }

    pub(super) fn set_debug_exception_mask(&mut self, handle: u32, mask: u32) -> Result<(), u32> {
        let session = self
            .device
            .iter_mut()
            .flat_map(Device::device_channels_mut)
            .filter_map(|channel| channel.debugger.as_mut())
            .find(|session| session.handle == handle)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if mask & !DEBUG_EXCEPTION_MASK_ALL != 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        session.exception_mask = mask;
        Ok(())
    }
}

pub(super) fn free(
    rpc: &Rpc,
    root_client: &mut Option<RootClient>,
    status_sequence: u32,
) -> (Vec<u8>, u32) {
    let params = rpc.payload();
    if params.len() != FREE_PARAMS_SIZE {
        return (
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        );
    }
    let client = word(params, CLIENT);
    let object = word(params, OBJECT);
    let status = if word(params, PARENT) != 0 {
        NV_ERR_INVALID_OBJECT_PARENT
    } else if let Some(root) = root_client.as_mut().filter(|root| root.handle == client) {
        if client == object {
            *root_client = None;
            NV_OK
        } else {
            root.remove_child(object).err().unwrap_or(NV_OK)
        }
    } else {
        NV_ERR_INVALID_CLIENT
    };
    let mut response = [0; FREE_PARAMS_SIZE];
    response[..FREE_STATUS].copy_from_slice(&params[..FREE_STATUS]);
    put_word(&mut response, FREE_STATUS, status);
    (rpc.reply(&response, status, status_sequence), status)
}

pub(super) fn duplicate_object(
    rpc: &Rpc,
    target: &mut Option<RootClient>,
    source: Option<&RootClient>,
    controls: &rm_control::State,
    sequence: u32,
) -> (Vec<u8>, u32) {
    // rpc_dup_object_v03_00 contains NVOS55_PARAMETERS.
    const SIZE: usize = 28;
    let params = rpc.payload();
    if params.len() != SIZE {
        return (
            rpc.reply(&[], NV_ERR_INVALID_DATA, sequence),
            NV_ERR_INVALID_DATA,
        );
    }
    let result = (|| {
        let source = source
            .filter(|root| root.handle == word(params, 12))
            .ok_or(NV_ERR_INVALID_CLIENT)?;
        let target = target
            .as_mut()
            .filter(|root| root.handle == word(params, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)?;
        let device = target.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
        let handle = word(params, 8);
        if handle == 0
            || handle == target.handle
            || device.owns(handle)
            || word(params, 20) & !1 != 0
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let parent = word(params, 4);
        let client = source.handle;
        let source = source.device.as_ref().ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let object = word(params, 16);
        if let Some(reference) = source.mig_references.get(&object).copied() {
            let alias = match reference {
                MigReference::Gpu(uuid) if Some(uuid) == controls.mig_instance_uuid() => {
                    // nvGpuOpsGetGpuInfo temporarily duplicates the GI under its device.
                    if parent != device.handle
                        && !device
                            .subdevice
                            .is_some_and(|subdevice| subdevice.handle == parent)
                    {
                        return Err(NV_ERR_INVALID_OBJECT_PARENT);
                    }
                    reference
                }
                MigReference::Compute {
                    parent: source_parent,
                    uuid,
                } if Some(uuid) == controls.mig_compute_instance_uuid() => {
                    let gi = controls.mig_instance_uuid().ok_or(NV_ERR_INVALID_STATE)?;
                    if source.mig_references.get(&source_parent) != Some(&MigReference::Gpu(gi))
                        || device.mig_references.get(&parent) != Some(&MigReference::Gpu(gi))
                    {
                        return Err(NV_ERR_INVALID_OBJECT_PARENT);
                    }
                    MigReference::Compute { parent, uuid }
                }
                _ => return Err(NV_ERR_INVALID_OBJECT_HANDLE),
            };
            device
                .mig_references
                .try_reserve(1)
                .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
            device.mig_references.insert(handle, alias);
            return Ok(());
        }
        let reference = if parent == device.handle {
            if let Some(space) = source
                .private_vaspaces
                .get(&object)
                .filter(|space| space.uvm)
            {
                device
                    .private_vaspaces
                    .try_reserve(1)
                    .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
                device.private_vaspaces.insert(handle, *space);
                return Ok(());
            }
            let group = source
                .channel_groups
                .get(&object)
                .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
            UvmReference::Group {
                client,
                group: object,
                generation: group.generation,
            }
        } else {
            let group = referenced_group(device, parent, client, source)?;
            if !group
                .subcontexts
                .iter()
                .flatten()
                .any(|subcontext| subcontext.handle == object)
            {
                return Err(NV_ERR_INVALID_OBJECT_HANDLE);
            }
            UvmReference::Child { parent }
        };
        device
            .uvm_references
            .try_reserve(1)
            .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
        device.uvm_references.insert(handle, reference);
        Ok(())
    })();
    let status = result.err().unwrap_or(NV_OK);
    if status != NV_OK {
        log::debug!("GSP rejected RM object duplication, status {status:#x}");
    }
    let mut response = [0; SIZE];
    response[..24].copy_from_slice(&params[..24]);
    put_word(&mut response, 24, status);
    (rpc.reply(&response, status, sequence), status)
}

fn referenced_group<'a>(
    device: &Device,
    parent: u32,
    source_client: u32,
    source: &'a Device,
) -> Result<&'a ChannelGroup, u32> {
    let Some(UvmReference::Group {
        client,
        group,
        generation,
    }) = device.uvm_references.get(&parent).copied()
    else {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    };
    source
        .channel_groups
        .get(&group)
        .filter(|group| client == source_client && group.generation == generation)
        .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)
}

fn retain_uvm_channel(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
    clients: &HashMap<u32, RootClient>,
) -> Result<RootClient, u32> {
    let mut root = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = root.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0 || handle == root.handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let client = word(parameters, 0);
    let source = clients
        .get(&client)
        .and_then(|root| root.device.as_ref())
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let parent = word(header, PARENT);
    let group = referenced_group(device, parent, client, source)?;
    let channel = &group
        .channels
        .get(&word(parameters, 4))
        .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?
        .fifo;
    let (channel_handle, generation) = (channel.handle, channel.generation);
    device
        .uvm_references
        .try_reserve(1)
        .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
    device.uvm_references.insert(
        handle,
        UvmReference::Channel {
            parent,
            client,
            channel: channel_handle,
            generation,
        },
    );
    Ok(root)
}

pub(super) fn register_memory(
    rpc: &Rpc,
    root: &mut Option<RootClient>,
    dma: &DmaMappings,
    model: Model,
    status_sequence: u32,
) -> (Vec<u8>, u32) {
    let params = rpc.payload();
    let result = root
        .as_mut()
        .ok_or(NV_ERR_INVALID_CLIENT)
        .and_then(|root| register_memory_pages(params, root, dma, model));
    let status = result.err().unwrap_or(NV_OK);
    if status != NV_OK {
        log::debug!("GSP rejected RM memory registration, status {status:#x}");
    }
    (rpc.reply(&[], status, status_sequence), status)
}

fn register_memory_pages(
    params: &[u8],
    root: &mut RootClient,
    dma: &DmaMappings,
    model: Model,
) -> Result<(), u32> {
    // R620 rpc_alloc_memory_v30_0A followed by direct pte_desc entries.
    const PAGES_OFFSET: usize = 64;
    const MEMORY_LIST_SYSTEM: u32 = 0x81;
    const MEMORY_LIST_FBMEM: u32 = 0x82;
    let pages = params.get(PAGES_OFFSET..).ok_or(NV_ERR_INVALID_DATA)?;
    let count = word(params, 40) as usize;
    let class = word(params, CLASS);
    let length = double_word(params, 32);
    let adjust = u64::from(word(params, 20));
    if !matches!(class, MEMORY_LIST_SYSTEM | MEMORY_LIST_FBMEM) {
        return Err(NV_ERR_INVALID_CLASS);
    }
    if count == 0
        || count.checked_mul(size_of::<u64>()) != Some(pages.len())
        || word(params, 56) != (count as u32) << 16
        || word(params, 44) != PAGE as u32
        || length == 0
        || adjust >= PAGE as u64
    {
        return Err(NV_ERR_INVALID_DATA);
    }

    let device = root
        .device
        .as_mut()
        .filter(|device| device.handle == word(params, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(params, OBJECT);
    if handle == 0 || root.handle == handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }

    let span = length.checked_add(adjust).ok_or(NV_ERR_INVALID_LIMIT)?;
    let page = PAGE as u64;
    if count > 1 && span.div_ceil(page) != count as u64 {
        return Err(NV_ERR_INVALID_DATA);
    }
    for record in pages.chunks_exact(size_of::<u64>()) {
        let address = double_word(record, 0)
            .checked_mul(page)
            .ok_or(NV_ERR_INVALID_ADDRESS)?;
        let size = if count == 1 {
            usize::try_from(span).map_err(|_| NV_ERR_INVALID_LIMIT)?
        } else {
            PAGE
        };
        let valid = if class == MEMORY_LIST_SYSTEM {
            dma.check_read(address, size).is_ok()
        } else {
            address
                .checked_add(size as u64)
                .is_some_and(|end| end <= model.usable_framebuffer_bytes())
        };
        if !valid {
            return Err(NV_ERR_INVALID_ADDRESS);
        }
    }

    device.registered_memory.insert(handle);
    Ok(())
}

pub(super) fn reply(
    rpc: &Rpc,
    root_client: Option<RootClient>,
    clients: &HashMap<u32, RootClient>,
    dma: &DmaMappings,
    controls: &rm_control::State,
    status_sequence: u32,
) -> Option<(Vec<u8>, u32, Option<RootClient>)> {
    let (model, r620) = controls.wire_layout();
    let Some((header, parameters)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
            None,
        ));
    };
    let class = word(header, CLASS);
    let channel_class = model.copy_channel_class();
    let is_channel_class = class == channel_class || class == model.compute_channel_class();
    let copy_object_class = model.copy_object_class();
    let compute_object_class = model.compute_object_class();
    let parameter_size = match class {
        // The class's four reserved bytes are optional (cl2081.h).
        NV2081_BINAPI if model.has_compute_channels() => match word(header, PARAMS_SIZE) {
            0 => 0,
            _ => 4,
        },
        // NVIDIA allocates the boot object without parameters. CUDA supplies
        // NV_GR_ALLOCATION_PARAMETERS (nvos.h) for its own compute object.
        class if Some(class) == compute_object_class => {
            if word(header, PARAMS_SIZE) == 0 {
                0
            } else {
                GR_ALLOCATION_PARAMS_SIZE
            }
        }
        NV01_ROOT => ROOT_PARAMS_SIZE,
        NV01_MEMORY_VIRTUAL => VIRTUAL_MEMORY_PARAMS_SIZE,
        NV01_DEVICE_0 => DEVICE_PARAMS_SIZE,
        NV20_SUBDEVICE_0 => SUBDEVICE_PARAMS_SIZE,
        GPU_INSTANCE_REF | COMPUTE_INSTANCE_REF => INSTANCE_REF_PARAMS_SIZE,
        NV40_I2C | NV04_DISPLAY_COMMON | GF100_SUBDEVICE_MASTER => 0,
        GT200_DEBUGGER if model.has_compute_channels() => DEBUGGER_PARAMS_SIZE,
        NV_EVENT_BUFFER if r620 => EVENT_BUFFER_PARAMS_SIZE,
        VIDMEM_ACCESS_BIT_BUFFER if r620 => VIDMEM_ACCESS_BIT_PARAMS_SIZE,
        NV01_EVENT_KERNEL_CALLBACK_EX => EVENT_PARAMS_SIZE,
        NV01_EVENT_OS_EVENT if model.has_compute_channels() => EVENT_PARAMS_SIZE,
        FERMI_VASPACE_A => VASPACE_PARAMS_SIZE,
        copy_channel::GP100_UVM_SW => 0,
        UVM_CHANNEL_RETAINER => UVM_CHANNEL_RETAINER_PARAMS_SIZE,
        FERMI_CONTEXT_SHARE_A if r620 => 16,
        FERMI_CONTEXT_SHARE_A if model.has_compute_channels() => CONTEXT_SHARE_PARAMS_SIZE,
        KEPLER_CHANNEL_GROUP_A if r620 => 32,
        KEPLER_CHANNEL_GROUP_A if model.has_compute_channels() => CHANNEL_GROUP_PARAMS_SIZE,
        _ if is_channel_class || class == VOLTA_CHANNEL_GPFIFO_A => copy_channel::params_size(r620),
        class if class == copy_object_class => copy_channel::COPY_OBJECT_PARAMS_SIZE,
        _ => {
            let sequence = word(&rpc.data, RPC_SEQUENCE);
            log::debug!(
                "GSP awaiting handler for RM allocation class {class:#06x}, sequence {sequence}, parameter length {}",
                word(header, PARAMS_SIZE)
            );
            return None;
        }
    };

    // The stock driver copies allocation parameters into the queue element
    // after the fixed RPC record. That range is outside the record checksum,
    // so validate every field that selects a resource or a memory range.
    let queue_parameters = &rpc.data[super::RPC_OFFSET + super::RPC_HEADER_SIZE + HEADER_SIZE..];
    // The driver declares the full parameter structure and sends the fixed
    // header with the requested handles.
    let allocation = if !parameters.is_empty()
        || queue_parameters.len() < parameter_size
        || word(header, PARAMS_SIZE) as usize != parameter_size
        || word(header, FLAGS) != 0
    {
        Err(NV_ERR_INVALID_DATA)
    } else {
        match class {
            NV01_ROOT => allocate_root(header, root_client),
            NV01_MEMORY_VIRTUAL => allocate_virtual_memory(header, root_client, queue_parameters),
            NV01_DEVICE_0 => allocate_device(header, root_client),
            NV20_SUBDEVICE_0 => allocate_subdevice(header, root_client),
            GPU_INSTANCE_REF | COMPUTE_INSTANCE_REF => {
                allocate_mig_reference(header, root_client, queue_parameters, controls)
            }
            NV2081_BINAPI | VIDMEM_ACCESS_BIT_BUFFER | GF100_SUBDEVICE_MASTER => {
                allocate_subdevice_resource(header, root_client)
            }
            class if Some(class) == compute_object_class => {
                allocate_graphics_object(header, root_client, &queue_parameters[..parameter_size])
            }
            FERMI_CONTEXT_SHARE_A => allocate_context_share(header, root_client, queue_parameters),
            KEPLER_CHANNEL_GROUP_A => {
                let mig_copy_engine = root_client.as_ref().and_then(|root| {
                    root.has_mig_subscription(controls.mig_instance_uuid())
                        .then(|| copy_channel::mig_copy_engine_type(model))
                });
                allocate_channel_group(
                    header,
                    root_client,
                    queue_parameters,
                    mig_copy_engine,
                    status_sequence,
                )
            }
            NV40_I2C | NV04_DISPLAY_COMMON => reject_display_allocation(header, root_client),
            GT200_DEBUGGER => allocate_debugger(header, root_client, queue_parameters),
            // The guest can initialize without the optional GSP operational-event stream.
            NV_EVENT_BUFFER => Err(super::NV_ERR_NOT_SUPPORTED),
            NV01_EVENT_KERNEL_CALLBACK_EX | NV01_EVENT_OS_EVENT => {
                let notify_index = word(queue_parameters, EVENT_NOTIFY_INDEX);
                allocate_event(header, root_client, notify_index)
            }
            FERMI_VASPACE_A if word(queue_parameters, 0) == VASPACE_INDEX_GPU_DEVICE => {
                allocate_vaspace(header, root_client)
            }
            FERMI_VASPACE_A
                if model.has_compute_channels()
                    && word(queue_parameters, 0) == VASPACE_INDEX_GPU_NEW =>
            {
                allocate_private_vaspace(header, root_client, queue_parameters, status_sequence)
            }
            FERMI_VASPACE_A => Err(super::NV_ERR_NOT_SUPPORTED),
            copy_channel::GP100_UVM_SW => allocate_uvm_object(header, root_client),
            UVM_CHANNEL_RETAINER => {
                retain_uvm_channel(header, root_client, queue_parameters, clients)
            }
            _ if is_channel_class || class == VOLTA_CHANNEL_GPFIFO_A => {
                let queue_parameters = &queue_parameters[..parameter_size];
                if model.has_compute_channels()
                    && is_channel_class
                    && root_client
                        .as_ref()
                        .and_then(|root| root.device.as_ref())
                        .is_some_and(|device| {
                            device.channel_groups.contains_key(&word(header, PARENT))
                        })
                {
                    allocate_group_channel(header, root_client, queue_parameters, dma, model)
                } else if model.has_compute_channels()
                    && is_channel_class
                    && copy_channel::engine_type(queue_parameters) == GRAPHICS_ENGINE_TYPE
                {
                    allocate_initialization_channel(
                        header,
                        root_client,
                        queue_parameters,
                        dma,
                        model,
                    )
                } else {
                    allocate_copy_channel(header, root_client, queue_parameters, dma, model)
                }
            }
            class if class == copy_object_class => {
                allocate_copy_object(header, root_client, &queue_parameters[..parameter_size])
            }
            _ => unreachable!(),
        }
    };

    let mut body = vec![0; HEADER_SIZE + parameter_size];
    body[..STATUS].copy_from_slice(&header[..STATUS]);
    match allocation {
        Ok(client) => {
            put_word(&mut body, PARAMS_SIZE, parameter_size as u32);
            let params = &mut body[HEADER_SIZE..HEADER_SIZE + parameter_size];
            match class {
                NV01_ROOT => put_word(params, 0, client.handle),
                NV01_MEMORY_VIRTUAL => {
                    let range = client
                        .device
                        .as_ref()
                        .and_then(|device| device.virtual_memory)
                        .unwrap();
                    params[..8].copy_from_slice(&range.start.to_le_bytes());
                    params[8..16].copy_from_slice(&range.limit.to_le_bytes());
                    put_word(params, 16, word(queue_parameters, 16));
                }
                NV01_DEVICE_0 => {
                    // The fixture exposes device zero with default VA options.
                    put_word(params, DEVICE_SHARE_CLIENT, client.handle);
                }
                class if Some(class) == compute_object_class => {
                    // RM copies the optional allocation record back to the
                    // client. Only version two defines caps as an output.
                    params.copy_from_slice(&queue_parameters[..parameter_size]);
                    if parameter_size != 0 && word(queue_parameters, 0) == 2 {
                        put_word(params, 12, 0);
                    }
                }
                GPU_INSTANCE_REF | COMPUTE_INSTANCE_REF => {
                    put_word(params, 8, word(queue_parameters, 8));
                }
                NV20_SUBDEVICE_0 | NV2081_BINAPI => {
                    // The subdevice ID and the Binary API reserved word are zero.
                }
                VIDMEM_ACCESS_BIT_BUFFER => {
                    // No framebuffer ranges are reserved for hardware access-bit tracking.
                }
                KEPLER_CHANNEL_GROUP_A
                | FERMI_CONTEXT_SHARE_A
                | GT200_DEBUGGER
                | UVM_CHANNEL_RETAINER => {
                    params.copy_from_slice(&queue_parameters[..parameter_size]);
                }
                _ if is_channel_class || class == copy_object_class => {
                    params.copy_from_slice(&queue_parameters[..parameter_size]);
                }
                copy_channel::GP100_UVM_SW | GF100_SUBDEVICE_MASTER => {}
                FERMI_VASPACE_A if word(queue_parameters, 0) == VASPACE_INDEX_GPU_NEW => {
                    let space =
                        &client.device.as_ref().unwrap().private_vaspaces[&word(header, OBJECT)];
                    params.copy_from_slice(&queue_parameters[..parameter_size]);
                    params[8..16].copy_from_slice(&space.size.to_le_bytes());
                    params[40..48].copy_from_slice(&space.base.to_le_bytes());
                }
                FERMI_VASPACE_A => {
                    // CPU-RM acquires this alias to publish the device's
                    // shared page-directory descriptors.
                    put_word(params, 0, VASPACE_INDEX_GPU_DEVICE);
                }
                NV01_EVENT_KERNEL_CALLBACK_EX | NV01_EVENT_OS_EVENT => {
                    // CPU-RM owns the OS event and keeps its guest handle.
                    put_word(params, 0, client.handle);
                    put_word(params, EVENT_CLASS, class);
                    put_word(
                        params,
                        EVENT_NOTIFY_INDEX,
                        word(queue_parameters, EVENT_NOTIFY_INDEX) | NV01_EVENT_CLIENT_RM,
                    );
                }
                _ => unreachable!(),
            }
            Some((
                rpc.reply(
                    &body[..HEADER_SIZE + parameter_size],
                    NV_OK,
                    status_sequence,
                ),
                NV_OK,
                Some(client),
            ))
        }
        Err(status) => {
            log::debug!("GSP rejected RM allocation class {class:#06x}, status {status:#x}");
            put_word(&mut body, STATUS, status);
            Some((
                rpc.reply(&body[..HEADER_SIZE], status, status_sequence),
                status,
                None,
            ))
        }
    }
}

fn allocate_root(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let handle = word(header, CLIENT);
    if matches!(
        handle,
        0 | INTERNAL_CLIENT | INTERNAL_DEVICE | INTERNAL_SUBDEVICE
    ) {
        return Err(NV_ERR_INVALID_CLIENT);
    }
    if word(header, PARENT) != 0 {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    if word(header, OBJECT) != 0 {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match root_client {
        Some(_) => Err(NV_ERR_IN_USE),
        None => Ok(RootClient {
            handle,
            device: None,
        }),
    }
}

fn allocate_device(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    if word(header, PARENT) != client.handle {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    let handle = word(header, OBJECT);
    if handle == 0 || handle == client.handle {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match client.device {
        Some(device) if device.handle == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            client.device = Some(Device {
                handle,
                subdevice: None,
                vaspace: None,
                private_vaspaces: HashMap::new(),
                channel_groups: HashMap::new(),
                server_directory: None,
                copy_channel: None,
                initialization_channel: None,
                virtual_memory: None,
                registered_memory: HashSet::new(),
                uvm_references: HashMap::new(),
                mig_references: HashMap::new(),
            });
            Ok(client)
        }
    }
}

fn allocate_virtual_memory(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if let Some(memory) = device.virtual_memory {
        return Err(if memory.handle == handle {
            NV_ERR_IN_USE
        } else {
            NV_ERR_INSUFFICIENT_RESOURCES
        });
    }
    let address_space = word(params, 16);
    if address_space != 0 && device.vaspace != Some(address_space) {
        return Err(NV_ERR_INVALID_OBJECT_HANDLE);
    }
    let start = double_word(params, 0);
    let requested_limit = double_word(params, 8);
    let limit = if requested_limit == 0 {
        GMMU_V3_VA_SIZE - 1
    } else {
        requested_limit
    };
    if limit >= GMMU_V3_VA_SIZE {
        return Err(NV_ERR_INVALID_LIMIT);
    }
    if start > limit {
        return Err(NV_ERR_INVALID_OFFSET);
    }
    device.virtual_memory = Some(VirtualMemory {
        handle,
        start,
        limit,
    });
    Ok(client)
}

fn reject_display_allocation(
    header: &[u8],
    root_client: Option<RootClient>,
) -> Result<RootClient, u32> {
    let client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let parent = word(header, PARENT);
    let valid_parent = match word(header, CLASS) {
        NV40_I2C => client.has_subdevice(parent),
        NV04_DISPLAY_COMMON => client.device.is_some_and(|device| device.handle == parent),
        _ => unreachable!(),
    };
    if !valid_parent {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    // RmUnixInitRmApi treats these classes as optional on devices without
    // I2C ports and a display engine.
    Err(NV_ERR_INVALID_CLASS)
}

fn allocate_copy_channel(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
    dma: &DmaMappings,
    model: Model,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if word(header, CLASS) != model.copy_channel_class() {
        return Err(NV_ERR_INVALID_CLASS);
    }
    let address_space = word(params, 28);
    let scrub_vaspace = if address_space == 0 {
        if device.server_directory.is_none() {
            return Err(NV_ERR_INVALID_STATE);
        }
        None
    } else {
        let space = device
            .private_vaspaces
            .get(&address_space)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if !space.mig_scrubber || space.directory.is_none() {
            return Err(NV_ERR_INVALID_STATE);
        }
        Some(address_space)
    };
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.has_virtual_memory(handle)
        || device.owns_context_resource(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if device.copy_channel.is_some() {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    device.copy_channel = Some(GpfifoChannel::from_params(
        handle,
        params,
        dma,
        model,
        scrub_vaspace,
    )?);
    Ok(client)
}

fn allocate_initialization_channel(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
    dma: &DmaMappings,
    model: Model,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let address_space = word(params, 28);
    if !device.private_vaspaces.contains_key(&address_space) {
        return Err(NV_ERR_INVALID_OBJECT_HANDLE);
    }
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if device.initialization_channel.is_some() {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    let fifo = GpfifoChannel::parse_initialization(handle, params, dma, model)?;
    if device
        .device_channels()
        .any(|channel| channel.fifo.id == fifo.id)
    {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    device.initialization_channel = Some(DeviceChannel {
        fifo,
        address_space,
        subcontext: None,
        context: None,
        compute_preemption: ComputePreemption::WaitForIdle,
        debugger: None,
        compute_events: [None; COMPUTE_EVENT_COUNT],
    });
    Ok(client)
}

fn allocate_graphics_object(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
) -> Result<RootClient, u32> {
    // KernelGraphicsObject does not consume optional fields with version
    // zero. Stock libcuda supplies that form with only zero creation flags.
    if !params.is_empty()
        && (word(params, 4) != 0
            || match word(params, 0) {
                0 => false,
                2 => word(params, 8) as usize != GR_ALLOCATION_PARAMS_SIZE,
                _ => true,
            })
    {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let parent = word(header, PARENT);
    if device
        .graphics_context_mut(parent)
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?
        .is_none()
    {
        return Err(NV_ERR_INVALID_STATE);
    }
    let channel = graphics_channel_mut(
        &mut device.initialization_channel,
        &mut device.channel_groups,
        parent,
    )
    .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if channel.fifo.object.is_some() {
        return Err(NV_ERR_IN_USE);
    }
    channel.fifo.object = Some(handle);
    Ok(client)
}

fn allocate_uvm_object(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0 || handle == client.handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let channel = device
        .device_channels_mut()
        .find(|channel| channel.fifo.handle == word(header, PARENT))
        .filter(|channel| channel.fifo.runlist == copy_channel::RUNLIST_ID)
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if channel.fifo.uvm_object.is_some() {
        return Err(NV_ERR_IN_USE);
    }
    channel.fifo.uvm_object = Some(handle);
    Ok(client)
}

fn allocate_copy_object(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let handle = word(header, OBJECT);
    let parent = word(header, PARENT);
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || handle == parent
        || device.has_virtual_memory(handle)
        || device.owns_context_resource(handle)
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if let Some((channel, copy_engine)) = device.channel_groups.values_mut().find_map(|group| {
        group
            .channels
            .get_mut(&parent)
            .map(|channel| (channel, group.engine))
    }) {
        let version = word(params, 0);
        let engine = word(params, 4);
        // NvB0B5 uses the instance for version zero and engine type for version one.
        let slot = match (channel.fifo.runlist, version, engine) {
            (GRAPHICS_RUNLIST_ID, 0, 0)
            | (GRAPHICS_RUNLIST_ID, 1, copy_channel::GRAPHICS_COPY_ENGINE_TYPE) => {
                if channel.fifo.object.is_none() {
                    return Err(NV_ERR_INVALID_STATE);
                }
                &mut channel.fifo.paired_copy
            }
            (copy_channel::RUNLIST_ID, 0, 4)
            | (copy_channel::RUNLIST_ID, 1, copy_channel::ENGINE_TYPE) => &mut channel.fifo.object,
            (copy_channel::RUNLIST_ID, 0, instance)
                if Some(instance)
                    == copy_engine.checked_sub(copy_channel::GRAPHICS_COPY_ENGINE_TYPE) =>
            {
                &mut channel.fifo.object
            }
            (copy_channel::RUNLIST_ID, 1, engine) if engine == copy_engine => {
                &mut channel.fifo.object
            }
            _ => return Err(NV_ERR_INVALID_ARGUMENT),
        };
        if slot.is_some() {
            return Err(NV_ERR_IN_USE);
        }
        *slot = Some(handle);
        return Ok(client);
    }
    let channel = client.channel_mut(parent)?;
    if channel.runlist != copy_channel::RUNLIST_ID {
        return Err(NV_ERR_INVALID_OBJECT_PARENT);
    }
    if channel.object.is_some() {
        return Err(NV_ERR_IN_USE);
    }
    // The kernel's scrubber binds the copy object to the global CE.
    // Its channel allocation uses the GPU instance's local CE number.
    if word(params, 0) != 1 || word(params, 4) != copy_channel::ENGINE_TYPE {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    channel.object = Some(handle);
    Ok(client)
}

fn allocate_vaspace(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if device.private_vaspaces.contains_key(&handle) || device.channel_groups.contains_key(&handle)
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match device.vaspace {
        Some(vaspace) if vaspace == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            device.vaspace = Some(handle);
            Ok(client)
        }
    }
}

fn allocate_channel_group(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
    mig_copy_engine: Option<u32>,
    generation: u32,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    let address_space = word(parameters, 8);
    let engine = word(parameters, 12);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if (!matches!(engine, 0 | GRAPHICS_ENGINE_TYPE | copy_channel::ENGINE_TYPE)
        && Some(engine) != mig_copy_engine)
        || word(parameters, 0) != 0
        || word(parameters, 4) != 0
        || parameters[16] != 0
    {
        return Err(super::NV_ERR_NOT_SUPPORTED);
    }
    if address_space != 0 && !device.owns_vaspace(address_space) {
        return Err(NV_ERR_INVALID_OBJECT_HANDLE);
    }
    device
        .channel_groups
        .try_reserve(1)
        .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
    device.channel_groups.insert(
        handle,
        ChannelGroup {
            generation,
            address_space,
            engine,
            timeslice_us: DEFAULT_GROUP_TIMESLICE_US,
            compute_preemption: ComputePreemption::WaitForIdle,
            fault_buffers: [None; FAULT_BUFFER_SLOTS],
            subcontexts: [None; SUBCONTEXT_COUNT],
            channels: HashMap::new(),
        },
    );
    Ok(client)
}

fn allocate_group_channel(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
    dma: &DmaMappings,
    model: Model,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|fifo| fifo.handle == handle || fifo.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let group = device
        .channel_groups
        .get(&word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if word(parameters, 28) != 0 {
        return Err(super::NV_ERR_NOT_SUPPORTED);
    }
    let subcontext = word(parameters, 24);
    let engine = copy_channel::engine_type(parameters);
    let (runlist, address_space, ve_id) = match group.engine {
        GRAPHICS_ENGINE_TYPE if matches!(engine, 0 | GRAPHICS_ENGINE_TYPE) => {
            let (ve_id, context) = group
                .subcontexts
                .iter()
                .enumerate()
                .filter_map(|(index, context)| context.as_ref().map(|context| (index, context)))
                .find(|(_, context)| context.handle == subcontext)
                .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
            (GRAPHICS_RUNLIST_ID, context.address_space, ve_id)
        }
        copy_engine
            if copy_engine >= copy_channel::GRAPHICS_COPY_ENGINE_TYPE
                && subcontext == 0
                && (engine == 0
                    || engine == copy_engine
                    || engine == copy_channel::ENGINE_TYPE) =>
        {
            if !device.private_vaspaces.contains_key(&group.address_space) {
                return Err(NV_ERR_INVALID_OBJECT_HANDLE);
            }
            (copy_channel::RUNLIST_ID, group.address_space, 0)
        }
        _ => return Err(super::NV_ERR_NOT_SUPPORTED),
    };
    let mut fifo = GpfifoChannel::parse(handle, parameters, dma, model, runlist)?;
    fifo.ve_id = ve_id as u16;
    if device
        .copy_channel
        .iter()
        .chain(device.device_channels().map(|channel| &channel.fifo))
        .any(|channel| channel.runlist == runlist && channel.id == fifo.id)
    {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    let group = device
        .channel_groups
        .get_mut(&word(header, PARENT))
        .unwrap();
    group
        .channels
        .try_reserve(1)
        .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
    group.channels.insert(
        handle,
        DeviceChannel {
            fifo,
            address_space,
            subcontext: (subcontext != 0).then_some(subcontext),
            context: None,
            compute_preemption: ComputePreemption::WaitForIdle,
            debugger: None,
            compute_events: [None; COMPUTE_EVENT_COUNT],
        },
    );
    Ok(client)
}

fn allocate_context_share(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let group_handle = word(header, PARENT);
    let group = device
        .channel_groups
        .get(&group_handle)
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let address_space = match word(parameters, 0) {
        0 => group.address_space,
        space => space,
    };
    if address_space != 0 && !device.owns_vaspace(address_space) {
        return Err(NV_ERR_INVALID_OBJECT_HANDLE);
    }
    let index = word(parameters, 8) as usize;
    let flags = word(parameters, 4);
    if index >= SUBCONTEXT_COUNT || !matches!((flags, index), (0, 0) | (1, 1) | (2, _)) {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let slot = &mut device
        .channel_groups
        .get_mut(&group_handle)
        .unwrap()
        .subcontexts[index];
    if slot.is_some() {
        return Err(NV_ERR_IN_USE);
    }
    *slot = Some(ContextShare {
        handle,
        address_space,
        context: None,
    });
    Ok(client)
}

fn allocate_private_vaspace(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
    generation: u32,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.owns_context_resource(handle)
        || device.has_virtual_memory(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.owns(handle))
        || device
            .copy_channel
            .as_ref()
            .is_some_and(|channel| channel.handle == handle || channel.object == Some(handle))
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let flags = word(parameters, 4);
    // CPU-RM provides heap-backed page tables, while UVM manages its own.
    if !matches!(
        flags,
        0 | VASPACE_HEAP_MANAGED_PAGE_TABLES
            | VASPACE_SHARED_MANAGEMENT
            | VASPACE_UVM
            | VASPACE_MIG_SCRUBBER
    ) || double_word(parameters, 16) != 0
        || double_word(parameters, 24) != 0
        || !matches!(word(parameters, 32), 0 | 65536)
        || word(parameters, 48) != 0
    {
        return Err(super::NV_ERR_NOT_SUPPORTED);
    }

    let base = match double_word(parameters, 40) {
        0 if flags & VASPACE_ALLOW_ZERO_ADDRESS == 0 => PAGE as u64,
        start => start,
    };
    let requested_size = double_word(parameters, 8);
    if base >= GMMU_V3_VA_SIZE || !base.is_multiple_of(PAGE as u64) {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let size = match requested_size {
        0 => GMMU_V3_VA_SIZE - base,
        size if flags == VASPACE_MIG_SCRUBBER => size
            .checked_next_multiple_of(PAGE as u64)
            .ok_or(NV_ERR_INVALID_LIMIT)?,
        size => size,
    };
    if !size.is_multiple_of(PAGE as u64) || size > GMMU_V3_VA_SIZE - base {
        return Err(NV_ERR_INVALID_LIMIT);
    }
    device
        .private_vaspaces
        .try_reserve(1)
        .map_err(|_| NV_ERR_INSUFFICIENT_RESOURCES)?;
    device.private_vaspaces.insert(
        handle,
        PrivateVaspace {
            generation,
            base,
            size,
            directory: None,
            external_directory: None,
            uvm: matches!(flags, VASPACE_SHARED_MANAGEMENT | VASPACE_UVM),
            mig_scrubber: flags == VASPACE_MIG_SCRUBBER,
        },
    );
    Ok(client)
}

fn allocate_subdevice(header: &[u8], root_client: Option<RootClient>) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.has_virtual_memory(handle)
        || device.owns_context_resource(handle)
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match device.subdevice {
        Some(subdevice) if subdevice.handle == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            device.subdevice = Some(Subdevice {
                handle,
                callback_event: None,
                nvlink_error_event: None,
                graphics_event: None,
                copy_event: None,
                binary_api: None,
                access_bit_buffer: None,
                master: None,
            });
            Ok(client)
        }
    }
}

fn allocate_mig_reference(
    header: &[u8],
    root_client: Option<RootClient>,
    params: &[u8],
    controls: &rm_control::State,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    let parent = word(header, PARENT);
    if handle == 0 || handle == client.handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if word(params, 8) != 0 {
        return Err(NV_ERR_INVALID_DATA);
    }
    let uuid = controls.mig_instance_uuid().ok_or(NV_ERR_INVALID_STATE)?;
    let reference = match word(header, CLASS) {
        GPU_INSTANCE_REF
            if device
                .subdevice
                .is_some_and(|subdevice| subdevice.handle == parent) =>
        {
            MigReference::Gpu(uuid)
        }
        COMPUTE_INSTANCE_REF
            if device.mig_references.get(&parent) == Some(&MigReference::Gpu(uuid)) =>
        {
            MigReference::Compute {
                parent,
                uuid: controls
                    .mig_compute_instance_uuid()
                    .ok_or(NV_ERR_INVALID_STATE)?,
            }
        }
        _ => return Err(NV_ERR_INVALID_OBJECT_PARENT),
    };
    device.mig_references.insert(handle, reference);
    Ok(client)
}

fn allocate_subdevice_resource(
    header: &[u8],
    root_client: Option<RootClient>,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0 || handle == client.handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let subdevice = device
        .subdevice
        .as_mut()
        .filter(|subdevice| subdevice.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let slot = match word(header, CLASS) {
        NV2081_BINAPI => &mut subdevice.binary_api,
        VIDMEM_ACCESS_BIT_BUFFER => &mut subdevice.access_bit_buffer,
        GF100_SUBDEVICE_MASTER => &mut subdevice.master,
        _ => unreachable!(),
    };
    if slot.is_some() {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    *slot = Some(handle);
    Ok(client)
}

fn allocate_debugger(
    header: &[u8],
    root_client: Option<RootClient>,
    parameters: &[u8],
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let app_client = word(parameters, 4);
    if app_client != 0 && app_client != client.handle {
        return Err(NV_ERR_INVALID_CLIENT);
    }
    if word(parameters, 0) != 0 {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let device = client
        .device
        .as_mut()
        .filter(|device| device.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0 || handle == client.handle || device.owns(handle) {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let target = word(parameters, 8);
    let channel = device
        .device_channels_mut()
        .find(|channel| channel.fifo.object == Some(target))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if channel.debugger.is_some() {
        return Err(NV_ERR_IN_USE);
    }
    channel.debugger = Some(DebuggerSession {
        handle,
        exception_mask: DEBUG_EXCEPTION_MASK_ALL,
    });
    Ok(client)
}

fn allocate_event(
    header: &[u8],
    root_client: Option<RootClient>,
    notify_index: u32,
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    let parent = word(header, PARENT);
    let occupied = handle == 0 || handle == client.handle || device.owns(handle);
    if word(header, CLASS) == NV01_EVENT_OS_EVENT
        && !device
            .subdevice
            .is_some_and(|subdevice| subdevice.handle == parent)
    {
        let channel = device
            .device_channels_mut()
            .find(|channel| channel.fifo.object == Some(parent))
            .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
        // The stock compute object registers subdevice-zero, stall events
        // without an event-data payload.
        let flags =
            NV01_EVENT_SUBDEVICE_SPECIFIC | NV01_EVENT_WITHOUT_EVENT_DATA | NV01_EVENT_CLIENT_RM;
        let notifier = notify_index & !flags;
        if notify_index & flags != flags || !(1..=COMPUTE_EVENT_COUNT as u32).contains(&notifier) {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if occupied {
            return Err(NV_ERR_INVALID_OBJECT_NEW);
        }
        let slot = &mut channel.compute_events[(notifier - 1) as usize];
        if slot.is_some() {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        }
        *slot = Some(RegisteredEvent {
            handle,
            notification: NotificationAction::Repeat,
            notifier,
        });
        return Ok(client);
    }
    let notifier = if word(header, CLASS) == NV01_EVENT_OS_EVENT {
        let flags = NV01_EVENT_SUBDEVICE_SPECIFIC
            | NV01_EVENT_WITHOUT_EVENT_DATA
            | NV01_EVENT_NONSTALL_INTR
            | NV01_EVENT_CLIENT_RM;
        let id = notify_index & !flags;
        if notify_index & flags != flags
            || !matches!(id, NV2080_NOTIFIERS_GRAPHICS | NV2080_NOTIFIERS_CE4)
        {
            log::debug!("Unsupported OS event notifier {notify_index:#x}");
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        id
    } else {
        let id = notify_index & !(NV01_EVENT_CLIENT_RM | NV01_EVENT_NONSTALL_INTR);
        if !matches!(
            id,
            NV2080_NOTIFIERS_POWER_RESUME
                | NV2080_NOTIFIERS_FIFO_EVENT
                | NV2080_NOTIFIERS_NVLINK_UNCONTAINED_ERROR
        ) {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        id
    };
    let subdevice = device
        .subdevice
        .as_mut()
        .filter(|subdevice| subdevice.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let slot = subdevice.event_slot(notifier);
    if slot.is_some_and(|event| event.handle == handle) {
        return Err(NV_ERR_IN_USE);
    }
    if occupied {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let slot = subdevice.event_slot(notifier);
    match *slot {
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            *slot = Some(RegisteredEvent {
                handle,
                notification: NotificationAction::Disabled,
                notifier,
            });
            Ok(client)
        }
    }
}

#[cfg(test)]
mod tests {
    mod fault_method_buffers;
    mod uvm_graphics_context;

    use std::sync::Arc;

    use super::*;
    use crate::fabric::{Hgx, HgxFabric};
    use crate::gpu::fsp::gsp::{
        rm_control, GSP_RM_CONTROL, RPC_HEADER_SIZE, RPC_HEADER_VERSION, RPC_OFFSET, RPC_SIGNATURE,
    };
    use crate::pci::PciIdentity;

    fn allocation_header(client: u32, parent: u32, object: u32) -> [u8; HEADER_SIZE] {
        let mut header = [0; HEADER_SIZE];
        put_word(&mut header, CLIENT, client);
        put_word(&mut header, PARENT, parent);
        put_word(&mut header, OBJECT, object);
        header
    }

    fn client_with_device(client: u32, device: u32) -> RootClient {
        let root = allocate_root(&allocation_header(client, 0, 0), None).unwrap();
        allocate_device(&allocation_header(client, client, device), Some(root)).unwrap()
    }

    fn rpc(function: u32, body: &[u8]) -> Rpc {
        let length = RPC_HEADER_SIZE + body.len();
        let mut data = vec![0; PAGE];
        put_word(&mut data, RPC_OFFSET, RPC_HEADER_VERSION);
        put_word(&mut data, RPC_OFFSET + 4, RPC_SIGNATURE);
        put_word(&mut data, RPC_OFFSET + 8, length as u32);
        put_word(&mut data, RPC_OFFSET + 12, function);
        let start = RPC_OFFSET + RPC_HEADER_SIZE;
        data[start..start + body.len()].copy_from_slice(body);
        Rpc { data, length }
    }

    fn reply_for_test(
        rpc: &Rpc,
        root_client: Option<RootClient>,
        sequence: u32,
    ) -> Option<(Vec<u8>, u32, Option<RootClient>)> {
        reply(
            rpc,
            root_client,
            &HashMap::new(),
            &DmaMappings::default(),
            &rm_control::State::with_wire_layout(Model::RTX_5090, false),
            sequence,
        )
    }

    #[test]
    fn nvlink_error_mask_requires_a_live_subdevice_master() {
        const GET_ERROR_MASK: u32 = 0x90e6_0102;
        const MASK_SIZE: usize = 8;
        let (client, device, subdevice, master) =
            (0xc123_0001, 0xc123_0002, 0xc123_0003, 0xc123_0004);
        let root = allocate_subdevice(
            &allocation_header(client, device, subdevice),
            Some(client_with_device(client, device)),
        )
        .unwrap();
        let mut allocation = allocation_header(client, subdevice, master);
        put_word(&mut allocation, CLASS, GF100_SUBDEVICE_MASTER);
        let request = rpc(super::super::GSP_RM_ALLOC, &allocation);
        let (_, status, updated) = reply_for_test(&request, Some(root.clone()), 1).unwrap();
        assert_eq!(status, NV_OK);
        let mut root = updated.unwrap();

        let model = Model::Gb100;
        let board = Arc::new(HgxFabric::new(Hgx::B200));
        let mut controls = rm_control::State::new(model);
        controls.fabric_endpoint = Some(board.gpu(0));
        let mut body = [0; rm_control::HEADER_SIZE + MASK_SIZE];
        put_word(&mut body, 0, client);
        put_word(&mut body, 4, master);
        put_word(&mut body, 8, GET_ERROR_MASK);
        put_word(&mut body, 16, MASK_SIZE as u32);
        let request = rpc(GSP_RM_CONTROL, &body);
        let mut control = |mut root: Option<RootClient>| {
            rm_control::reply(
                &request,
                model.identity(),
                [0; 3],
                &DmaMappings::default(),
                &mut root,
                &mut controls,
                2,
            )
            .unwrap()
        };
        let (response, status) = control(Some(root.clone()));
        assert_eq!(status, NV_OK);
        let offset = RPC_OFFSET + RPC_HEADER_SIZE + rm_control::HEADER_SIZE;
        assert_eq!(word(&response, offset), 0);
        assert_eq!(
            word(&response, offset + 4),
            crate::fabric::NVLINK_UNCONTAINED_ERROR_MASK
        );
        let (_, status) = control(None);
        assert_eq!(status, NV_ERR_INVALID_CLIENT);
        root.remove_child(master).unwrap();
        let (_, status) = control(Some(root));
        assert_eq!(status, NV_ERR_INVALID_OBJECT_HANDLE);
    }

    #[test]
    fn fabric_gsp_advertises_uvm() {
        const GSP_GET_FEATURES: u32 = 0x2080_3601;
        const FEATURES_SIZE: usize = 72;
        let (client, device, subdevice) = (0xc123_0001, 0xc123_0002, 0xc123_0003);
        let root = allocate_subdevice(
            &allocation_header(client, device, subdevice),
            Some(client_with_device(client, device)),
        )
        .unwrap();
        let mut body = [0; rm_control::HEADER_SIZE + FEATURES_SIZE];
        put_word(&mut body, 0, client);
        put_word(&mut body, 4, subdevice);
        put_word(&mut body, 8, GSP_GET_FEATURES);
        put_word(&mut body, 16, FEATURES_SIZE as u32);
        let request = rpc(GSP_RM_CONTROL, &body);
        let features_offset = RPC_OFFSET + RPC_HEADER_SIZE + rm_control::HEADER_SIZE;

        for layout in [Hgx::H100, Hgx::H200, Hgx::B200, Hgx::B300, Hgx::Gr100] {
            let model = layout.gpu_model();
            let mut state = rm_control::State::new(model);
            state.fabric_endpoint = Some(Arc::new(HgxFabric::new(layout)).gpu(0));
            let (response, status) = rm_control::reply(
                &request,
                model.identity(),
                [0; 3],
                &DmaMappings::default(),
                &mut Some(root.clone()),
                &mut state,
                1,
            )
            .unwrap();
            assert_eq!(status, NV_OK);
            assert_eq!(word(&response, features_offset) & 1, 1);
        }
    }

    #[test]
    fn graphics_queries_require_the_owning_client_and_subdevice() {
        let client = 0xc123_0001;
        let subdevice = 0xc123_0003;
        let root = RootClient {
            handle: client,
            device: Some(Device {
                handle: 0xc123_0002,
                subdevice: Some(Subdevice {
                    handle: subdevice,
                    callback_event: None,
                    nvlink_error_event: None,
                    graphics_event: None,
                    copy_event: None,
                    binary_api: None,
                    access_bit_buffer: None,
                    master: None,
                }),
                vaspace: None,
                private_vaspaces: HashMap::new(),
                channel_groups: HashMap::new(),
                server_directory: None,
                copy_channel: None,
                initialization_channel: None,
                virtual_memory: None,
                registered_memory: HashSet::new(),
                uvm_references: HashMap::new(),
                mig_references: HashMap::new(),
            }),
        };
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 72 + 184,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 88, 0x2080_0a1f);
        put_word(&mut request.data, 96, 184);
        request.data[120..304].fill(0xff);

        for (owner, object, expected) in [
            (client + 1, subdevice, NV_ERR_INVALID_CLIENT),
            (client, subdevice + 1, NV_ERR_INVALID_OBJECT_HANDLE),
            (client, subdevice, NV_OK),
        ] {
            put_word(&mut request.data, 80, owner);
            put_word(&mut request.data, 84, object);
            let (response, status) = rm_control::reply(
                &request,
                PciIdentity::GB202,
                [0; 3],
                &DmaMappings::default(),
                &mut Some(root.clone()),
                &mut rm_control::State::new(crate::gpu::Model::RTX_5090),
                44,
            )
            .unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&response, 56), 256);
            assert_eq!(word(&response, 92), expected);
            assert_eq!(&response[120..304], &[0; 184]);
        }
    }

    #[test]
    fn rejects_invalid_root_allocations_without_allocating_a_client() {
        let client = 0xc123_0001;
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 100, 120);

        for (offset, value, current, expected) in [
            (80, 0, None, 0x23),
            (80, INTERNAL_CLIENT, None, 0x23),
            (84, 1, None, 0x36),
            (88, 1, None, 0x34),
            (100, 119, None, 0x25),
            (104, 2, None, 0x25),
            (80, client, Some(client), 0x17),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let current = current.map(|handle| RootClient {
                handle,
                device: None,
            });
            let (response, status, new_root) =
                reply_for_test(&request, current.clone(), 21).unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected);
            assert_eq!(word(&response, 96), expected);
            assert_eq!(word(&response, 100), 0);
            assert_eq!(new_root, None);
            put_word(&mut request.data, offset, previous);
        }

        put_word(&mut request.data, 92, 0xffff);
        assert!(reply_for_test(&request, None, 21).is_none());
    }

    #[test]
    fn allocates_the_device_under_the_live_root_client() {
        let client = 0xc123_0001;
        let device = 0xc123_0002;
        let root = Some(RootClient {
            handle: client,
            device: None,
        });
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 84, client);
        put_word(&mut request.data, 88, device);
        put_word(&mut request.data, 92, 0x80);
        put_word(&mut request.data, 100, 56);

        let (response, status, updated) = reply_for_test(&request, root.clone(), 22).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 120);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 88), device);
        assert_eq!(word(&response, 96), 0);
        assert_eq!(word(&response, 100), 56);
        assert_eq!(word(&response, 112), 0);
        assert_eq!(word(&response, 116), client);
        assert!(response[120..168].iter().all(|&byte| byte == 0));
        assert_eq!(
            updated,
            Some(RootClient {
                handle: client,
                device: Some(Device {
                    handle: device,
                    subdevice: None,
                    vaspace: None,
                    private_vaspaces: HashMap::new(),
                    channel_groups: HashMap::new(),
                    server_directory: None,
                    copy_channel: None,
                    initialization_channel: None,
                    virtual_memory: None,
                    registered_memory: HashSet::new(),
                    uvm_references: HashMap::new(),
                    mig_references: HashMap::new(),
                }),
            })
        );

        for (offset, value, current, expected_status) in [
            (80, client, None, 0x23),
            (80, client + 7, root.clone(), 0x23),
            (84, 0, root.clone(), 0x36),
            (88, 0, root.clone(), 0x34),
            (88, client, root.clone(), 0x34),
            (88, device, updated.clone(), 0x17),
            (88, device + 1, updated.clone(), 0x1a),
            (100, 55, root.clone(), 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) =
                reply_for_test(&request, current.clone(), 22).unwrap();
            assert_eq!(status, expected_status);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected_status);
            assert_eq!(word(&response, 96), expected_status);
            assert_eq!(updated, None);
            put_word(&mut request.data, offset, previous);
        }
    }

    #[test]
    fn allocates_the_subdevice_under_the_live_device() {
        let client = 0xc123_0001;
        let parent = 0xc123_0002;
        let subdevice = 0xc123_0003;
        let root = RootClient {
            handle: client,
            device: None,
        };
        let with_device = RootClient {
            device: Some(Device {
                handle: parent,
                subdevice: None,
                vaspace: None,
                private_vaspaces: HashMap::new(),
                channel_groups: HashMap::new(),
                server_directory: None,
                copy_channel: None,
                initialization_channel: None,
                virtual_memory: None,
                registered_memory: HashSet::new(),
                uvm_references: HashMap::new(),
                mig_references: HashMap::new(),
            }),
            ..root
        };
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 84, parent);
        put_word(&mut request.data, 88, subdevice);
        put_word(&mut request.data, 92, 0x2080);
        put_word(&mut request.data, 100, 4);

        let (response, status, updated) =
            reply_for_test(&request, Some(with_device.clone()), 23).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 68);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 84), parent);
        assert_eq!(word(&response, 88), subdevice);
        assert_eq!(word(&response, 96), 0);
        assert_eq!(word(&response, 100), 4);
        assert_eq!(word(&response, 112), 0);
        assert_eq!(
            updated
                .as_ref()
                .unwrap()
                .device
                .as_ref()
                .unwrap()
                .subdevice
                .map(|object| object.handle),
            Some(subdevice)
        );

        for (offset, value, current, expected_status) in [
            (80, client, None, 0x23),
            (80, client + 7, Some(with_device.clone()), 0x23),
            (84, parent, Some(root.clone()), 0x36),
            (84, client, Some(with_device.clone()), 0x36),
            (88, 0, Some(with_device.clone()), 0x34),
            (88, client, Some(with_device.clone()), 0x34),
            (88, parent, Some(with_device.clone()), 0x34),
            (88, subdevice, updated.clone(), 0x17),
            (88, subdevice + 1, updated.clone(), 0x1a),
            (100, 3, Some(with_device.clone()), 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) =
                reply_for_test(&request, current.clone(), 23).unwrap();
            assert_eq!(status, expected_status);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected_status);
            assert_eq!(word(&response, 96), expected_status);
            assert_eq!(updated, None);
            put_word(&mut request.data, offset, previous);
        }
    }

    #[test]
    fn registers_resume_event_metadata_under_the_live_subdevice() {
        let client = 0xc123_0001;
        let device = 0xc123_0002;
        let subdevice = 0xc123_0003;
        let event = 0xc123_0004;
        let current = Some(RootClient {
            handle: client,
            device: Some(Device {
                handle: device,
                subdevice: Some(Subdevice {
                    handle: subdevice,
                    callback_event: None,
                    nvlink_error_event: None,
                    graphics_event: None,
                    copy_event: None,
                    binary_api: None,
                    access_bit_buffer: None,
                    master: None,
                }),
                vaspace: None,
                private_vaspaces: HashMap::new(),
                channel_groups: HashMap::new(),
                server_directory: None,
                copy_channel: None,
                initialization_channel: None,
                virtual_memory: None,
                registered_memory: HashSet::new(),
                uvm_references: HashMap::new(),
                mig_references: HashMap::new(),
            }),
        });
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 64,
        };
        put_word(&mut request.data, 60, 103);
        put_word(&mut request.data, 80, client);
        put_word(&mut request.data, 84, subdevice);
        put_word(&mut request.data, 88, event);
        put_word(&mut request.data, 92, 0x7e);
        put_word(&mut request.data, 100, 24);
        put_word(&mut request.data, 124, NV2080_NOTIFIERS_POWER_RESUME);

        let (response, status, updated) = reply_for_test(&request, current.clone(), 24).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 88);
        assert_eq!(word(&response, 88), event);
        assert_eq!(word(&response, 100), 24);
        assert_eq!(word(&response, 112), client);
        assert_eq!(word(&response, 116), 0);
        assert_eq!(word(&response, 120), 0x7e);
        assert_eq!(word(&response, 124), 0x0400_00c2);
        assert_eq!(&response[128..136], &[0; 8]);
        let allocated = updated.clone().unwrap().device.unwrap().subdevice.unwrap();
        assert_eq!(
            allocated.callback_event,
            Some(RegisteredEvent {
                handle: event,
                notification: NotificationAction::Disabled,
                notifier: NV2080_NOTIFIERS_POWER_RESUME,
            })
        );

        for (offset, value, root, expected_status) in [
            (80, client + 1, current.clone(), 0x23),
            (84, device, current.clone(), 0x36),
            (88, device, current.clone(), 0x34),
            (88, event, updated.clone(), 0x17),
            (88, event + 1, updated.clone(), 0x1a),
            (100, 23, current.clone(), 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) = reply_for_test(&request, root.clone(), 24).unwrap();
            assert_eq!(status, expected_status);
            assert_eq!(word(&response, 64), expected_status);
            assert_eq!(word(&response, 96), expected_status);
            assert_eq!(updated, None);
            put_word(&mut request.data, offset, previous);
        }

        let mut control = Rpc {
            data: vec![0; PAGE],
            length: 92,
        };
        put_word(&mut control.data, 60, 76);
        put_word(&mut control.data, 80, client);
        put_word(&mut control.data, 84, subdevice);
        put_word(&mut control.data, 88, 0x2080_0301);
        put_word(&mut control.data, 96, 20);
        put_word(&mut control.data, 120, 194);
        put_word(&mut control.data, 124, 2);
        let dma = DmaMappings::default();
        let send = |request: &Rpc, root: &mut Option<RootClient>| {
            rm_control::reply(
                request,
                PciIdentity::GB202,
                [0; 3],
                &dma,
                root,
                &mut rm_control::State::new(crate::gpu::Model::RTX_5090),
                25,
            )
            .unwrap()
        };

        for (offset, value, mut root, expected_status) in [
            (80, client, current.clone(), 0x40), // No callback is registered.
            (80, client + 1, updated.clone(), 0x23),
            (84, event, updated.clone(), 0x33),
            (96, 19, updated.clone(), 0x25),
            (100, 2, updated.clone(), 0x25), // Serialized parameters.
            (120, 193, updated.clone(), 0x1f),
            (124, 3, updated.clone(), 0x1f),
        ] {
            let previous = root.clone();
            let field = word(&control.data, offset);
            put_word(&mut control.data, offset, value);
            let (_, status) = send(&control, &mut root);
            assert_eq!(status, expected_status);
            assert_eq!(root, previous);
            put_word(&mut control.data, offset, field);
        }

        let mut root = updated;
        let (response, status) = send(&control, &mut root);
        assert_eq!(status, NV_OK);
        assert_eq!(word(&response, 56), 92);
        assert_eq!(word(&response, 64), NV_OK);
        assert_eq!(word(&response, 92), NV_OK);
        assert_eq!(&response[120..140], &control.data[120..140]);

        for (action, expected_status) in [
            (2, 0x40), // Already enabled.
            (1, 0x40), // Must disable before switching.
            (0, NV_OK),
            (0, NV_OK),
            (1, NV_OK),
            (2, 0x40),
        ] {
            put_word(&mut control.data, 124, action);
            let (response, status) = send(&control, &mut root);
            assert_eq!(status, expected_status);
            assert_eq!(word(&response, 92), expected_status);
        }
    }

    #[test]
    fn compute_debugger_and_events_follow_the_owned_compute_object() {
        use super::super::{rm_control, PciIdentity, NV_ERR_NOT_SUPPORTED};
        use rustix::fs::{memfd_create, MemfdFlags};
        use vfio_user::DmaMapFlags;

        let mut dma = DmaMappings::default();
        let method_buffer = std::fs::File::from(
            memfd_create("graphics-method-buffer", MemfdFlags::CLOEXEC).unwrap(),
        );
        method_buffer.set_len(PAGE as u64).unwrap();
        dma.map(
            DmaMapFlags::WRITE,
            0,
            PAGE as u64,
            PAGE as u64,
            Some(method_buffer),
        )
        .unwrap();
        let mut params = [0; copy_channel::PARAMS_SIZE];
        put_word(&mut params, 16, 1);
        put_word(&mut params, 20, 1 << 21);
        for offset in [144, 168, 192] {
            put_word(&mut params, offset + 8, PAGE as u32);
            put_word(&mut params, offset + 16, MEMORY_DESCRIPTOR_FRAMEBUFFER);
        }
        put_word(&mut params, 216, PAGE as u32);
        put_word(&mut params, 224, PAGE as u32);
        put_word(&mut params, 232, MEMORY_DESCRIPTOR_SYSTEM);
        let mut fifo = GpfifoChannel::parse_initialization(3, &params, &dma, Model::Gb110).unwrap();
        fifo.object = Some(4);

        let mut header = [0; HEADER_SIZE];
        put_word(&mut header, CLIENT, 1);
        put_word(&mut header, PARENT, 1);
        put_word(&mut header, OBJECT, 2);
        let mut root = allocate_device(
            &header,
            Some(RootClient {
                handle: 1,
                device: None,
            }),
        )
        .unwrap();
        root.device.as_mut().unwrap().initialization_channel = Some(DeviceChannel {
            fifo,
            address_space: 0,
            subcontext: None,
            context: None,
            compute_preemption: ComputePreemption::WaitForIdle,
            debugger: None,
            compute_events: [None; COMPUTE_EVENT_COUNT],
        });

        put_word(&mut header, PARENT, 2);
        put_word(&mut header, OBJECT, 5);
        put_word(&mut header, CLASS, GT200_DEBUGGER);
        let mut debugger = [0; DEBUGGER_PARAMS_SIZE];
        put_word(&mut debugger, 4, 2);
        put_word(&mut debugger, 8, 4);
        assert_eq!(
            allocate_debugger(&header, Some(root.clone()), &debugger),
            Err(NV_ERR_INVALID_CLIENT)
        );
        put_word(&mut debugger, 4, 1);
        root = allocate_debugger(&header, Some(root), &debugger).unwrap();
        root.set_debug_exception_mask(5, 0x3a).unwrap();
        assert_eq!(root.check_sm_debugger_channel(5, 3), Ok(()));
        assert_eq!(
            root.check_sm_debugger_channel(5, 4),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        let mut client = Some(root.clone());
        let size = 4824;
        let mut request = Rpc {
            data: vec![0; 2 * PAGE],
            length: 72 + size,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 80, root.handle);
        put_word(&mut request.data, 84, 5);
        put_word(&mut request.data, 88, 0x83de_030c);
        put_word(&mut request.data, 96, size as u32);
        for (channel, expected) in [(3, NV_ERR_NOT_SUPPORTED), (4, NV_ERR_INVALID_OBJECT_HANDLE)] {
            put_word(&mut request.data, 120, channel);
            let (reply, status) = rm_control::reply(
                &request,
                PciIdentity::GB202,
                [0; 3],
                &dma,
                &mut client,
                &mut rm_control::State::with_wire_layout(Model::RTX_5090, true),
                19,
            )
            .unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&reply, 92), expected);
        }
        assert_eq!(
            root.set_debug_exception_mask(5, 1 << 16),
            Err(NV_ERR_INVALID_ARGUMENT)
        );

        put_word(&mut header, PARENT, 4);
        put_word(&mut header, OBJECT, 6);
        put_word(&mut header, CLASS, NV01_EVENT_OS_EVENT);
        let selector = NV01_EVENT_SUBDEVICE_SPECIFIC
            | NV01_EVENT_WITHOUT_EVENT_DATA
            | NV01_EVENT_CLIENT_RM
            | 1;
        root = allocate_event(&header, Some(root), selector).unwrap();
        assert_eq!(root.remove_child(6), Ok(()));
        root = allocate_event(&header, Some(root), selector).unwrap();
        assert_eq!(root.remove_child(4), Ok(()));
        assert_eq!(
            root.set_debug_exception_mask(5, 0x3a),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(root.remove_child(6), Err(NV_ERR_INVALID_OBJECT_HANDLE));
        assert_eq!(
            allocate_event(&header, Some(root), selector),
            Err(NV_ERR_INVALID_OBJECT_PARENT)
        );
    }

    #[test]
    fn frees_live_objects_and_descendants_only_for_the_owning_client() {
        let mut root = Some(RootClient {
            handle: 1,
            device: Some(Device {
                handle: 2,
                subdevice: Some(Subdevice {
                    handle: 3,
                    graphics_event: None,
                    copy_event: None,
                    nvlink_error_event: None,
                    callback_event: Some(RegisteredEvent {
                        handle: 4,
                        notification: NotificationAction::Repeat,
                        notifier: NV2080_NOTIFIERS_POWER_RESUME,
                    }),
                    binary_api: None,
                    access_bit_buffer: None,
                    master: None,
                }),
                vaspace: None,
                private_vaspaces: HashMap::new(),
                channel_groups: HashMap::new(),
                server_directory: None,
                copy_channel: None,
                initialization_channel: None,
                virtual_memory: None,
                registered_memory: HashSet::new(),
                uvm_references: HashMap::new(),
                mig_references: HashMap::new(),
            }),
        });
        // A rejected range must not consume the handle for a later valid
        // allocation. On free, the range must no longer resolve.
        let mut allocation = Rpc {
            data: vec![0; PAGE],
            length: super::super::RPC_HEADER_SIZE + HEADER_SIZE,
        };
        let start = super::super::RPC_OFFSET + super::super::RPC_HEADER_SIZE;
        put_word(&mut allocation.data, start + CLIENT, 1);
        put_word(&mut allocation.data, start + PARENT, 2);
        put_word(&mut allocation.data, start + OBJECT, 5);
        put_word(&mut allocation.data, start + CLASS, NV01_MEMORY_VIRTUAL);
        put_word(
            &mut allocation.data,
            start + PARAMS_SIZE,
            VIRTUAL_MEMORY_PARAMS_SIZE as u32,
        );
        let offset = start + HEADER_SIZE;
        allocation.data[offset..offset + 8].copy_from_slice(&GMMU_V3_VA_SIZE.to_le_bytes());
        let (_, status, allocated) = reply_for_test(&allocation, root.clone(), 1).unwrap();
        assert_eq!(status, NV_ERR_INVALID_OFFSET);
        assert_eq!(allocated, None);
        allocation.data[offset..offset + 8].copy_from_slice(&4096u64.to_le_bytes());
        let (response, status, allocated) = reply_for_test(&allocation, root.clone(), 1).unwrap();
        assert_eq!(status, NV_OK);
        assert_eq!(double_word(&response, offset), 4096);
        assert_eq!(double_word(&response, offset + 8), GMMU_V3_VA_SIZE - 1);
        root = allocated;

        put_word(&mut allocation.data, start + PARENT, 3);
        put_word(&mut allocation.data, start + OBJECT, 6);
        put_word(
            &mut allocation.data,
            start + CLASS,
            VIDMEM_ACCESS_BIT_BUFFER,
        );
        put_word(
            &mut allocation.data,
            start + PARAMS_SIZE,
            VIDMEM_ACCESS_BIT_PARAMS_SIZE as u32,
        );
        allocation.data[offset..].fill(0);
        let (response, status, allocated) = reply(
            &allocation,
            root,
            &HashMap::new(),
            &DmaMappings::default(),
            &rm_control::State::with_wire_layout(Model::RTX_5090, true),
            1,
        )
        .unwrap();
        assert_eq!(status, NV_OK);
        assert_eq!(
            &response[offset..offset + VIDMEM_ACCESS_BIT_PARAMS_SIZE],
            &[0; VIDMEM_ACCESS_BIT_PARAMS_SIZE]
        );
        root = allocated;

        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 48,
        };
        put_word(&mut request.data, 60, 10);
        put_word(&mut request.data, 80, 1);

        for (client, parent, object, expected) in [
            (5, 0, 4, NV_ERR_INVALID_CLIENT),
            (1, 3, 4, NV_ERR_INVALID_OBJECT_PARENT),
            (1, 0, 6, NV_OK),
            (1, 0, 6, NV_ERR_INVALID_OBJECT_HANDLE),
            (1, 0, 5, NV_OK),
            (1, 0, 5, NV_ERR_INVALID_OBJECT_HANDLE),
            (1, 0, 2, NV_OK),
            (1, 0, 4, NV_ERR_INVALID_OBJECT_HANDLE),
            (1, 0, 3, NV_ERR_INVALID_OBJECT_HANDLE),
            (1, 0, 1, NV_OK),
            (1, 0, 1, NV_ERR_INVALID_CLIENT),
        ] {
            put_word(&mut request.data, 80, client);
            put_word(&mut request.data, 84, parent);
            put_word(&mut request.data, 88, object);
            let (response, status) = free(&request, &mut root, 1);
            assert_eq!(status, expected);
            assert_eq!(word(&response, 64), expected);
            assert_eq!(word(&response, 92), expected);
        }
        assert_eq!(root, None);
    }
}
