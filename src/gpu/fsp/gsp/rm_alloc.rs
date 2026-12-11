/* SPDX-License-Identifier: MIT */

use crate::dma::DmaMappings;
use crate::gpu::bar2::VirtualDirectory;
use crate::gpu::Model;

use super::copy_channel::{self, CopyChannel};
use super::global_va::GlobalDirectory;
use super::{
    double_word, put_word, word, Rpc, GMMU_V3_VA_SIZE, INTERNAL_CLIENT, INTERNAL_DEVICE,
    INTERNAL_SUBDEVICE, NV_ERR_INSUFFICIENT_RESOURCES, NV_ERR_INVALID_ARGUMENT,
    NV_ERR_INVALID_CLIENT, NV_ERR_INVALID_DATA, NV_ERR_INVALID_OBJECT_HANDLE, NV_OK, RPC_SEQUENCE,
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
const NV01_EVENT_KERNEL_CALLBACK_EX: u32 = 0x7e;
const NV01_DEVICE_0: u32 = 0x80;
const NV20_SUBDEVICE_0: u32 = 0x2080;
const NV40_I2C: u32 = 0x402c;
const FERMI_VASPACE_A: u32 = 0x90f1;
const ROOT_PARAMS_SIZE: usize = 120;
const DEVICE_PARAMS_SIZE: usize = 56;
const SUBDEVICE_PARAMS_SIZE: usize = 4;
const DEVICE_SHARE_CLIENT: usize = 4;
const CALLBACK_EVENT_PARAMS_SIZE: usize = 24;
const VASPACE_PARAMS_SIZE: usize = 56;
const VASPACE_INDEX_GPU_DEVICE: u32 = 3;
const EVENT_CLASS: usize = 8;
const EVENT_NOTIFY_INDEX: usize = 12;
const NV01_EVENT_CLIENT_RM: u32 = 0x0400_0000;
const NV2080_NOTIFIERS_POWER_RESUME: u32 = 194;
const NV2080_NOTIFIERS_FIFO_EVENT: u32 = 35;
const NV01_EVENT_NONSTALL_INTR: u32 = 0x0800_0000;
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_INVALID_LIMIT: u32 = 0x2e;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const NV_ERR_INVALID_OBJECT_PARENT: u32 = 0x36;
const NV_ERR_INVALID_OFFSET: u32 = 0x37;
const NV_ERR_INVALID_STATE: u32 = 0x40;
const NV_ERR_INVALID_CLASS: u32 = 0x22;
const VOLTA_CHANNEL_GPFIFO_A: u32 = 0xc36f;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RootClient {
    pub(super) handle: u32,
    device: Option<Device>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Device {
    handle: u32,
    subdevice: Option<Subdevice>,
    vaspace: Option<u32>,
    server_directory: Option<GlobalDirectory>,
    copy_channel: Option<CopyChannel>,
    virtual_memory: Option<VirtualMemory>,
}

impl Device {
    fn has_virtual_memory(&self, handle: u32) -> bool {
        self.virtual_memory
            .is_some_and(|memory| memory.handle == handle)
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
    callback_event: Option<CallbackEvent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CallbackEvent {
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
    pub(super) fn has_subdevice(&self, handle: u32) -> bool {
        self.device
            .and_then(|device| device.subdevice)
            .is_some_and(|subdevice| subdevice.handle == handle)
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
        if device.vaspace == Some(handle) {
            device.vaspace = None;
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
            return Ok(());
        }
        if subdevice
            .callback_event
            .is_some_and(|event| event.handle == handle)
        {
            subdevice.callback_event = None;
            return Ok(());
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    pub(super) fn copy_channel(&self) -> Option<CopyChannel> {
        self.device.and_then(|device| device.copy_channel)
    }

    pub(super) fn copy_channel_for_token(
        &mut self,
        token: u32,
    ) -> Option<(&mut CopyChannel, VirtualDirectory)> {
        let device = self.device.as_mut()?;
        let directory = device.server_directory?.root()?;
        let channel = device.copy_channel.as_mut()?;
        (channel.enabled && channel.token() == token).then_some((channel, directory))
    }

    pub(super) fn copy_channel_mut(&mut self, handle: u32) -> Result<&mut CopyChannel, u32> {
        self.device
            .as_mut()
            .and_then(|device| device.copy_channel.as_mut())
            .filter(|channel| channel.handle == handle)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    pub(super) fn set_vaspace_directory(
        &mut self,
        handle: u32,
        directory: GlobalDirectory,
    ) -> Result<(), u32> {
        let device = self
            .device
            .as_mut()
            .filter(|device| device.vaspace == Some(handle))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        // CPU-RM releases its alias after the device VA handoff.
        device.server_directory = Some(directory);
        Ok(())
    }

    pub(super) fn set_notification(
        &mut self,
        subdevice: u32,
        notifier: u32,
        action: u32,
    ) -> Result<(), u32> {
        let event = self
            .device
            .as_mut()
            .and_then(|device| device.subdevice.as_mut())
            .filter(|object| object.handle == subdevice)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?
            .callback_event
            .as_mut()
            .ok_or(NV_ERR_INVALID_STATE)?;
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

pub(super) fn reply(
    rpc: &Rpc,
    root_client: Option<RootClient>,
    dma: &DmaMappings,
    model: Model,
    status_sequence: u32,
) -> Option<(Vec<u8>, u32, Option<RootClient>)> {
    let Some((header, parameters)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
            None,
        ));
    };
    let class = word(header, CLASS);
    let channel_class = model.copy_channel_class();
    let copy_object_class = model.copy_object_class();
    let parameter_size = match class {
        NV01_ROOT => ROOT_PARAMS_SIZE,
        NV01_MEMORY_VIRTUAL => VIRTUAL_MEMORY_PARAMS_SIZE,
        NV01_DEVICE_0 => DEVICE_PARAMS_SIZE,
        NV20_SUBDEVICE_0 => SUBDEVICE_PARAMS_SIZE,
        NV40_I2C | NV04_DISPLAY_COMMON => 0,
        NV01_EVENT_KERNEL_CALLBACK_EX => CALLBACK_EVENT_PARAMS_SIZE,
        FERMI_VASPACE_A => VASPACE_PARAMS_SIZE,
        class if class == channel_class || class == VOLTA_CHANNEL_GPFIFO_A => {
            copy_channel::PARAMS_SIZE
        }
        class if class == copy_object_class => copy_channel::COPY_OBJECT_PARAMS_SIZE,
        _ => {
            let sequence = word(&rpc.data, RPC_SEQUENCE);
            log::debug!(
                "GSP awaiting handler for RM allocation class {class:#06x}, sequence {sequence}"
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
            NV40_I2C | NV04_DISPLAY_COMMON => reject_display_allocation(header, root_client),
            NV01_EVENT_KERNEL_CALLBACK_EX => {
                let notify_index = word(queue_parameters, EVENT_NOTIFY_INDEX);
                allocate_callback_event(header, root_client, notify_index)
            }
            FERMI_VASPACE_A if word(queue_parameters, 0) == VASPACE_INDEX_GPU_DEVICE => {
                allocate_vaspace(header, root_client)
            }
            FERMI_VASPACE_A => Err(super::NV_ERR_NOT_SUPPORTED),
            class if class == channel_class || class == VOLTA_CHANNEL_GPFIFO_A => {
                allocate_copy_channel(header, root_client, queue_parameters, dma, model)
            }
            class if class == copy_object_class => {
                allocate_copy_object(header, root_client, queue_parameters)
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
                NV20_SUBDEVICE_0 => {
                    // The single GPU has subDeviceId zero.
                }
                class if class == channel_class || class == copy_object_class => {
                    params.copy_from_slice(&queue_parameters[..parameter_size]);
                }
                FERMI_VASPACE_A => {
                    // CPU-RM acquires this alias to publish the device's
                    // shared page-directory descriptors.
                    put_word(params, 0, VASPACE_INDEX_GPU_DEVICE);
                }
                NV01_EVENT_KERNEL_CALLBACK_EX => {
                    // The callback pointer belongs to the guest kernel.
                    put_word(params, 0, client.handle);
                    put_word(params, EVENT_CLASS, NV01_EVENT_KERNEL_CALLBACK_EX);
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
                server_directory: None,
                copy_channel: None,
                virtual_memory: None,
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
        || device.vaspace == Some(handle)
        || device.subdevice.is_some_and(|subdevice| {
            subdevice.handle == handle
                || subdevice
                    .callback_event
                    .is_some_and(|event| event.handle == handle)
        })
        || device
            .copy_channel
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
    if word(header, CLASS) != model.copy_channel_class()
        || word(params, 128) != copy_channel::ENGINE_TYPE
    {
        return Err(NV_ERR_INVALID_CLASS);
    }
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || device.has_virtual_memory(handle)
        || device.vaspace == Some(handle)
        || device.subdevice.is_some_and(|subdevice| {
            subdevice.handle == handle
                || subdevice
                    .callback_event
                    .is_some_and(|event| event.handle == handle)
        })
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    if device.copy_channel.is_some() {
        return Err(NV_ERR_INSUFFICIENT_RESOURCES);
    }
    if device.server_directory.is_none() {
        return Err(NV_ERR_INVALID_STATE);
    }
    device.copy_channel = Some(CopyChannel::from_params(handle, params, dma, model)?);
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
    let device = client.device.as_ref().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || handle == parent
        || device.has_virtual_memory(handle)
        || device.vaspace == Some(handle)
        || device
            .subdevice
            .is_some_and(|subdevice| subdevice.handle == handle)
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    let channel = client.copy_channel_mut(parent)?;
    if channel.object.is_some() {
        return Err(NV_ERR_IN_USE);
    }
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
        || device.subdevice.is_some_and(|subdevice| {
            subdevice.handle == handle
                || subdevice
                    .callback_event
                    .is_some_and(|event| event.handle == handle)
        })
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
        || device.vaspace == Some(handle)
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
            });
            Ok(client)
        }
    }
}

fn allocate_callback_event(
    header: &[u8],
    root_client: Option<RootClient>,
    notify_index: u32,
) -> Result<RootClient, u32> {
    let notifier = notify_index & !(NV01_EVENT_CLIENT_RM | NV01_EVENT_NONSTALL_INTR);
    if !matches!(
        notifier,
        NV2080_NOTIFIERS_POWER_RESUME | NV2080_NOTIFIERS_FIFO_EVENT
    ) {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    let virtual_memory_handle_in_use = device.has_virtual_memory(handle);
    let subdevice = device
        .subdevice
        .as_mut()
        .filter(|subdevice| subdevice.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || handle == subdevice.handle
        || virtual_memory_handle_in_use
        || device.vaspace == Some(handle)
    {
        return Err(NV_ERR_INVALID_OBJECT_NEW);
    }
    match subdevice.callback_event {
        Some(event) if event.handle == handle => Err(NV_ERR_IN_USE),
        Some(_) => Err(NV_ERR_INSUFFICIENT_RESOURCES),
        None => {
            subdevice.callback_event = Some(CallbackEvent {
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
    use super::*;
    use crate::gpu::fsp::gsp::{rm_control, PAGE};
    use crate::gpu::pci::PciIdentity;

    fn reply_for_test(
        rpc: &Rpc,
        root_client: Option<RootClient>,
        sequence: u32,
    ) -> Option<(Vec<u8>, u32, Option<RootClient>)> {
        reply(
            rpc,
            root_client,
            &DmaMappings::default(),
            Model::Gb202,
            sequence,
        )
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
                }),
                vaspace: None,
                server_directory: None,
                copy_channel: None,
                virtual_memory: None,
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
                &mut Some(root),
                &mut rm_control::State::new(crate::gpu::Model::Gb202),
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
            let (response, status, new_root) = reply_for_test(&request, current, 21).unwrap();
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

        let (response, status, updated) = reply_for_test(&request, root, 22).unwrap();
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
                    server_directory: None,
                    copy_channel: None,
                    virtual_memory: None,
                }),
            })
        );

        for (offset, value, current, expected_status) in [
            (80, client, None, 0x23),
            (80, client + 7, root, 0x23),
            (84, 0, root, 0x36),
            (88, 0, root, 0x34),
            (88, client, root, 0x34),
            (88, device, updated, 0x17),
            (88, device + 1, updated, 0x1a),
            (100, 55, root, 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) = reply_for_test(&request, current, 22).unwrap();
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
                server_directory: None,
                copy_channel: None,
                virtual_memory: None,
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

        let (response, status, updated) = reply_for_test(&request, Some(with_device), 23).unwrap();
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
                .unwrap()
                .device
                .unwrap()
                .subdevice
                .map(|object| object.handle),
            Some(subdevice)
        );

        for (offset, value, current, expected_status) in [
            (80, client, None, 0x23),
            (80, client + 7, Some(with_device), 0x23),
            (84, parent, Some(root), 0x36),
            (84, client, Some(with_device), 0x36),
            (88, 0, Some(with_device), 0x34),
            (88, client, Some(with_device), 0x34),
            (88, parent, Some(with_device), 0x34),
            (88, subdevice, updated, 0x17),
            (88, subdevice + 1, updated, 0x1a),
            (100, 3, Some(with_device), 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) = reply_for_test(&request, current, 23).unwrap();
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
                }),
                vaspace: None,
                server_directory: None,
                copy_channel: None,
                virtual_memory: None,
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

        let (response, status, updated) = reply_for_test(&request, current, 24).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 88);
        assert_eq!(word(&response, 88), event);
        assert_eq!(word(&response, 100), 24);
        assert_eq!(word(&response, 112), client);
        assert_eq!(word(&response, 116), 0);
        assert_eq!(word(&response, 120), 0x7e);
        assert_eq!(word(&response, 124), 0x0400_00c2);
        assert_eq!(&response[128..136], &[0; 8]);
        let allocated = updated.unwrap().device.unwrap().subdevice.unwrap();
        assert_eq!(
            allocated.callback_event,
            Some(CallbackEvent {
                handle: event,
                notification: NotificationAction::Disabled,
                notifier: NV2080_NOTIFIERS_POWER_RESUME,
            })
        );

        for (offset, value, root, expected_status) in [
            (80, client + 1, current, 0x23),
            (84, device, current, 0x36),
            (88, device, current, 0x34),
            (88, event, updated, 0x17),
            (88, event + 1, updated, 0x1a),
            (100, 23, current, 0x25),
        ] {
            let previous = word(&request.data, offset);
            put_word(&mut request.data, offset, value);
            let (response, status, updated) = reply_for_test(&request, root, 24).unwrap();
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
                &mut rm_control::State::new(crate::gpu::Model::Gb202),
                25,
            )
            .unwrap()
        };

        for (offset, value, mut root, expected_status) in [
            (80, client, current, 0x40), // No callback is registered.
            (80, client + 1, updated, 0x23),
            (84, event, updated, 0x33),
            (96, 19, updated, 0x25),
            (100, 2, updated, 0x25), // Serialized parameters.
            (120, 193, updated, 0x1f),
            (124, 3, updated, 0x1f),
        ] {
            let previous = root;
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
    fn frees_live_objects_and_descendants_only_for_the_owning_client() {
        let mut root = Some(RootClient {
            handle: 1,
            device: Some(Device {
                handle: 2,
                subdevice: Some(Subdevice {
                    handle: 3,
                    callback_event: Some(CallbackEvent {
                        handle: 4,
                        notification: NotificationAction::Repeat,
                        notifier: NV2080_NOTIFIERS_POWER_RESUME,
                    }),
                }),
                vaspace: None,
                server_directory: None,
                copy_channel: None,
                virtual_memory: None,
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
        let (_, status, allocated) = reply_for_test(&allocation, root, 1).unwrap();
        assert_eq!(status, NV_ERR_INVALID_OFFSET);
        assert_eq!(allocated, None);
        allocation.data[offset..offset + 8].copy_from_slice(&4096u64.to_le_bytes());
        let (response, status, allocated) = reply_for_test(&allocation, root, 1).unwrap();
        assert_eq!(status, NV_OK);
        assert_eq!(double_word(&response, offset), 4096);
        assert_eq!(double_word(&response, offset + 8), GMMU_V3_VA_SIZE - 1);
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
