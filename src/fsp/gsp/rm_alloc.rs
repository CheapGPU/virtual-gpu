/* SPDX-License-Identifier: MIT */

use super::{
    put_word, word, Rpc, INTERNAL_CLIENT, INTERNAL_DEVICE, INTERNAL_SUBDEVICE,
    NV_ERR_INSUFFICIENT_RESOURCES, NV_ERR_INVALID_ARGUMENT, NV_ERR_INVALID_CLIENT,
    NV_ERR_INVALID_DATA, NV_ERR_INVALID_OBJECT_HANDLE, NV_OK, RPC_SEQUENCE,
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
const NV01_EVENT_KERNEL_CALLBACK_EX: u32 = 0x7e;
const NV01_DEVICE_0: u32 = 0x80;
const NV20_SUBDEVICE_0: u32 = 0x2080;
const ROOT_PARAMS_SIZE: usize = 120;
const DEVICE_PARAMS_SIZE: usize = 56;
const SUBDEVICE_PARAMS_SIZE: usize = 4;
const DEVICE_SHARE_CLIENT: usize = 4;
const CALLBACK_EVENT_PARAMS_SIZE: usize = 24;
const EVENT_CLASS: usize = 8;
const EVENT_NOTIFY_INDEX: usize = 12;
const NV01_EVENT_CLIENT_RM: u32 = 0x0400_0000;
const NV2080_NOTIFIERS_POWER_RESUME: u32 = 194;
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_INVALID_OBJECT_NEW: u32 = 0x34;
const NV_ERR_INVALID_OBJECT_PARENT: u32 = 0x36;
const NV_ERR_INVALID_STATE: u32 = 0x40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RootClient {
    pub(super) handle: u32,
    device: Option<Device>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Device {
    handle: u32,
    subdevice: Option<Subdevice>,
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

    pub(super) fn set_resume_notification(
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
        if notifier != NV2080_NOTIFIERS_POWER_RESUME {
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
    let parameter_size = match class {
        NV01_ROOT => ROOT_PARAMS_SIZE,
        NV01_DEVICE_0 => DEVICE_PARAMS_SIZE,
        NV20_SUBDEVICE_0 => SUBDEVICE_PARAMS_SIZE,
        NV01_EVENT_KERNEL_CALLBACK_EX => CALLBACK_EVENT_PARAMS_SIZE,
        _ => {
            let sequence = word(&rpc.data, RPC_SEQUENCE);
            log::debug!(
                "GSP awaiting handler for RM allocation class {class:#06x}, sequence {sequence}"
            );
            return None;
        }
    };

    // The driver declares the full parameter structure and sends the fixed
    // header with the requested handles.
    let allocation = if !parameters.is_empty()
        || word(header, PARAMS_SIZE) as usize != parameter_size
        || word(header, FLAGS) != 0
    {
        Err(NV_ERR_INVALID_DATA)
    } else {
        match class {
            NV01_ROOT => allocate_root(header, root_client),
            NV01_DEVICE_0 => allocate_device(header, root_client),
            NV20_SUBDEVICE_0 => allocate_subdevice(header, root_client),
            NV01_EVENT_KERNEL_CALLBACK_EX => allocate_callback_event(header, root_client),
            _ => unreachable!(),
        }
    };

    let mut body = [0; HEADER_SIZE + ROOT_PARAMS_SIZE];
    body[..STATUS].copy_from_slice(&header[..STATUS]);
    match allocation {
        Ok(client) => {
            put_word(&mut body, PARAMS_SIZE, parameter_size as u32);
            let params = &mut body[HEADER_SIZE..HEADER_SIZE + parameter_size];
            match class {
                NV01_ROOT => put_word(params, 0, client.handle),
                NV01_DEVICE_0 => {
                    // The fixture exposes device zero with default VA options.
                    put_word(params, DEVICE_SHARE_CLIENT, client.handle);
                }
                NV20_SUBDEVICE_0 => {
                    // The single GPU has subDeviceId zero.
                }
                NV01_EVENT_KERNEL_CALLBACK_EX => {
                    // CPU-RM owns the suspend-resume callback. GSP registers
                    // its notification metadata with the callback data left zero.
                    put_word(params, 0, client.handle);
                    put_word(params, EVENT_CLASS, NV01_EVENT_KERNEL_CALLBACK_EX);
                    put_word(
                        params,
                        EVENT_NOTIFY_INDEX,
                        NV2080_NOTIFIERS_POWER_RESUME | NV01_EVENT_CLIENT_RM,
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
            });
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
    if handle == 0 || handle == client.handle || handle == device.handle {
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
) -> Result<RootClient, u32> {
    let mut client = root_client
        .filter(|root| root.handle == word(header, CLIENT))
        .ok_or(NV_ERR_INVALID_CLIENT)?;
    let device = client.device.as_mut().ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let subdevice = device
        .subdevice
        .as_mut()
        .filter(|subdevice| subdevice.handle == word(header, PARENT))
        .ok_or(NV_ERR_INVALID_OBJECT_PARENT)?;
    let handle = word(header, OBJECT);
    if handle == 0
        || handle == client.handle
        || handle == device.handle
        || handle == subdevice.handle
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
            });
            Ok(client)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dma::DmaMappings;
    use crate::fsp::gsp::{rm_control, PAGE};
    use crate::pci::PciIdentity;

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
                &mut rm_control::State::default(),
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
            let (response, status, new_root) = reply(&request, current, 21).unwrap();
            assert_eq!(status, expected);
            assert_eq!(word(&response, 56), 64);
            assert_eq!(word(&response, 64), expected);
            assert_eq!(word(&response, 96), expected);
            assert_eq!(word(&response, 100), 0);
            assert_eq!(new_root, None);
            put_word(&mut request.data, offset, previous);
        }

        put_word(&mut request.data, 92, 0xffff);
        assert!(reply(&request, None, 21).is_none());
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

        let (response, status, updated) = reply(&request, root, 22).unwrap();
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
                    subdevice: None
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
            let (response, status, updated) = reply(&request, current, 22).unwrap();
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

        let (response, status, updated) = reply(&request, Some(with_device), 23).unwrap();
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
            let (response, status, updated) = reply(&request, current, 23).unwrap();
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

        let (response, status, updated) = reply(&request, current, 24).unwrap();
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
                notification: NotificationAction::Disabled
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
            let (response, status, updated) = reply(&request, root, 24).unwrap();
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
                &mut rm_control::State::default(),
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
                    }),
                }),
            }),
        });
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 48,
        };
        put_word(&mut request.data, 60, 10);
        put_word(&mut request.data, 80, 1);

        for (client, parent, object, expected) in [
            (5, 0, 4, NV_ERR_INVALID_CLIENT),
            (1, 3, 4, NV_ERR_INVALID_OBJECT_PARENT),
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
