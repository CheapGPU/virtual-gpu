/* SPDX-License-Identifier: MIT */

use std::fs::File;

use rustix::fs::{memfd_create, MemfdFlags};
use vfio_user::DmaMapFlags;

use super::*;
use crate::gpu::fsp::gsp::{
    DUP_OBJECT, GSP_RM_CONTROL, RPC_HEADER_SIZE, RPC_HEADER_VERSION, RPC_OFFSET, RPC_SIGNATURE,
};

const OWNER: u32 = 0xc123_0001;
const OWNER_DEVICE: u32 = 0xc123_0002;
const VASPACE: u32 = 0xc123_0003;
const GROUP: u32 = 0xc123_0004;
const SHARE: u32 = 0xc123_0005;
const CHANNELS: [u32; 2] = [0xc123_0006, 0xc123_0007];
const GRAPHICS_OBJECTS: [u32; 2] = [0xc123_0008, 0xc123_0009];
const REQUESTER: u32 = 0xc124_0001;
const REQUESTER_DEVICE: u32 = 0xc124_0002;
const REQUESTER_SUBDEVICE: u32 = 0xc124_0003;
const RETAINED_GROUP: u32 = 0xc124_0004;
const RETAINED_CHANNELS: [u32; 2] = [0xc124_0005, 0xc124_0006];
const GPU_PROMOTE_CONTEXT: u32 = 0x2080_012b;
const GPU_EVICT_CONTEXT: u32 = 0x2080_012c;
const VA_BASE: u64 = 0x1_0000_0000;
const FB_ADDRESSES: [u64; 3] = [0x20000, 0x24000, 0x28000];
const VA_ADDRESSES: [u64; 3] = [VA_BASE, VA_BASE + 0x2000, VA_BASE + 0x4000];
const BUFFER_IDS: [u16; 3] = [CONTEXT_BUFFER_MAIN, CONTEXT_BUFFER_PATCH, CONTEXT_BUFFER_PM];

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

fn context_params(channel: u32) -> [u8; PROMOTE_CONTEXT_PARAMS_SIZE] {
    let mut params = [0; PROMOTE_CONTEXT_PARAMS_SIZE];
    put_word(&mut params, 0, GRAPHICS_ENGINE_TYPE);
    put_word(&mut params, 12, OWNER);
    put_word(&mut params, 16, channel);
    put_word(&mut params, 40, BUFFER_IDS.len() as u32);
    params
}

fn expected_buffers(addrs: [Option<u64>; 3]) -> ContextBuffers {
    let [main, patch, pm] = std::array::from_fn(|index| ContextBuffer {
        physical_address: FB_ADDRESSES[index],
        virtual_address: addrs[index],
    });
    ContextBuffers {
        main,
        patch,
        pm: Some(pm),
    }
}

struct SharedContext {
    owner: RootClient,
    requester: RootClient,
}

impl SharedContext {
    fn new() -> Self {
        let owner = client_with_device(OWNER, OWNER_DEVICE);
        let mut vaspace = [0; VASPACE_PARAMS_SIZE];
        put_word(&mut vaspace, 4, VASPACE_UVM);
        vaspace[8..16].copy_from_slice(&(16 * PAGE as u64).to_le_bytes());
        vaspace[40..48].copy_from_slice(&VA_BASE.to_le_bytes());
        let owner = allocate_private_vaspace(
            &allocation_header(OWNER, OWNER_DEVICE, VASPACE),
            Some(owner),
            &vaspace,
            1,
        )
        .unwrap();
        let mut group = [0; CHANNEL_GROUP_PARAMS_SIZE];
        put_word(&mut group, 8, VASPACE);
        put_word(&mut group, 12, GRAPHICS_ENGINE_TYPE);
        let owner = allocate_channel_group(
            &allocation_header(OWNER, OWNER_DEVICE, GROUP),
            Some(owner),
            &group,
            2,
        )
        .unwrap();
        let mut owner = allocate_context_share(
            &allocation_header(OWNER, GROUP, SHARE),
            Some(owner),
            &[0; CONTEXT_SHARE_PARAMS_SIZE],
        )
        .unwrap();

        let notifier =
            File::from(memfd_create("uvm-context-notifiers", MemfdFlags::CLOEXEC).unwrap());
        notifier.set_len(PAGE as u64).unwrap();
        let notifier_address = 0x10000u64;
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::WRITE,
            0,
            notifier_address,
            PAGE as u64,
            Some(notifier),
        )
        .unwrap();
        for (index, handle) in CHANNELS.into_iter().enumerate() {
            let mut fifo = [0; copy_channel::PARAMS_SIZE];
            put_word(&mut fifo, 16, 1);
            put_word(&mut fifo, 20, (1 << 21) | ((index as u32) << 8));
            put_word(&mut fifo, 24, SHARE);
            for (descriptor, page) in [(144, 2 * index), (168, 2 * index + 1)] {
                fifo[descriptor..descriptor + 8]
                    .copy_from_slice(&((page * PAGE) as u64).to_le_bytes());
                put_word(&mut fifo, descriptor + 8, PAGE as u32);
                put_word(&mut fifo, descriptor + 16, MEMORY_DESCRIPTOR_FRAMEBUFFER);
            }
            fifo[248..256].copy_from_slice(&(notifier_address + 32 * index as u64).to_le_bytes());
            put_word(&mut fifo, 256, 32);
            put_word(&mut fifo, 264, MEMORY_DESCRIPTOR_SYSTEM);
            owner = allocate_group_channel(
                &allocation_header(OWNER, GROUP, handle),
                Some(owner),
                &fifo,
                &dma,
                Model::RTX_5090,
            )
            .unwrap();
        }

        // UVM retains the owner's GPFIFO channels through a duplicate of their RM group.
        let mut requester = Some(
            allocate_subdevice(
                &allocation_header(REQUESTER, REQUESTER_DEVICE, REQUESTER_SUBDEVICE),
                Some(client_with_device(REQUESTER, REQUESTER_DEVICE)),
            )
            .unwrap(),
        );
        let mut dup = [0; 28];
        for (index, value) in [REQUESTER, REQUESTER_DEVICE, RETAINED_GROUP, OWNER, GROUP]
            .into_iter()
            .enumerate()
        {
            put_word(&mut dup, 4 * index, value);
        }
        assert_eq!(
            duplicate_object(&rpc(DUP_OBJECT, &dup), &mut requester, Some(&owner), 0).1,
            NV_OK
        );
        let mut clients = HashMap::from([(OWNER, owner)]);
        for (retained, channel) in RETAINED_CHANNELS.into_iter().zip(CHANNELS) {
            let mut params = [0; UVM_CHANNEL_RETAINER_PARAMS_SIZE];
            put_word(&mut params, 0, OWNER);
            put_word(&mut params, 4, channel);
            requester = Some(
                retain_uvm_channel(
                    &allocation_header(REQUESTER, RETAINED_GROUP, retained),
                    requester,
                    &params,
                    &clients,
                )
                .unwrap(),
            );
        }
        Self {
            owner: clients.remove(&OWNER).unwrap(),
            requester: requester.unwrap(),
        }
    }

    fn promote(&mut self) {
        let mut params = context_params(CHANNELS[0]);
        for (entry, index) in params[48..]
            .chunks_exact_mut(CONTEXT_ENTRY_SIZE)
            .zip([2, 0, 1])
        {
            entry[..8].copy_from_slice(&FB_ADDRESSES[index].to_le_bytes());
            entry[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
            put_word(entry, 24, CONTEXT_FB_UNCACHED);
            entry[28..30].copy_from_slice(&BUFFER_IDS[index].to_le_bytes());
            entry[30..32].copy_from_slice(&[1, 1]); // The UVM client supplies virtual addresses later.
        }
        assert_eq!(
            self.owner
                .promote_graphics_context(&params, Model::RTX_5090),
            Ok(())
        );
    }

    fn bind(&mut self) {
        let mut params = context_params(CHANNELS[0]);
        for (entry, index) in params[48..]
            .chunks_exact_mut(CONTEXT_ENTRY_SIZE)
            .zip([1, 2, 0])
        {
            entry[8..16].copy_from_slice(&VA_ADDRESSES[index].to_le_bytes());
            entry[28..30].copy_from_slice(&BUFFER_IDS[index].to_le_bytes());
        }
        assert_eq!(self.control(GPU_PROMOTE_CONTEXT, &params), NV_OK);
    }

    fn evict(&mut self, channel: u32) -> u32 {
        let mut params = [0; 20];
        put_word(&mut params, 0, GRAPHICS_ENGINE_TYPE);
        put_word(&mut params, 4, REQUESTER);
        put_word(&mut params, 12, OWNER);
        put_word(&mut params, 16, channel);
        self.control(GPU_EVICT_CONTEXT, &params)
    }

    fn control(&mut self, command: u32, params: &[u8]) -> u32 {
        let mut body = vec![0; rm_control::HEADER_SIZE + params.len()];
        put_word(&mut body, 0, REQUESTER);
        put_word(&mut body, 4, REQUESTER_SUBDEVICE);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, params.len() as u32);
        body[rm_control::HEADER_SIZE..].copy_from_slice(params);
        let request = rpc(GSP_RM_CONTROL, &body);
        assert_eq!(
            rm_control::context_control_clients(&request),
            Some((REQUESTER, OWNER))
        );
        let (reply, status) = rm_control::context_control_reply(
            &request,
            Some(&self.requester),
            Some(&mut self.owner),
            1,
        );
        assert_eq!(word(&reply, RPC_OFFSET + RPC_HEADER_SIZE + 12), status);
        status
    }

    fn context(&self) -> ContextBuffers {
        self.owner.device.as_ref().unwrap().channel_groups[&GROUP].subcontexts[0]
            .unwrap()
            .context
            .unwrap()
    }
}

#[test]
fn uvm_binds_main_patch_and_pm_virtual_addresses_to_their_own_buffers() {
    let mut shared = SharedContext::new();
    shared.promote();
    assert_eq!(shared.context(), expected_buffers([None; 3]));
    shared.bind();
    assert_eq!(shared.context(), expected_buffers(VA_ADDRESSES.map(Some)));
}

#[test]
fn evicting_a_shared_uvm_context_waits_for_the_last_enabled_channel() {
    let mut shared = SharedContext::new();
    shared.promote();
    shared.bind();
    for (channel, object) in CHANNELS.into_iter().zip(GRAPHICS_OBJECTS) {
        shared.owner = allocate_graphics_object(
            &allocation_header(OWNER, channel, object),
            Some(shared.owner),
            &[],
        )
        .unwrap();
    }
    assert_eq!(shared.owner.schedule_group(GROUP, true), Ok(()));
    let bound = expected_buffers(VA_ADDRESSES.map(Some));
    assert_eq!(shared.evict(CHANNELS[0]), NV_ERR_INVALID_STATE);
    assert_eq!(shared.context(), bound);

    shared.owner.channel_mut(CHANNELS[0]).unwrap().enabled = false;
    assert_eq!(shared.evict(CHANNELS[0]), NV_OK);
    assert_eq!(shared.context(), bound);

    assert_eq!(shared.owner.schedule_group(GROUP, false), Ok(()));
    assert_eq!(shared.evict(CHANNELS[1]), NV_OK);
    assert_eq!(shared.context(), expected_buffers([None; 3]));
}
