/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::os::unix::fs::FileExt;

use rustix::fs::{memfd_create, MemfdFlags};
use vfio_user::DmaMapFlags;

use super::*;
use crate::gpu::bar2::Bar2;
use crate::gpu::fsp::gsp::{
    Gsp, COMMAND_QUEUE_HEAD, COMMAND_QUEUE_TAIL, DMA_COHERENT_SYSTEM, GSP_RM_ALLOC,
    LIBOS_ENTRY_SIZE, NV_ERR_BUFFER_TOO_SMALL, NV_OK, RMARGS_ID, RPC_HEADER_VERSION, RPC_SIGNATURE,
    STATUS_QUEUE_HEAD, STATUS_QUEUE_TAIL,
};

mod initialization;
mod resource_lifecycle;

const BASE: u64 = 0x1_0040_0000;
const RMARGS: usize = PAGE;
const PAGE_TABLE: usize = 2 * PAGE;
const COMMAND_HEADER: usize = 3 * PAGE;
const RING_ENTRIES: usize = 22;
const STATUS_HEADER: usize = COMMAND_HEADER + (RING_ENTRIES + 1) * PAGE;
const GUEST_BYTES: usize = STATUS_HEADER + (RING_ENTRIES + 1) * PAGE;
const CLIENT: u32 = 0xc123_0001;
const DEVICE: u32 = 0xc123_0002;
const SUBDEVICE: u32 = 0xc123_0003;
const GR_GET_GLOBAL_SM_ORDER: u32 = 0x2080_0a22;

struct RubinGuest {
    memory: File,
    dma: DmaMappings,
    gsp: Gsp,
}

impl RubinGuest {
    fn boot() -> Self {
        let memory = File::from(memfd_create("gr100-msgq-guest", MemfdFlags::CLOEXEC).unwrap());
        memory.set_len(GUEST_BYTES as u64).unwrap();
        let mut dma = DmaMappings::default();
        dma.map(
            DmaMapFlags::READ | DmaMapFlags::WRITE,
            0,
            BASE,
            GUEST_BYTES as u64,
            Some(memory.try_clone().unwrap()),
        )
        .unwrap();

        let mut args = [0; 256];
        args[..4].copy_from_slice(b"FMC ");
        args[92] = 1; // Boot GSP-RM.
        put_word(&mut args, 128, DMA_COHERENT_SYSTEM);
        args[136..144].copy_from_slice(&BASE.to_le_bytes());

        let mut libos = [0; LIBOS_ENTRY_SIZE];
        libos[..8].copy_from_slice(&RMARGS_ID.to_le_bytes());
        libos[8..16].copy_from_slice(&(BASE + RMARGS as u64).to_le_bytes());
        libos[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
        libos[24..26].copy_from_slice(&[1, 1]); // Contiguous system memory.
        memory.write_all_at(&libos, 0).unwrap();

        let mut rmargs = [0; 200];
        rmargs[..4].copy_from_slice(b"GSP ");
        rmargs[24..32].copy_from_slice(&(BASE + PAGE_TABLE as u64).to_le_bytes());
        rmargs[32..40].copy_from_slice(&(PAGE as u64).to_le_bytes());
        rmargs[40..48].copy_from_slice(&((STATUS_HEADER - PAGE_TABLE) as u64).to_le_bytes());
        put_word(&mut rmargs, 68, ((GUEST_BYTES - PAGE_TABLE) / PAGE) as u32);
        memory.write_all_at(&rmargs, RMARGS as u64).unwrap();
        for (index, offset) in (PAGE_TABLE..GUEST_BYTES).step_by(PAGE).enumerate() {
            let address = BASE + offset as u64;
            memory
                .write_all_at(&address.to_le_bytes(), (PAGE_TABLE + index * 8) as u64)
                .unwrap();
        }
        let mut header = [0; 32];
        put_word(&mut header, 0, 2); // MSGQ 2.0.
        put_word(&mut header, 4, ((RING_ENTRIES + 1) * PAGE) as u32);
        put_word(&mut header, 8, PAGE as u32);
        put_word(&mut header, 12, RING_ENTRIES as u32);
        put_word(&mut header, 16, PAGE as u32);
        memory.write_all_at(&header, COMMAND_HEADER as u64).unwrap();

        let model = Model::Gr100;
        let framebuffer =
            File::from(memfd_create("gr100-msgq-framebuffer", MemfdFlags::CLOEXEC).unwrap());
        framebuffer.set_len(model.framebuffer_bytes()).unwrap();
        let gsp = Gsp::boot(
            &args,
            &dma,
            model,
            model.identity(),
            Bar2::new(framebuffer, model),
        )
        .unwrap();
        Self { memory, dma, gsp }
    }

    fn write_command(&self, start: u32, record: &[u8]) -> u32 {
        assert!(record.len().is_multiple_of(PAGE));
        for (page, bytes) in record.chunks_exact(PAGE).enumerate() {
            let slot = (start as usize + page) % RING_ENTRIES;
            let offset = COMMAND_HEADER + (slot + 1) * PAGE;
            self.memory.write_all_at(bytes, offset as u64).unwrap();
        }
        start + (record.len() / PAGE) as u32
    }

    fn ring_doorbell(&mut self, head: u32) {
        assert!(self.gsp.write(COMMAND_QUEUE_HEAD, head, &self.dma));
    }

    fn submit_with_reply(&mut self, record: &[u8]) -> Packet {
        let start = self.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
        let head = self.write_command(start, record);
        let status_start = self.gsp.read(STATUS_QUEUE_HEAD).unwrap();
        self.ring_doorbell(head);
        assert_eq!(self.gsp.read(COMMAND_QUEUE_TAIL), Some(head));
        let status_end = self.gsp.read(STATUS_QUEUE_HEAD).unwrap();
        let reply = read(
            &self.dma,
            self.gsp.queues.status_entries(),
            status_start,
            status_end,
        )
        .unwrap();
        assert_eq!(status_end.wrapping_sub(status_start) as usize, reply.pages);
        assert!(self.gsp.write(STATUS_QUEUE_TAIL, status_end, &self.dma));
        reply
    }

    fn submit_rpc(&mut self, function: u32, body: &[u8], trailing_params: &[u8]) -> Packet {
        let sequence = self.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
        let mut record = rpc_record(function, sequence, body);
        let end = FRAME_HEADER + RPC_HEADER_SIZE + body.len();
        record[end..end + trailing_params.len()].copy_from_slice(trailing_params);
        let reply = self.submit_with_reply(&record);
        assert_eq!(reply.kind, RM_RPC);
        assert_eq!(word(&reply.payload, 12), function);
        assert_eq!(word(&reply.payload, RPC_SEQUENCE - RPC_OFFSET), sequence);
        reply
    }

    fn allocate(&mut self, parent: u32, handle: u32, class: u32, params: &[u8]) -> u32 {
        let mut body = [0; 32];
        put_word(&mut body, 0, CLIENT);
        put_word(&mut body, 4, parent);
        put_word(&mut body, 8, handle);
        put_word(&mut body, 12, class);
        put_word(&mut body, 20, params.len() as u32);
        // Allocation parameters follow the declared RPC in page padding.
        let reply = self.submit_rpc(GSP_RM_ALLOC, &body, params);
        let status = word(&reply.payload, 16);
        assert_eq!(word(&reply.payload, RPC_HEADER_SIZE + 16), status);
        status
    }

    fn allocate_device(&mut self) {
        assert_eq!(self.allocate(0, 0, 0, &[0; 120]), NV_OK); // NV01_ROOT.
        assert_eq!(self.allocate(CLIENT, DEVICE, 0x80, &[0; 56]), NV_OK); // NV01_DEVICE_0.
    }
}

fn rpc_record(function: u32, sequence: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = vec![0; RPC_HEADER_SIZE + body.len()];
    put_word(&mut payload, 0, RPC_HEADER_VERSION);
    put_word(&mut payload, 4, RPC_SIGNATURE);
    let length = payload.len() as u32;
    put_word(&mut payload, 8, length);
    put_word(&mut payload, 12, function);
    put_word(&mut payload, RPC_SEQUENCE - RPC_OFFSET, sequence);
    payload[RPC_HEADER_SIZE..].copy_from_slice(body);
    frame(RM_RPC, &payload)
}

fn gmc_record(command: u32, token: u64, reply_capacity: u32, body: &[u8]) -> Vec<u8> {
    let mut request = vec![0; GMC_HEADER + body.len()];
    put_word(&mut request, 0, command);
    put_word(&mut request, 4, body.len() as u32);
    request[8..16].copy_from_slice(&token.to_le_bytes());
    put_word(&mut request, 16, reply_capacity);
    request[GMC_HEADER..].copy_from_slice(body);
    frame(GMCAPI, &request)
}

#[test]
fn gr100_access_counter_slots_have_independent_lifecycles() {
    use crate::gpu::fsp::gsp::tests::access_counters::{
        map_access_counter_buffers, verify_access_counter_buffers,
    };

    let mut guest = RubinGuest::boot();
    map_access_counter_buffers(&mut guest.dma);
    verify_access_counter_buffers(Model::Gr100, |function, body| {
        let sequence = guest.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
        let reply = guest.submit_with_reply(&rpc_record(function, sequence, body));
        assert_eq!(reply.kind, RM_RPC);
        assert_eq!(word(&reply.payload, 12), function);
        assert_eq!(word(&reply.payload, 16), NV_OK);
        assert_eq!(word(&reply.payload, RPC_SEQUENCE - RPC_OFFSET), sequence);
        reply.payload[RPC_HEADER_SIZE..reply.length].to_vec()
    });
}

#[test]
fn gr100_init_preserves_system_info_until_the_guest_provides_enough_reply_space() {
    let mut guest = RubinGuest::boot();
    let system_info = StaticInfo {
        pci_address: 0x0100,
        bar_offsets: [0xc100_0000, 0x8_0000_0000, 0x8_1000_0000],
    };
    let mut properties = Vec::new();
    for (bar, address) in system_info.bar_offsets.into_iter().enumerate() {
        key64(&mut properties, 0x1010 + bar as u16, 0, address);
    }
    key64(&mut properties, 0x1020, 0, system_info.pci_address);
    let config = static_config(
        &system_info,
        Model::Gr100,
        guest.gsp.controls.supports_mig(),
    );
    let capacity = config.len() as u32;

    let too_small = guest.submit_with_reply(&gmc_record(GSP_INIT, 41, capacity - 1, &properties));
    assert_eq!(too_small.kind, GMCAPI);
    assert_eq!(too_small.length, GMC_HEADER);
    assert_eq!(word(&too_small.payload, 0), GSP_INIT | RESPONSE);
    assert_eq!(word(&too_small.payload, 4), 0);
    assert_eq!(double_word(&too_small.payload, 8), 41);
    assert_eq!(word(&too_small.payload, 16), NV_ERR_BUFFER_TOO_SMALL);
    assert_eq!(guest.gsp.static_info.pci_address, 0);
    assert_eq!(guest.gsp.static_info.bar_offsets, [0; 3]);

    let ready = guest.submit_with_reply(&gmc_record(GSP_INIT, 42, capacity, &properties));
    assert_eq!(ready.kind, GMCAPI);
    assert_eq!(word(&ready.payload, 0), GSP_INIT | RESPONSE);
    assert_eq!(word(&ready.payload, 4), capacity);
    assert_eq!(double_word(&ready.payload, 8), 42);
    assert_eq!(word(&ready.payload, 16), NV_OK);
    assert_eq!(&ready.payload[GMC_HEADER..ready.length], config);
    assert_eq!(guest.gsp.static_info.pci_address, system_info.pci_address);
    assert_eq!(guest.gsp.static_info.bar_offsets, system_info.bar_offsets);
}

#[test]
fn mig_rejects_teardown_out_of_order_and_stale_instance_handles() {
    const SET_MODE: u32 = 0x2080_0aa3;
    const SET_GPU_INSTANCE: u32 = 0x2080_0aa5;
    const CREATE_COMPUTE_INSTANCE: u32 = 0xc637_0101;
    const DELETE_COMPUTE_INSTANCE: u32 = 0xc637_0102;
    const GET_COMPUTE_IDS: u32 = 0xc637_0104;
    const INSTANCE: u32 = 0xc123_0004;
    const STATE_IN_USE: u32 = 0x63;
    let mut guest = RubinGuest::boot();
    guest.allocate_device();
    assert_eq!(guest.allocate(DEVICE, SUBDEVICE, 0x2080, &[0; 4]), NV_OK);

    let control = |guest: &mut RubinGuest, owner, object, command, arguments: &[u8], status| {
        let mut body = vec![0; rm_control::HEADER_SIZE];
        put_word(&mut body, 0, owner);
        put_word(&mut body, 4, object);
        put_word(&mut body, 8, command);
        put_word(&mut body, 16, arguments.len() as u32);
        body.extend_from_slice(arguments);
        let reply = guest.submit_rpc(GSP_RM_CONTROL, &body, &[]);
        assert_eq!(word(&reply.payload, 16), NV_OK);
        assert_eq!(
            word(&reply.payload, RPC_HEADER_SIZE + 12),
            status,
            "command {command:#x}"
        );
        reply.payload[RPC_HEADER_SIZE + rm_control::HEADER_SIZE..reply.length].to_vec()
    };
    let system_control = |guest: &mut RubinGuest, command, arguments: &[u8], status| {
        control(
            guest,
            INTERNAL_CLIENT,
            INTERNAL_SUBDEVICE,
            command,
            arguments,
            status,
        )
    };

    let mut gpu_instance = [0; 392];
    put_word(&mut gpu_instance, 0, 1);
    gpu_instance[32] = 1;
    system_control(&mut guest, SET_MODE, &2u32.to_le_bytes(), NV_OK);
    let first = system_control(&mut guest, SET_GPU_INSTANCE, &gpu_instance, NV_OK);
    assert_eq!(guest.allocate(SUBDEVICE, INSTANCE, 0xc637, &[0; 16]), NV_OK);

    let empty = control(
        &mut guest,
        CLIENT,
        INSTANCE,
        GET_COMPUTE_IDS,
        &[0; 364],
        NV_OK,
    );
    assert_eq!(word(&empty, 0), 0);
    let mut compute_instance = [0; 492];
    put_word(&mut compute_instance, 8, 1);
    control(
        &mut guest,
        CLIENT,
        INSTANCE,
        CREATE_COMPUTE_INSTANCE,
        &compute_instance,
        NV_OK,
    );
    let active = control(
        &mut guest,
        CLIENT,
        INSTANCE,
        GET_COMPUTE_IDS,
        &[0; 364],
        NV_OK,
    );
    assert_eq!(word(&active, 0), 1);
    assert_eq!(&active[36..40], b"MIG-");
    assert_eq!(active[76], 0);

    gpu_instance[32] = 0;
    system_control(&mut guest, SET_GPU_INSTANCE, &gpu_instance, STATE_IN_USE);
    system_control(&mut guest, SET_MODE, &[0; 4], STATE_IN_USE);
    let mut remove = [0; 36];
    put_word(&mut remove, 0, 1);
    control(
        &mut guest,
        CLIENT,
        INSTANCE,
        DELETE_COMPUTE_INSTANCE,
        &remove,
        NV_OK,
    );
    system_control(&mut guest, SET_GPU_INSTANCE, &gpu_instance, NV_OK);
    system_control(&mut guest, SET_MODE, &[0; 4], NV_OK);

    system_control(&mut guest, SET_MODE, &2u32.to_le_bytes(), NV_OK);
    gpu_instance[32] = 1;
    let replacement = system_control(&mut guest, SET_GPU_INSTANCE, &gpu_instance, NV_OK);
    assert_eq!(word(&replacement, 8), word(&first, 8));
    assert_ne!(&replacement[12..28], &first[12..28]);
    control(
        &mut guest,
        CLIENT,
        INSTANCE,
        GET_COMPUTE_IDS,
        &[0; 364],
        0x33,
    );
}

#[test]
fn gr100_clock_controls_validate_domains_and_boost() {
    let mut guest = RubinGuest::boot();

    crate::gpu::fsp::gsp::tests::clock_controls::verify_clock_controls(|function, body| {
        let sequence = guest.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
        let reply = guest.submit_with_reply(&rpc_record(function, sequence, body));
        assert_eq!(reply.kind, RM_RPC);
        assert_eq!(word(&reply.payload, 12), function);
        assert_eq!(word(&reply.payload, 16), NV_OK);
        assert_eq!(word(&reply.payload, RPC_SEQUENCE - RPC_OFFSET), sequence);
        reply.payload[RPC_HEADER_SIZE..reply.length].to_vec()
    });
}

#[test]
fn gr100_suspend_consumes_the_command_and_stops_servicing_the_ring() {
    let mut guest = RubinGuest::boot();
    let init = gmc_record(GSP_INIT, 1, PAGE as u32, &[]);
    let ready = guest.submit_with_reply(&init);
    assert_eq!(ready.kind, GMCAPI);
    assert_eq!(word(&ready.payload, 16), NV_OK);
    assert!(guest.gsp.is_running());
    let start = guest.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
    let status_head = guest.gsp.read(STATUS_QUEUE_HEAD).unwrap();

    let suspend = gmc_record(GSP_SUSPEND, 2, 0, &(1u64 << 3).to_le_bytes()); // Fast unload.
    let after_suspend = guest.write_command(start, &suspend);
    let head = guest.write_command(after_suspend, &gmc_record(GSP_INIT, 3, PAGE as u32, &[]));
    guest.ring_doorbell(head);
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_TAIL), Some(after_suspend));
    assert_eq!(guest.gsp.read(STATUS_QUEUE_HEAD), Some(status_head));
    assert!(!guest.gsp.is_running());

    guest.ring_doorbell(head);
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_HEAD), Some(head));
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_TAIL), Some(after_suspend));
    assert_eq!(guest.gsp.read(STATUS_QUEUE_HEAD), Some(status_head));
}

#[test]
fn gr100_reassembles_a_late_rm_continuation_and_replies_once_across_ring_wrap() {
    let mut guest = RubinGuest::boot();
    guest.allocate_device();
    assert_eq!(guest.allocate(DEVICE, SUBDEVICE, 0x2080, &[0; 4]), NV_OK); // NV20_SUBDEVICE_0.
    let start = guest.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
    let status_start = guest.gsp.read(STATUS_QUEUE_HEAD).unwrap();

    let mut request = vec![0; rm_control::HEADER_SIZE + GR_GLOBAL_SM_ORDER_BYTES];
    put_word(&mut request, 0, CLIENT);
    put_word(&mut request, 4, SUBDEVICE);
    put_word(&mut request, 8, GR_GET_GLOBAL_SM_ORDER);
    put_word(&mut request, 16, GR_GLOBAL_SM_ORDER_BYTES as u32);
    // Give each page's parameter bytes a different value to detect assembly out of order.
    for (index, page) in request[rm_control::HEADER_SIZE..]
        .chunks_mut(PAGE)
        .enumerate()
    {
        page.fill(index as u8 + 1);
    }
    let (first, tail) = request.split_at(MAX_FRAME_RPC_BYTES - RPC_HEADER_SIZE);
    let sequence = 41;
    let first_end = guest.write_command(start, &rpc_record(GSP_RM_CONTROL, sequence, first));
    guest.ring_doorbell(first_end);
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_TAIL), Some(start));
    assert_eq!(guest.gsp.read(STATUS_QUEUE_HEAD), Some(status_start));
    let mut untouched = [0xff; PAGE];
    guest
        .memory
        .read_exact_at(
            &mut untouched,
            (STATUS_HEADER + (1 + status_start as usize % RING_ENTRIES) * PAGE) as u64,
        )
        .unwrap();
    assert_eq!(untouched, [0; PAGE]);

    let end = guest.write_command(
        first_end,
        &rpc_record(CONTINUATION_RECORD, sequence + 1, tail),
    );
    assert!((first_end as usize) < RING_ENTRIES && (end as usize) > RING_ENTRIES);
    let entries = guest.gsp.queues.command_entries();
    let packet = read(&guest.dma, entries, start, end).unwrap();
    let (assembled, pages) = rpc(&guest.dma, entries, start, end, packet)
        .unwrap()
        .unwrap();
    assert_eq!(assembled.function(), GSP_RM_CONTROL);
    assert_eq!(assembled.payload(), request);
    assert_eq!(pages, (end - start) as usize);

    guest.ring_doorbell(end);
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_TAIL), Some(end));
    let status_end = guest.gsp.read(STATUS_QUEUE_HEAD).unwrap();
    assert_eq!(status_end - status_start, end - start);
    let status_entries = guest.gsp.queues.status_entries();
    let reply = read(&guest.dma, status_entries, status_start, status_end).unwrap();
    assert_eq!(reply.kind, RM_RPC);
    assert_eq!(word(&reply.payload, 12), GSP_RM_CONTROL);
    assert_eq!(word(&reply.payload, RPC_SEQUENCE - RPC_OFFSET), sequence);
    assert_eq!(word(&reply.payload, RPC_HEADER_SIZE + 12), NV_OK);
    let sm_count = RPC_HEADER_SIZE + rm_control::HEADER_SIZE + 512 * 20;
    assert_eq!(&reply.payload[sm_count..sm_count + 4], &[2, 0, 1, 0]);
    let continuation = read(
        &guest.dma,
        status_entries,
        status_start + reply.pages as u32,
        status_end,
    )
    .unwrap();
    assert_eq!(continuation.kind, RM_RPC);
    assert_eq!(word(&continuation.payload, 12), CONTINUATION_RECORD);
    assert_eq!(
        word(&continuation.payload, RPC_SEQUENCE - RPC_OFFSET),
        sequence + 1
    );
    assert_eq!(
        reply.pages + continuation.pages,
        (status_end - status_start) as usize
    );

    guest.ring_doorbell(end);
    assert_eq!(guest.gsp.read(COMMAND_QUEUE_TAIL), Some(end));
    assert_eq!(guest.gsp.read(STATUS_QUEUE_HEAD), Some(status_end));
}

#[test]
fn gr100_information_queries_validate_entries_and_recover() {
    let mut guest = RubinGuest::boot();

    crate::gpu::fsp::gsp::tests::info_queries::verify_information_queries(
        0x49,
        |function, body| {
            let sequence = guest.gsp.read(COMMAND_QUEUE_TAIL).unwrap();
            let reply = guest.submit_with_reply(&rpc_record(function, sequence, body));
            assert_eq!(reply.kind, RM_RPC);
            assert_eq!(word(&reply.payload, 12), function);
            assert_eq!(word(&reply.payload, 16), NV_OK);
            assert_eq!(word(&reply.payload, RPC_SEQUENCE - RPC_OFFSET), sequence);
            reply.payload[RPC_HEADER_SIZE..reply.length].to_vec()
        },
    );
}
