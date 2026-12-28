/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{bar1_directory_base, RESERVED_SIZE};
use crate::gpu::Model;

use super::rm_control::MIG_VMMU_SEGMENT_SIZE;
use super::{
    double_word, invalid, put_word, rm_control, word, Rpc, StaticInfo, CONTINUATION_RECORD,
    GSP_RM_CONTROL, INTERNAL_CLIENT, INTERNAL_DEVICE, INTERNAL_SUBDEVICE, MAX_RPC_PAGES,
    NV_ERR_NOT_SUPPORTED, PAGE, RPC_HEADER_SIZE, RPC_OFFSET, RPC_SEQUENCE,
};

#[cfg(test)]
mod tests;

// MSGQ 2.0 and unencrypted MCTP/NVDM framing from NVIDIA 620.70.06.
const VERSION: u32 = 2;
const MCTP_MAGIC: u32 = 0x4d43_5450;
const MCTP_TRANSPORT: u32 = 0xc000_0001;
const NVIDIA_NVDM: u32 = 0x0010_de7e;
pub(super) const FRAME_HEADER: usize = 24;
pub(super) const RM_RPC: u8 = 0x25;
pub(super) const GMCAPI: u8 = 0x26;
pub(super) const GSP_INIT: u32 = 0x10001;
pub(super) const GSP_SUSPEND: u32 = 0x10004;
// Cold unload accepts the fast and force flags.
pub(super) const GSP_UNLOAD_FLAGS: u64 = (1 << 3) | (1 << 4);
pub(super) const GMC_HEADER: usize = 40;
const RESPONSE: u32 = 1 << 24;
const MAX_FRAME_RPC_BYTES: usize = MAX_RPC_PAGES * PAGE - FRAME_HEADER;
// R620's expanded graphics topology record is the largest control the model serves.
pub(super) const GR_GLOBAL_SM_ORDER_BYTES: usize = 81_952;

#[derive(Default)]
pub(super) struct Registers {
    pub(super) command_head: u32,
    pub(super) command_tail: u32,
    pub(super) status_head: u32,
    pub(super) status_tail: u32,
}

pub(super) struct Packet {
    pub(super) kind: u8,
    pub(super) payload: Vec<u8>,
    pub(super) length: usize,
    pub(super) pages: usize,
}

fn put_header(header: &mut [u8], entries: usize) {
    put_word(header, 0, VERSION);
    put_word(header, 4, ((entries + 1) * PAGE) as u32);
    put_word(header, 8, PAGE as u32);
    put_word(header, 12, entries as u32);
    put_word(header, 16, PAGE as u32);
}

pub(super) fn initialize(
    dma: &DmaMappings,
    command: u64,
    status: u64,
    command_entries: usize,
    status_entries: usize,
) -> io::Result<()> {
    let mut expected = [0; 32];
    let mut actual = [0; 32];
    put_header(&mut expected, command_entries);
    dma.read_exact(command, &mut actual)?;
    if actual != expected {
        return Err(invalid("Invalid MSGQ 2.0 command ring header"));
    }
    put_header(&mut expected, status_entries);
    dma.write_all(status, &expected)
}

pub(super) fn read(dma: &DmaMappings, entries: &[u64], start: u32, end: u32) -> io::Result<Packet> {
    let available = end.wrapping_sub(start) as usize;
    if available == 0 || available > entries.len() {
        return Err(invalid("Invalid MSGQ 2.0 command ring indices"));
    }

    let mut first = [0; PAGE];
    dma.read_exact(entries[start as usize % entries.len()], &mut first)?;
    let size = word(&first, 4) as usize;
    let pages = size.div_ceil(PAGE);
    let nvdm = word(&first, 12);
    if !(FRAME_HEADER..=MAX_RPC_PAGES * PAGE).contains(&size)
        || pages > available
        || word(&first, 0) != MCTP_MAGIC
        || word(&first, 8) & 0xc000_000f != MCTP_TRANSPORT
        || nvdm & 0x00ff_ffff != NVIDIA_NVDM
        || word(&first, 16) as usize != size - FRAME_HEADER
    {
        return Err(invalid("Invalid MSGQ 2.0 packet header"));
    }

    let mut bytes = vec![0; pages * PAGE];
    bytes[..PAGE].copy_from_slice(&first);
    for (i, page) in bytes.chunks_exact_mut(PAGE).enumerate().skip(1) {
        let slot = start.wrapping_add(i as u32) as usize % entries.len();
        dma.read_exact(entries[slot], page)?;
    }
    Ok(Packet {
        kind: (nvdm >> 24) as u8,
        payload: bytes.split_off(FRAME_HEADER),
        length: size - FRAME_HEADER,
        pages,
    })
}

pub(super) fn frame(kind: u8, payload: &[u8]) -> Vec<u8> {
    let size = FRAME_HEADER + payload.len();
    let mut record = vec![0; size.next_multiple_of(PAGE)];
    put_word(&mut record, 0, MCTP_MAGIC);
    put_word(&mut record, 4, size as u32);
    put_word(&mut record, 8, MCTP_TRANSPORT);
    put_word(&mut record, 12, NVIDIA_NVDM | (u32::from(kind) << 24));
    put_word(&mut record, 16, payload.len() as u32);
    record[FRAME_HEADER..size].copy_from_slice(payload);
    record
}

pub(super) fn rpc(
    dma: &DmaMappings,
    entries: &[u64],
    start: u32,
    end: u32,
    first: Packet,
) -> io::Result<Option<(Rpc, usize)>> {
    let mut rpc = Rpc::from_msgq(&first.payload, first.length)?;
    let mut pages = first.pages;
    if rpc.function() != GSP_RM_CONTROL || first.length != MAX_FRAME_RPC_BYTES {
        return Ok(Some((rpc, pages)));
    }
    let Some(length) = rm_control::request_length(rpc.payload()) else {
        return Err(invalid("Missing MSGQ 2.0 RM control header"));
    };
    let length = RPC_HEADER_SIZE + length;
    if length <= rpc.length {
        return Ok(Some((rpc, pages)));
    }
    if length > GR_GLOBAL_SM_ORDER_BYTES + RPC_HEADER_SIZE + rm_control::HEADER_SIZE {
        return Err(invalid(
            "MSGQ 2.0 continuation exceeds the largest supported RM control",
        ));
    }

    // The guest rings the doorbell for each record, so the first frame can
    // become visible before its continuation. Leave the read pointer in place.
    let next = start.wrapping_add(pages as u32);
    if next == end {
        return Ok(None);
    }
    let continuation = read(dma, entries, next, end)?;
    let tail = Rpc::from_msgq(&continuation.payload, continuation.length)?;
    if continuation.kind != RM_RPC
        || tail.function() != CONTINUATION_RECORD
        || word(&tail.data, RPC_SEQUENCE) != word(&rpc.data, RPC_SEQUENCE).wrapping_add(1)
        || rpc.length + tail.payload().len() != length
    {
        return Err(invalid("Invalid MSGQ 2.0 RM control continuation"));
    }

    rpc.data.truncate(RPC_OFFSET + rpc.length);
    rpc.data.extend_from_slice(tail.payload());
    rpc.length = length;
    pages += continuation.pages;
    Ok(Some((rpc, pages)))
}

pub(super) fn rpc_frame(record: &[u8]) -> Vec<u8> {
    let length = word(record, RPC_OFFSET + 8) as usize;
    let rpc = &record[RPC_OFFSET..RPC_OFFSET + length];
    if length <= MAX_FRAME_RPC_BYTES {
        return frame(RM_RPC, rpc);
    }

    let (first, tail) = rpc.split_at(MAX_FRAME_RPC_BYTES);
    let mut first = first.to_vec();
    put_word(&mut first, 8, MAX_FRAME_RPC_BYTES as u32);
    let mut frames = frame(RM_RPC, &first);

    let mut continuation = rpc[..RPC_HEADER_SIZE].to_vec();
    continuation.extend_from_slice(tail);
    put_word(&mut continuation, 8, (RPC_HEADER_SIZE + tail.len()) as u32);
    put_word(&mut continuation, 12, CONTINUATION_RECORD);
    let sequence = RPC_SEQUENCE - RPC_OFFSET;
    put_word(
        &mut continuation,
        sequence,
        word(rpc, sequence).wrapping_add(1),
    );
    frames.extend_from_slice(&frame(RM_RPC, &continuation));
    frames
}

pub(super) fn gmc_reply(request: &[u8], status: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = vec![0; GMC_HEADER];
    put_word(&mut payload, 0, word(request, 0) | RESPONSE);
    put_word(&mut payload, 4, body.len() as u32);
    payload[8..16].copy_from_slice(&request[8..16]);
    put_word(&mut payload, 16, status);
    payload.extend_from_slice(body);
    frame(GMCAPI, &payload)
}

pub(super) fn mmu_fault_queued() -> Vec<u8> {
    // GMCAPI MMU_FAULT_QUEUED is a fire-and-forget command with no payload.
    let mut payload = [0; GMC_HEADER];
    put_word(&mut payload, 0, 0x0004_0001);
    frame(GMCAPI, &payload)
}

pub(super) fn gmc_request(payload: &[u8]) -> io::Result<(u32, &[u8])> {
    if payload.len() < GMC_HEADER
        || word(payload, 0) >> 24 != 0
        || word(payload, 4) as usize != payload.len() - GMC_HEADER
    {
        return Err(invalid("Invalid GMCAPI command header"));
    }
    Ok((word(payload, 0), &payload[GMC_HEADER..]))
}

pub(super) fn unsupported(request: &[u8]) -> Vec<u8> {
    gmc_reply(request, NV_ERR_NOT_SUPPORTED, &[])
}

fn key64(bytes: &mut Vec<u8>, key: u16, index: u16, value: u64) {
    let key = 1u64 << 32 | 2 << 28 | u64::from(index) << 16 | u64::from(key);
    bytes.extend_from_slice(&key.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn key32(bytes: &mut Vec<u8>, key: u16, index: u16, value: u32) {
    let key = u64::from(value) << 32 | u64::from(index) << 16 | u64::from(key);
    bytes.extend_from_slice(&key.to_le_bytes());
}

fn key_bytes(bytes: &mut Vec<u8>, key: u16, value: &[u8]) {
    let key = (value.len() as u64) << 32 | 3 << 28 | u64::from(key);
    bytes.extend_from_slice(&key.to_le_bytes());
    bytes.extend_from_slice(value);
    bytes.resize(bytes.len().next_multiple_of(8), 0);
}

fn key_string(bytes: &mut Vec<u8>, key: u16, value: &str) {
    let value = std::ffi::CString::new(value).expect("GPU names contain no NUL bytes");
    key_bytes(bytes, key, value.as_bytes_with_nul());
}

pub(super) fn system_info(body: &[u8]) -> io::Result<StaticInfo> {
    if !body.len().is_multiple_of(8) {
        return Err(invalid("Unaligned GMCAPI system info"));
    }
    let mut info = StaticInfo {
        pci_address: 0,
        bar_offsets: [0; 3],
    };
    let mut bytes = body;
    while !bytes.is_empty() {
        let descriptor = double_word(bytes, 0);
        let key = descriptor as u16;
        let index = ((descriptor >> 16) & 0xfff) as u16;
        let opcode = (descriptor >> 28) & 0xf;
        let count = (descriptor >> 32) as usize;
        let size = match opcode {
            0 => 0,
            1 | 4 => count * 4,
            2 | 5 => count * 8,
            3 => count,
            _ => return Err(invalid("Unsupported NVKV opcode")),
        };
        let end = 8 + size.next_multiple_of(8);
        if end > bytes.len() {
            return Err(invalid("Truncated NVKV system info"));
        }
        if opcode == 2 && index == 0 {
            for (i, value) in bytes[8..8 + size].chunks_exact(8).enumerate() {
                match usize::from(key) + i {
                    0x1010..=0x1012 => {
                        info.bar_offsets[usize::from(key) + i - 0x1010] = double_word(value, 0);
                    }
                    0x1020 => info.pci_address = double_word(value, 0),
                    _ => {}
                }
            }
        }
        bytes = &bytes[end..];
    }
    Ok(info)
}

pub(super) fn static_config(info: &StaticInfo, model: Model, mig_supported: bool) -> Vec<u8> {
    // NVGMC_SC keys from gmcapi_gsp_config.h. Enumerate the region count before
    // indexed region properties so the driver's decoder can check each index.
    let mut body = Vec::new();
    let (name, short) = model.names();
    key_string(&mut body, 0x2000, name);
    key_string(&mut body, 0x2001, short);
    let gid = info.gid(model);
    // NVGMC_SC_GPU_GID_SHA1 supplies the UUID, and NVGMC_SC_PDI identifies the PCI function.
    key_bytes(&mut body, 0x2002, &gid);
    key64(&mut body, 0x0020, 0, double_word(&gid, 0));
    key32(&mut body, 0x0ff0, 0, INTERNAL_CLIENT);
    key32(&mut body, 0x0ff1, 0, INTERNAL_DEVICE);
    key32(&mut body, 0x0ff2, 0, INTERNAL_SUBDEVICE);
    key32(&mut body, 0x0010, 0, 2);
    key32(&mut body, 0x0012, 0, 2);
    let size = model.framebuffer_bytes();
    let usable = model.usable_framebuffer_bytes();
    key64(&mut body, 0x1010, 0, size);
    key64(&mut body, 0x1012, 0, usable - 1);
    key64(&mut body, 0x1011, 1, usable);
    key64(&mut body, 0x1012, 1, size - 1);
    key64(&mut body, 0x1013, 1, RESERVED_SIZE);
    key64(&mut body, 0x1020, 0, bar1_directory_base(model));
    key64(&mut body, 0x1021, 0, usable);
    key32(&mut body, 0x0210, 0, 0x300c_0000);
    if mig_supported {
        const MISC_FEATURES: u16 = 0x1001;
        const IS_MIG_SUPPORTED: u64 = 1;
        const VMMU_SEGMENT_SIZE: u16 = 0x1050;
        key64(&mut body, MISC_FEATURES, 0, IS_MIG_SUPPORTED);
        key64(&mut body, VMMU_SEGMENT_SIZE, 0, MIG_VMMU_SEGMENT_SIZE);
    }
    body
}
