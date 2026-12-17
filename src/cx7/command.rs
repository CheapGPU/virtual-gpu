/* SPDX-License-Identifier: MIT */

use std::{fs::File, io};

use crate::dma::DmaMappings;
use crate::fabric::management::ManagementPort;
use crate::fabric::SwitchEndpoint;

use super::{event::Events, port, rdma::Rdma, Registers, MSI_X_VECTORS};

// mlx5_cmd_layout and mlx5_cmd_prot_block in Linux 7.0 device.h.
const SLOTS: usize = 32;
const DESCRIPTOR_SIZE: usize = 64;
pub(super) const QUEUE_FORMAT: u32 = 0x56; // log2 of slots and entry stride.
const INLINE_SIZE: usize = 16;
const BLOCK_SIZE: usize = 512;
const NEXT_BLOCK: usize = 560;
const MAX_MESSAGE: usize = 8192;
pub(super) const STATUS_BAD_OP: u8 = 2;
pub(super) const STATUS_BAD_PARAM: u8 = 3;
const STATUS_BAD_STATE: u8 = 4;
pub(super) const STATUS_NO_RESOURCES: u8 = 0xf;

#[derive(Default, PartialEq)]
enum Hca {
    #[default]
    Disabled,
    Enabled,
    Initialized,
}

#[derive(Default)]
pub(super) struct Firmware {
    hca: Hca,
    issi: u16,
    host_endianness: u8,
    capabilities: Capabilities,
    pub(super) events: Events,
    xrc_domains: [bool; 8],
    rdma: Rdma,
    management: ManagementPort,
    endpoint: Option<SwitchEndpoint>,
}

impl Firmware {
    pub(super) fn new(endpoint: SwitchEndpoint, management: ManagementPort) -> Self {
        Self {
            management,
            endpoint: Some(endpoint),
            ..Self::default()
        }
    }

    pub(super) fn data_port(index: u8) -> Self {
        Self {
            rdma: Rdma::data_port(),
            management: ManagementPort::data(index),
            ..Self::default()
        }
    }

    pub(super) fn reset(&mut self) {
        let mut management = std::mem::take(&mut self.management);
        management.reset();
        *self = match self.endpoint.take() {
            Some(endpoint) => {
                endpoint.set_ready(false);
                Self::new(endpoint, management)
            }
            None => Self {
                rdma: if self.rdma.supports_data() {
                    Rdma::data_port()
                } else {
                    Rdma::default()
                },
                management,
                ..Self::default()
            },
        };
    }

    pub(super) fn receive_management(
        &mut self,
        dma: &DmaMappings,
        interrupts: &[Option<File>; MSI_X_VECTORS],
    ) -> io::Result<()> {
        self.management.deliver_inband(|lid, packet| {
            self.rdma
                .receive_gsi(lid, packet, dma, &mut self.events, interrupts)
        })
    }

    pub(super) fn ring_uar(
        &mut self,
        offset: u64,
        value: &[u8],
        dma: &DmaMappings,
        interrupts: &[Option<File>; MSI_X_VECTORS],
        peer: Option<&mut Registers>,
    ) -> io::Result<()> {
        let link = peer.map(|peer| super::rdma::DataLink {
            local_lid: self.management.host(|port| port.lid),
            remote_lid: peer.firmware.management.host(|port| port.lid),
            remote: &mut peer.firmware.rdma,
            events: &mut peer.firmware.events,
            dma: &peer.dma,
            interrupts: &peer.interrupts,
        });
        self.rdma.doorbell(
            offset,
            value,
            dma,
            &mut self.events,
            interrupts,
            &mut self.management,
            link,
        )
    }

    pub(super) fn service(&mut self, queue: u64, mask: u32, dma: &DmaMappings) -> io::Result<u32> {
        dma.check_read(queue, SLOTS * DESCRIPTOR_SIZE)?;
        let mut finished = 0;
        for slot in 0..SLOTS {
            if mask & (1 << slot) != 0 {
                let address = queue + (slot * DESCRIPTOR_SIZE) as u64;
                match self.service_slot(address, dma) {
                    Ok(true) => finished |= 1 << slot,
                    Ok(false) => {}
                    Err(error) => log::debug!("CX7 command slot {slot}: {error}"),
                }
            }
        }
        Ok(finished)
    }

    fn service_slot(&mut self, address: u64, dma: &DmaMappings) -> io::Result<bool> {
        let mut desc = [0; DESCRIPTOR_SIZE];
        dma.read_exact(address, &mut desc)?;
        if desc[63] & 1 == 0 {
            return Ok(false);
        }
        dma.check_write(address, desc.len())?;
        let input_len = word(&desc, 4) as usize;
        let output_len = word(&desc, 56) as usize;
        if desc[0] != 7
            || !(8..=MAX_MESSAGE).contains(&input_len)
            || !(8..=MAX_MESSAGE).contains(&output_len)
        {
            // Invalid command descriptor, reported in the delivery-status field.
            desc[63] = 0x10 << 1;
            set_signature(&mut desc, 61);
            return dma.write_all(address, &desc).map(|()| true);
        }
        let mut input = vec![0; input_len];
        let mut output = vec![0; output_len];
        let inline = input_len.min(INLINE_SIZE);
        input[..inline].copy_from_slice(&desc[16..16 + inline]);
        let input_blocks = blocks(dword(&desc, 8), input_len.saturating_sub(INLINE_SIZE), dma)?;
        for (data, (_, block)) in input[inline..].chunks_mut(BLOCK_SIZE).zip(input_blocks) {
            data.copy_from_slice(&block[..data.len()]);
        }
        let inline = output_len.min(INLINE_SIZE);
        let output_blocks = blocks(
            dword(&desc, 48),
            output_len.saturating_sub(INLINE_SIZE),
            dma,
        )?;
        for (address, block) in &output_blocks {
            dma.check_write(*address, block.len())?;
        }
        let opcode = half(&input, 0);
        let op_mod = half(&input, 6);
        output[0] = self.execute(opcode, op_mod, &input, &mut output, dma);
        log::debug!(
            "CX7 command {opcode:#05x} mode {op_mod:#x}, {input_len}/{output_len} bytes: {:#04x}",
            output[0]
        );
        for (data, (address, mut block)) in output[inline..].chunks(BLOCK_SIZE).zip(output_blocks) {
            block[..data.len()].copy_from_slice(data);
            set_signature(&mut block[BLOCK_SIZE..], 62);
            set_signature(&mut block, 575);
            dma.write_all(address, &block)?;
        }
        desc[32..32 + inline].copy_from_slice(&output[..inline]);
        desc[63] = 0;
        set_signature(&mut desc, 61);
        dma.write_all(address, &desc).map(|()| true)
    }

    fn execute(
        &mut self,
        opcode: u16,
        op_mod: u16,
        input: &[u8],
        output: &mut [u8],
        dma: &DmaMappings,
    ) -> u8 {
        match (opcode, &self.hca) {
            (0x104, Hca::Disabled) => {
                self.hca = Hca::Enabled;
                0
            }
            (0x105, Hca::Enabled) => {
                self.reset();
                0
            }
            (0x102, Hca::Enabled) => {
                self.hca = Hca::Initialized;
                if let Some(endpoint) = &self.endpoint {
                    endpoint.set_ready(true);
                }
                0
            }
            (0x103, Hca::Initialized) => {
                self.hca = Hca::Enabled;
                0
            }
            (0x102..=0x105, _) => STATUS_BAD_STATE,
            (_, Hca::Disabled) => STATUS_BAD_STATE,
            (0x100, _) if matches!(op_mod, 0 | 1) && output.len() >= 16 + 256 => {
                let caps = if op_mod == 0 {
                    Capabilities::default()
                } else {
                    self.capabilities
                };
                caps.encode(&mut output[16..], self.rdma.supports_data());
                0
            }
            (0x109, Hca::Enabled) if op_mod == 0 && input.len() >= 16 + 256 => {
                self.capabilities.configure(&input[16..])
            }
            (0x805, _) if input.len() >= 32 && output.len() >= 32 && half(input, 10) == 0x7004 => {
                if op_mod == 0 {
                    self.host_endianness = input[16] & 0x80;
                } else if op_mod != 1 {
                    return STATUS_BAD_PARAM;
                }
                output[16] = self.host_endianness;
                0
            }
            (0x762 | 0x764 | 0x765, Hca::Initialized) if op_mod == 0 && output.len() >= 16 => self
                .management
                .host(|host| port::query(opcode, input, output, host)),
            (0x763, Hca::Initialized) if op_mod == 0 && input.len() == 528 => self
                .management
                .host(|host| port::modify_caps(input, &mut host.cap_flags)),
            (0x805, Hca::Initialized) if op_mod == 1 && input.len() >= 18 && output.len() >= 18 => {
                port::register(half(input, 10), &input[16..], &mut output[16..])
            }
            (0x80e, Hca::Initialized) if output.len() >= 16 => {
                allocate_number(&mut self.xrc_domains, output)
            }
            (0x80f, Hca::Initialized)
                if input.len() >= 16 && !self.rdma.xrc_in_use(word(input, 8) & 0xff_ffff) =>
            {
                release_number(&mut self.xrc_domains, input)
            }
            (0x705, Hca::Initialized) if output.len() >= 16 => {
                self.rdma.create_srq(input, output, &self.xrc_domains, dma)
            }
            (0x90c, Hca::Initialized) if output.len() >= 16 => {
                self.rdma.create_rmp(input, output, dma)
            }
            (0x706 | 0x90e, Hca::Initialized) if input.len() >= 16 => {
                self.rdma.destroy_receive_queue(input, opcode == 0x706)
            }
            (0x101, Hca::Initialized) if op_mod == 0 && output.len() >= 272 => {
                output[41..44].copy_from_slice(&[0x00, 0x02, 0xc9]); // Mellanox OUI.
                output[256..266].copy_from_slice(b"VIRTUALCX7");
                0
            }
            (0x802, Hca::Initialized) if output.len() >= 16 => self.events.allocate_uar(output),
            (0x803, Hca::Initialized)
                if input.len() >= 16 && !self.rdma.uar_in_use(word(input, 8) & 0xff_ffff) =>
            {
                self.events.deallocate_uar(input)
            }
            (0x301, Hca::Initialized) if output.len() >= 16 => {
                self.events.create(input, output, dma)
            }
            (0x302, Hca::Initialized) if input.len() >= 16 && !self.rdma.eq_in_use(input[11]) => {
                self.events.destroy(input)
            }
            (0x800, Hca::Initialized) if output.len() >= 16 => self.rdma.allocate_pd(output),
            (0x801, Hca::Initialized) if input.len() >= 16 => self.rdma.deallocate_pd(input),
            (0x200, Hca::Initialized) if output.len() >= 16 => {
                self.rdma.create_mkey(input, output, dma)
            }
            (0x202, Hca::Initialized) if input.len() >= 16 => self.rdma.destroy_mkey(input),
            (0x400, Hca::Initialized) if output.len() >= 16 => {
                self.rdma.create_cq(input, output, &self.events, dma)
            }
            (0x401, Hca::Initialized) if input.len() >= 16 => self.rdma.destroy_cq(input),
            (0x500, Hca::Initialized) if output.len() >= 16 => {
                self.rdma.create_qp(input, output, &self.events, dma)
            }
            (0x501, Hca::Initialized) if input.len() >= 16 => self.rdma.destroy_qp(input),
            (0x502..=0x505 | 0x507 | 0x50a | 0x50e, Hca::Initialized) if input.len() >= 16 => {
                self.rdma.modify_qp(opcode, input)
            }
            (0x50b, Hca::Initialized) if input.len() >= 16 && output.len() >= 256 => {
                self.rdma.query_qp(input, output)
            }
            (0x50d, Hca::Initialized) if op_mod <= 3 => {
                self.management.host(|host| port::mad(input, output, host))
            }
            // The firmware model does not request host-owned startup pages.
            (0x107, _) if matches!(op_mod, 1..=3) && output.len() >= 16 => 0,
            (0x10a, _) if output.len() >= 112 => {
                output[10..12].copy_from_slice(&self.issi.to_be_bytes());
                output[108..112].copy_from_slice(&3u32.to_be_bytes());
                0
            }
            (0x10b, _) if input.len() >= 12 && half(input, 10) <= 1 => {
                self.issi = half(input, 10);
                0
            }
            (0x107 | 0x10a | 0x10b, _) => STATUS_BAD_PARAM,
            _ => STATUS_BAD_OP,
        }
    }
}

// Only the general HCA capabilities needed by the management port.
#[derive(Clone, Copy)]
struct Capabilities {
    log_max_qp: u8,
    pkey_table_size: u16,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            log_max_qp: 8,
            pkey_table_size: 0,
        }
    }
}

impl Capabilities {
    fn encode(&self, data: &mut [u8], data_port: bool) {
        // cmd_hca_cap in Linux 7.0 mlx5_ifc.h. Bit offsets are MSB-first.
        set_bits(data, 0x80, 8, 8); // log_max_srq_sz.
        set_bits(data, 0x88, 8, 12); // log_max_qp_sz.
        set_bits(data, 0x9b, 5, u64::from(self.log_max_qp));
        set_bits(data, 0xab, 5, 5); // log_max_srq.
        set_bits(data, 0xc8, 8, 12); // log_max_cq_sz.
        set_bits(data, 0xdb, 5, 8); // log_max_cq.
        set_bits(data, 0xe0, 8, 13); // log_max_eq_sz.
        set_bits(data, 0xea, 6, u64::from(super::rdma::LOG_MAX_MKEY));
        set_bits(data, 0xfc, 4, 3); // log_max_eq.
        set_bits(data, 0x109, 7, 20); // log_max_mrw_sz.
        set_bits(data, 0x170, 16, 0); // Minimum GID table.
        set_bits(data, 0x190, 16, u64::from(self.pkey_table_size));
        set_bits(data, 0x1a2, 1, 1); // HCA vport commands for InfiniBand.
        set_bits(data, 0x1b8, 8, 1); // Physical ports.
        set_bits(data, 0x1c3, 5, u64::from(super::rdma::LOG_MAX_MSG));
        set_bits(data, 0x1fc, 4, 1); // CQE version.
        set_bits(data, 0x207, 1, 1); // UMR cannot update page translations.
        set_bits(data, 0x23c, 1, 1); // XRC domains used by mlx5_ib setup.
        set_bits(data, 0x23f, 1, u64::from(data_port)); // Reliable connected queue pairs.
        set_bits(data, 0x26b, 5, 8); // BlueFlame register aperture size.

        // The kernel initializes a UMR SQ before registering a user MR.
        // For a regular RC QP, rdma-core also includes memory-window control
        // segments when calculating its maximum aligned WQE size.
        set_bits(data, 0x290, 16, if data_port { 256 } else { 128 });
        set_bits(data, 0x2b0, 16, 64); // Maximum receive WQE size.
        set_bits(data, 0x32b, 5, 8); // log_max_pd.
        set_bits(data, 0x470, 16, 8); // max_num_eqs.
    }

    fn configure(&mut self, data: &[u8]) -> u8 {
        let log_max_qp = bits(data, 0x9b, 5) as u8;
        let pkey_table_size = bits(data, 0x190, 16) as u16;
        if log_max_qp > Self::default().log_max_qp || pkey_table_size != 0 {
            return STATUS_BAD_PARAM;
        }
        *self = Self {
            log_max_qp,
            pkey_table_size,
        };
        0
    }
}

pub(super) fn set_bits(data: &mut [u8], offset: usize, count: usize, value: u64) {
    for i in 0..count {
        let bit = offset + i;
        let mask = 1 << (7 - bit % 8);
        let byte = &mut data[bit / 8];
        *byte &= !mask;
        if value & (1 << (count - 1 - i)) != 0 {
            *byte |= mask;
        }
    }
}

pub(super) fn bits(data: &[u8], offset: usize, count: usize) -> u64 {
    (offset..offset + count).fold(0, |value, bit| {
        (value << 1) | u64::from(data[bit / 8] >> (7 - bit % 8) & 1)
    })
}

pub(super) fn allocate_number(pool: &mut [bool], output: &mut [u8]) -> u8 {
    let Some(index) = pool.iter().position(|used| !used) else {
        return STATUS_NO_RESOURCES;
    };
    pool[index] = true;
    output[8..12].copy_from_slice(&(index as u32 + 1).to_be_bytes());
    0
}

pub(super) fn release_number(pool: &mut [bool], input: &[u8]) -> u8 {
    let id = word(input, 8) & 0xff_ffff;
    match id.checked_sub(1).and_then(|id| pool.get_mut(id as usize)) {
        Some(used) if *used => {
            *used = false;
            0
        }
        _ => STATUS_BAD_PARAM,
    }
}

fn blocks(mut address: u64, length: usize, dma: &DmaMappings) -> io::Result<Vec<(u64, [u8; 576])>> {
    let mut blocks = Vec::with_capacity(length.div_ceil(BLOCK_SIZE));
    for index in 0..length.div_ceil(BLOCK_SIZE) {
        let mut block = [0; 576];
        if address == 0 || !address.is_multiple_of(64) {
            return Err(io::Error::other("Invalid CX7 mailbox pointer"));
        }
        dma.read_exact(address, &mut block)?;
        if word(&block, 568) as usize != index {
            return Err(io::Error::other("Invalid CX7 mailbox block number"));
        }
        blocks.push((address, block));
        address = dword(&block, NEXT_BLOCK);
    }
    Ok(blocks)
}

fn set_signature(data: &mut [u8], offset: usize) {
    data[offset] = 0;
    data[offset] = data.iter().fold(u8::MAX, |checksum, &byte| checksum ^ byte);
}

pub(super) fn half(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes(data[offset..offset + 2].try_into().unwrap())
}

pub(super) fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap())
}

pub(super) fn dword(data: &[u8], offset: usize) -> u64 {
    u64::from_be_bytes(data[offset..offset + 8].try_into().unwrap())
}
