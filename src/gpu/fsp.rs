/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io;
use std::sync::atomic::AtomicBool;

use crate::dma::DmaMappings;
use crate::fabric::{GpuEndpoint, NVLINK_UNCONTAINED_ERROR_MASK};
use crate::gpu::bar2::Bar2;
use crate::gpu::Model;
use crate::pci::PciIdentity;

mod boot;
mod gsp;
mod mnoc;

// NVIDIA 580.196.07's dev_fsp_pri.h, GB202 dev_therm_addendum.h,
// fsp_mctp_format.h, fsp_nvdm_format.h and kern_fsp_retval.h define the mailbox.
const EMEM_CONTROL: u64 = 0x8f2ac0;
// NV_VIRTUAL_FUNCTION_ERR_CONT in GB100 dev_vm.h.
const VIRTUAL_FUNCTION_ERROR_CONTAINMENT: u64 = 0x30094;
const EMEM_DATA: u64 = 0x8f2ac4;
const COMMAND_HEAD: u64 = 0x8f2c00;
const COMMAND_TAIL: u64 = 0x8f2c04;
const MESSAGE_HEAD: u64 = 0x8f2c80;
const MESSAGE_TAIL: u64 = 0x8f2c84;
// GB100 NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS and NV_PFSP_FUSE_ERROR_CHECK.
const GSP_DEBUG_DISABLE_FUSE: u64 = 0x82074c;
const FSP_FUSE_STATUS: u64 = 0x8f033c;
const EMEM_OFFSET: u32 = 0xfffc;
const AUTO_INCREMENT_WRITE: u32 = 1 << 24;
const AUTO_INCREMENT_READ: u32 = 1 << 25;
const MCTP_SINGLE_PACKET: u32 = 0xc000_0000;
const MCTP_SEQUENCE_AND_TAG: u32 = 0x3700_0000;
const MCTP_NVIDIA_PCI_HEADER: u32 = 0x10de7e;
const MCTP_NVIDIA_IANA_HEADER: u32 = 0x0016_477f;
const NVDM_CHAIN_OF_TRUST: u32 = 0x14;
const NVDM_RESPONSE: u32 = 0x15;
const FSP_OK: u32 = 0;
const FSP_NOT_SUPPORTED: u32 = 0xa0;
const FSP_INVALID_STATE: u32 = 0x9e;
const BOOT_LOG_TARGET: &str = "virtual_gpu::fsp_boot";

pub struct Mailbox {
    model: Model,
    pci_identity: PciIdentity,
    framebuffer: File,
    emem: [u32; 256],
    mnoc: mnoc::Mnoc,
    control: u32,
    command_head: u32,
    command_tail: u32,
    message_head: u32,
    message_tail: u32,
    gsp: Option<gsp::Gsp>,
    fabric_endpoint: Option<GpuEndpoint>,
}

impl Mailbox {
    fn is_fuse_register(&self, offset: u64) -> bool {
        matches!(self.model, Model::Gb100 | Model::Gb110)
            && matches!(offset, GSP_DEBUG_DISABLE_FUSE | FSP_FUSE_STATUS)
    }

    pub fn new(model: Model, pci_identity: PciIdentity, framebuffer: File) -> Self {
        Self {
            model,
            pci_identity,
            framebuffer,
            emem: [0; 256],
            mnoc: mnoc::Mnoc::default(),
            control: 0,
            command_head: 0,
            command_tail: 0,
            message_head: 0,
            message_tail: 0,
            gsp: None,
            fabric_endpoint: None,
        }
    }

    pub(crate) fn connect_fabric(&mut self, endpoint: GpuEndpoint) {
        self.fabric_endpoint = Some(endpoint);
    }

    pub fn reset(&mut self) {
        if let Some(endpoint) = &self.fabric_endpoint {
            endpoint.enable_links(0);
            endpoint.set_traffic_links(None);
            endpoint.stop_probe();
        }
        self.emem.fill(0);
        self.mnoc = mnoc::Mnoc::default();
        self.control = 0;
        self.command_head = 0;
        self.command_tail = 0;
        self.message_head = 0;
        self.message_tail = 0;
        self.gsp = None;
    }

    pub(crate) fn has_gpu_work(&self) -> bool {
        self.gsp.as_ref().is_some_and(gsp::Gsp::has_gpu_work)
    }

    pub(crate) fn scheduled_job_count(&self) -> usize {
        self.gsp.as_ref().map_or(0, gsp::Gsp::scheduled_job_count)
    }

    pub(crate) fn step_gpu_work(
        &mut self,
        dma: &DmaMappings,
        request_pending: &AtomicBool,
    ) -> bool {
        self.gsp
            .as_mut()
            .is_some_and(|gsp| gsp.step_gpu_work(dma, request_pending))
    }

    pub(crate) fn take_replayable_fault_interrupt(&mut self) -> bool {
        self.gsp
            .as_mut()
            .is_some_and(gsp::Gsp::take_replayable_fault_interrupt)
    }

    pub(crate) fn status_interrupt_pending(&self) -> bool {
        self.gsp
            .as_ref()
            .is_some_and(gsp::Gsp::status_interrupt_pending)
    }

    pub(crate) fn bar2(&self) -> io::Result<&Bar2> {
        self.gsp
            .as_ref()
            .filter(|gsp| gsp.is_running())
            .map(gsp::Gsp::bar2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "BAR2 has no GSP directory"))
    }

    pub(crate) fn write_bar2(
        &mut self,
        offset: u64,
        data: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        let gsp = self
            .gsp
            .as_mut()
            .filter(|gsp| gsp.is_running())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotConnected, "BAR2 has no GSP directory")
            })?;
        if let Some(token) = gsp.bar2().write(offset, data, dma)? {
            gsp.submit_channel(token);
        }
        Ok(())
    }

    pub(crate) fn read_bar1(
        &self,
        offset: u64,
        data: &mut [u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        if let Some(gsp) = self.gsp.as_ref().filter(|gsp| gsp.is_running()) {
            gsp.bar2().read_bar1(offset, data, dma)
        } else {
            data.fill(0);
            Ok(())
        }
    }

    pub(crate) fn write_bar1(
        &mut self,
        offset: u64,
        data: &[u8],
        dma: &DmaMappings,
    ) -> io::Result<()> {
        if let Some(gsp) = self.gsp.as_mut().filter(|gsp| gsp.is_running()) {
            gsp.write_bar1(offset, data, dma)?;
        }
        Ok(())
    }

    pub fn read(&mut self, offset: u64) -> Option<u32> {
        if self.model == Model::Gr100 {
            if let Some(value) = self.read_mnoc(offset) {
                return Some(value);
            }
        }
        Some(match offset {
            // The modeled mailbox is ready after reset. FMC authentication
            // and GSP startup are later device states.
            offset if offset == self.model.fsp_boot_status_register() => 0xff,
            offset if self.is_fuse_register(offset) => 0,
            EMEM_CONTROL => self.control,
            EMEM_DATA => self.emem_word(AUTO_INCREMENT_READ).copied().unwrap_or(0),
            COMMAND_HEAD => self.command_head,
            COMMAND_TAIL => self.command_tail,
            MESSAGE_HEAD => self.message_head,
            MESSAGE_TAIL => self.message_tail,
            VIRTUAL_FUNCTION_ERROR_CONTAINMENT => {
                u32::from(
                    self.fabric_endpoint
                        .as_ref()
                        .is_some_and(GpuEndpoint::nvlink_error_pending),
                ) * NVLINK_UNCONTAINED_ERROR_MASK
            }
            _ => return self.gsp.as_ref()?.read(offset),
        })
    }

    pub fn write(&mut self, offset: u64, value: u32, dma: &DmaMappings) -> bool {
        if self.model == Model::Gr100 && self.write_mnoc(offset, value, dma) {
            return true;
        }
        match offset {
            offset if self.is_fuse_register(offset) => {}
            EMEM_CONTROL => {
                self.control = value & (EMEM_OFFSET | AUTO_INCREMENT_WRITE | AUTO_INCREMENT_READ);
            }
            EMEM_DATA => {
                if let Some(word) = self.emem_word(AUTO_INCREMENT_WRITE) {
                    *word = value;
                }
            }
            COMMAND_HEAD => {
                self.command_head = value;
                self.receive_command(dma);
            }
            COMMAND_TAIL => self.command_tail = value,
            MESSAGE_HEAD => self.message_head = value,
            MESSAGE_TAIL => self.message_tail = value,
            _ => {
                return self
                    .gsp
                    .as_mut()
                    .is_some_and(|gsp| gsp.write(offset, value, dma));
            }
        }
        true
    }

    fn emem_word(&mut self, increment: u32) -> Option<&mut u32> {
        let index = (self.control & EMEM_OFFSET) as usize / size_of::<u32>();
        let word = self.emem.get_mut(index)?;
        if self.control & increment != 0 {
            self.control += size_of::<u32>() as u32;
        }
        Some(word)
    }

    fn receive_command(&mut self, dma: &DmaMappings) {
        let word_size = size_of::<u32>() as u32;
        if self.command_head != 0
            || self.command_tail < word_size
            || self.command_tail as usize >= size_of_val(&self.emem)
            || !self.command_tail.is_multiple_of(word_size)
            || self.message_head != self.message_tail
        {
            return;
        }

        let words = (self.command_tail / word_size + 1) as usize;
        let packet = self.emem;
        // Blackwell asks for the FSP DMEM log after an unsupported command.
        // Firmware without DMEM logging consumes the request without replying.
        if matches!(packet[..words], [transport, MCTP_NVIDIA_IANA_HEADER, 0x0601_8000, 0x0000_ff01]
            if transport & MCTP_SINGLE_PACKET == MCTP_SINGLE_PACKET)
        {
            self.command_head = self.command_tail;
            return;
        }
        if let Some(response) = self.reply_to_packet(&packet[..words], dma) {
            self.emem[..response.len()].copy_from_slice(&response);
            self.command_head = self.command_tail;
            self.message_head = 0;
            self.message_tail = size_of_val(&response) as u32 - word_size;
        }
    }

    fn reply_to_packet(&mut self, packet: &[u32], dma: &DmaMappings) -> Option<[u32; 5]> {
        let transport = packet[0];
        let message = packet[1];
        if transport & MCTP_SINGLE_PACKET != MCTP_SINGLE_PACKET
            || message & 0x00ff_ffff != MCTP_NVIDIA_PCI_HEADER
        {
            log::debug!("Unsupported FSP message header {transport:#010x} {message:#010x}");
            return None;
        }

        let command = message >> 24;
        let status = if command == NVDM_CHAIN_OF_TRUST {
            self.boot(&packet[2..], dma)
                .map(|mut gsp| {
                    if let Some(endpoint) = &self.fabric_endpoint {
                        gsp.connect_fabric(endpoint.clone());
                    }
                    self.gsp = Some(gsp);
                    log::debug!(target: BOOT_LOG_TARGET, "FSP chain-of-trust command completed");
                    FSP_OK
                })
                .unwrap_or_else(|error| {
                    log::debug!(target: BOOT_LOG_TARGET, "FSP chain-of-trust command rejected ({:?})", error.kind());
                    log::debug!("COT boot unavailable: {error}");
                    FSP_INVALID_STATE
                })
        } else {
            log::debug!("Unsupported FSP command {command:#04x}");
            FSP_NOT_SUPPORTED
        };
        Some([
            MCTP_SINGLE_PACKET | (transport & MCTP_SEQUENCE_AND_TAG),
            MCTP_NVIDIA_PCI_HEADER | (NVDM_RESPONSE << 24),
            0, // Task ID for the RM channel.
            command,
            status,
        ])
    }

    fn boot(&self, payload: &[u32], dma: &DmaMappings) -> io::Result<gsp::Gsp> {
        if self.gsp.as_ref().is_some_and(gsp::Gsp::is_running) {
            return Err(io::Error::other("GSP has already started"));
        }
        let inputs = boot::BootInputs::read(self.model, payload, dma)?;
        log::debug!(target: BOOT_LOG_TARGET, "FSP boot inputs verified");
        log::debug!(
            "COT boot inputs read: verified FMC signature ({} bytes), GSP arguments {} bytes",
            inputs.fmc.len(),
            inputs.gsp_arguments.len()
        );
        gsp::Gsp::boot(
            &inputs.gsp_arguments,
            dma,
            self.model,
            self.pci_identity,
            Bar2::new(self.framebuffer.try_clone()?, self.model),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustix::fs::{memfd_create, MemfdFlags};

    fn mailbox() -> Mailbox {
        let framebuffer =
            File::from(memfd_create("test-framebuffer", MemfdFlags::CLOEXEC).unwrap());
        framebuffer
            .set_len(crate::pci::NVIDIA_FRAMEBUFFER_SIZE)
            .unwrap();
        Mailbox::new(Model::RTX_5090, PciIdentity::GB202, framebuffer)
    }

    fn send_command(mailbox: &mut Mailbox, header: u32, command: u32) {
        let dma = DmaMappings::default();
        mailbox.write(EMEM_CONTROL, 0x1000000, &dma);
        mailbox.write(EMEM_DATA, header, &dma);
        mailbox.write(EMEM_DATA, 0x0010de7e | (command << 24), &dma);
        mailbox.write(EMEM_DATA, 0, &dma);
        assert_eq!(mailbox.read(EMEM_CONTROL), Some(0x100000c));
        mailbox.write(COMMAND_TAIL, 8, &dma);
        mailbox.write(COMMAND_HEAD, 0, &dma);
    }

    fn expect_response(mailbox: &mut Mailbox, command: u32, status: u32) {
        let dma = DmaMappings::default();
        assert_eq!(mailbox.read(COMMAND_HEAD), mailbox.read(COMMAND_TAIL));
        assert_eq!(mailbox.read(MESSAGE_HEAD), Some(0));
        assert_eq!(mailbox.read(MESSAGE_TAIL), Some(16));
        mailbox.write(EMEM_CONTROL, 0x2000000, &dma);
        for word in [0xe2000000, 0x1510de7e, 0, command, status] {
            assert_eq!(mailbox.read(EMEM_DATA), Some(word));
        }
        assert_eq!(mailbox.read(EMEM_CONTROL), Some(0x2000014));
        mailbox.write(MESSAGE_TAIL, 0, &dma);
    }

    #[test]
    fn mailbox_reports_unsupported_capability_and_incomplete_boot() {
        let mut mailbox = mailbox();
        let dma = DmaMappings::default();
        let boot_status = Model::RTX_5090.fsp_boot_status_register();
        mailbox.write(boot_status, 0, &dma);
        assert_eq!(mailbox.read(boot_status), Some(0xff));
        send_command(&mut mailbox, 0xe2000000, 0x16);
        expect_response(&mut mailbox, 0x16, 0xa0);
        mailbox.write(EMEM_CONTROL, AUTO_INCREMENT_WRITE, &dma);
        for word in [
            0xc100_0000,
            MCTP_NVIDIA_IANA_HEADER,
            0x0601_8000,
            0x0000_ff01,
        ] {
            mailbox.write(EMEM_DATA, word, &dma);
        }
        mailbox.write(COMMAND_TAIL, 12, &dma);
        mailbox.write(COMMAND_HEAD, 0, &dma);
        assert_eq!(mailbox.read(COMMAND_HEAD), mailbox.read(COMMAND_TAIL));
        assert_eq!(mailbox.read(MESSAGE_HEAD), mailbox.read(MESSAGE_TAIL));
        send_command(&mut mailbox, 0xe2000000, 0x14);
        expect_response(&mut mailbox, 0x14, 0x9e);
    }

    #[test]
    fn mailbox_rejects_incomplete_packets_and_bounds_emem_after_reset() {
        let mut mailbox = mailbox();
        let dma = DmaMappings::default();
        send_command(&mut mailbox, 0x80000000, 0x16);
        assert_eq!(mailbox.read(MESSAGE_HEAD), mailbox.read(MESSAGE_TAIL));
        mailbox.reset();
        mailbox.write(EMEM_CONTROL, 0x1000400, &dma);
        mailbox.write(EMEM_DATA, 0xabcdef, &dma);
        assert_eq!(mailbox.read(EMEM_DATA), Some(0));
        mailbox.write(EMEM_CONTROL, 0, &dma);
        assert_eq!(mailbox.read(EMEM_DATA), Some(0));
    }
}
