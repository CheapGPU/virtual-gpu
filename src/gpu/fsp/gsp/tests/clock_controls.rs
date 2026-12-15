/* SPDX-License-Identifier: MIT */

use super::queue::GuestQueue;
use super::*;

const CLIENT: u32 = 0xc123_0001;
const DEVICE: u32 = 0xc123_0002;
const SUBDEVICE: u32 = 0xc123_0003;

const CLK_DOMAIN_SELECT: u32 = 0x2080_9001;
const CLK_DOMAIN_MASK: u32 = 0x2080_9009;
const CLK_DOMAIN_DATA: u32 = 0x2080_9064;
const PERF_CLOCK_INFO: u32 = 0x2080_a026;
const PERF_CLOCK_CAPABILITIES: u32 = 0x2080_a084;
const PERF_BOOST_SET: u32 = 0x2080_0a9a;
const DOMAIN_CAPACITY: usize = 32;
const DOMAIN_ENTRY_WORDS: usize = 4;
const STATIC_LIMITS: u32 = 0x400;

pub(in crate::gpu::fsp::gsp) fn verify_clock_controls(
    mut submit: impl FnMut(u32, &[u8]) -> Vec<u8>,
) {
    for (parent, object, class, param_size) in [
        (0, 0, 0, 120),
        (CLIENT, DEVICE, 0x80, 56),
        (DEVICE, SUBDEVICE, 0x2080, 4),
    ] {
        let mut body = [0; 32];
        put_word(&mut body, 0, CLIENT);
        put_word(&mut body, 4, parent);
        put_word(&mut body, 8, object);
        put_word(&mut body, 12, class);
        // The guest page padding supplies the zeroed allocation parameters.
        put_word(&mut body, 20, param_size);
        assert_eq!(
            word(&submit(GSP_RM_ALLOC, &body), 16),
            NV_OK,
            "RM_ALLOC {class:#x}"
        );
    }

    let mut control = |command: u32, params: &[u32], expected_status| {
        let mut body = vec![0; rm_control::HEADER_SIZE + size_of_val(params)];
        let (header, fields) = body.split_at_mut(rm_control::HEADER_SIZE);
        put_word(header, 0, CLIENT);
        put_word(header, 4, SUBDEVICE);
        put_word(header, 8, command);
        put_word(header, 16, size_of_val(params) as u32);
        for (field, &value) in fields.chunks_exact_mut(4).zip(params) {
            put_word(field, 0, value);
        }

        let reply = submit(GSP_RM_CONTROL, &body);
        assert_eq!(reply.len(), body.len(), "RM_CONTROL {command:#x}");
        put_word(&mut body, 12, expected_status);
        assert_eq!(
            &reply[..rm_control::HEADER_SIZE],
            &body[..rm_control::HEADER_SIZE],
            "RM_CONTROL {command:#x} reply header"
        );
        reply[rm_control::HEADER_SIZE..]
            .chunks_exact(4)
            .map(|field| word(field, 0))
            .collect::<Vec<_>>()
    };

    // The two clock domain bits appear in different fields of the two replies.
    assert_eq!(control(CLK_DOMAIN_MASK, &[0; 2], NV_OK), [0, 0b101]);
    assert_eq!(control(CLK_DOMAIN_SELECT, &[0; 2], NV_OK), [0b101, 0]);
    assert_eq!(control(PERF_CLOCK_CAPABILITIES, &[0], NV_OK), [0]);

    let mut domains = [0; 2 + DOMAIN_CAPACITY * DOMAIN_ENTRY_WORDS];
    for count in [0, DOMAIN_CAPACITY as u32 + 1] {
        domains[1] = count;
        control(CLK_DOMAIN_DATA, &domains, NV_ERR_INVALID_ARGUMENT);
    }
    domains[1] = 2;
    domains[2] = 4;
    domains[6] = 2; // Unsupported clock domain.
    control(CLK_DOMAIN_DATA, &domains, NV_ERR_NOT_SUPPORTED);

    // Check both entries in request order, including their domain IDs and fixed values.
    domains[6] = 1;
    let mut expected_domains = domains;
    expected_domains[2..10].copy_from_slice(&[4, 4, 0, 100, 1, 1, 0, 100]);
    assert_eq!(control(CLK_DOMAIN_DATA, &domains, NV_OK), expected_domains);

    let mut limits = [0; 5 + DOMAIN_CAPACITY * DOMAIN_ENTRY_WORDS];
    limits[4] = 2;
    limits[5] = 4;
    limits[9] = 1;
    control(PERF_CLOCK_INFO, &limits, NV_ERR_NOT_SUPPORTED);
    limits[0] = STATIC_LIMITS;
    // This model has no physical clock rates. The domain IDs still round-trip.
    let expected_limits = limits;
    limits[6..9].fill(u32::MAX);
    limits[10..13].fill(u32::MAX);
    assert_eq!(control(PERF_CLOCK_INFO, &limits, NV_OK), expected_limits);

    const BOOST_FLAG: u32 = 1;
    const MAX_BOOST_DURATION: u32 = 3600;
    for invalid in [
        [BOOST_FLAG, MAX_BOOST_DURATION + 1],
        [0b0011, 1], // Mutually exclusive flags.
        [0b0100, 1], // Unsupported flag.
    ] {
        control(PERF_BOOST_SET, &invalid, NV_ERR_INVALID_ARGUMENT);
    }
    for duration in [MAX_BOOST_DURATION, u32::MAX] {
        let request = [BOOST_FLAG, duration];
        assert_eq!(control(PERF_BOOST_SET, &request, NV_OK), request);
    }

    // A valid boost request leaves the reported static clock limits intact.
    assert_eq!(control(PERF_CLOCK_INFO, &limits, NV_OK), expected_limits);
}

#[test]
fn gb202_clock_controls_validate_domains_and_boost() {
    let (args, file, dma) = boot_memory(DmaMapFlags::READ | DmaMapFlags::WRITE);
    let gsp = boot_test_gsp(&args, &dma, PciIdentity::GB202).unwrap();
    let mut queue = GuestQueue::new(file, dma, gsp);

    verify_clock_controls(|function, body| {
        let reply = queue.submit(function, body, &[]);
        let length = word(&reply, RPC_OFFSET + 8) as usize;
        reply[RPC_OFFSET + RPC_HEADER_SIZE..RPC_OFFSET + length].to_vec()
    });
}
