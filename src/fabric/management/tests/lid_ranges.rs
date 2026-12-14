/* SPDX-License-Identifier: MIT */

use std::sync::{Arc, Mutex};

use crate::fabric::{Hgx, HgxFabric};

use super::*;

type Ranges = [[u32; 3]; 3];

// Each entry contains the first LID, capacity, and highest assigned LID.
const CONFIGURED_RANGES: Ranges = [
    [0x0100, 0x0040, 0x013f],
    [0x0140, 0x0020, 0x013f], // No assigned LIDs, so top is start minus one.
    [0xbfc0, 0x0040, 0xbfff], // The highest unicast LID is usable.
];

fn management_port() -> ManagementPort {
    let board = Arc::new(HgxFabric::new(Hgx::B200));
    ManagementPort::Qm3 {
        subnet: Arc::new(Mutex::new(Qm3Subnet::new(board))),
        index: 0,
    }
}

fn split_request() -> [u8; MAD_SIZE] {
    let mut request = [0; MAD_SIZE];
    request[..4].copy_from_slice(&[1, SUBNET_DIRECTED_ROUTE, 1, 1]);
    request[6..8].copy_from_slice(&[1, 1]);
    request[16..18].copy_from_slice(&LINEAR_FORWARDING_TABLE_SPLIT.to_be_bytes());
    request[129] = 1;
    request
}

fn set_ranges(port: &mut ManagementPort, ranges: Ranges) -> [u8; MAD_SIZE] {
    let mut request = split_request();
    request[3] = 2;
    for (field, value) in request[64..128]
        .chunks_exact_mut(4)
        .zip(ranges.into_iter().flatten())
    {
        field.copy_from_slice(&value.to_be_bytes());
    }
    port.smp(&request)
        .expect("SMP Set should reach the QM3 switch")
}

fn decoded_ranges(reply: [u8; MAD_SIZE]) -> Ranges {
    assert_eq!(reply[3..6], [0x81, 0x80, 0]);
    let mut fields = reply[64..128]
        .chunks_exact(4)
        .map(|field| u32::from_be_bytes(field.try_into().unwrap()));
    std::array::from_fn(|_| std::array::from_fn(|_| fields.next().unwrap()))
}

fn get_ranges(port: &mut ManagementPort) -> Ranges {
    let reply = port
        .smp(&split_request())
        .expect("SMP Get should reach the QM3 switch");
    decoded_ranges(reply)
}

#[test]
fn lft_split_preserves_adjacent_ranges_and_the_last_unicast_lid() {
    let mut port = management_port();
    let reply = set_ranges(&mut port, CONFIGURED_RANGES);
    assert_eq!(decoded_ranges(reply), CONFIGURED_RANGES);
    assert_eq!(get_ranges(&mut port), CONFIGURED_RANGES);
}

#[test]
fn invalid_lft_split_preserves_all_installed_ranges() {
    let mut port = management_port();
    assert_eq!(set_ranges(&mut port, CONFIGURED_RANGES)[5], 0);

    for (case, last_range) in [
        (
            "overlaps the second range by one LID",
            [0x015f, 0x0020, 0x0160],
        ),
        (
            "extends past the forwarding table",
            [0xbfc0, 0x0041, 0xbfff],
        ),
        ("sets top to the exclusive end", [0x0180, 0x0010, 0x0190]),
    ] {
        let mut ranges = CONFIGURED_RANGES;
        ranges[0][2] = 0x0120; // A valid change that must also be discarded.
        ranges[2] = last_range;
        let reply = set_ranges(&mut port, ranges);
        assert_eq!(reply[3..6], [0x81, 0x80, INVALID_FIELD], "{case}");
        assert_eq!(get_ranges(&mut port), CONFIGURED_RANGES, "{case}");
    }
}
