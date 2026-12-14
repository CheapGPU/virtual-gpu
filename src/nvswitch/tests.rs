/* SPDX-License-Identifier: MIT */

mod minion_mailbox;

use std::io::Read;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;

use crate::fabric::HgxFabric;

use super::*;

fn read_word(switch: &mut Ls10, register: u64) -> u32 {
    let mut bytes = [0; 4];
    switch.read(register, &mut bytes);
    u32::from_le_bytes(bytes)
}

#[test]
fn inband_probe_interrupt_requires_both_masks_and_clears_on_reset() {
    let fabric = Arc::new(HgxFabric::default());
    let gpu = fabric.gpu(0);
    let mut switch = Ls10::new();
    switch.connect_fabric(fabric.switch(0));
    // H100 GPU 0 link 2 reaches LS10 switch 0 port 40, in interrupt group 10.
    gpu.enable_links(1 << 2);
    assert!(!gpu.start_probe(0x100, [1; 16], 0));
    assert_eq!(read_word(&mut switch, MINION_STATUS), 1);

    let (output, mut input) = UnixStream::pair().unwrap();
    input.set_nonblocking(true).unwrap();
    switch
        .set_msi(Some(File::from(OwnedFd::from(output))))
        .unwrap();
    let dma = DmaMappings::default();
    let group = 1u32 << 10;
    let mut signal = [0; 8];

    assert!(gpu.start_probe(0x100, [1; 16], 0));
    assert_eq!(read_word(&mut switch, CPU_INTR_TOP_PENDING), 1);
    assert_eq!(read_word(&mut switch, CPU_INTR_NVLW_FATAL), group);
    switch.write(CPU_INTR_LEAF_ENABLE_SET, &group.to_le_bytes(), &dma);
    assert_eq!(
        input.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    switch.write(CPU_INTR_TOP_ENABLE_SET, &1u32.to_le_bytes(), &dma);
    input.read_exact(&mut signal).unwrap();
    assert_eq!(u64::from_ne_bytes(signal), 1);

    switch.write(CPU_INTR_LEAF_ENABLE_CLEAR, &group.to_le_bytes(), &dma);
    assert_eq!(read_word(&mut switch, CPU_INTR_LEAF_ENABLE_SET), 0);
    gpu.stop_probe();
    assert!(gpu.start_probe(0x100, [1; 16], 0));
    assert_eq!(
        input.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );

    switch.reset();
    assert_eq!(read_word(&mut switch, CPU_INTR_TOP_PENDING), 0);
    assert_eq!(read_word(&mut switch, CPU_INTR_NVLW_FATAL), 0);
    assert_eq!(read_word(&mut switch, CPU_INTR_TOP_ENABLE_SET), 0);
    assert!(!gpu.start_probe(0x100, [1; 16], 0));
    assert_eq!(read_word(&mut switch, MINION_STATUS), 1);
    assert!(gpu.start_probe(0x100, [1; 16], 0));
    assert_eq!(
        input.read(&mut signal).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[test]
fn nport_broadcast_initializes_connected_ports_and_unicast_updates_only_one() {
    let fabric = Arc::new(HgxFabric::default());
    let mut switch = Ls10::new();
    switch.connect_fabric(fabric.switch(0));
    let dma = DmaMappings::default();
    // NPORT_INITIALIZATION at offset 0x4c in each port's 0x8000-byte window.
    let port_initialization = |port: u64| 0x90004c + 0x8000 * port;
    let first = port_initialization(40);
    let second = port_initialization(41);
    let disconnected = port_initialization(0);

    switch.write(NPORT_BCAST + 0x4c, &1u32.to_le_bytes(), &dma);
    assert_eq!(read_word(&mut switch, first), 1);
    assert_eq!(read_word(&mut switch, second), 1);
    assert_eq!(read_word(&mut switch, disconnected), 0);

    switch.write(first, &0u32.to_le_bytes(), &dma);
    assert_eq!(read_word(&mut switch, first), 0);
    assert_eq!(read_word(&mut switch, second), 1);
    switch.reset();
    assert_eq!(read_word(&mut switch, second), 0);
}
