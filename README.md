# vfio-gpu

vfio-gpu gives CPU-only CI a PCI device to pass through to a VM. The
device runs in a userspace process. QEMU presents it to a Linux VM over
[vfio-user](https://www.qemu.org/docs/master/interop/vfio-user.html), and that VM
can use Linux `vfio-pci` and libvirt to assign it to an inner guest.

The generic PCI fixture has configurable PCI vendor, device, and class codes, a 4 KiB
memory BAR, and one PCI INTx line. Use it to test PCI discovery, IOMMU group
handling, and device assignment and release. The GB202 PCI profile adds
chip identification, BAR layout, and FSP and GSP boot interfaces for driver bring-up.

[GPU VFIO Tests](https://github.com/CheapGPU/gpu-vfio-tests) runs the nested
VM acceptance tests for this device. [vfio-nvswitch](https://github.com/CheapGPU/vfio-nvswitch)
owns NVIDIA switch modeling.

## Build

Build on Linux with Rust 1.87 or newer, Cargo, and a system linker. On
Ubuntu 26.04, run these commands from the repository root.

```sh
sudo apt-get update
sudo apt-get install build-essential cargo
scripts/build.sh
```

The device uses the [rust-vmm `vfio_user` server](https://docs.rs/vfio_user/0.1.8/vfio_user/).
The build script uses the versions in `Cargo.lock` and installs the executable
at `build/vfio-gpu`. Run it with a socket path, vendor ID, device ID, and class
code. This example uses the GeForce RTX 5090 PCI identity.

```sh
build/vfio-gpu .work/card.sock 10de 2b85 030000
```

Use a distinct socket path for each card and start a new card process for each
QEMU connection.

In the QEMU command for the first VM, add the card to a PCI bus and use
a shared memory backend, such as `memory-backend-memfd` with `share=on`.

```sh
-device '{"driver":"vfio-user-pci","bus":"fixture","socket":{"type":"unix","path":".work/card.sock"}}'
```

Here, `fixture` is the ID of a `pcie-root-port` on the QEMU command line. The
[integration harness](https://github.com/CheapGPU/gpu-vfio-tests/blob/main/tests/run-libvirt.py) shows the full command, including
the virtual IOMMU and PCI topology.

## GB202 PCI profile

```sh
build/vfio-gpu --gb202 .work/card.sock
```

This profile presents `10de:2b85` (GeForce RTX 5090), the GB202 boot
identification registers, a 16 MiB BAR0, and 64-bit prefetchable BAR1 and
BAR3 windows of 256 MiB and 32 MiB. It is intended for testing PCI resource
assignment, reset, and driver probing. The FSP mailbox receives management
packets from the stock driver and returns a response through its message
queue. For a Chain of Trust request, the model reads the full FMC image and
GSP boot arguments through QEMU's file-backed DMA mappings. The COT digest
selects the exact length of supported NVIDIA 580.196.07 GB202 images. The
model checks the SHA-384 digest of the bytes it read and verifies the P-384
signature with the published NVIDIA public key paired with that image.

For a supported cold boot, the model validates the driver's
`GSP_SET_SYSTEM_INFO` and `SET_REGISTRY` queue entries, initializes the
status queue, and publishes `GSP_INIT_DONE` before acknowledging COT.
After startup, the status queue returns the `SET_GUEST_SYSTEM_INFO` version
handshake and `GET_GSP_STATIC_INFO` for NVIDIA 580.196.07. The reported
framebuffer describes the fixture's 256 MiB BAR1-backed memory. For
`INIT_GSP_TRACE_CRASH_BUFFER`, the model verifies that the driver supplied a
writable DMA buffer. The model leaves the buffer empty because it generates
no firmware trace records. `GSP_RM_CONTROL` supports the internal
`GET_CHIP_INFO` command, which returns the fixture's PCI and subsystem IDs
and marks unavailable register groups. `GET_USER_REGISTER_ACCESS_MAP` returns
a bitmap with all user-mode register permissions denied.
`GET_CONSTRUCTED_FALCON_INFO` reports the model's empty list of constructed
Falcon engines. `NVLINK_GET_NVLINK_DEVICE_INFO` reports that NVLink is
unavailable on this model. `GET_DEVICE_INFO_TABLE` describes the asynchronous
copy engine so the driver can classify its MMU fault ID.
`FIFO_GET_DEVICE_INFO_TABLE` reports the engines for framebuffer accounting,
memory clearing and software operations. The copy engine has its own runlist
and pushbuffer DMA logic. Its GPFIFO channel can clear ranges of framebuffer
memory and publish semaphore completion after the clear.
`INTR_GET_KERNEL_TABLE`
describes the polled GSP and assigns idle replayable-fault and access-counter
sources to the UVM-owned interrupt subtree. The CPU software interrupt vector
is routed through QEMU's PCI INTx eventfd.
The static graphics queries require an allocated subdevice. They report the
fixture's empty execution topology and disabled graphics capabilities.
`MEMSYS_GET_STATIC_CONFIG` reports an uncompressed framebuffer configuration
with no physical memory or cache topology. `DISPLAY_GET_IP_VERSION` reports
that the model's display engine is disabled. `CONF_COMPUTE_GET_STATIC_INFO`
clears both trusted-access flags for protected memory. `BIF_GET_STATIC_INFO`
reports a single-function device with no Gen4 capability, C2C link, or GCX
PMU configuration-space restore. `CE_GET_FAULT_METHOD_BUFFER_SIZE` reports a
4 KiB fault method buffer for the driver's guest allocations.
`INIT_USER_SHARED_DATA` validates the driver's writable telemetry buffer
and accepts teardown. The fixture preserves the driver's cleared data.
`USER_SHARED_DATA_SET_DATA_POLL` accepts an empty
polling mask and reports active telemetry polling as unsupported.
`GSP_RM_ALLOC` creates `NV01_ROOT` clients, each with its own
`NV01_DEVICE_0` and `NV20_SUBDEVICE_0` handles supplied by the driver.
`NV01_MEMORY_VIRTUAL` tracks a virtual address range under its owning device.
The model exposes a copy channel and reports graphics channel execution,
display, I²C, copy-engine decompression, and MIG as unavailable.
`FREE` removes a live object and its descendants from the owning client.
On normal driver unload, GSP releases its client state, clears the BAR2 root
and exposes the suspended and halted register state before the next boot.
The CCU control validates and tracks the driver's device counter buffer without
generating samples. The separate VMMU partitioning capability is unsupported.
The global VA control binds the validated backing descriptors for the
driver's server-managed range and clears them on normal unload or reset.
It records the subdevice's `NV01_EVENT_KERNEL_CALLBACK_EX` resume event as
notification metadata. `EVENT_SET_NOTIFICATION` sets the registered resume
notifier's action on that subdevice. An active action must be disabled before
it can be enabled again. Device reset clears the allocation tree and notification
state. `INTERNAL_GMMU_GET_STATIC_INFO` reports one page of storage per fault
buffer with no confidential-compute shadow metadata. With
`RUST_LOG=vfio_gpu::fsp=debug`, the endpoint logs replies and the first
unhandled request. The [driver enumeration test](https://github.com/CheapGPU/gpu-vfio-tests)
boots Ubuntu 26.04 with the unmodified NVIDIA 580.196.07 driver and requires
`nvidia-smi -L` to list the RTX 5090. The endpoint models the FSP and GSP
interfaces in software.

The BAR0 PRAMIN window aliases 2 MiB of the BAR1 framebuffer at a base selected
in 64 KiB increments. The driver uses that window to write and read its BAR2 bootstrap
page tables before submitting the root entry to GSP. `UPDATE_BAR_PDE` publishes
that entry in a reserved framebuffer region. PCI BAR3 uses the resulting GMMU
v3 tables to translate accesses to framebuffer space or mapped guest memory.
`INTERNAL_MEMSYS_L2_INVALIDATE_EVICT` accepts the documented cache maintenance
flags. The fixture reads and writes backing storage directly.

Run `make test` for the DMA mapping, boot queue, mailbox register, and reset tests.

## PCI identities

Pass the vendor and device IDs as four hexadecimal digits and the class code
as six. The class code contains the base class, subclass, and programming
interface in that order.

| GPU example | Vendor ID | Device ID | Class code |
| --- | --- | --- | --- |
| NVIDIA GeForce RTX 5090 | `10de` | `2b85` | `030000` (VGA controller) |
| NVIDIA T4 | `10de` | `1eb8` | `030200` (3D controller) |
| AMD Radeon RX 7900 XTX | `1002` | `744c` | `030000` (VGA controller) |
| AMD Radeon RX 6800 XT | `1002` | `73bf` | `030000` (VGA controller) |

Look up more devices in the
[NVIDIA Linux driver table](https://download.nvidia.com/XFree86/Linux-x86_64/580.119.02/README/supportedchips.html)
or the [AMD GPUOpen device table](https://github.com/GPUOpen-Tools/device_info/blob/dff4582fe929ae85e6224a5b4a8761eec4872d18/device_info.cpp).

Multiple models can share a device ID. For a specific card, read its vendor
and device IDs with `lspci -Dnn` and its full class code from
`/sys/bus/pci/devices/<address>/class`. See the
[PCI-SIG class-code table](https://pcisig.com/sites/default/files/files/PCI_Code-ID_r_1_12__v9_Jan_2020.pdf#page=12).

## License

vfio-gpu is available under the [MIT License](LICENSE).
The `vfio_user` dependency is available under the [Apache 2.0 license](https://crates.io/crates/vfio_user/0.1.8).
