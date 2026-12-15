# Connect the device to QEMU

Build `virtual-gpu` using the [local quick start](testing.md#run-locally).
Start one model process per QEMU connection with its own socket.

```sh
mkdir -p .work
build/virtual-gpu --gb202 .work/card.sock
```

Add the socket to a PCI bus in QEMU and use a shared memory backend with
`share=on`. The [VM test harness](../tests/run-libvirt.py) shows the full QEMU
configuration. To expose the configurable PCI fixture directly, pass its
vendor ID, device ID, and class code:

```sh
build/virtual-gpu .work/card.sock 1002 73bf 030000
```

See [NVSwitch](nvswitch.md) for HGX systems and
[CX7 Bridge](cx7-bridge.md) for the NVLink 5 management function.

## PCI identities

Pass the vendor and device IDs as four hexadecimal digits and the class code
as six. The class code contains the base class, subclass, and programming
interface in that order.

| GPU example | Vendor ID | Device ID | Class code |
| --- | --- | --- | --- |
| NVIDIA GeForce RTX 5090 | `10de` | `2b85` | `030000` (VGA controller) |
| NVIDIA H100 80GB HBM3 | `10de` | `2330` | `030200` (3D controller) |
| NVIDIA B300 SXM6 AC | `10de` | `3182` | `030200` (3D controller) |
| NVIDIA VR NVL72 (Rubin GR100) | `10de` | `3041` | `030200` (3D controller) |
| NVIDIA T4 | `10de` | `1eb8` | `030200` (3D controller) |
| AMD Radeon RX 7900 XTX | `1002` | `744c` | `030000` (VGA controller) |
| AMD Radeon RX 6800 XT | `1002` | `73bf` | `030000` (VGA controller) |

Look up more devices in the
[NVIDIA Linux driver table](https://download.nvidia.com/XFree86/Linux-x86_64/580.196.07/README/supportedchips.html)
or the [AMD GPUOpen device table](https://github.com/GPUOpen-Tools/device_info/blob/dff4582fe929ae85e6224a5b4a8761eec4872d18/device_info.cpp).

Multiple models can share a device ID. For a specific card, read its vendor
and device IDs with `lspci -Dnn` and its full class code from
`/sys/bus/pci/devices/<address>/class`. See the
[PCI-SIG class-code table](https://pcisig.com/sites/default/files/files/PCI_Code-ID_r_1_12__v9_Jan_2020.pdf#page=12).
