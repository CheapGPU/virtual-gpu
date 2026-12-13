# Virtual GPU

Run GPU driver and management software tests in QEMU on a CPU-only Linux host.
Virtual GPU implements PCI device models in userspace and connects them to QEMU
through [vfio-user](https://www.qemu.org/docs/master/system/devices/vfio-user.html).

The [GB202 model](docs/gb202.md) presents a GeForce RTX 5090. The
[GB100 and GB110 models](docs/gb100.md) present NVIDIA B200 and B300 SXM6 AC
GPUs. The [GH100 model](docs/gh100.md) presents an H100 80GB HBM3. The
[LS10 model](docs/nvswitch.md) presents a third-generation NVSwitch.
The `driver` test boots one Ubuntu 26.04 VM and installs the stock NVIDIA
580.196.07 driver. It checks `nvidia-smi -L` for GPU models and opens
`/dev/nvidia-nvswitch0` for LS10. The [HGX H100](docs/nvswitch.md#hgx-h100)
and [HGX B200 and B300](docs/nvswitch.md#hgx-b200-and-b300) tests run NVIDIA
Fabric Manager with eight GPUs in one VM. The `hgx-b200` and `hgx-b300` tests also
check CUDA peer reads, asynchronous NVLink copies, and stock NCCL AllReduce
on two, four, or eight GPUs in the same guest.
The [CX7 Bridge test](docs/cx7-bridge.md) uses the stock Linux `mlx5`
drivers to expose an InfiniBand management port. It checks that the NVIDIA
Fabric Manager startup precheck recognizes it and that NVLSM discovers and
programs the virtual switch. The test reads the forwarding entries back
through the same management port.
The `vfio-passthrough` test uses an outer VM to assign a device to an inner VM with Linux VFIO and
libvirt. It covers assignment, release, reattachment, and IOMMU group rejection.
The GB202 case also boots Ubuntu in the inner VM, installs the stock NVIDIA
driver, and verifies CUDA vector addition and device-to-device copies.

## Run locally

Use an x86-64 Linux host with KVM access, Rust 1.87 or newer, and QEMU with
`vfio-user-pci`. On Ubuntu 26.04, install the host dependencies and build:

```sh
sudo apt-get install build-essential cargo curl python3 qemu-system-x86 qemu-utils xorriso
scripts/build.sh
make test
scripts/smoke-test.sh --gpu-binary build/virtual-gpu
```

The smoke test checks the Ubuntu image against its pinned checksum. The VM
installs packages from the Ubuntu Azure HTTPS archive. Add `--model` with a
value from the table below to select a GPU, NVSwitch, or fabric test.
To run a nested test,
use `--profile vfio-passthrough --model gb202` for the RTX 5090 layout, or
`--profile vfio-passthrough --model pci` for the configurable PCI fixture.
Use `--vendor`, `--device`, and `--class-code` with that fixture.

## Use in GitHub Actions

Use a runner with Rust, the host dependencies above, and read/write access
to `/dev/kvm`. See the [CI workflow](.github/workflows/ci.yml) for an Ubuntu
26.04 example. The action builds the model from the same commit as the test.

```yaml
- uses: CheapGPU/virtual-gpu@main
```

Set `model` to choose the device and test.

| Model | Devices | Test |
| --- | --- | --- |
| `gb202` | GeForce RTX 5090 | Driver enumeration, CUDA vector addition, and device-to-device copy |
| `gh100` | H100 80GB HBM3 | Driver enumeration, CUDA vector addition, and device-to-device copy |
| `gb100` | B200 | Driver enumeration, CUDA vector addition, and device-to-device copy |
| `gb102` | B300 SXM6 AC | Driver enumeration, CUDA vector addition, and device-to-device copy |
| `ls10` | Third-generation NVSwitch | Driver initialization |
| `cx7-bridge` | ConnectX-7 Bridge | NVLSM discovery and routing |
| `hgx-h100` | Eight H100 GPUs and four NVSwitches | Fabric Manager registration |
| `hgx-b200` | Eight B200 GPUs and two NVSwitches | Fabric Manager and NVLSM registration, CUDA peer access, and NCCL AllReduce |
| `hgx-b300` | Eight B300 GPUs and two NVSwitches | Fabric Manager and NVLSM registration, CUDA peer access, and NCCL AllReduce |

Set `nccl-ranks` to `2`, `4`, or `8` on `hgx-b200` or `hgx-b300`. The default is
two. Use `--nccl-ranks` with `scripts/smoke-test.sh` to select the same test locally.

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    model: hgx-b200
    nccl-ranks: '8'
```

For an explicit nested VFIO test with a configurable PCI identity:

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    profile: vfio-passthrough
    model: pci
    vendor-id: '1002'
    device-id: '73bf'
    class-code: '030000'
```

Quote PCI IDs and class codes to preserve leading zeros. Pin to a commit SHA
for reproducible builds.

## Connect the device to QEMU

Start one model process per QEMU connection with its own socket:

```sh
build/virtual-gpu --gb202 .work/card.sock
```

Add the socket to a PCI bus in QEMU and use a shared memory backend with
`share=on`. The [VM test harness](tests/run-libvirt.py) shows the full QEMU
configuration. To expose the configurable PCI fixture directly, pass its
vendor ID, device ID, and class code:

```sh
build/virtual-gpu .work/card.sock 1002 73bf 030000
```

See [NVSwitch](docs/nvswitch.md) for HGX H100 and
[CX7 Bridge](docs/cx7-bridge.md) for the NVLink 5 management function.

## PCI identities

Pass the vendor and device IDs as four hexadecimal digits and the class code
as six. The class code contains the base class, subclass, and programming
interface in that order.

| GPU example | Vendor ID | Device ID | Class code |
| --- | --- | --- | --- |
| NVIDIA GeForce RTX 5090 | `10de` | `2b85` | `030000` (VGA controller) |
| NVIDIA H100 80GB HBM3 | `10de` | `2330` | `030200` (3D controller) |
| NVIDIA B300 SXM6 AC | `10de` | `3182` | `030200` (3D controller) |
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

## License

Virtual GPU is available under the [MIT License](LICENSE).
The `vfio_user` dependency is available under the [Apache 2.0 license](https://crates.io/crates/vfio_user/0.1.8).
