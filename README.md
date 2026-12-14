# Virtual GPU

Run GPU driver and management software tests in QEMU on a CPU-only Linux host.
Virtual GPU implements PCI device models in userspace and connects them to QEMU
through [vfio-user](https://www.qemu.org/docs/master/system/devices/vfio-user.html).

## Support matrix

These tables show the acceptance checks for each model on `main`. See the
[release notes](https://github.com/CheapGPU/virtual-gpu/releases) for coverage
at a version tag.

### Stock driver

The `driver` profile boots one Ubuntu 26.04 VM. The NVIDIA GPU and NVSwitch
tests use the stock 580.196.07 driver. The CX7 Bridge test uses Linux `mlx5`.

#### Standalone GPUs

| Model | Virtual hardware | Driver check | CUDA checks |
| --- | --- | --- | --- |
| `gb202` | [GeForce RTX 5090](docs/gb202.md) | `nvidia-smi -L` | `sm_120` vector addition and device-to-device copies |
| `gh100` | [H100 80GB HBM3](docs/gh100.md) | `nvidia-smi -L` | `sm_90` vector addition and device-to-device copies |
| `gb100` | [B200](docs/gb100.md) | `nvidia-smi -L` | `sm_100` vector addition and device-to-device copies |
| `gb102` | [B300 SXM6 AC](docs/gb100.md) | `nvidia-smi -L` | `sm_103` vector addition and device-to-device copies |

#### HGX systems

| Model | Virtual hardware | Fabric checks | CUDA checks | NCCL AllReduce |
| --- | --- | --- | --- | --- |
| `hgx-h100` | [8 H100 GPUs and 4 NVSwitches](docs/nvswitch.md#hgx-h100) | Fabric Manager registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b200` | [8 B200 GPUs and 2 NVSwitches](docs/nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b300` | [8 B300 GPUs and 2 NVSwitches](docs/nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |

See the
[`v0.7.0` support matrix](https://github.com/CheapGPU/virtual-gpu/blob/v0.7.0/README.md#support-matrix)
for the two-rank HGX H100 test and the two-, four-, and eight-rank HGX B200
and B300 tests.

#### NVSwitch

| Model | Virtual hardware | Driver checks |
| --- | --- | --- |
| `ls10` | [Third-generation NVSwitch](docs/nvswitch.md) | `nvidia-nvswitch` bind, device open, and unbind |

#### ConnectX-7 Bridge

| Model | Virtual hardware | Management checks |
| --- | --- | --- |
| `cx7-bridge` | [ConnectX-7 Bridge](docs/cx7-bridge.md) | Fabric Manager precheck and NVLSM forwarding-table readback |

### Nested VFIO passthrough

The `vfio-passthrough` profile uses Linux VFIO and libvirt in an outer VM to
assign a device to an inner VM. Both models check PCI identity and IRQ
assignment in the inner guest, release and reattachment, and rejection of a
shared IOMMU group. CI runs the GB202 case on pushes to `main`, pull requests,
and `main` merge-queue candidates. Run the configurable PCI fixture via the
workflow's `vfio_passthrough` input.

| Model | Virtual hardware | Inner-guest checks |
| --- | --- | --- |
| `gb202` | RTX 5090 with emulated VT-d | BAR sizes and flags, stock NVIDIA driver, CUDA vector addition, and device-to-device copies |
| `pci` | Configurable PCI fixture | Selected vendor ID, device ID, and class code |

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
value from the [support matrix](#support-matrix) to select a test.
For a nested test, use `--profile vfio-passthrough --model gb202` for the
RTX 5090 driver and CUDA test, or `--profile vfio-passthrough --model pci` for the
configurable PCI fixture.
Use `--vendor`, `--device`, and `--class-code` with that fixture.

### Run NVIDIA's upstream CUDA tests

Pull request CI runs `deviceQuery` and `vectorAdd` on the four standalone
GPUs (H100, B200, B300, and RTX 5090). It also runs the two-rank
`all_reduce_perf` check on HGX H100. Look for the `Upstream CUDA` checks
on your pull request. Documentation-only changes skip these checks.

For a local run, use `--upstream-cuda-test` with a built NVIDIA test executable.
Repeat the option to run multiple tests in one guest after the regular
stock-driver checks. The harness fails if any check fails.

- Build `deviceQuery` and `vectorAdd` from [CUDA Samples v13.0][cuda-samples]
  with CUDA Toolkit 13.0.3 in a supported build environment such as Ubuntu
  24.04. Link the CUDA Runtime statically and include the selected GPU's
  `sm_90`, `sm_100`, `sm_103`, or `sm_120` target when building `vectorAdd`.
- Build `all_reduce_perf` from [NCCL Tests v2.22.0][nccl-tests] with the same
  Toolkit and the NCCL 2.32.7 headers. Link the CUDA Runtime statically and
  NCCL dynamically so the executable uses the guest's pinned NCCL package.

On an Ubuntu 24.04 amd64 host, run
`scripts/build-upstream-cuda-tests.sh build/upstream-cuda` to build the same
executables as CI. Pass each executable's absolute path with its original basename.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gh100 \
  --upstream-cuda-test "$PWD/build/upstream-cuda/deviceQuery" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/vectorAdd"
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-h100 --nccl-ranks 2 \
  --upstream-cuda-test "$PWD/build/upstream-cuda/all_reduce_perf"
```

The harness uses each executable's exit status for its result. It also checks
that `deviceQuery` reports one CUDA device with the expected model and compute
capability. The software GPU reports 0 MHz for the GPU and memory clock
attributes because it has no physical clocks. `all_reduce_perf` runs its
correctness check on a 512-byte INT32 sum at the selected rank count. Timing and
bandwidth are informational.

[cuda-samples]: https://github.com/NVIDIA/cuda-samples/tree/3f1c50965017932fc81e6d94a3fc9e04c105b312
[nccl-tests]: https://github.com/NVIDIA/nccl-tests/tree/826b3e67e00e479cba37196806a5e310bf1adb20

### Run the CUDA compatibility suite

The pull request `CUDA compatibility` jobs run the same cases on H100, B200,
B300, and RTX 5090 with the stock NVIDIA driver and QEMU. The GitHub Actions
summary lists pass, fail, skip, timeout, or execution error for every completed
case. The compatibility jobs are advisory. The compatibility command returns
nonzero if any case fails to pass or the guest cannot complete the suite.

| Suite | What the selected upstream cases exercise |
| --- | --- |
| [NVIDIA CUDA Python 13.0.3][cuda-python] | Driver and Runtime APIs for memory, arrays, module loading, streams, memory-pool attributes, and CUDA graph operations |
| [NVIDIA CCCL 3.0.1][cccl] | CUB warp and block scans, including aggregate results |
| [ZLUDA ptx_tests][ptx-tests] | Carry, bit operations, conversion, and floating-point kernel results compared with the CPU reference |

The PTX suite uses up to 1,024 deterministic inputs per case. Its input limit
keeps the QEMU run bounded and leaves upstream PTX and result checks intact.
CUDA Python and CUB run their upstream test assertions unchanged. These cases
cover selected contracts and instruction families. The full upstream suites
cover additional models, APIs, algorithms, and inputs.

Build the bundle on Ubuntu 24.04 amd64 with GCC, CMake, Ninja, `m4`, `patch`,
`python3-pip`, and Rustup. Run the archive with the same QEMU host setup as above.

```sh
rustup toolchain install nightly-2026-02-17 --profile minimal
scripts/build-cuda-compatibility-tests.sh build/cuda-compatibility.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gh100 \
  --cuda-compatibility-suite build/cuda-compatibility.tar.gz
```

[cuda-python]: https://github.com/NVIDIA/cuda-python/tree/v13.0.3/cuda_bindings/tests
[cccl]: https://github.com/NVIDIA/cccl/tree/v3.0.1/cub/test
[ptx-tests]: https://github.com/vosen/ptx_tests/tree/76d4dcef6a2e40fb3ab173c2ceda5f0098218f8b

## Use in GitHub Actions

Use a runner with Rust, the host dependencies above, and read/write access
to `/dev/kvm`. See the [CI workflow](.github/workflows/ci.yml) for an Ubuntu
26.04 example. The action builds the model from the same commit as the test
and invokes the same `scripts/smoke-test.sh` entry point as local runs.

```yaml
- uses: CheapGPU/virtual-gpu@main
```

Set `model` to a value in the [support matrix](#support-matrix). On HGX H100,
B200, and B300, set `nccl-ranks` to `2`, `4`, or `8`. The default is two.
Use `--nccl-ranks` with `scripts/smoke-test.sh` to select the same test locally.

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
