# Virtual GPU

Run GPU driver, CUDA, NCCL, and device management checks in GitHub Actions on a
CPU-only Linux runner. Virtual GPU implements PCI device models in userspace
and connects them to QEMU through [vfio-user](https://www.qemu.org/docs/master/system/devices/vfio-user.html).

## Use in GitHub Actions

Add the following workflow to `.github/workflows/virtual-gpu.yml` in your
repository. It sets up QEMU and KVM on an Ubuntu 26.04 runner and runs the
built-in RTX 5090 driver and CUDA checks on pull requests. Once the workflow
is on your default branch, you can also [run it manually](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
from the **Actions** tab.

```yaml
name: Virtual GPU
on: [pull_request, workflow_dispatch]

permissions:
  contents: read

jobs:
  virtual-gpu:
    runs-on: ubuntu-26.04
    steps:
      - name: Check out the runner setup
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          repository: CheapGPU/virtual-gpu
          ref: main
          path: virtual-gpu
          persist-credentials: false
      - name: Set up QEMU and KVM
        run: sh virtual-gpu/.github/setup-qemu-runner.sh
      - name: Test RTX 5090
        uses: CheapGPU/virtual-gpu@main
        with:
          model: gb202
```

On a runner that already has Rust 1.87 or newer, QEMU with `vfio-user-pci`, the
[host packages](.github/setup-qemu-runner.sh), and read/write access to
`/dev/kvm`, add just the Virtual GPU step. For reproducible runs, pin the
setup checkout and the action to the same commit SHA.

Set `driver-branch` to `'580'` to run the selected scenario with NVIDIA
R580. The default is `'620'`. See the [driver coverage notes](docs/support-matrix.md#stock-driver)
for the pinned package versions and model coverage.

### Test HGX with NCCL

Set `model` to an HGX entry in the support matrix. Set `nccl-ranks` to `2`,
`4`, or `8` to choose how many ranks run AllReduce. The default is two.

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    model: hgx-b200
    nccl-ranks: '8'
```

### Test nested VFIO passthrough

Use `profile: vfio-passthrough` to test Linux assigning a device from an outer
VM to an inner VM. Choose a [standalone GPU](#standalone-gpus) for driver and
CUDA checks, or see the
[configurable PCI example](docs/testing.md#test-a-configurable-pci-device-in-github-actions).

```yaml
jobs:
  nested:
    uses: CheapGPU/virtual-gpu/.github/workflows/virtual-gpu.yml@main
    with:
      profile: vfio-passthrough
      model: gb202
```

The reusable workflow builds once and can move a slow first PCI cycle to
two fresh runners. Pin the workflow to a commit for reproducible runs.
With `driver-and-vfio` the direct driver job runs independently and only
the nested job can retry. Calling the composite action inside `steps`
keeps the test on the caller's runner.

## Support matrix

Use a value from the **Model** column for the action's `model` input. These
tables cover `main`. See the [release notes](https://github.com/CheapGPU/virtual-gpu/releases)
for coverage at a version tag.

### Standalone GPUs

| Model | Virtual hardware | Driver check | CUDA checks |
| --- | --- | --- | --- |
| `gb202` | [GeForce RTX 5090](docs/gb202.md) | `nvidia-smi -L` | `sm_120` vector addition and device-to-device copies |
| `rtx-pro-6000-server` | [RTX PRO 6000 Blackwell Server Edition](docs/gb202.md) | `nvidia-smi -L` | `sm_120` vector addition and device-to-device copies |
| `rtx-pro-6000-workstation` | [RTX PRO 6000 Blackwell Workstation Edition](docs/gb202.md) | `nvidia-smi -L` | `sm_120` vector addition and device-to-device copies |
| `gh100` | [H100 80GB HBM3](docs/gh100.md) | `nvidia-smi -L` | `sm_90` vector addition and device-to-device copies |
| `h100-pcie` | [H100 PCIe 80 GB](docs/gh100.md) | `nvidia-smi -L` | `sm_90` vector addition and device-to-device copies |
| `h200-sxm` | [H200 SXM 141 GB](docs/gh100.md) | `nvidia-smi -L` | `sm_90` vector addition and device-to-device copies |
| `gb100` | [B200](docs/gb100.md) | `nvidia-smi -L` | `sm_100` vector addition and device-to-device copies |
| `gb102` | [B300 SXM6 AC](docs/gb100.md) | `nvidia-smi -L` | `sm_103` vector addition and device-to-device copies |
| `gr100` | [Rubin GR100 (one Vera Rubin NVL72 GPU)](docs/gr100.md) | `nvidia-smi -L` | `sm_107` vector addition and device-to-device copies |

### Multi-GPU NVLink scenarios

| Model | Virtual hardware | Fabric checks | CUDA checks | NCCL AllReduce |
| --- | --- | --- | --- | --- |
| `hgx-h100` | [8 H100 GPUs and 4 NVSwitches](docs/nvswitch.md#hgx-h100) | Fabric Manager registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-h200` | [8 H200 GPUs and 4 NVSwitches](docs/nvswitch.md#hgx-h200) | Fabric Manager registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b200` | [8 B200 GPUs and 2 NVSwitches](docs/nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b300` | [8 B300 GPUs and 2 NVSwitches](docs/nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `gr100-nvlink` | [2 Rubin GR100 GPUs and 2 modeled NVLink switches](docs/gr100.md#two-gpu-nvlink-test) | Fabric Manager and NVLSM registration on R620 | Shared memory, NVLink peer reads, and byte-verified asynchronous peer copies | 2 ranks |

### NVSwitch and ConnectX-7 Bridge

| Model | Virtual hardware | Checks |
| --- | --- | --- |
| `ls10` | [Third-generation NVSwitch](docs/nvswitch.md) | `nvidia-nvswitch` bind, device open, and unbind |
| `cx7-bridge` | [ConnectX-7 Bridge](docs/cx7-bridge.md) | Fabric Manager precheck, NVLSM forwarding-table readback, and [cross-guest RC transfers](docs/cx7-bridge.md#cross-guest-rc-transfers) |

### Nested VFIO

Use these models with `profile: vfio-passthrough`.

| Model | Virtual hardware | Inner-guest checks |
| --- | --- | --- |
| [Standalone GPU models](#standalone-gpus) | Emulated GPU with VT-d | Stock NVIDIA driver, CUDA vector addition, and device-to-device copies. RTX 5090 also checks BAR sizes and flags. |
| `pci` | Configurable PCI fixture | Selected vendor ID, device ID, and class code |

See the [coverage notes](docs/support-matrix.md) for driver versions, shared
VFIO checks, and how repository CI runs them.

## Guides

- [Run locally and use upstream CUDA and NCCL tests](docs/testing.md)
- [Connect a device to QEMU and choose a PCI identity](docs/qemu.md)

## License

Virtual GPU is available under the [MIT License](LICENSE).
The `vfio_user` dependency is available under the [Apache 2.0 license](https://crates.io/crates/vfio_user/0.1.8).
