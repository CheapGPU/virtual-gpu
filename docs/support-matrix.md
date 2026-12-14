# Support matrix

These tables show the acceptance checks for each model on `main`. See the
[release notes](https://github.com/CheapGPU/virtual-gpu/releases) for coverage
at a version tag.

## Stock driver

The `driver` profile boots one Ubuntu 26.04 VM. Rubin GR100 uses NVIDIA
620.70.10 from the signed CUDA package repository. The other NVIDIA GPU and
NVSwitch tests use the stock 580.196.07 driver. The CX7 Bridge test uses Linux
`mlx5`.

### Standalone GPUs

| Model | Virtual hardware | Driver check | CUDA checks |
| --- | --- | --- | --- |
| `gb202` | [GeForce RTX 5090](gb202.md) | `nvidia-smi -L` | `sm_120` vector addition and device-to-device copies |
| `gh100` | [H100 80GB HBM3](gh100.md) | `nvidia-smi -L` | `sm_90` vector addition and device-to-device copies |
| `gb100` | [B200](gb100.md) | `nvidia-smi -L` | `sm_100` vector addition and device-to-device copies |
| `gb102` | [B300 SXM6 AC](gb100.md) | `nvidia-smi -L` | `sm_103` vector addition and device-to-device copies |
| `gr100` | [Rubin GR100 (one Vera Rubin NVL72 GPU)](gr100.md) | `nvidia-smi -L` | `sm_107` vector addition and device-to-device copies |

### HGX systems

| Model | Virtual hardware | Fabric checks | CUDA checks | NCCL AllReduce |
| --- | --- | --- | --- | --- |
| `hgx-h100` | [8 H100 GPUs and 4 NVSwitches](nvswitch.md#hgx-h100) | Fabric Manager registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b200` | [8 B200 GPUs and 2 NVSwitches](nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |
| `hgx-b300` | [8 B300 GPUs and 2 NVSwitches](nvswitch.md#hgx-b200-and-b300) | Fabric Manager and NVLSM registration | Shared memory, NVLink peer reads, and asynchronous peer copies | 2, 4, or 8 ranks |

See the
[`v0.7.0` support matrix](https://github.com/CheapGPU/virtual-gpu/blob/v0.7.0/README.md#support-matrix)
for the two-rank HGX H100 test and the two-, four-, and eight-rank HGX B200
and B300 tests.

### NVSwitch

| Model | Virtual hardware | Driver checks |
| --- | --- | --- |
| `ls10` | [Third-generation NVSwitch](nvswitch.md) | `nvidia-nvswitch` bind, device open, and unbind |

### ConnectX-7 Bridge

| Model | Virtual hardware | Management checks |
| --- | --- | --- |
| `cx7-bridge` | [ConnectX-7 Bridge](cx7-bridge.md) | Fabric Manager precheck and NVLSM forwarding-table readback |

## Nested VFIO passthrough

The `vfio-passthrough` profile uses Linux VFIO and libvirt in an outer VM to
assign a device to an inner VM. Both models check PCI identity and IRQ
assignment in the inner guest, release and reattachment, and rejection of a
shared IOMMU group. On changes that run GPU acceptance, CI tests GB202 on
pull requests, `main` merge-queue candidates, and pushes to `main`. To run the
configurable PCI fixture in CI, dispatch the [CI workflow](../.github/workflows/ci.yml)
with `vfio_passthrough` enabled.

| Model | Virtual hardware | Inner-guest checks |
| --- | --- | --- |
| `gb202` | RTX 5090 with emulated VT-d | BAR sizes and flags, stock NVIDIA driver, CUDA vector addition, and device-to-device copies |
| `pci` | Configurable PCI fixture | Selected vendor ID, device ID, and class code |

Choose a model using the [local smoke test or GitHub Action](../README.md#quick-start).
See the [testing guide](testing.md#run-nested-vfio-passthrough) for nested VFIO examples.
