# Test coverage notes

See the [support matrix](../README.md#support-matrix) for the checks that
run on each model. This page describes the guest environment and CI coverage.

## Stock driver

The `driver` profile uses Ubuntu 26.04 guests with pinned NVIDIA packages
from the Ubuntu archive. Select `driver-branch: '580'` for 580.196.07 or
`driver-branch: '620'` for 620.70.06. The default is R620 Server Open. R580
uses the Open packages for standalone GPUs and LS10 and Server Open for HGX.
The CX7 Bridge test uses Linux `mlx5` and the selected branch's Fabric Manager
preflight script in one guest, followed by an InfiniBand RC data-path check
with a separate two-guest CX7 pair.

Pull requests and the merge queue run the full stock-driver, upstream CUDA,
and CUDA compatibility matrices for both branches on their supported models.
The standalone Rubin GR100 and its two-GPU NVLink scenario require R620.
Unqualified job names refer to R620. Jobs labeled `R580` run the same scenario
with R580.

The stock-driver CUDA check verifies compute capability, vector addition,
CTA-local shared memory and synchronization across warps, 2D, Z-axis, and 3D
launch coordinates, and two byte-checked local device copies. The fabric
scenarios run these checks on every GPU and require a result at each expected
PCI address, independent of the NCCL rank count. They also run the Fabric
Manager, peer transfer, and NCCL checks. The CUDA compatibility suite checks
data exchange across CTAs through distributed shared memory.

CUDA managed memory and memory pools are exercised on every fabric GPU
with the pinned stock driver. The HGX H100, H200, B200, and B300 scenarios
cover R580 and R620, and the GR100 NVLink scenario covers R620. Acceptance
requires both CUDA device attributes and passing pointer, memory-range,
graph-memory, and runtime memory-pool attribute cases at each PCI address.
The fabric checks also verify peer transfers and NCCL AllReduce. See
[issue #313](https://github.com/CheapGPU/virtual-gpu/issues/313).

See the
[`v0.7.0` support matrix](https://github.com/CheapGPU/virtual-gpu/blob/v0.7.0/README.md#support-matrix)
for the two-rank HGX H100 test and the two-, four-, and eight-rank HGX B200
and B300 tests.

## Nested VFIO passthrough

The `vfio-passthrough` profile uses Linux VFIO and libvirt in an outer KVM VM to
assign a device to an inner QEMU TCG VM. It checks PCI identity and IRQ
assignment in the inner guest, release and reattachment, and rejection of a
shared IOMMU group. For standalone GPUs it also checks NVIDIA driver enumeration, CUDA
vector addition, and two device-to-device copies inside the inner VM, then
verifies that the outer VM can reattach the device.

Pull request and merge-queue CI require direct and nested results for the
stock-driver CUDA check. NVIDIA's `deviceQuery` and `vectorAdd` samples and
the CUDA compatibility suite run in the direct VM. CI requires all of these
results for the same revision, for each [standalone GPU](../README.md#standalone-gpus)
on R580 and R620. GR100 requires R620. To run the configurable PCI fixture in CI, dispatch the
[CI workflow](../.github/workflows/ci.yml) with `vfio_passthrough` enabled.

See the [GitHub Actions example](../README.md#test-nested-vfio-passthrough)
or [run the nested test locally](testing.md#run-nested-vfio-passthrough).
