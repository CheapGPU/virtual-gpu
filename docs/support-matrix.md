# Test coverage notes

See the [support matrix](../README.md#support-matrix) for the checks that
run on each model. This page describes the guest environment and CI coverage.

## Stock driver

The `driver` profile boots one Ubuntu 26.04 VM. The NVIDIA GPU and NVSwitch
tests use Canonical's precompiled NVIDIA 620.70.06 Server Open modules and
driver libraries. The CX7 Bridge test uses Linux `mlx5` and checks the preflight
script from the matching Ubuntu Fabric Manager package.

See the
[`v0.7.0` support matrix](https://github.com/CheapGPU/virtual-gpu/blob/v0.7.0/README.md#support-matrix)
for the two-rank HGX H100 test and the two-, four-, and eight-rank HGX B200
and B300 tests.

## Nested VFIO passthrough

The `vfio-passthrough` profile uses Linux VFIO and libvirt in an outer VM to
assign a device to an inner VM. Both models check PCI identity and IRQ
assignment in the inner guest, release and reattachment, and rejection of a
shared IOMMU group. On changes that run GPU acceptance, CI tests GB202 on
pull requests and in the `main` merge queue. The CI run for the merge-group
commit contains its acceptance results and coverage reports. To run the
configurable PCI fixture in CI, dispatch the [CI workflow](../.github/workflows/ci.yml)
with `vfio_passthrough` enabled.

See the [GitHub Actions example](../README.md#test-nested-vfio-passthrough)
or [run the nested test locally](testing.md#run-nested-vfio-passthrough).
