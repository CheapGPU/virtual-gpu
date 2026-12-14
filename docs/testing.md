# Test Virtual GPU

Use the [GitHub Actions quick start](../README.md#use-in-github-actions) to
run the built-in checks in CI.

## Run locally

Use an x86-64 Linux host with read and write access to `/dev/kvm`, Rust 1.87
or newer, and QEMU with `vfio-user-pci`. On Ubuntu 26.04, install the host
dependencies and run the default RTX 5090 smoke test.

```sh
sudo apt-get install build-essential cargo curl python3 qemu-system-x86 qemu-utils xorriso
scripts/build.sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu
```

Set `--model` to a value from the [support matrix](../README.md#support-matrix)
to select a different device. Run `make test` for the Rust unit tests.

The smoke test verifies the Ubuntu guest image against its pinned checksum.
The VM installs packages from the Ubuntu Azure HTTPS archive. The GR100 test
also fetches pinned NVIDIA driver packages. The GitHub Action builds the
model from the same commit as the test and runs the same script.

## Run NVIDIA's upstream CUDA tests

Pull request CI runs `deviceQuery` and `vectorAdd` on the GH100 and GB202
boards in the support matrix and on Rubin GR100. It also runs the two-rank
`all_reduce_perf` check on HGX H100, B200, and B300. Look for the `Upstream CUDA`
checks on your pull request. Documentation-only changes skip these checks.

For a local run, use `--upstream-cuda-test` with a built NVIDIA test executable.
Repeat the option to run multiple tests in one guest after the regular
stock-driver checks. The harness fails if any check fails.

CI builds both sample sets with NVIDIA CUDA Toolkit 13.5.1 on Ubuntu 26.04
amd64. It links the CUDA Runtime statically and uses native GPU code so the
R580 guests can run the CUDA 13.5 binaries. The [CUDA Samples v13.0][cuda-samples] build targets
`sm_90` for GH100, `sm_120` for GB202, and `sm_107` for Rubin GR100. [NCCL Tests
v2.22.0][nccl-tests] targets `sm_90`, `sm_100`, and `sm_103` and links NCCL dynamically so
the guest uses its pinned NCCL 2.32.7 package.

To reproduce the CI build on an Ubuntu 26.04 amd64 build machine, install the
NVIDIA toolchain packages and run the sample build scripts.

```sh
sudo sh scripts/install-upstream-cuda-toolchain.sh
scripts/build-upstream-cuda-tests.sh build/upstream-cuda
scripts/build-upstream-cuda-tests.sh build/upstream-cuda/gr100 gr100
```

Pass each executable's absolute path with its original basename when running
the guest tests. See the [GR100 test commands](gr100.md) for Rubin.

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

## Run NCCL AllReduce on HGX

For HGX H100, B200, and B300, set `--nccl-ranks` to `2`, `4`, or `8`.
The default is two ranks.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-b200 --nccl-ranks 8
```

## Run nested VFIO passthrough

Use the `vfio-passthrough` profile to assign a device to an inner VM. Select
`gb202` to test the RTX 5090 driver and CUDA, or select `pci` to test a
configurable PCI identity.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --profile vfio-passthrough --model gb202
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --profile vfio-passthrough --model pci \
  --vendor 1002 --device 73bf --class-code 030000
```

## Test a configurable PCI device in GitHub Actions

Use the `pci` model with the `vfio-passthrough` profile to set a custom PCI
identity. Quote PCI IDs and class codes to preserve leading zeros.

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    profile: vfio-passthrough
    model: pci
    vendor-id: '1002'
    device-id: '73bf'
    class-code: '030000'
```

See the [coverage notes](support-matrix.md#nested-vfio-passthrough) for
shared nested VFIO checks and CI coverage.
