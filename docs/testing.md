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
The VM installs pinned packages from the Ubuntu Azure HTTPS archive. Pass
`--driver-branch 580` to test R580. The default is R620, which Rubin GR100
requires. The GitHub Action builds the model from the same commit as the
test and runs the same script.

## Run NVIDIA's upstream CUDA tests

Pull request and merge-queue CI run `deviceQuery` and `vectorAdd` on H100, B200, B300,
RTX 5090, and Rubin GR100. It also runs the two-rank `all_reduce_perf`
check on HGX H100, B200, and B300. Each driver branch runs the same applicable cases.
Look for the `Upstream CUDA` checks on
your pull request. Documentation-only changes skip these checks.

For a local run, use `--upstream-cuda-test` with a built NVIDIA test executable.
Repeat the option to run multiple tests in one guest after the regular
stock-driver checks. The harness fails if any check fails.

- Build `deviceQuery` and `vectorAdd` from [CUDA Samples v13.0][cuda-samples]
  with CUDA Toolkit 13.0.3 in a supported build environment such as Ubuntu
  24.04. Link the CUDA Runtime statically and include the selected GPU's
  `sm_90`, `sm_100`, `sm_103`, or `sm_120` target when building `vectorAdd`.
  For Rubin GR100, use CUDA Toolkit 13.5.1 and target `sm_107`.
- Build `all_reduce_perf` from [NCCL Tests v2.22.0][nccl-tests] with the same
  Toolkit and the NCCL 2.32.7 headers. Include `sm_90` for H100, `sm_100` for
  B200, and `sm_103` for B300. Link the CUDA Runtime statically and NCCL
  dynamically so the executable uses the guest's pinned NCCL package.

On an Ubuntu 24.04 amd64 host, run
`scripts/build-upstream-cuda-tests.sh build/upstream-cuda` to build the same
executables as CI. See the [GR100 test commands](gr100.md) for the Rubin
executables. Pass each executable's absolute path with its original basename.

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

## Run the CUDA compatibility suite

The `CUDA compatibility` jobs run the same cases on H100, B200, B300, and RTX 5090
with both stock driver branches. They also run on Rubin GR100 with R620. They run on pull requests
and their merge-queue candidates when the change affects more than documentation.
The `CUDA compatibility required` check combines the stock-driver, upstream CUDA,
and CUDA compatibility results. Documentation-only changes pass the check without
booting a guest.
The GitHub Actions summary lists pass, fail, skip, timeout, or execution error
for every completed case. Each model job and the local command fail if a case
fails to pass or the guest cannot complete the suite.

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

Build the bundle on Ubuntu 24.04 amd64 with GCC, CMake, Ninja, `make`, `m4`, `patch`,
`python3-pip`, and Rustup. Run the archive on a host that meets the
[QEMU requirements](../README.md#run-locally).

```sh
rustup toolchain install nightly-2026-02-17 --profile minimal
scripts/build-cuda-compatibility-tests.sh build/cuda-compatibility.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gh100 \
  --cuda-compatibility-suite build/cuda-compatibility.tar.gz
```

For GR100, build the same suite with CUDA Toolkit 13.5.1 and native
`sm_107` CUB binaries.

```sh
scripts/build-cuda-compatibility-tests.sh build/cuda-compatibility-gr100.tar.gz gr100
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gr100 \
  --cuda-compatibility-suite build/cuda-compatibility-gr100.tar.gz
```

[cuda-python]: https://github.com/NVIDIA/cuda-python/tree/v13.0.3/cuda_bindings/tests
[cccl]: https://github.com/NVIDIA/cccl/tree/v3.0.1/cub/test
[ptx-tests]: https://github.com/vosen/ptx_tests/tree/76d4dcef6a2e40fb3ab173c2ceda5f0098218f8b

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
