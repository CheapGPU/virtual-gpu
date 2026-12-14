# Test Virtual GPU

Follow the [quick start](../README.md#quick-start) to set up the host and run
the default smoke test. Use a model from the [support matrix](support-matrix.md)
with `--model` locally or the `model` input in GitHub Actions.

Run `make test` for the Rust unit tests. The smoke test verifies the Ubuntu
guest image against its pinned checksum, and the VM installs packages from the
Ubuntu Azure HTTPS archive. The GR100 test also fetches pinned NVIDIA driver
packages. The GitHub Action builds the model from the same commit as the
test and runs the same smoke-test script.

## Run NVIDIA's upstream CUDA tests

Pull request CI runs `deviceQuery` and `vectorAdd` on H100, RTX 5090, and Rubin
GR100. It also runs the two-rank `all_reduce_perf` check on HGX H100, B200, and
B300. Look for the `Upstream CUDA` checks on your pull request. Documentation-only
changes skip these checks.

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

## Run NCCL AllReduce on HGX

For HGX H100, B200, and B300, set `--nccl-ranks` locally or `nccl-ranks` in
GitHub Actions to `2`, `4`, or `8`. The default is two ranks.

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    model: hgx-b200
    nccl-ranks: '8'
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

In GitHub Actions, set the same profile and model. Quote PCI IDs and class
codes to preserve leading zeros.

```yaml
- uses: CheapGPU/virtual-gpu@main
  with:
    profile: vfio-passthrough
    model: pci
    vendor-id: '1002'
    device-id: '73bf'
    class-code: '030000'
```

See the [support matrix](support-matrix.md#nested-vfio-passthrough) for
inner-guest checks and CI coverage.
