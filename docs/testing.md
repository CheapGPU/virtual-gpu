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

The `vfio-passthrough` and `driver-and-vfio` profiles require nested KVM.
The outer VM must have VMX or SVM and access to its own `/dev/kvm`.

Set `--model` to a value from the [support matrix](../README.md#support-matrix)
to select a different device. Run `make test` for the Rust unit tests.

The runner reads the vCPU counts and CPU feature settings for both VM layers from the pinned
[shared VM CPU profiles](https://github.com/CheapGPU/github-actions/tree/main/actions/vm-cpu-profiles).
Direct tests use the `direct` profile. Multi-device fabric explicitly requests
four vCPUs and uses the CPU feature settings required by the Fabric fixture.

The smoke test verifies the Ubuntu guest image against its pinned checksum.
The VM installs Ubuntu packages from the 2026-12-20 UTC snapshot. This keeps
both NVIDIA userspace versions available for the image's 7.0.0-44 kernel.
Verify both driver branches and Fabric Manager when updating the snapshot
in `tests/run-libvirt.py` or the guest image. Pass
`--driver-branch 580` to test R580. The default is R620, which Rubin GR100
requires. The GitHub Action builds the model from the same commit as the
test and runs the same script.

### Test Multi-Instance GPU (MIG)

Pass `--mig` to exercise the stock driver's MIG lifecycle on standalone H100
SXM, H100 PCIe, H200 SXM, B200, B300, and RTX PRO 6000 Blackwell Server and
Workstation models with R580 or R620. Test GR100 with R620.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gh100 --driver-branch 620 --mig
```

The emulator provides one compute-only GPU instance with one compute instance
using its available execution resources. The guest checks that CUDA enumerates
the same MIG UUID as `nvidia-smi`, runs vector addition and device copies, then
removes the instances and checks whole-device CUDA again. The Workstation
fixture runs headless with no emulated display engine. The stock-driver CI jobs
record the result for each applicable model and driver. Use `mig: 'true'` to run
the same check from the GitHub Action. With `driver-and-vfio`, the direct guest
runs the MIG lifecycle check.

Combine `--mig` and `--cuda-compatibility-suite` to also run the compatibility
cases on the created instance before it is removed. The direct guest runs the
suite on both the whole GPU and the instance. The nested guest runs the
whole-GPU suite. The MIG acceptance result records the instance UUID, parent
GPU UUID and PCI address, driver version, and passed case IDs. The cluster
probe queries the instance's cluster launch support and the maximum width for
its kernel. It exercises width 1 and width 2 where supported.

### Check Rust coverage before pushing

CI requires 76% Rust line coverage and 77% function coverage. The local pre-push
hook requires 77% line coverage and 78% function coverage. Each check uses one
test run for both thresholds and writes its HTML report to `build/coverage/html`.
CI reads both thresholds from `scripts/coverage.sh thresholds` before measuring.
The public Rust reporter checks the counters after HTML export, so the HTML
artifact remains available when coverage falls below a threshold.

Install `cargo-llvm-cov` and the Rust toolchain's `llvm-tools-preview` component
before enabling the hook in your clone.

```sh
cargo install --locked cargo-llvm-cov --version 0.9.1
rustup component add llvm-tools-preview
git config --local core.hooksPath .githooks
```

Commit your changes and push from that clean checkout so the hook measures the
commit being sent. Run `scripts/coverage.sh pre-push` to check both thresholds
without pushing.

### Runner package downloads

The stock, upstream CUDA and CUDA compatibility jobs give the runner 120 seconds
in total for the APT index refresh and QEMU dependency downloads. The runner
installs those archives with further downloads disabled. Package installation,
guest networking and CUDA execution keep their own deadlines.

If the download deadline expires, the [shared workflow](https://github.com/CheapGPU/github-actions/blob/b2851c834ef40b1b2ad3d5f5588c16fd07a08611/.github/workflows/nested-vm.yml)
schedules that case on a fresh runner with the same source, inputs and build.
The case gets three attempts total, shared with the first PCI checkpoint on
VFIO runs. APT errors, guest download timeouts and test failures fail the case.
A handoff uploads no acceptance or coverage artifacts. The protected stock
checks verify the matching R620 result for the tested commit. The final gate
also verifies the complete set of scenarios.

### Check QEMU acceptance coverage

CI requires the following QEMU acceptance line coverage on both R580 and R620.
The GB202 report combines direct-driver and CUDA compatibility profiles from
the same instrumented executable. Manual runs without a release tag run the
compatibility suite only for GB202 on both driver branches. Releases and manual
VFIO runs also include nested VFIO profiles. Selecting `vfio_passthrough` adds
the configurable PCI profiles to the R620 report.

| Model | Measured source | Minimum |
| --- | --- | ---: |
| GB202 | `src/gpu/fsp/gsp/compute/sass.rs` | 44.84% |
| LS10 | `src/nvswitch.rs` | 65% |
| CX7 Bridge | `src/cx7/command.rs` | 80% |

The `qemu-coverage-*` artifact contains the HTML report and per-file JSON
summary, including when the coverage check fails below the minimum.

## Run NVIDIA's upstream CUDA tests

Pull request and merge-queue CI run `deviceQuery` and `vectorAdd` in the
direct VM for each standalone GPU.
CI also runs `all_reduce_perf`, `all_gather_perf`, and `reduce_scatter_perf` at 2, 4,
and 8 ranks on HGX H100, H200, B200, and B300. The two-GPU GR100 NVLink model runs
all three tests at 2 ranks on R620.
At 8 ranks on HGX B200 and B300, AllReduce runs in one guest and AllGather and
ReduceScatter run in a second guest in parallel, on each driver branch.
The 2-rank job also runs `deviceQuery` and `vectorAdd` on every GPU in each
fabric model, once per applicable driver branch.
Each driver branch runs all applicable cases. Look for the `Upstream CUDA`
checks on your pull request. Documentation-only changes skip these checks.

For a local run, use `--upstream-cuda-test` with a built NVIDIA test executable.
Repeat the option to run multiple tests in one guest after the regular
stock-driver checks. The harness fails if any check fails.

CI builds both sample sets with NVIDIA CUDA Toolkit 13.5.1 on Ubuntu 26.04
amd64. It links the CUDA Runtime statically and uses native GPU code so the
R580 guests can run the CUDA 13.5 binaries. The [CUDA Samples v13.0][cuda-samples] build targets
`sm_90` for GH100, `sm_100` for B200, `sm_103` for B300, `sm_120` for GB202,
and `sm_107` for Rubin GR100. [NCCL Tests
v2.22.0][nccl-tests] targets `sm_90`, `sm_100`, `sm_103`, and `sm_107` and links NCCL dynamically so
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
  --upstream-cuda-test "$PWD/build/upstream-cuda/deviceQuery" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/vectorAdd" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/all_reduce_perf" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/all_gather_perf" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/reduce_scatter_perf"
```

The harness uses each executable's exit status for its result. It also checks
that `deviceQuery` reports one CUDA device with the expected model and compute
capability. On a fabric GPU, pass both samples together. The guest makes one
GPU visible to both samples and the runner checks its PCI address against the
expected slot. CI requires both passing results for each expected GPU address.
The software GPU reports 0 MHz for the GPU and memory clock
attributes because it has no physical clocks. The NCCL tests use a 512-byte
INT32 payload at the selected rank count and sum for the reduction operations.
The runner requires each collective to report a distinct GPU per rank and zero
incorrect values. CI verifies a separate acceptance result per board, driver,
rank count, and collective. Timing and bandwidth are informational.

[cuda-samples]: https://github.com/NVIDIA/cuda-samples/tree/3f1c50965017932fc81e6d94a3fc9e04c105b312
[nccl-tests]: https://github.com/NVIDIA/nccl-tests/tree/826b3e67e00e479cba37196806a5e310bf1adb20

## Run the CUDA compatibility suite

The `CUDA compatibility` jobs run all applicable cases in the direct VM for
each standalone GPU. They run on both stock driver branches,
with R620 only for Rubin GR100, when a pull request or merge-queue candidate
changes more than documentation.
The suite evaluates the same 28 cases for every GPU in HGX H100, H200, B200,
and B300 guests on R580 and R620, and for both GR100 NVLink GPUs on R620.
Every job uses the two-rank fabric fixture. The eight-GPU R580 combinations
run in four parallel jobs with two GPUs each to fit the merge queue deadline.
Use `--cuda-compatibility-shard` with a group number from 1 through 4 to run
one of these groups locally. The guest checks that each case process can see
only the selected GPU and matches it to its expected PCI address. The separate
NCCL jobs cover their supported rank counts.

The [main merge queue][main-merge-queue] allows 90 minutes for required checks
to report (`merge_queue.parameters.check_response_timeout_minutes`). At 60
minutes, GitHub removed a candidate whose checks were still running. A separate
successful run took 76 minutes to report its required result, including runner
queue time. See [the timeout investigation][merge-queue-timeout].

[main-merge-queue]: https://github.com/CheapGPU/virtual-gpu/rules/29437558
[merge-queue-timeout]: https://github.com/CheapGPU/virtual-gpu/issues/372

The `CUDA compatibility required` check combines the stock-driver, upstream CUDA,
and CUDA compatibility results. It combines the evidence from all four R580 jobs
and requires the full case roster for each fabric GPU exactly once.
Documentation-only changes pass the check without
booting a guest. The summary lists the GPU PCI address and every completed case
outcome. A fabric GPU can mark the CUDA Python pointer and memory-range
attribute cases inapplicable when the driver returns `managed_memory=0`, or
the graph-memory and runtime memory-pool attribute cases when it returns
`memory_pools=0`. The guest still invokes these tests and records the
matching driver attribute alongside the upstream skip. Other skips fail
qualification.

| Suite | What the selected cases exercise |
| --- | --- |
| [NVIDIA CUDA Python 13.0.3][cuda-python] | Driver and Runtime APIs for memory, arrays, module loading, streams, memory-pool attributes, and CUDA graph operations |
| [NVIDIA CCCL 3.0.1][cccl] | CUB warp and block scans, including aggregate results |
| [ZLUDA ptx_tests][ptx-tests] | Carry, bit operations, conversion, and floating-point kernel results compared with the CPU reference |
| CUDA thread-block clusters | Driver-reported cluster capability and synchronized reads and writes through distributed shared memory in one- and two-block clusters |

The cluster case runs on each standalone and fabric GPU and driver listed in the CI
matrix. It launches four blocks so the two-block launch checks both peer
addressing within a cluster and isolation between clusters.

The PTX suite uses up to 1,024 deterministic inputs per case. Its input limit
keeps the QEMU run bounded and leaves upstream PTX and result checks intact.
CUDA Python and CUB run their upstream test assertions unchanged. These cases
cover selected contracts and instruction families. The full upstream suites
cover additional models, APIs, algorithms, and inputs.

Build the bundles on Ubuntu 26.04 amd64 with the same CUDA 13.5.1 packages as
the sample build, plus NVRTC 13.5.1, CMake, Ninja, `m4`, `patch`, `python3-pip`,
and Rustup. The standard bundle keeps CUDA Runtime 13.0.3 for the pinned CUDA
Python tests on R580. The Rubin bundle uses CUDA Runtime 13.5.1. CUB uses
native GPU code, and the PTX tests use the guest's driver JIT. Run the archive
on a host that meets the [QEMU requirements](#run-locally).

CI builds `ptx_tests` once per workflow run, in parallel with the standard and
GR100 CUDA components. Each bundle includes that same executable and the native
CUB binaries for its target.

```sh
sudo sh scripts/install-upstream-cuda-toolchain.sh
sudo apt-get install cmake ninja-build m4 patch python3-pip \
  cuda-nvrtc-13-5=13.5.79-1 cuda-nvrtc-dev-13-5=13.5.79-1
rustup toolchain install nightly-2026-02-17 --profile minimal
scripts/build-cuda-compatibility-tests.sh build/cuda-compatibility.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gh100 \
  --cuda-compatibility-suite build/cuda-compatibility.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-h100 \
  --cuda-compatibility-suite build/cuda-compatibility.tar.gz
```

For GR100, build the same suite with CUDA Toolkit 13.5.1 and native
`sm_107` CUB binaries.

```sh
scripts/build-cuda-compatibility-tests.sh build/cuda-compatibility-gr100.tar.gz gr100
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gr100 \
  --cuda-compatibility-suite build/cuda-compatibility-gr100.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gr100-nvlink \
  --cuda-compatibility-suite build/cuda-compatibility-gr100.tar.gz
```

[cuda-python]: https://github.com/NVIDIA/cuda-python/tree/v13.0.3/cuda_bindings/tests
[cccl]: https://github.com/NVIDIA/cccl/tree/v3.0.1/cub/test
[ptx-tests]: https://github.com/vosen/ptx_tests/tree/76d4dcef6a2e40fb3ab173c2ceda5f0098218f8b

## Run upstream CCCL test artifacts

GPU CI builds a native SM120 C++17 subset once for both stock GB202 drivers.
Each driver runs the [30 libcu++ tests](../tests/cccl-gb202-lit.txt) and
[CUB control](../tests/cccl-gb202-ctest.txt) in a direct guest through the
shared VM workflow. The required check compares the guest reports against
both lists, including the driver, configuration and every case outcome.
Missing, duplicate, skipped or unexpected cases fail verification.

CI uses `--cccl-lit-workers 2` for this selection. Other replays default to
one lit worker so each GPU diagnostic can be traced to one test. CTest
runs serially in both cases.

The [shared guest](../tests/cccl-guest.sh) gives each libcu++ test 120 seconds.
The [replay command](../tests/cccl-lit.sh) passes this limit to both lit and
CCCL's native executor, which starts using its own configuration before lit
applies command-line options. Only `cuda/iterators/shuffle_iterator/uniformity.pass.cpp`
retains the upstream 200-second limit. It passed in about 135 seconds on
both GB202 drivers under load ([#798](https://github.com/CheapGPU/virtual-gpu/issues/798)).
CTest and the VM deadline have independent limits.

The build checks timeout handling with temporary executables in a separate
output tree. A native timeout reports the executable and limit, leaves the
case `UNRESOLVED`, and fails the replay after the remaining cases run.

With the build tools below installed, run `scripts/build-cccl-gb202.sh` and
use `build/cccl-gb202.tar.gz` as the suite in the two smoke tests below.
The CI build uses Ubuntu's `llvm-21-tools` with `/usr/lib/llvm-21/bin` on
`PATH` and the CUDA 13.5 NVRTC and cuRAND development packages. When
LLVM's `FileCheck` is available, CUB also requires `cuobjdump` during
configuration. Install `cuda-cuobjdump-13-5=13.5.76-1` on the build host.

Use CUDA Toolkit 13.5.79, Ubuntu's `cmake` package, Ninja, and LLVM lit on
an Ubuntu 26.04 amd64 build host. RAPIDS records the absolute CMake path
in CTest launchers. The configure script uses `/usr/bin/cmake` to match
the guest even when a hosted runner provides another CMake on `PATH`.
Make `lit` available on `PATH` before configuring. The configure
script prints the path to the source and native builds for its pinned CCCL
release.

The [v3.6.1 GPU inventory](cccl-v3.6.1-gpu-inventory.json) records the exact
CCCL commit, 1,251 CTest GPU execution names, all 3,891 libcu++ lit names,
upstream exclusions, and their mapping to the accepted models, driver branches,
and profiles. Each NVIDIA lit executable runs its entry point on the host and
in a GPU kernel through `force_include.h`; scanning individual sources for
kernel launch syntax misses most GPU tests. For C++17, 3,515 lit names are
eligible for GPU replay; for C++20, 3,552 are eligible. These are inventory
counts, not execution results.

```sh
cccl=$(scripts/configure-cccl-tests.sh 120)
/usr/bin/cmake --build "$cccl/sm120" --target cub.test cub.example thrust.cpp.cuda.test libcudacxx.test.c2h_all \
  thrust.cpp.cuda.example libcudacxx.test.debugging generate_ctest_json
lit_filter=$(python3 scripts/cccl-lit-runtime-filter.py 17)
LIBCUDACXX_SITE_CONFIG="$cccl/sm120/libcudacxx/test/libcudacxx/lit.site.cfg" \
  lit '-Dexecutor=NoopExecutor()' -Dtest_executable_mode=build \
  --filter "$lit_filter" "$cccl/source/libcudacxx/test/libcudacxx"
ctest --test-dir "$cccl/sm120" --show-only=json-v1
```

Pass `20` as the second argument to `scripts/configure-cccl-tests.sh` for
the upstream C++20 GPU configuration. This creates a separate build directory
such as `sm120-cpp20`; use `20` with the lit filter helper in that build. List
the requested CTest GPU cases in `ctest-tests.txt`, one name per line from the
versioned inventory and the selected build's CTest registration. Generate the
applicable roster with `python3 scripts/cccl-ctest-roster.py sm120-cpp17`;
`--unexercised` prints the known empty selections separately. The upstream
NoopExecutor only compiles lit executables; its status for a runtime-expected-
failure case is not a GPU result. Confirm the selected executables exist before
packaging and report build failures separately. For the pinned SM120/C++17 build,
the inventory records 24 CUB CTest selections that match no Catch2 test case
on physical GB202. Report these selections separately and omit them from the
applicable execution roster; do not count their CTest exit status as a pass.

For a physical baseline, retain the Catch2 summary in JUnit just as the guest
does. Run the selected lit tests with `--output lit.json` and save their expected
names in `lit-tests.txt`. Check both native exit codes and the report verifier.

```sh
ctest --test-dir "$cccl/sm120" --tests-from-file "$PWD/ctest-tests.txt" \
  --no-tests=error --timeout 300 -j 1 --test-output-truncation middle \
  --test-output-size-passed 1048576 --test-output-size-failed 1048576 \
  --output-junit "$PWD/ctest.xml"
python3 tests/cccl-results.py ctest-tests.txt ctest.xml lit-tests.txt lit.json
```

Catch2 can return success when a memory limit skips one or more cases.
The verifier reports `partial` when some cases skipped and `skipped` when
all did. Both fail verification, even if assertions ran before the skip.

For `libcudacxx.test.cuda.barrier.shared_memory_barrier`, the verifier also
reports `skipped` when Catch2 reports `assertions: - none -`. The
[pinned test](https://github.com/NVIDIA/cccl/blob/51ff67e003ddce4f4e54250fb18b3b4906bfc7ef/libcudacxx/test/libcudacxx/cuda/barrier/shared_memory_barrier.cu#L596-L628)
returns before launching its kernels if the driver API is below CUDA 13.4
or the device has a compute capability below 9.0.

The guest installs the compiler used by lit for configuration checks. It
inspects the packaged ELF dependencies before installing optional CUDA
runtimes. For example, `cub.test.nvrtc` requires NVRTC, while the GB202
regression subset needs neither NVRTC nor cuRAND.

Package the build with the same lit filter used to compile it and run it under
the stock guest driver. The `.` filter includes compile-only, negative-compile,
and upstream-unsupported cases, so it cannot establish complete GPU execution
coverage. If the full artifact exceeds the guest disk, partition the requested
CTest and lit names into disjoint batches, then reconcile the union against the
inventory. Set the additional VM time to match each workload and device count.
The released `copy_llm` case OOM-killed the default 2 GiB guest after allocating
its decode logits. Give CCCL replays 8 GiB of guest system RAM; this setting is
separate from the emulated GPU framebuffer capacity.

```sh
scripts/package-cccl-tests.sh "$cccl" sm120 ctest-tests.txt "$lit_filter" build/cccl-sm120.tar.gz
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gb202 \
  --driver-branch 580 --cccl-suite build/cccl-sm120.tar.gz --cccl-minutes 20 \
  --cccl-guest-memory-mib 8192
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model gb202 \
  --driver-branch 620 --cccl-suite build/cccl-sm120.tar.gz --cccl-minutes 20 \
  --cccl-guest-memory-mib 8192
```

The same input works with the nested VFIO profile, with `--mig` on eligible
models, and in fabric guests. Fabric guests run with one GPU visible at a time
by default. For upstream tests that use multiple devices, add
`--cccl-fabric-all-gpus` to replay once with the full fabric inventory visible.
Set `VM_CONSOLE_DIR` to an existing directory to keep the nested VM's full
console with the native failure diagnostics. The host prints its per-case
results in the main log.
CTest and lit report their own outcomes. Treat absent, skipped, or empty CTest results,
unsupported lit cases, and execution failures as incomplete qualification. The full CCCL matrix remains available on demand. See [#323](https://github.com/CheapGPU/virtual-gpu/issues/323)
for the expanded qualification.

## Run NCCL AllReduce on HGX

Set `--nccl-ranks` to `2`, `4`, or `8` for any HGX model.
The default is two ranks.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-b200 --nccl-ranks 8
```

## Run nested VFIO passthrough

Use the `vfio-passthrough` profile to assign a device to an inner VM. Select a
[standalone GPU](../README.md#standalone-gpus) to test the stock NVIDIA driver
and CUDA, or select `pci` to test a configurable PCI identity.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --profile vfio-passthrough --model gh100
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --profile vfio-passthrough --model pci \
  --vendor 1002 --device 73bf --class-code 030000
```

Use `--profile driver-and-vfio` with a standalone GPU to run the direct
stock-driver and nested VFIO/CUDA tests in parallel on one runner. The GitHub
Action also accepts the combined profile. The release workflow runs the direct
stock and nested VFIO checks on separate runners and requires both results for
the same revision and driver branch. Each test uses its own guest disks,
sockets, and serial log.
The RTX 5090 run summary includes guest timings for boot, driver setup, and CUDA.

Each direct or outer VM has up to five minutes to start the guest script.
Package installation and tests use the remaining scenario budget. After the
script reports its exit code, cloud-init has up to 90 seconds to request
poweroff. QEMU then has up to 90 seconds to exit cleanly. Neither window
extends the original deadline. The runner logs the observed durations in
`VM_PHASE_SECONDS` and identifies the expired phase on failure.

Both PCI cycles share a 12-minute deadline measured from the outer VM's boot.
The PCI fixture uses `loglevel=6` to limit serial I/O during nested startup.
It retains early kernel notices, warnings, errors and the fixture's own
progress messages. The CUDA guest keeps its stock console settings.

For manual and release runs, the
[shared VFIO workflow](https://github.com/CheapGPU/github-actions/blob/b2851c834ef40b1b2ad3d5f5588c16fd07a08611/.github/workflows/nested-vm.yml)
allows 60 seconds from the start of the first GPU PCI wait through guest
shutdown. If that limit expires, even during a `virsh domstate` poll, the
controller checks the `virsh domstats` snapshot collected before destroying
the domain. Only a successful snapshot showing a running guest can qualify
for a retry. An unknown state, a late shutdown or an expired scenario or
poweroff deadline fails the attempt.

For a retry, the controller must also confirm device reattachment and
the outer VM must exit cleanly. GitHub then runs the same
case and build on a fresh runner, up to three attempts in total. GitHub
chooses the CPU. A third timeout or any other error fails the case.
Only a passing attempt uploads acceptance results and coverage profiles.
The same first-cycle limit applies to the configurable PCI fixture. The
second PCI cycle and CUDA keep their existing deadlines. Local runs and
individual composite steps do not request fresh runners.

The pinned [VM runtime](https://github.com/CheapGPU/github-actions/blob/b2851c834ef40b1b2ad3d5f5588c16fd07a08611/actions/vm-cpu-profiles/vm_test.py)
builds overlays and NoCloud seeds, runs QEMU and verifies each paused
libvirt domain before resume. The same runtime is staged in the outer guest.
It masks scheduled APT timers at boot. This covers direct and outer guests as well as
the nested Ubuntu CUDA guest. The guest reports a failed result if either
timer is still enabled or active. Explicit driver installation still runs.

The PCI and CUDA guests request their own poweroff. Once the controller sees
that request, it allows up to 90 seconds for a clean libvirt shutdown, using
the [shared QEMU exit limit](https://github.com/CheapGPU/github-actions/blob/b2851c834ef40b1b2ad3d5f5588c16fd07a08611/actions/capture-vm-console/qemu_shutdown.py).
The earlier scenario deadline still applies. The controller reserves one exit
window for device reattachment and outer VM shutdown.

The summary identifies the PCI cycle and last observed phase if its wait
fails. The nested CUDA check ends early if a required filesystem failure
leads to emergency mode or if PID 1 freezes after systemd manager startup
fails. Success requires the CUDA result, normal guest shutdown and verified
device reattachment.

Add the [upstream samples](#run-nvidias-upstream-cuda-tests) or the
[compatibility suite](#run-the-cuda-compatibility-suite) to either profile.
For example, run the built samples in both VMs on the RTX 5090 with R580.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --profile driver-and-vfio \
  --model gb202 --driver-branch 580 \
  --upstream-cuda-test "$PWD/build/upstream-cuda/deviceQuery" \
  --upstream-cuda-test "$PWD/build/upstream-cuda/vectorAdd"
```

## Publish a version

In GitHub Actions, run the [CI workflow](../.github/workflows/ci.yml) on `main`
with `release_tag` set to the intended version, such as `v0.11.0`. The workflow
checks Rust coverage, direct CUDA acceptance, and all required nested KVM VFIO
cases on the same commit. After the checks pass, it tags that exact commit and
publishes the GitHub Release. Use **Re-run failed jobs** to retry the same commit
if a runner fails. To exercise nested VFIO without publishing, run the workflow
with `vfio_passthrough` enabled and leave `release_tag` blank.

## Test a configurable PCI device in GitHub Actions

Use the `pci` model with the `vfio-passthrough` profile to set a custom PCI
identity. Quote PCI IDs and class codes to preserve leading zeros.

```yaml
jobs:
  pci:
    uses: CheapGPU/virtual-gpu/.github/workflows/virtual-gpu.yml@main
    with:
      profile: vfio-passthrough
      model: pci
      vendor-id: '1002'
      device-id: '73bf'
      class-code: '030000'
```

See the [coverage notes](support-matrix.md#nested-vfio-passthrough) for
shared nested VFIO checks and CI coverage.
