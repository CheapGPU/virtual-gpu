# LS10 NVSwitch

The LS10 model provides a third-generation NVSwitch (`10de:22a3`) over
vfio-user. The standalone switch exposes its PCI and engine discovery
interfaces, the Switch Offload Engine (SOE) queues and DMA, and board
configuration through a synthetic VBIOS table. It has zero active NVLink
ports.

Run the stock NVIDIA driver test in one Ubuntu 26.04 VM.

```sh
scripts/build.sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model ls10
```

The test requires `nvidia-nvswitch` to bind to the PCI device, open
`/dev/nvidia-nvswitch0`, and detach without driver errors. Use `model: ls10` in the
GitHub Action.

## HGX H100

The HGX H100 model connects eight H100 80GB HBM3 devices to four LS10 switches.
The devices share the 144 NVLink connections defined in the
[NVIDIA HGX H100 baseboard topology](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#the-nvidia-hgx-h100-gpu-baseboard).
The switch model exposes its routing tables and relays GPU registration
messages between the stock driver and Fabric Manager.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-h100
```

The test uses a single Ubuntu 26.04 VM with 6 GiB of RAM and four vCPUs.
It installs the [selected NVIDIA driver and Fabric Manager](support-matrix.md#stock-driver)
from the [Ubuntu snapshot used for guest testing](testing.md). It requires four PCI devices bound to `nvidia-nvswitch`,
an active Fabric Manager service, and eight H100 GPUs reporting
`Completed` and `Success` in the `nvidia-smi` Fabric state and status fields.
Use `model: hgx-h100` in the GitHub Action.

For a custom QEMU setup, start the model with
`build/virtual-gpu --hgx-h100 SOCKET_DIRECTORY`. It creates `card1.sock`
through `card12.sock` in the existing directory. Connect the eight GPUs
first, followed by the four switches, using separate PCIe root ports
as in the [VM test harness](../tests/run-libvirt.py).

The CUDA test covers all eight registered GPUs. It tests each GPU as the
source and destination of a peer transfer, including GPU 7 to GPU 0. For
each pair it verifies shared-memory CUDA execution, a kernel that reads a
peer allocation over NVLink, and both asynchronous peer copies. The runner
checks the source, destination, and length in the device copy trace.

The guest runs NCCL 2.32.7 AllReduce on two GPUs by default. Set
`nccl-ranks` in the GitHub Action or `--nccl-ranks` in the smoke test to use
four or eight ranks. Each rank checks all 128 integer sums, and the runner
requires modeled NVLink writes from every participating GPU. Each H100 has
a 2 GiB virtual framebuffer for the stock driver's allocations and the NCCL
peer buffers.

## HGX H200

The HGX H200 model connects eight [H200 SXM GPUs](gh100.md) to four LS10
switches using the [HGX H100 NVLink topology](#hgx-h100). It uses the same
guest setup and checks the H200 identity and fabric registration on all
eight GPUs, CUDA peer reads and copies, and NCCL AllReduce at two, four,
or eight ranks. Each GPU has a 2 GiB virtual framebuffer.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-h200 --nccl-ranks 8
```

Use `model: hgx-h200` in the GitHub Action. For a custom QEMU setup, start
`build/virtual-gpu --hgx-h200 SOCKET_DIRECTORY` and connect its twelve
sockets in the same order as HGX H100.

## HGX B200 and B300

Each model connects eight GPUs of the selected type to two fourth-generation
NVSwitches over the [NVIDIA HGX B200 and B300 baseboard topology](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#the-nvidia-hgx-b200-b300-gpu-baseboard).
Each virtual CX7 Bridge exposes one switch to the stock Linux mlx5 driver.
The switches share a management subnet through their service ports.

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-b200
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model hgx-b300
```

The test uses one Ubuntu 26.04 VM with 8 GiB of RAM and four vCPUs. The
selected branch's Fabric Manager runs with NVLSM 2025.12.211 and
its Fabric Manager plugin. The test requires eight distinct GPUs of the
selected type reporting fabric state `Completed` and status `Success` in
`nvidia-smi`. Set `model` to `hgx-b200` or `hgx-b300` in the GitHub Action.

Both tests cover all eight GPUs, with each GPU serving as the source and
destination of a peer transfer. On each pair, a kernel on the destination
reads the source allocation over the registered NVLink fabric and verifies
every element of the vector-add result for two input patterns.

Each pair also runs `cuMemcpyPeerAsync` on the destination stream. The
test compares every destination byte, including a guard after the shorter
transfer, and the runner checks the source, destination, and length against
the device model's copy-engine trace.

The guest runs NCCL 2.32.7 on two GPUs by default. Select four or eight ranks
with the GitHub Action's `nccl-ranks` input or the smoke test's `--nccl-ranks`
option. Each rank submits different inputs to `ncclAllReduce` and verifies
all 128 returned integer sums. The runner also checks for modeled NVLink
writes from every participating GPU. Each GPU has a 2 GiB virtual
framebuffer for the stock library's transport buffers and the driver's
allocations.

For a custom QEMU setup, run `build/virtual-gpu` with `--hgx-b200` or
`--hgx-b300` and an existing socket directory. Attach `card1.sock` through `card8.sock` as the
GPUs and `card9.sock` and `card10.sock` as the CX7 Bridge functions, each
behind a separate PCIe root port. This profile exercises subnet discovery,
routing configuration, and GPU registration.
