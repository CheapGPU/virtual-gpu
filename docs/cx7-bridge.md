# CX7 Bridge device model

The ConnectX-7 (CX7) Bridge model presents one limited PCI function used
for NVSwitch management on NVIDIA HGX B200 and B300 systems. It exposes
PCI ID `15b3:1021`, class `020700` (InfiniBand controller), and the read-only
VPD marker `SMDL=SW_MNG`. The local port reports `Initializing` and `LinkUp`.
One virtual NVSwitch is connected to it through the management link.

Run the driver test on a Linux host with KVM and QEMU, using the setup in
the [testing guide](testing.md#run-locally).

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model cx7-bridge
```

In GitHub Actions, set `model: cx7-bridge` on the Virtual GPU action.

The management test boots one Ubuntu 26.04 VM with the stock `mlx5_core`, `mlx5_ib`,
and `ib_umad` drivers. It checks the PCI identity and VPD, locates the port's
`umad` and `issm` character devices, and uses the Ubuntu `libibumad` package
to open port 1 and register a subnet management agent. It also runs the
original `nvidia-fabricmanager-start.sh --mode precheck` from the
[selected Ubuntu Fabric Manager package](support-matrix.md#stock-driver) and checks that the script recognizes
the switch-management device and finds the InfiniBand interface.

The same VM runs the original NVLink Subnet Manager (NVLSM) 2025.12.211 from
NVIDIA's Ubuntu 26.04 CUDA repository. The test starts an independent sweep
through the NVLSM console in NVLink mode. Its test configuration omits the
Fabric Manager IPC plugin, whose packaged configuration requires a signal
from Fabric Manager to begin the sweep.

The sweep uses the stock driver's management queues to discover switch GUID
`0x0200000000000100`, assign LIDs, and program a linear forwarding table.
The test uses Ubuntu's `smpquery` and `ibroute` to read the configuration back
over the same directed route. It verifies the host LID routes to external
port 1 and the switch LID routes to management port 0.

The model handles `PortInfo`, `SwitchInfo`, `P_KeyTable`, and
`LinearForwardingTable` reads and writes for this topology. The
[HGX B200 profile](nvswitch.md#hgx-b200-and-b300) exercises both CX7 functions,
eight GB100 GPUs, and the packaged Fabric Manager and NVLSM services.
See the [NVIDIA Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#additional-steps-for-nvidia-hgx-b200-b300-systems).

## Cross-guest RC transfers

The same smoke test also boots two Ubuntu 26.04 VMs with stock `mlx5` and a
paired CX7 data link. Each VM connects to its own vfio-user socket in the
`virtual-gpu --cx7-pair SOCKET_DIRECTORY` process and sees an active InfiniBand
port with its own LID. A private QEMU Ethernet link exchanges connection
parameters. RC work requests and payload DMA go through the modeled CX7 queues.

The Ubuntu `ibv_rc_pingpong` tool exercises 16 round trips with 8 KiB messages.
The test rejects failed work completions and mismatches from the tool's
page-level buffer check. A second probe uses Ubuntu's Pyverbs package to send
different 8 KiB patterns in both directions and verifies every received byte,
both completion statuses, and the received length in each guest.

This scenario covers two-sided RC SEND and RECEIVE with posted receive buffers
and locally registered memory. One-sided RDMA READ and WRITE, atomics,
retransmission and multi-guest NCCL are outside this modeled data link.
