# CX7 Bridge device model

The ConnectX-7 (CX7) Bridge model presents one limited PCI function used
for NVSwitch management on NVIDIA HGX B200 and B300 systems. It exposes
PCI ID `15b3:1021`, class `020700` (InfiniBand controller), and the read-only
VPD marker `SMDL=SW_MNG`. The local port reports `Initializing` and `LinkUp`
while it awaits a subnet manager.

Run the driver test on a Linux host with KVM and QEMU, using the setup in
the [README](../README.md#run-locally).

```sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu --model cx7-bridge
```

In GitHub Actions, set `model: cx7-bridge` on the Virtual GPU action.

The test boots one Ubuntu 26.04 VM with the stock `mlx5_core`, `mlx5_ib`,
and `ib_umad` drivers. It checks the PCI identity and VPD, locates the port's
`umad` and `issm` character devices, and uses the Ubuntu `libibumad` package
to open port 1 and register a subnet management agent. It also runs the
original `nvidia-fabricmanager-start.sh --mode precheck` from Ubuntu's
Fabric Manager 580.196.07 package and checks that the script recognizes
the switch-management device and finds the InfiniBand interface.

The model currently covers driver initialization and management agent
registration. The next layer is management packet exchange with an NVSwitch
model and an end-to-end test with NVIDIA Fabric Manager and NVLink Subnet
Manager (NVLSM). See the [NVIDIA Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#additional-steps-for-nvidia-hgx-b200-b300-systems).
