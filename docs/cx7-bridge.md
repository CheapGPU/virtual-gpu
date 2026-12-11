# CX7 Bridge device model

The planned ConnectX-7 (CX7) Bridge model targets the PCIe functions and
management interface used to reach the NVSwitch devices on NVIDIA HGX B200
and B300 systems.

The Fabric Manager test will connect GPU, [NVSwitch](nvswitch.md), and bridge
models in one VM. NVIDIA Fabric Manager and NVLink Subnet Manager (NVLSM)
will use the bridge's management interface to configure the switches.
See the [NVIDIA Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#additional-steps-for-nvidia-hgx-b200-b300-systems).
