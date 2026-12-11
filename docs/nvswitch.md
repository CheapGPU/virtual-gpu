# NVSwitch device model

The planned NVSwitch model will expose switch device behavior and link state
to QEMU over vfio-user. The first target is an HGX H100 topology.

The `fabric-manager` acceptance will connect the GPU and switch models in a
VM and start the NVIDIA drivers and Fabric Manager. It passes when Fabric
Manager configures the fabric and the GPUs report successful registration.
See the [NVIDIA Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#nvswitch-core-software-stack)
and the [NVSwitch implementation issue](https://github.com/CheapGPU/vfio-nvswitch/issues/1).
