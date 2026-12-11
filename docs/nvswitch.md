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
It installs NVIDIA driver and Fabric Manager 580.196.07 from the Ubuntu
Azure archive. It requires four PCI devices bound to `nvidia-nvswitch`,
an active Fabric Manager service, and eight H100 GPUs reporting
`Completed` and `Success` in the `nvidia-smi` Fabric state and status fields.
Use `model: hgx-h100` in the GitHub Action.

For a custom QEMU setup, start the model with
`build/virtual-gpu --hgx-h100 SOCKET_DIRECTORY`. It creates `card1.sock`
through `card12.sock` in the existing directory. Connect the eight GPUs
first, followed by the four switches, using separate PCIe root ports
as in the [VM test harness](../tests/run-libvirt.py).

This scenario covers NVLink discovery, switch routing configuration, and
GPU registration. It models the management traffic needed for those
operations. GPU compute and NVLink peer memory transfers are outside its
current capabilities.
