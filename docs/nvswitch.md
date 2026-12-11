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

The next milestone is an HGX H100 topology with NVLink state shared between
the GPU and switch models. The Fabric Manager test will require the service
to configure the fabric and the GPUs to report successful registration.
See the [NVIDIA Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html#nvswitch-core-software-stack)
and the [NVSwitch issue](https://github.com/CheapGPU/virtual-gpu/issues/4).
