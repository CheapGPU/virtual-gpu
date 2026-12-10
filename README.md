# vfio-test-card

vfio-test-card gives CPU-only CI a PCI device to pass through to a VM. The
device runs in a userspace process. QEMU presents it to a Linux VM over
[vfio-user](https://www.qemu.org/docs/master/interop/vfio-user.html), and that VM
can use Linux `vfio-pci` and libvirt to assign it to an inner guest.

The card has configurable PCI vendor, device, and class codes, and a 4 KiB
memory BAR. Use it to test PCI discovery, IOMMU group handling, and device
assignment and release. GPU drivers, CUDA, graphics, DMA, and NVLink/Fabric
Manager are outside the device model.

## Build

On Ubuntu, install the build dependencies and build the card from the
repository root.

```sh
sudo apt-get update
sudo apt-get install build-essential curl libcmocka-dev libjson-c-dev \
    meson ninja-build pkg-config
scripts/build.sh
```

The build script downloads and verifies the pinned
[libvfio-user](https://github.com/nutanix/libvfio-user) source. Run the built
binary with a socket path and three hexadecimal PCI codes.

```sh
build/vfio-test-card .work/card.sock 10de 1ff2 030200
```

This example uses the NVIDIA T400 PCI identity. To test discovery for another
vendor, pass its PCI IDs and class code. Use a distinct socket path for each
card and start a new card process for each QEMU connection.

In the QEMU command for the first VM, add the card to a PCI bus and use
a shared memory backend, such as `memory-backend-memfd` with `share=on`.

```sh
-device '{"driver":"vfio-user-pci","bus":"fixture","socket":{"type":"unix","path":".work/card.sock"}}'
```

Here, `fixture` is the ID of a `pcie-root-port` on the QEMU command line. The
[integration harness](tests/run-libvirt.py) shows the full command, including
the virtual IOMMU and PCI topology.

## Test with libvirt

Use an x86-64 Linux host with access to `/dev/kvm` and QEMU with the
`vfio-user-pci` device. Ubuntu 26.04 provides QEMU 10.2.1. The outer VM uses
KVM. The inner VM uses QEMU software emulation.

```sh
sudo apt-get install python3 qemu-system-x86 qemu-utils xorriso
scripts/smoke-test.sh
```

The script downloads a pinned Ubuntu 24.04 minimal image and boots a temporary
VM. The VM installs libvirt and runs two attach, boot, and release cycles for a
card alone in its IOMMU group. It also checks that VFIO rejects a second card
whose IOMMU group contains an active network device. All VFIO operations run
inside the temporary VM.

To test another PCI identity, supply its codes to the smoke test.

```sh
scripts/smoke-test.sh --vendor 1002 --device 73bf --class-code 030000
```

## Use in GitHub Actions

Install the build dependencies on the runner, then add the composite action
to your workflow. The action builds the card and exposes the binary path to
later steps.

```yaml
- uses: CheapGPU/vfio-test-card@main
  id: fixture
- name: Check the fixture binary
  env:
    VFIO_TEST_CARD: ${{ steps.fixture.outputs.binary-path }}
  run: test -x "$VFIO_TEST_CARD"
```

Pin the action to a commit SHA for reproducible builds. The
[CI workflow](.github/workflows/ci.yml) shows how to install the dependencies
and run the libvirt test.

## License

vfio-test-card is available under the [MIT License](LICENSE).
libvfio-user has its [own license](https://github.com/nutanix/libvfio-user/blob/37491ed9af828fc161238dacd82e83ea35a09f87/LICENSE).
