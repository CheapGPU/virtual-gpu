# vfio-test-card

vfio-test-card gives CPU-only CI a PCI device to pass through to a VM. The
device runs in a userspace process. QEMU presents it to a Linux VM over
[vfio-user](https://www.qemu.org/docs/master/interop/vfio-user.html), and that VM
can use Linux `vfio-pci` and libvirt to assign it to an inner guest.

The card has configurable PCI vendor, device, and class codes, a 4 KiB
memory BAR, and one PCI INTx line. Use it to test PCI discovery, IOMMU group
handling, and device assignment and release. GPU drivers, CUDA, graphics,
DMA, and NVLink/Fabric Manager are outside the device model.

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
binary with a socket path, vendor ID, device ID, and class code. This example
uses the GeForce RTX 5090 PCI identity.

```sh
build/vfio-test-card .work/card.sock 10de 2b85 030000
```

Use a distinct socket path for each card and start a new card process for each
QEMU connection.

In the QEMU command for the first VM, add the card to a PCI bus and use
a shared memory backend, such as `memory-backend-memfd` with `share=on`.

```sh
-device '{"driver":"vfio-user-pci","bus":"fixture","socket":{"type":"unix","path":".work/card.sock"}}'
```

Here, `fixture` is the ID of a `pcie-root-port` on the QEMU command line. The
[integration harness](tests/run-libvirt.py) shows the full command, including
the virtual IOMMU and PCI topology.

## GB202 PCI profile

```sh
build/vfio-test-card --gb202 .work/card.sock
```

This profile presents `10de:2b85` (GeForce RTX 5090), the GB202 boot
identification registers, a 16 MiB BAR0, and 64-bit prefetchable BAR1 and
BAR3 windows of 256 MiB and 32 MiB. It is intended for testing PCI resource
assignment, reset, and driver probing. For full NVIDIA driver initialization,
the FSP and GSP device behavior is tracked in [issue #4](https://github.com/CheapGPU/vfio-test-card/issues/4).

## PCI identities

Pass the vendor and device IDs as four hexadecimal digits and the class code
as six. The class code contains the base class, subclass, and programming
interface in that order.

| GPU example | Vendor ID | Device ID | Class code |
| --- | --- | --- | --- |
| NVIDIA GeForce RTX 5090 | `10de` | `2b85` | `030000` (VGA controller) |
| NVIDIA T4 | `10de` | `1eb8` | `030200` (3D controller) |
| AMD Radeon RX 7900 XTX | `1002` | `744c` | `030000` (VGA controller) |
| AMD Radeon RX 6800 XT | `1002` | `73bf` | `030000` (VGA controller) |

Look up more devices in the
[NVIDIA Linux driver table](https://download.nvidia.com/XFree86/Linux-x86_64/580.119.02/README/supportedchips.html)
or the [AMD GPUOpen device table](https://github.com/GPUOpen-Tools/device_info/blob/dff4582fe929ae85e6224a5b4a8761eec4872d18/device_info.cpp).

Multiple models can share a device ID. For a specific card, read its vendor
and device IDs with `lspci -Dnn` and its full class code from
`/sys/bus/pci/devices/<address>/class`. See the
[PCI-SIG class-code table](https://pcisig.com/sites/default/files/files/PCI_Code-ID_r_1_12__v9_Jan_2020.pdf#page=12).

## Test with libvirt

Use an x86-64 Linux host with access to `/dev/kvm` and QEMU with the
`vfio-user-pci` device. Ubuntu 26.04 provides QEMU 10.2.1. The outer VM uses
KVM. The inner VM uses QEMU software emulation.

```sh
sudo apt-get install python3 qemu-system-x86 qemu-utils xorriso
scripts/smoke-test.sh --vendor 10de --device 2b85 --class-code 030000
```

The script downloads a pinned Ubuntu 26.04 minimal image and boots a temporary
VM. The VM installs libvirt and runs two attach, boot, and release cycles for a
card alone in its IOMMU group. It checks that the inner guest gets an IRQ in
each cycle and that VFIO rejects a second card whose IOMMU group contains an
active network device. All VFIO operations run inside the temporary VM.

To test another PCI identity, supply its codes to the smoke test.

```sh
scripts/smoke-test.sh --vendor 1002 --device 73bf --class-code 030000
```

Run `scripts/smoke-test.sh --gb202` to verify the GB202 BAR sizes and flags
after both inner-guest attachments.

## Use in GitHub Actions

Install the build dependencies on the runner and add the composite action to
your workflow. Use its `binary-path` output to start the card. Pass the PCI
values as arguments in the step that runs your QEMU tests. Quote each value in
YAML to preserve its hexadecimal digits and leading zeros.

```yaml
- uses: CheapGPU/vfio-test-card@main
  id: fixture
- name: Run QEMU tests with a GeForce RTX 5090 identity
  shell: bash
  env:
    VFIO_TEST_CARD: ${{ steps.fixture.outputs.binary-path }}
    PCI_VENDOR_ID: '10de'
    PCI_DEVICE_ID: '2b85'
    PCI_CLASS_CODE: '030000'
  run: |
    socket_dir=$(mktemp -d)
    socket="$socket_dir/card.sock"
    "$VFIO_TEST_CARD" "$socket" "$PCI_VENDOR_ID" "$PCI_DEVICE_ID" "$PCI_CLASS_CODE" &
    card_pid=$!
    cleanup() {
      kill "$card_pid" 2>/dev/null || true
      wait "$card_pid" 2>/dev/null || true
      rm -rf "$socket_dir"
    }
    trap cleanup EXIT
    for _ in {1..50}; do
      if test -S "$socket"; then
        break
      fi
      kill -0 "$card_pid"
      sleep 0.1
    done
    test -S "$socket"
    ./ci/run-qemu-tests.sh "$socket"
```

Replace `./ci/run-qemu-tests.sh` with your test command. Use the socket path
passed to the command for the QEMU `vfio-user-pci` device.

Pin the action to a commit SHA for reproducible builds. The
[CI workflow](.github/workflows/ci.yml) shows how to install the dependencies
and run the libvirt test.

## License

vfio-test-card is available under the [MIT License](LICENSE).
libvfio-user has its [own license](https://github.com/nutanix/libvfio-user/blob/37491ed9af828fc161238dacd82e83ea35a09f87/LICENSE).
