# Virtual GPU

Run GPU driver and management software tests in QEMU on a CPU-only Linux host.
Virtual GPU implements PCI device models in userspace and connects them to QEMU
through [vfio-user](https://www.qemu.org/docs/master/system/devices/vfio-user.html).

## Quick start

### Run locally

Use an x86-64 Linux host with read and write access to `/dev/kvm`, Rust 1.87
or newer, and QEMU with `vfio-user-pci`. On Ubuntu 26.04, install the host
dependencies and run the default RTX 5090 smoke test.

```sh
sudo apt-get install build-essential cargo curl python3 qemu-system-x86 qemu-utils xorriso
scripts/build.sh
scripts/smoke-test.sh --gpu-binary build/virtual-gpu
```

### Use in GitHub Actions

Add this step to a job on a runner that meets the [host requirements](#run-locally).
For an Ubuntu 26.04 runner setup, see the [CI workflow](.github/workflows/ci.yml).
Pin the action to a commit SHA for reproducible builds.

```yaml
- uses: CheapGPU/virtual-gpu@main
```

Both examples run the `driver` profile with `gb202` by default. To select a
different model, set `--model` locally or the `model` input in GitHub Actions.

## Support matrix

| Test profile | Virtual hardware | Model values |
| --- | --- | --- |
| `driver` | RTX 5090, H100, B200, B300, Rubin GR100 | `gb202`, `gh100`, `gb100`, `gb102`, `gr100` |
| `driver` | HGX H100, HGX B200, HGX B300 | `hgx-h100`, `hgx-b200`, `hgx-b300` |
| `driver` | Third-generation NVSwitch, ConnectX-7 Bridge | `ls10`, `cx7-bridge` |
| `vfio-passthrough` | RTX 5090, configurable PCI fixture | `gb202`, `pci` |

See the [full support matrix](docs/support-matrix.md) for driver, CUDA, NCCL,
and nested VFIO coverage on `main`. See the
[release notes](https://github.com/CheapGPU/virtual-gpu/releases) for coverage
at a version tag.

## Guides

- [Run upstream CUDA tests, HGX NCCL, and nested VFIO](docs/testing.md)
- [Connect a device to QEMU and choose a PCI identity](docs/qemu.md)

## License

Virtual GPU is available under the [MIT License](LICENSE).
The `vfio_user` dependency is available under the [Apache 2.0 license](https://crates.io/crates/vfio_user/0.1.8).
