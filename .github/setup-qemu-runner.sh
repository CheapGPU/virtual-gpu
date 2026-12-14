#!/bin/sh
set -eu

# Match the guest's Ubuntu archive on this disposable hosted runner.
sudo sed -i 's|^URIs: .*|URIs: https://azure.archive.ubuntu.com/ubuntu|' \
    /etc/apt/sources.list.d/ubuntu.sources
grep -qx 'URIs: https://azure.archive.ubuntu.com/ubuntu' /etc/apt/sources.list.d/ubuntu.sources
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential curl python3 \
    qemu-system-x86 qemu-utils xorriso

test -c /dev/kvm
# Keep access when udev updates the device between scenarios.
printf 'SUBSYSTEM=="misc", KERNEL=="kvm", GROUP:="%s", MODE:="0660"\n' "$(id -gn)" \
    | sudo tee /etc/udev/rules.d/99-virtual-gpu-kvm.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --settle /sys/class/misc/kvm
test -r /dev/kvm && test -w /dev/kvm
