#!/bin/sh
set -eu

test -c /dev/kvm
# Keep access when udev updates the device between scenarios.
printf 'SUBSYSTEM=="misc", KERNEL=="kvm", GROUP:="%s", MODE:="0660"\n' "$(id -gn)" \
    | sudo tee /etc/udev/rules.d/99-virtual-gpu-kvm.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --settle /sys/class/misc/kvm
test -r /dev/kvm && test -w /dev/kvm
