#!/bin/sh
set -eu

export DEBIAN_FRONTEND=noninteractive
kernel=$(uname -r)
version=580.196.07

apt-get update -q
apt-get install -qy --no-install-recommends "linux-modules-nvidia-580-open-$kernel"
test "$(modinfo -F version nvidia)" = "$version"

modprobe nvidia

switch=
for device in /sys/bus/pci/devices/*; do
    if [ "$(cat "$device/vendor")" = 0x10de ] &&
        [ "$(cat "$device/device")" = 0x22a3 ]; then
        test -z "$switch"
        test "$(cat "$device/class")" = 0x068000
        switch=$device
    fi
done
test -n "$switch"
test "$(basename "$(readlink "$switch/driver")")" = nvidia-nvswitch

# The kernel creates a character device for the initialized switch.
# nvidia-modprobe can also create the node when udev does not supply it.
node=/dev/nvidia-nvswitch0
if [ ! -c "$node" ]; then
    major=$(awk '$2 == "nvidia-nvswitch" { print $1 }' /proc/devices)
    test -n "$major"
    mknod "$node" c "$major" 0
fi
(exec 3<>"$node")
address=$(basename "$switch")
printf '%s\n' "$address" > /sys/bus/pci/drivers/nvidia-nvswitch/unbind
test ! -L "$switch/driver"
kernel_log=$(dmesg --color=never)
printf '%s\n' "$kernel_log" | grep -i 'nvidia-nvswitch' | tail -n 35
if printf '%s\n' "$kernel_log" | grep -Ei 'NVSwitch: Assertion failed|nvidia-nvswitch.*(SXid|timed out)'; then
    exit 1
fi
printf 'NVSWITCH_DRIVER_READY %s\n' "$address"
