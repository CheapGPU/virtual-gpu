#!/bin/sh
set -eu

export DEBIAN_FRONTEND=noninteractive
kernel=$(uname -r)
version=580.196.07

apt-get update -q
apt-get install -qy --no-install-recommends \
    "linux-modules-nvidia-580-open-$kernel" "nvidia-utils-580=$version-0ubuntu0.26.04.1"
test "$(modinfo -F version nvidia)" = "$version"

modprobe nvidia

result=0
devices=$(timeout 90 nvidia-smi -L) || result=$?
printf '%s\n' "$devices"
printf 'nvidia-smi -L exit status: %s\n' "$result"
if [ "$result" -ne 0 ] || ! printf '%s\n' "$devices" |
    grep -qE '^GPU [0-9]+: NVIDIA GeForce RTX 5090([[:space:]]|$)'; then
    dmesg --color=never |
        grep -E 'NVRM: (Xid|.*FSP boot|.*WaitForGfwBootOk|.*RmInitAdapter|.*rm_init_adapter)' |
        tail -n 12
    echo "Expected the stock NVIDIA driver to list an RTX 5090" >&2
    exit 1
fi
