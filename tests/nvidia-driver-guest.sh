#!/bin/sh
set -eu

case "$1" in
  gb202) expected='NVIDIA GeForce RTX 5090' ;;
  gb100) expected='NVIDIA B200' ;;
  gb102) expected='NVIDIA B300 SXM6 AC' ;;
  gh100) expected='NVIDIA H100 80GB HBM3' ;;
  *) printf 'Unknown NVIDIA model: %s\n' "$1" >&2; exit 2 ;;
esac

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
    grep -qE "^GPU [0-9]+: $expected([[:space:]]|$)"; then
    dmesg --color=never |
        grep -E 'NVRM: (Xid|.*FSP boot|.*WaitForGfwBootOk|.*RmInitAdapter|.*rm_init_adapter)' |
        tail -n 12
    printf 'Expected the stock NVIDIA driver to list %s\n' "$expected" >&2
    exit 1
fi

case "$1" in
    gb202|gb100|gb102|gh100)
        result=0
        timeout --kill-after=5 90 python3 -u /root/nvidia-cuda-guest.py "$1" || result=$?
        if [ "$result" -ne 0 ]; then
            dmesg --color=never | tail -70
            exit "$result"
        fi
        ;;
esac
