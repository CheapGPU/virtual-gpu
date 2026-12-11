#!/bin/sh
set -eu

export LC_ALL=C
export DEBIAN_FRONTEND=noninteractive
scratch=$(mktemp -d)
report_failure() {
    dmesg --color=never | grep -Ei 'mlx5|infiniband|vpd' | tail -n 40
}
trap 'rc=$?; if [ "$rc" -ne 0 ]; then report_failure; fi; rm -rf "$scratch"' EXIT

pci=/sys/bus/pci/devices/0000:01:00.0
modprobe mlx5_core
modprobe mlx5_ib
modprobe ib_umad
udevadm settle --timeout=15

test "$(cat "$pci/vendor")" = 0x15b3
test "$(cat "$pci/device")" = 0x1021
test "$(basename "$(readlink "$pci/driver")")" = mlx5_core
grep -aFq SMDL=SW_MNG "$pci/vpd"

set -- "$pci"/infiniband/*
test "$#" -eq 1
ib_device=$(basename "$1")
test "$(cat "$1/ports/1/link_layer")" = InfiniBand

umad=
for candidate in /sys/class/infiniband_mad/umad*; do
    if [ -r "$candidate/ibdev" ] && [ "$(cat "$candidate/ibdev")" = "$ib_device" ]; then
        test "$(cat "$candidate/port")" -eq 1
        umad="/dev/infiniband/${candidate##*/}"
        break
    fi
done
test -c "$umad"
test -c "/dev/infiniband/issm${umad##*umad}"
apt-get update -q
apt-get install -qy --no-install-recommends infiniband-diags pciutils
# Register and release a subnet management agent through the stock UMAD library.
python3 - "$ib_device" <<'PYCODE'
import ctypes
import sys

umad = ctypes.CDLL("libibumad.so.3", use_errno=True)
port = umad.umad_open_port(sys.argv[1].encode(), 1)
if port < 0:
    raise SystemExit(f"Opening UMAD port 1 failed ({port})")
try:
    methods = (ctypes.c_long * (16 // ctypes.sizeof(ctypes.c_long)))(1 << 1)
    agent = umad.umad_register(port, 1, 1, 0, methods)
    if agent < 0:
        raise SystemExit(f"Registering a subnet management agent failed (errno {ctypes.get_errno()})")
    if umad.umad_unregister(port, agent) != 0:
        raise SystemExit("Unregistering the subnet management agent failed")
finally:
    umad.umad_close_port(port)
print("Opened the UMAD port and registered a subnet management agent")
PYCODE

(cd "$scratch" && apt-get download nvidia-fabricmanager-580=580.196.07-0ubuntu0.26.04.1)
# The stock precheck only needs the script, not the NVIDIA kernel modules.
dpkg-deb --fsys-tarfile "$scratch"/nvidia-fabricmanager-580_*.deb |
    tar -xOf - ./usr/bin/nvidia-fabricmanager-start.sh > "$scratch/fabricmanager-start.sh"
status=$(ibstat "$ib_device")
printf '%s\n' "$status"
cap_mask=$(printf '%s\n' "$status" | awk '/Capability mask:/ { print $3; exit }')
test -n "$cap_mask"
test "$((cap_mask & 1024))" -eq 0
precheck=$(timeout --kill-after=5 70 sh "$scratch/fabricmanager-start.sh" --mode precheck)
printf '%s\n' "$precheck"
printf '%s\n' "$precheck" | grep -Fq 'Polling for at least one Infiniband device'
printf '%s\n' 'CX7_BRIDGE_MANAGEMENT_READY'
