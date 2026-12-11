#!/bin/sh
set -eu

export LC_ALL=C
export DEBIAN_FRONTEND=noninteractive
scratch=$(mktemp -d)
nvlsm_pid=
cleanup() {
    rc=$?
    if [ -n "$nvlsm_pid" ]; then
        kill "$nvlsm_pid" 2>/dev/null || true
        wait "$nvlsm_pid" 2>/dev/null || true
    fi
    if [ "$rc" -ne 0 ]; then
        if [ -r /var/log/nvlsm.log ]; then tail -n 60 /var/log/nvlsm.log; fi
        dmesg --color=never | grep -Ei 'mlx5|infiniband|vpd' | tail -n 40
    fi
    rm -rf "$scratch"
}
trap cleanup EXIT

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
apt-get install -qy --no-install-recommends curl infiniband-diags pciutils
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

# NVLSM is supplied by NVIDIA's Ubuntu 26.04 CUDA repository. The driver,
# Fabric Manager, and userspace libraries still come from the Ubuntu archive.
nvlsm_package=nvlsm_2025.12.211-1_amd64.deb
nvlsm_sha=a1986f8f6ab8e5bf3ad0128b3757789761a8c63aadc7a918013414f33e80577e
curl -fsSL --retry 2 -o "$scratch/$nvlsm_package" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/$nvlsm_package"
printf '%s  %s\n' "$nvlsm_sha" "$scratch/$nvlsm_package" | sha256sum --check
dpkg-deb -x "$scratch/$nvlsm_package" /
port_guid=$(printf '%s\n' "$status" | awk '/Port GUID:/ { print $3; exit }')
test -n "$port_guid"

# The packaged IPC plugin waits for Fabric Manager to release the first sweep.
# For the independent discovery test, keep NVLink mode and use NVLSM's local
# console to start the sweep through the stock driver.
sed '/^plugin_name /d; /^plugin_options /d' /usr/share/nvidia/nvlsm/nvlsm.conf > "$scratch/nvlsm.conf"
mkfifo "$scratch/nvlsm-console"
exec 3<>"$scratch/nvlsm-console"
timeout --kill-after=5 50 /opt/nvidia/nvlsm/sbin/nvlsm \
    -F "$scratch/nvlsm.conf" -g "$port_guid" -V --console local <&3 &
nvlsm_pid=$!
printf '%s\n' 'sweep on' >&3

deadline=$(($(date +%s) + 40))
nvlsm_log=/var/log/nvlsm.log
discovered=
while [ "$(date +%s)" -lt "$deadline" ] && kill -0 "$nvlsm_pid" 2>/dev/null; do
    # Port 0 discovery confirms that NVLSM processed SwitchInfo and then
    # queried the port successfully.
    if [ -r "$nvlsm_log" ] &&
        grep -Fq 'osm_si_rcv_process: Switch GUID 0x0200000000000100,' "$nvlsm_log" &&
        grep -Em1 'osm_pi_rcv_process: Discovered port num 0 with GUID 0x0?200000000000100 for parent node GUID' "$nvlsm_log"; then
        discovered=yes
        printf '%s\n' 'CX7_NVLSM_DISCOVERED 0x0200000000000100'
        break
    fi
    sleep 1
done
test -n "$discovered"

# Read LIDs and forwarding entries from the device through a separate stock
# management client. The default port LIDs are unassigned and the LFT is empty.
while [ "$(date +%s)" -lt "$deadline" ] && kill -0 "$nvlsm_pid" 2>/dev/null; do
    host_port=$(smpquery -t 1000 -C "$ib_device" -P 1 -D portinfo 0 1)
    switch_port=$(smpquery -t 1000 -C "$ib_device" -P 1 -D portinfo 0,1 0)
    host_lid=$(printf '%s\n' "$host_port" | sed -n 's/^Lid:[.[:space:]]*//p')
    switch_lid=$(printf '%s\n' "$switch_port" | sed -n 's/^Lid:[.[:space:]]*//p')
    if [ -n "$host_lid" ] && [ -n "$switch_lid" ] &&
        [ "$((host_lid))" -gt 0 ] && [ "$((switch_lid))" -gt 0 ] &&
        [ "$((host_lid))" -ne "$((switch_lid))" ]; then
        host_hex=$(printf '0x%04x' "$((host_lid))")
        switch_hex=$(printf '0x%04x' "$((switch_lid))")
        routes=$(ibroute -t 1000 -C "$ib_device" -P 1 -D -n 0,1)
        if printf '%s\n' "$routes" | grep -Eq "^$host_hex +001([[:space:]]|$)" &&
            printf '%s\n' "$routes" | grep -Eq "^$switch_hex +000([[:space:]]|$)"; then
            printf '%s\n' "$routes" 'CX7_NVLSM_CONFIGURED 0x0200000000000100'
            exit 0
        fi
    fi
    sleep 1
done
exit 1
