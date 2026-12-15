#!/bin/sh
set -eu

export LC_ALL=C
export DEBIAN_FRONTEND=noninteractive
endpoint=$1
pci=/sys/bus/pci/devices/0000:01:00.0

modprobe mlx5_core
modprobe mlx5_ib
udevadm settle --timeout=15
test "$(basename "$(readlink "$pci/driver")")" = mlx5_core
set -- "$pci"/infiniband/*
test "$#" -eq 1
device=${1##*/}
test "$(cat "$1/ports/1/link_layer")" = InfiniBand
test "$(cat "$1/ports/1/state")" = '4: ACTIVE'
test "$(( $(cat "$1/ports/1/lid") ))" -eq "$endpoint"

apt-get update -q
apt-get install -qy --no-install-recommends ibverbs-utils ibverbs-providers python3-pyverbs

# RC ping-pong uses this separate Ethernet link for its TCP address exchange.
# The test selects the modeled mlx5 device for the InfiniBand payload.
for interface in /sys/class/net/*; do
    if [ "$(cat "$interface/address")" = "52:54:00:00:00:0$endpoint" ]; then
        break
    fi
done
test "$(cat "$interface/address")" = "52:54:00:00:00:0$endpoint"
ip link set "${interface##*/}" up
ip addr add "192.0.2.$endpoint/24" dev "${interface##*/}"

# Four receives and sixteen iterations exercise reposting and WQE reuse.
# The checked payload spans two 4 KiB pages of registered guest memory.
set -- -d "$device" -c -s 8192 -r 4 -n 16

log=$(mktemp)
verify_log=$(mktemp)
server=
verifier=
cleanup() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    if [ -n "$verifier" ]; then
        kill "$verifier" 2>/dev/null || true
        wait "$verifier" 2>/dev/null || true
    fi
    cat "$log" "$verify_log"
    rm -f "$log" "$verify_log"
}
trap cleanup EXIT
if [ "$endpoint" -eq 1 ]; then
    python3 /root/cx7-rdma-verify.py "$endpoint" "$device" >"$verify_log" 2>&1 &
    verifier=$!
    ibv_rc_pingpong "$@" >"$log" 2>&1 &
    server=$!
    # A TCP connect probe would consume the tool's single address exchange.
    until ss -Hlt 'sport = :18515' | grep -q . &&
        ss -Hlt 'sport = :18516' | grep -q .; do
        kill -0 "$server" "$verifier"
        sleep 1
    done
    printf '%s\n' CX7_RDMA_LISTENING
    wait "$server"
    server=
    wait "$verifier"
    verifier=
else
    ibv_rc_pingpong "$@" 192.0.2.1 >"$log" 2>&1
    python3 /root/cx7-rdma-verify.py "$endpoint" "$device" >"$verify_log" 2>&1
fi

# rdma-core reports invalid data on stdout without changing its exit status.
if grep -Fq 'invalid data in page' "$log"; then
    exit 1
fi
grep -Eq '^262144 bytes in ' "$log"
printf 'CX7_RDMA_RC_VERIFIED endpoint=%s bytes=262144\n' "$endpoint"
