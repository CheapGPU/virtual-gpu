#!/usr/bin/env bash
set -euo pipefail

source_image=$1
debug_image=$2
scratch=$(mktemp -d "$(dirname "$debug_image")/generator-image.XXXXXX")
mount_dir=$scratch/root
raw_image=$scratch/guest.raw
cleanup() {
    if mountpoint -q "$mount_dir"; then
        sudo -n umount "$mount_dir" || return
    fi
    rm -f -- "$raw_image" "$scratch/debug.conf"
    rmdir -- "$mount_dir" "$scratch"
}
mkdir "$mount_dir"
trap cleanup EXIT

# Only the CUDA guest receives this copy. Use the pinned cloud image's
# named root partition, leaving the kernel and firmware boot path in place.
qemu-img convert -q -f qcow2 -O raw -S 4k "$source_image" "$raw_image"
geometry=$(sfdisk --json "$raw_image" | python3 -c '
import json
import sys

table = json.load(sys.stdin)["partitiontable"]
root = next(p for p in table["partitions"] if p.get("name") == "cloudimg-rootfs")
sector_size = table["sectorsize"]
print(root["start"] * sector_size, root["size"] * sector_size)
')
read -r offset size <<< "$geometry"
sudo -n mount -t ext4 -o "loop,offset=$offset,sizelimit=$size,nosuid,nodev,noexec" "$raw_image" "$mount_dir"
test -f "$mount_dir/etc/os-release"
cat > "$scratch/debug.conf" <<'EOF'
[Manager]
LogLevel=debug
LogTarget=console
LogColor=no
LogTime=yes
EOF
sudo -n install -D -m 0644 "$scratch/debug.conf" \
    "$mount_dir/etc/systemd/system.conf.d/90-generator-trace.conf"
sudo -n umount "$mount_dir"
qemu-img convert -q -f raw -O qcow2 -S 4k "$raw_image" "$debug_image"
