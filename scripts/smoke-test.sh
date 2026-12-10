#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

release=20261203
sha=104057a8e744fa36b713544e6b8e73dc7af2ecbfd4fc24914b518b708906041d
image=".work/ubuntu-24.04-minimal-$release-amd64.img"
mkdir -p .work
if [ ! -f "$image" ]; then
    download=$(mktemp .work/cloud-image.XXXXXX)
    trap 'rm -f "$download"' EXIT
    curl -fsSL --retry 3 -o "$download" \
        "https://cloud-images.ubuntu.com/minimal/releases/noble/release-$release/ubuntu-24.04-minimal-cloudimg-amd64.img"
    printf '%s  %s\n' "$sha" "$download" | sha256sum --check --status
    mv "$download" "$image"
fi
printf '%s  %s\n' "$sha" "$image" | sha256sum --check

python3 tests/run-libvirt.py "$image" "$@"
