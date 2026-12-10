#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Match the Ubuntu release used to validate CheapGPU supplier hosts.
release=20261206
sha=11e6cdb594cad62338f60439bca0d9d2814909597afda0bde36995239d6e0691
image=".work/ubuntu-26.04-minimal-$release-amd64.img"
mkdir -p .work
if [ ! -f "$image" ]; then
    download=$(mktemp .work/cloud-image.XXXXXX)
    trap 'rm -f "$download"' EXIT
    curl -fsSL --retry 3 -o "$download" \
        "https://cloud-images.ubuntu.com/minimal/releases/resolute/release-$release/ubuntu-26.04-minimal-cloudimg-amd64.img"
    printf '%s  %s\n' "$sha" "$download" | sha256sum --check --status
    mv "$download" "$image"
fi
printf '%s  %s\n' "$sha" "$image" | sha256sum --check

python3 tests/run-libvirt.py "$image" "$@"
