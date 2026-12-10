#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

rev=37491ed9af828fc161238dacd82e83ea35a09f87
sha=cd1e1f69346601eabf1f346234509d7c466551e9c592b00a7d773708ed9c4d4d
source=".work/libvfio-user-$rev"
build=".work/libvfio-build-$rev"

if [ ! -d "$source" ]; then
    mkdir -p .work
    temp=$(mktemp -d .work/libvfio-fetch.XXXXXX)
    trap 'rm -rf "$temp"' EXIT
    curl -fsSL --retry 3 -o "$temp/source.tar.gz" \
        "https://codeload.github.com/nutanix/libvfio-user/tar.gz/$rev"
    printf '%s  %s\n' "$sha" "$temp/source.tar.gz" | sha256sum --check --status
    tar -C "$temp" -xzf "$temp/source.tar.gz"
    mv "$temp/libvfio-user-$rev" "$source"
fi

if [ ! -f "$build/build.ninja" ]; then
    meson setup "$build" "$source" --buildtype=release
fi
ninja -C "$build" lib/libvfio-user.so.0.0.1
make VFIO_USER_SOURCE="$source" VFIO_USER_BUILD="$build"
