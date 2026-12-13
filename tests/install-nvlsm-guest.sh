#!/bin/sh
set -eu

printf '%s\n' NVLSM_PACKAGE_INSTALL_START
package=nvlsm_2025.12.211-1_amd64.deb
deb="/var/tmp/$package"
/usr/lib/apt/apt-helper download-file \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/$package" \
    "$deb" SHA256:a1986f8f6ab8e5bf3ad0128b3757789761a8c63aadc7a918013414f33e80577e
apt-get install -qy --no-install-recommends "$deb"
rm "$deb"
