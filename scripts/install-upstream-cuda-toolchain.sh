#!/bin/sh
set -eu

keyring=$(mktemp)
trap 'rm -f "$keyring"' EXIT
apt-get update -q
apt-get install -qy --no-install-recommends ca-certificates curl
curl -fsSL --retry 3 -o "$keyring" \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
printf '%s  %s\n' f7f474b5f6a4adf987aa587920df00e713285958ef6a913dda1945a544a3099e "$keyring" | sha256sum --check
dpkg -i "$keyring"
apt-get update -q

# Pin the CUDA 13.5.1 build inputs for the R580 and R620 sample binaries.
apt-get install -qy --no-install-recommends \
    cccl-13-5=13.3.5.0.6-1 \
    cuda-crt-13-5=13.5.79-1 \
    cuda-cudart-13-5=13.5.76-1 \
    cuda-cudart-dev-13-5=13.5.76-1 \
    cuda-nvcc-13-5=13.5.79-1 \
    libnvvm-13-5=13.5.79-1
