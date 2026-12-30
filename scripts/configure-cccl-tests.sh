#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
. "$repo/scripts/cuda-toolkit.sh"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [[ ! "$1" =~ ^[0-9]+$ ]]; then
    printf 'Usage: %s NATIVE_CUDA_ARCHITECTURE [17|20]\n' "$0" >&2
    exit 2
fi
architecture=$1
dialect=${2:-17}
case "$dialect" in
    17) build="sm$architecture" ;;
    20) build="sm$architecture-cpp20" ;;
    *) printf 'Unsupported CCCL C++ standard: %s\n' "$dialect" >&2; exit 2 ;;
esac
# NVIDIA CCCL v3.6.1, the released baseline for upstream compatibility tests.
cccl_revision=51ff67e003ddce4f4e54250fb18b3b4906bfc7ef
cccl_archive_sha256=621b55d188b53a54e86dfdab7a5ebb9b09e74a977f3727d115f62dd47c60d142
work="$repo/.work/cccl-${cccl_revision:0:12}"
require_cuda_toolkit
export PATH="$cuda_toolkit/bin:$PATH"
mkdir -p "$work/build-inputs"

source_archive() {
    local upstream=$1 revision=$2 digest=$3 destination=$4
    local archive="$staging/$(basename "$destination").tar.gz"
    if [ ! -d "$destination" ]; then
        download "https://codeload.github.com/$upstream/tar.gz/$revision" "$digest" "$archive" >&2
        local source_tree
        source_tree=$(mktemp -d "$staging/source.XXXXXX")
        tar -xf "$archive" --strip-components=1 -C "$source_tree"
        mv -T "$source_tree" "$destination"
    fi
}

staging=$(mktemp -d "$work/download.XXXXXX")
trap 'rm -rf "$staging"' EXIT
source_archive NVIDIA/cccl "$cccl_revision" "$cccl_archive_sha256" "$work/source"
source_archive catchorg/Catch2 refs/tags/v3.12.0 \
    e077079f214afc99fee940d91c14cf1a8c1d378212226bb9f50efff75fe07b23 "$work/build-inputs/Catch2"
source_archive NVIDIA/NVTX abc6aed8bc34fd04b6fb36246032ff9b49b92133 \
    85880e50d2cd7f335884275ea6573e65a0f6844f6a1c50804dc34952d5b50898 "$work/build-inputs/NVTX"
source_archive rapidsai/rapids-cmake 7ec250f5a0a815d4dfc3273fc77e1a7db511addd \
    d6dea7ea0d9b8092369ac585ff83fa626e31f4cee2a38927356151d3da3c8784 "$work/build-inputs/rapids-cmake"
source_archive dmlc/dlpack refs/tags/v1.2 \
    58284a3b004a48450c958a23b30274527ebaf35a061124bbd4193fffa45efbd6 "$work/build-inputs/dlpack"

# Select upstream's CUDA device backend for Thrust, with its host reference
# implementation. Keep separate builds for the C++17 and C++20 GPU presets.
# RAPIDS embeds CMAKE_COMMAND in CTest launchers. Use the Ubuntu package
# installed by cccl-guest.sh even when the runner shadows it on PATH.
/usr/bin/cmake -S "$work/source" -B "$work/$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda_toolkit/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES="$architecture-real" \
    -DCMAKE_CUDA_STANDARD="$dialect" -DCMAKE_CXX_STANDARD="$dialect" \
    -DCCCL_ENABLE_TESTING=ON -DCCCL_ENABLE_CUB=ON -DCCCL_ENABLE_THRUST=ON \
    -DCCCL_ENABLE_LIBCUDACXX=ON -DLIBCUDACXX_ENABLE_LIBCUDACXX_TESTS=ON \
    -DTHRUST_ENABLE_MULTICONFIG=ON -DTHRUST_MULTICONFIG_ENABLE_SYSTEM_CUDA=ON \
    -DTHRUST_MULTICONFIG_ENABLE_SYSTEM_CPP=ON \
    -DCPM_Catch2_SOURCE="$work/build-inputs/Catch2" \
    -DCPM_NVTX_SOURCE="$work/build-inputs/NVTX" -DCPM_dlpack_SOURCE="$work/build-inputs/dlpack" \
    -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE="$work/build-inputs/rapids-cmake" >&2
printf '%s\n' "$work"
