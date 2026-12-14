#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname "$0")/.." && pwd)
. "$root/tests/nvidia-packages-guest.sh"
output=${1:?usage: $0 OUTPUT_DIRECTORY}
mkdir -p "$output" "$root/.work"
work=$(mktemp -d "$root/.work/upstream-build.XXXXXX")
trap 'rm -rf -- "$work"' EXIT

. "$root/scripts/cuda-toolkit.sh"
cuda="$work/cuda"
extract_cuda_toolkit "$cuda" "$work"

samples="$work/cuda-samples"
nccl_tests="$work/nccl-tests"
mkdir "$samples" "$nccl_tests"
# CUDA Samples v13.0 and NCCL Tests v2.22.0.
download https://codeload.github.com/NVIDIA/cuda-samples/tar.gz/3f1c50965017932fc81e6d94a3fc9e04c105b312 \
    8a9bdf5c583b6dff0dd63237fe88df4fd2aae2ce9b43e9bd3c8276d9ab21d6b2 "$work/cuda-samples.tgz"
download https://codeload.github.com/NVIDIA/nccl-tests/tar.gz/826b3e67e00e479cba37196806a5e310bf1adb20 \
    98a5e51a3b02f570afc5ac9e391befa641766d96dde55182faef63a7acbe2164 "$work/nccl-tests.tgz"
tar -xf "$work/cuda-samples.tgz" --strip-components=1 -C "$samples"
tar -xf "$work/nccl-tests.tgz" --strip-components=1 -C "$nccl_tests"

"$cuda/bin/nvcc" --cudart static -L "$cuda/lib" -I "$samples/Common" \
    "$samples/Samples/1_Utilities/deviceQuery/deviceQuery.cpp" -o "$work/deviceQuery"
"$cuda/bin/nvcc" --cudart static -L "$cuda/lib" -I "$samples/Common" \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 \
    -gencode arch=compute_103,code=sm_103 -gencode arch=compute_120,code=sm_120 \
    "$samples/Samples/0_Introduction/vectorAdd/vectorAdd.cu" -o "$work/vectorAdd"

nccl_dev_deb="libnccl-dev_${nccl_package_version}_amd64.deb"
download "$nccl_archive/$nccl_runtime_deb" "$nccl_runtime_sha256" "$work/$nccl_runtime_deb"
download "$nccl_archive/$nccl_dev_deb" \
    6dc62524178b91c10fa21dc48b3a0cf26ad721a538630f2a6035b3176f12b682 "$work/$nccl_dev_deb"
dpkg-deb -x "$work/$nccl_runtime_deb" "$work/nccl"
dpkg-deb -x "$work/$nccl_dev_deb" "$work/nccl"

# Compile the NCCL Tests kernels natively for HGX H100, B200, and B300.
nccl_gencode='-gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_100,code=sm_100 -gencode=arch=compute_103,code=sm_103'
LIBRARY_PATH="$cuda/lib:$work/nccl/usr/lib/x86_64-linux-gnu" \
    make -C "$nccl_tests/src" -j"$(nproc)" CUDA_HOME="$cuda" CUDA_LIB="$cuda/lib" \
    NCCL_HOME="$work/nccl/usr" CUDARTLIB=cudart_static \
    NVCC_GENCODE="$nccl_gencode" \
    BUILDDIR="$work/nccl-build" "$work/nccl-build/all_reduce_perf"

install -m 755 "$work/deviceQuery" "$work/vectorAdd" "$work/nccl-build/all_reduce_perf" "$output"
install -m 644 "$samples/LICENSE" "$output/cuda-samples.LICENSE"
install -m 644 "$nccl_tests/LICENSE.txt" "$output/nccl-tests.LICENSE"
install -m 644 "$cuda/LICENSE" "$output/cuda-toolkit.LICENSE"
