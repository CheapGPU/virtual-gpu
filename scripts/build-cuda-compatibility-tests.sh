#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname "$0")/.." && pwd)
. "$root/scripts/cuda-toolkit.sh"

usage() {
    printf '%s\n' \
        "Usage: $0 OUTPUT_ARCHIVE [standard|gr100]" \
        "       $0 --ptx OUTPUT_ARCHIVE" \
        "       $0 --cuda-components OUTPUT_ARCHIVE [standard|gr100]" \
        "       $0 --assemble OUTPUT_ARCHIVE CUDA_COMPONENTS_ARCHIVE PTX_ARCHIVE" >&2
    exit 2
}

source_archive() {
    download "https://codeload.github.com/$1/tar.gz/$2" "$3" "$work/$4.tar.gz"
    mkdir "$work/$4"
    tar -xf "$work/$4.tar.gz" --strip-components=1 -C "$work/$4"
}

build_cuda_components() {
    target=$1
    case "$target" in
        standard) architectures='90-real;100-real;103-real;120-real' ;;
        gr100) architectures='107-real' ;;
        *) printf 'Unsupported CUDA compatibility target: %s\n' "$target" >&2; exit 2 ;;
    esac
    require_cuda_toolkit

    native_architectures=$(printf '%s' "$architectures" | tr ';' ' ')
    set --
    for architecture in $native_architectures; do
        sm=${architecture%-real}
        set -- "$@" "-gencode=arch=compute_$sm,code=sm_$sm"
    done
    "$cuda_toolkit/bin/nvcc" --cudart static -L "$cuda_lib" "$@" \
        "$root/tests/cuda-clusters.cu" -o "$suite/bin/cuda_clusters"

    mkdir -p "$suite/lib" "$suite/bindings-tests"
    source_archive NVIDIA/cuda-python refs/tags/v13.0.3 \
        4885b7898ba30735cdf8a07b52496ecfe2b8f7d119245f3ced190f9ad445ffd4 cuda-python
    source_archive NVIDIA/cccl refs/tags/v3.0.1 \
        8dbb11d6b1b16c84ed8511cf5e816d797598f627dbe8960a3aab0c9214aa308b cccl
    source_archive catchorg/Catch2 refs/tags/v3.8.0 \
        1ab2de20460d4641553addfdfe6acd4109d871d5531f8f519a52ea4926303087 catch2
    source_archive NVIDIA/NVTX abc6aed8bc34fd04b6fb36246032ff9b49b92133 \
        85880e50d2cd7f335884275ea6573e65a0f6844f6a1c50804dc34952d5b50898 nvtx
    case "$target" in
        standard)
            # Keep the Runtime matched to the pinned CUDA Python 13.0.3 tests on R580.
            runtime="$work/cuda-runtime"
            mkdir "$runtime"
            download https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.0.96-archive.tar.xz \
                25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1 "$work/cuda-runtime.tar.xz"
            tar -xf "$work/cuda-runtime.tar.xz" --strip-components=1 -C "$runtime"
            cp -a "$runtime/lib/"libcudart.so* "$suite/lib/"
            install -m 644 "$runtime/LICENSE" "$suite/licenses/cuda-runtime"
            ;;
        gr100)
            cp -a "$cuda_lib/"libcudart.so* "$suite/lib/"
            ;;
    esac

    # Select wheels for the Ubuntu 26.04 guest's CPython 3.14 ABI.
    python3 -m pip install --disable-pip-version-check --only-binary=:all: --no-deps \
        --platform manylinux_2_28_x86_64 --python-version 3.14 --implementation cp --abi cp314 \
        --target "$suite/python" -r "$root/tests/cuda-compatibility-requirements.txt"
    for test in test_cuda.py test_cudart.py; do
        cp "$work/cuda-python/cuda_bindings/tests/$test" "$suite/bindings-tests/"
    done

    # Build native CUB kernels for the stock-driver guests.
    cmake -S "$work/cccl" -B "$work/cub-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$cuda_toolkit/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_toolkit" \
        "-DCMAKE_CUDA_ARCHITECTURES=$architectures" -DCCCL_ENABLE_CUB=ON \
        -DCCCL_ENABLE_TESTING=ON -DCCCL_ENABLE_LIBCUDACXX=OFF -DCCCL_ENABLE_THRUST=OFF \
        -DCCCL_ENABLE_EXAMPLES=OFF -DCUB_ENABLE_DIALECT_CPP17=ON -DCUB_ENABLE_DIALECT_CPP20=OFF \
        -DCUB_ENABLE_HEADER_TESTING=OFF -DCUB_ENABLE_EXAMPLES=OFF \
        -DCPM_Catch2_SOURCE="$work/catch2" -DCPM_NVTX_SOURCE="$work/nvtx"
    cmake --build "$work/cub-build" --parallel 4 \
        --target cub.cpp17.test.warp_scan_api cub.cpp17.test.block_scan_api
    for case_name in warp_scan_api block_scan_api; do
        install "$work/cub-build/bin/cub.cpp17.test.$case_name" "$suite/bin/$case_name"
    done

    install -m 644 "$work/cuda-python/LICENSE.md" "$suite/licenses/cuda-python"
    install -m 644 "$work/cccl/LICENSE" "$suite/licenses/cccl"
    install -m 644 "$work/catch2/LICENSE.txt" "$suite/licenses/catch2"
    install -m 644 "$work/nvtx/LICENSE.txt" "$suite/licenses/nvtx"
    install -m 644 /usr/share/doc/cuda-cudart-dev-13-5/copyright "$suite/licenses/cuda-toolkit"
}

build_ptx_tests() {
    source_archive vosen/ptx_tests 76d4dcef6a2e40fb3ab173c2ceda5f0098218f8b \
        3963e1525e06f66158cb2d32ff690e7c6f60e181c7ece0cab0dd7ca7ac2ff1d9 ptx-tests

    # Only change the amount of generated input. Keep the upstream verifier and PTX intact.
    sed -i 's/\r$//' "$work/ptx-tests/src/test.rs"
    patch -d "$work/ptx-tests" -p1 < "$root/tests/ptx-sample-limit.patch"
    # Run outside the source directory to avoid its -Ctarget-cpu=native setting.
    (
        cd "$root"
        # The bundled GMP configure probe uses pre-C23 function declarations.
        CC="${CC:-gcc} -std=gnu17" CARGO_TARGET_DIR="$work/ptx-build" \
            cargo +nightly-2026-02-17 build --locked --release \
            --manifest-path "$work/ptx-tests/Cargo.toml"
    )
    install "$work/ptx-build/release/ptx_tests" "$suite/bin/ptx_tests"

    install -m 644 "$work/ptx-tests/LICENSE-APACHE" "$work/ptx-tests/LICENSE-MIT" "$suite/licenses/"
}

archive_suite() {
    # Wrap the bundle in a tarball so QEMU sees the executable bits and symlinks.
    tar -C "$suite" -czf "$output" bin lib bindings-tests python licenses
}

mode=full
case "${1:-}" in
    --ptx|--cuda-components|--assemble) mode=$1; shift ;;
esac
case "$mode" in
    --ptx) [ "$#" -eq 1 ] || usage ;;
    --assemble) [ "$#" -eq 3 ] || usage ;;
    *) [ "$#" -ge 1 ] && [ "$#" -le 2 ] || usage ;;
esac

mkdir -p "$(dirname "$1")" "$root/.work"
output=$(realpath "$1")
work=$(mktemp -d "$root/.work/cuda-compat-build.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
suite="$work/suite"
mkdir -p "$suite/bin" "$suite/licenses"

case "$mode" in
    --ptx)
        build_ptx_tests
        tar -C "$suite" -czf "$output" bin licenses
        ;;
    --cuda-components)
        build_cuda_components "${2:-standard}"
        archive_suite
        ;;
    --assemble)
        tar -xzf "$2" -C "$suite"
        tar -xzf "$3" -C "$suite"
        test -x "$suite/bin/ptx_tests"
        archive_suite
        ;;
    full)
        build_cuda_components "${2:-standard}"
        build_ptx_tests
        archive_suite
        ;;
esac
