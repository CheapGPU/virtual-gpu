# Shared by the upstream sample and compatibility test builders.
download() {
    curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check
}

cuda_toolkit=/usr/local/cuda-13.5
cuda_lib="$cuda_toolkit/targets/x86_64-linux/lib"

require_cuda_toolkit() {
    if [ ! -x "$cuda_toolkit/bin/nvcc" ]; then
        printf '%s\n' 'Install CUDA 13.5 with scripts/install-upstream-cuda-toolchain.sh before building the tests.' >&2
        exit 1
    fi
}
