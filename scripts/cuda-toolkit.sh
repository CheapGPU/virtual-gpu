# Shared by the upstream sample and compatibility test builders.
download() {
    curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check
}

extract_cuda_toolkit() (
    cuda=$1
    work=$2
    # CUDA Toolkit 13.0.3 redistributable components for Linux amd64.
    cuda_archive=https://developer.download.nvidia.com/compute/cuda/redist
    mkdir "$cuda"
    while read -r component version checksum; do
        archive="$component-linux-x86_64-$version-archive.tar.xz"
        download "$cuda_archive/$component/linux-x86_64/$archive" "$checksum" "$work/$archive"
        tar -xf "$work/$archive" --strip-components=1 -C "$cuda"
    done <<'EOF'
cuda_cccl 13.0.85 ed845eae8c1767706b6ee91e40c608a03f6f633551a849b63f7346d32d73ee60
cuda_crt 13.0.88 5a3279a049ffc1cdb951c44cb95206acfdde9e9ae5e87825fc18d7e4a6878bb0
cuda_cudart 13.0.96 25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1
cuda_nvcc 13.0.88 48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a
libnvvm 13.0.88 17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353
EOF
    if [ "${3:-}" = nvrtc ]; then
        archive=cuda_nvrtc-linux-x86_64-13.0.88-archive.tar.xz
        download "$cuda_archive/cuda_nvrtc/linux-x86_64/$archive" \
            00038aac08e1dba6f1933237dbfb217ac6452ae24fab970edcac808f103ca64b "$work/$archive"
        tar -xf "$work/$archive" --strip-components=1 -C "$cuda"
    fi
)
