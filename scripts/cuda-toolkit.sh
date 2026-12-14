# Shared by the upstream sample and compatibility test builders.
download() {
    curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check
}

extract_cuda_toolkit() (
    cuda=$1
    work=$2
    case "${3:-standard}" in
        standard)
            # CUDA Toolkit 13.0.3 targets Hopper and Blackwell.
            components='cuda_cccl 13.0.85 ed845eae8c1767706b6ee91e40c608a03f6f633551a849b63f7346d32d73ee60
cuda_crt 13.0.88 5a3279a049ffc1cdb951c44cb95206acfdde9e9ae5e87825fc18d7e4a6878bb0
cuda_cudart 13.0.96 25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1
cuda_nvcc 13.0.88 48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a
libnvvm 13.0.88 17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353'
            nvrtc='cuda_nvrtc 13.0.88 00038aac08e1dba6f1933237dbfb217ac6452ae24fab970edcac808f103ca64b'
            ;;
        gr100)
            # CUDA Toolkit 13.5.1 supplies the Rubin sm_107 compiler.
            components='cccl 13.3.5.0.6 5139f641e72df6b0c64ee9e68cabaeafa9a5e36a4b1f7d370a1dc0dac62dd72f
cuda_crt 13.5.79 4112b29757a19e88b2a3e580575f067b16e2699d331b4323967ee1951bc7be5c
cuda_cudart 13.5.76 f1d6e5fa74d91c7c18ebeeb13d0067530ad288b6b173b643167a97b8870a3826
cuda_nvcc 13.5.79 76d11137cd996c32fbc81e6100625767101d6134a7f0a8d53ed6cbe8cb92b98d
libnvvm 13.5.79 00f710d7596767458b8fb40ed184d7649ec6861e88666cd96288b5daa46ec130'
            nvrtc='cuda_nvrtc 13.5.79 cbca98465aca0b57ff78c9c0020143dea77aa49d948f889a7bc5917470e65613'
            ;;
        *) printf 'Unsupported CUDA toolkit target: %s\n' "$3" >&2; exit 2 ;;
    esac
    if [ "${4:-}" = nvrtc ]; then
        components="$components
$nvrtc"
    fi

    cuda_archive=https://developer.download.nvidia.com/compute/cuda/redist
    mkdir "$cuda"
    while read -r component version checksum; do
        archive="$component-linux-x86_64-$version-archive.tar.xz"
        download "$cuda_archive/$component/linux-x86_64/$archive" "$checksum" "$work/$archive"
        # NVIDIA archive UIDs can fall outside a rootless builder's ID mapping.
        tar -xf "$work/$archive" --no-same-owner --strip-components=1 -C "$cuda"
    done <<EOF
$components
EOF
)
