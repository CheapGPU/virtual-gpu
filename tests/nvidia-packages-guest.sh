#!/bin/sh

nvidia_driver_version=580.196.07
nvidia_driver_branch=${nvidia_driver_version%%.*}
nvidia_package_version="$nvidia_driver_version-0ubuntu0.26.04.1"
nvidia_fabricmanager_package="nvidia-fabricmanager-$nvidia_driver_branch=$nvidia_package_version"

nccl_archive=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64
nccl_package_version=2.32.7-1+cuda13.5
nccl_runtime_deb="libnccl2_${nccl_package_version}_amd64.deb"
nccl_runtime_sha256=0324a2fc8ed1b29b3bbdcd3751011f3ef52d9066766823240f1e358a8b801531

install_nvidia_driver() {
    nvidia_kernel_flavor=$1
    shift
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-$nvidia_kernel_flavor-$(uname -r)" "$@"
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}

install_nvidia_rubin_driver() (
    rubin_driver_version=620.70.10
    rubin_package_version="$rubin_driver_version-1ubuntu1"
    cuda_keyring=$(mktemp)
    trap 'rm -f -- "$cuda_keyring"' EXIT

    # Install the matching compiler and headers before DKMS configures R620.
    apt-get install -qy --no-install-recommends ca-certificates curl gcc "linux-headers-$(uname -r)"
    curl -fsSL --retry 3 -o "$cuda_keyring" "$nccl_archive/cuda-keyring_1.1-1_all.deb"
    printf '%s  %s\n' f7f474b5f6a4adf987aa587920df00e713285958ef6a913dda1945a544a3099e "$cuda_keyring" |
        sha256sum --check
    dpkg -i "$cuda_keyring"
    apt-get update -q
    apt-get install -qy --no-install-recommends \
        "nvidia-dkms-open=$rubin_package_version" "nvidia-kernel-common=$rubin_package_version" \
        "nvidia-firmware=$rubin_package_version" "libnvidia-compute=$rubin_package_version" \
        "nvidia-modprobe=$rubin_package_version" "nvidia-persistenced=$rubin_package_version"
    test "$(modinfo -F version nvidia)" = "$rubin_driver_version"
    modprobe nvidia
)
