#!/bin/sh

nvidia_driver_version=620.70.06
nvidia_driver_branch=${nvidia_driver_version%%.*}
nvidia_package_version="$nvidia_driver_version-0ubuntu0.26.04.1"
nvidia_fabricmanager_package="nvidia-fabricmanager-$nvidia_driver_branch=$nvidia_package_version"

nccl_archive=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64
nccl_package_version=2.32.7-1+cuda13.5
nccl_runtime_deb="libnccl2_${nccl_package_version}_amd64.deb"
nccl_runtime_sha256=0324a2fc8ed1b29b3bbdcd3751011f3ef52d9066766823240f1e358a8b801531

install_nvidia_driver() {
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-server-open-$(uname -r)" "$@"
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}
