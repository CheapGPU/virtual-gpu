#!/bin/sh

nvidia_driver_version=580.196.07
nvidia_driver_branch=${nvidia_driver_version%%.*}
nvidia_package_version="$nvidia_driver_version-0ubuntu0.26.04.1"
nvidia_fabricmanager_package="nvidia-fabricmanager-$nvidia_driver_branch=$nvidia_package_version"

install_nvidia_driver() {
    nvidia_kernel_flavor=$1
    shift
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-$nvidia_kernel_flavor-$(uname -r)" "$@"
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}
