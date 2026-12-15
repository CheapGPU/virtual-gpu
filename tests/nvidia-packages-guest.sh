#!/bin/sh

nvidia_driver_branch=${NVIDIA_DRIVER_BRANCH:?Select the stock driver branch}
case "$nvidia_driver_branch" in
    580)
        nvidia_driver_version=580.196.07
        nvidia_module_flavor=open
        nvidia_utils_suffix=
        ;;
    620)
        nvidia_driver_version=620.70.06
        nvidia_module_flavor=server-open
        nvidia_utils_suffix=-server
        ;;
    *) printf 'Unsupported NVIDIA driver branch: %s\n' "$nvidia_driver_branch" >&2; exit 2 ;;
esac
nvidia_package_version="$nvidia_driver_version-0ubuntu0.26.04.1"
nvidia_fabricmanager_package="nvidia-fabricmanager-$nvidia_driver_branch=$nvidia_package_version"

install_nvidia_driver() {
    install_nvidia_driver_packages "$@"
    load_nvidia_driver
}

install_nvidia_driver_packages() {
    nvidia_install_flavor=$1
    shift
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-$nvidia_install_flavor-$(uname -r)" "$@"
}

load_nvidia_driver() {
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}
