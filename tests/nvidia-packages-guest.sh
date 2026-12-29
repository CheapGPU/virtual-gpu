#!/bin/sh

nvidia_driver_branch=${NVIDIA_DRIVER_BRANCH:?Select the stock driver branch}
case "$nvidia_driver_branch" in
    580)
        nvidia_driver_version=580.196.07
        ;;
    620)
        nvidia_driver_version=620.70.06
        ;;
    *) printf 'Unsupported NVIDIA driver branch: %s\n' "$nvidia_driver_branch" >&2; exit 2 ;;
esac
nvidia_package_version="$nvidia_driver_version-0ubuntu0.26.04.1"
nvidia_utils_package="nvidia-utils-$nvidia_driver_branch-server=$nvidia_package_version"
nvidia_fabricmanager_package="nvidia-fabricmanager-$nvidia_driver_branch=$nvidia_package_version"

install_nvidia_driver() {
    install_nvidia_driver_packages "$@"
    load_nvidia_driver
}

install_nvidia_driver_packages() {
    # Use Ubuntu's Server Open package family on both branches of the headless
    # acceptance matrix, including the standalone GPU guests.
    # The prebuilt kernel module fixes the driver version. Pin its userspace
    # dependencies too: APT may otherwise select newer packages from updates
    # and reject the module's version-constrained kernel-common dependency.
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-server-open-$(uname -r)" \
        "nvidia-firmware-$nvidia_driver_branch-server-$nvidia_driver_version=$nvidia_package_version" \
        "nvidia-kernel-common-$nvidia_driver_branch-server=$nvidia_package_version" \
        "libnvidia-compute-$nvidia_driver_branch-server=$nvidia_package_version" \
        "$@"
}

load_nvidia_driver() {
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}
