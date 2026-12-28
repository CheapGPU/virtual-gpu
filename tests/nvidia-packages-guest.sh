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
    # HGX guests use server-open even on R580, whose direct GPU guests use open.
    case "$nvidia_install_flavor" in
        open) nvidia_dependency_suffix= ;;
        server-open) nvidia_dependency_suffix=-server ;;
        *) printf 'Unsupported NVIDIA module flavor: %s\n' "$nvidia_install_flavor" >&2; return 2 ;;
    esac
    # The prebuilt kernel module fixes the driver version. Pin its userspace
    # dependencies too: APT may otherwise select newer packages from updates
    # and reject the module's version-constrained kernel-common dependency.
    apt-get install -qy --no-install-recommends \
        "linux-modules-nvidia-$nvidia_driver_branch-$nvidia_install_flavor-$(uname -r)" \
        "nvidia-firmware-$nvidia_driver_branch$nvidia_dependency_suffix-$nvidia_driver_version=$nvidia_package_version" \
        "nvidia-kernel-common-$nvidia_driver_branch$nvidia_dependency_suffix=$nvidia_package_version" \
        "libnvidia-compute-$nvidia_driver_branch$nvidia_dependency_suffix=$nvidia_package_version" \
        "$@"
}

load_nvidia_driver() {
    test "$(modinfo -F version nvidia)" = "$nvidia_driver_version"
    modprobe nvidia
}
