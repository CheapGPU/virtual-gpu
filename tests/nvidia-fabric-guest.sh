#!/bin/sh
set -eu

export LC_ALL=C DEBIAN_FRONTEND=noninteractive
model=$1
version=580.196.07
kernel=$(uname -r)
package_version="$version-0ubuntu0.26.04.1"

# Start the packaged service explicitly after loading the packaged driver.
printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d
chmod 0755 /usr/sbin/policy-rc.d
apt-get update -q
apt-get install -qy --no-install-recommends \
    curl \
    "linux-modules-nvidia-580-server-open-$kernel" \
    "nvidia-utils-580-server=$package_version" \
    "nvidia-fabricmanager-580=$package_version" \
    "libnvidia-nscq-580=$package_version"
rm /usr/sbin/policy-rc.d

test "$(modinfo -F version nvidia)" = "$version"
modprobe nvidia

case "$model" in
    hgx-h100)
        gpu_name='NVIDIA H100 80GB HBM3'
        ready=HGX_H100_FABRIC_READY
        test "$(find /sys/bus/pci/drivers/nvidia-nvswitch -maxdepth 1 -name '*:*' | wc -l)" -eq 4
        ;;
    hgx-b200|hgx-b300)
        if [ "$model" = hgx-b300 ]; then
            gpu_name='NVIDIA B300 SXM6 AC'
            ready=HGX_B300_FABRIC_READY
        else
            gpu_name='NVIDIA B200'
            ready=HGX_B200_FABRIC_READY
        fi
        apt-get install -qy --no-install-recommends infiniband-diags
        nvlsm_package=nvlsm_2025.12.211-1_amd64.deb
        nvlsm_sha=a1986f8f6ab8e5bf3ad0128b3757789761a8c63aadc7a918013414f33e80577e
        nvlsm_deb=$(mktemp)
        curl -fsSL --retry 2 -o "$nvlsm_deb" \
            "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/$nvlsm_package"
        printf '%s  %s\n' "$nvlsm_sha" "$nvlsm_deb" | sha256sum --check
        dpkg-deb -x "$nvlsm_deb" /
        rm "$nvlsm_deb"
        modprobe mlx5_ib
        modprobe ib_umad
        udevadm settle --timeout=15
        test "$(find /sys/class/infiniband -maxdepth 1 -name 'mlx5_*' | wc -l)" -eq 2
        ;;
    *) exit 1 ;;
esac

report_failure() {
    if [ -n "${inventory:-}" ]; then printf '%s\n' "$inventory"; fi
    journalctl -b -u nvidia-fabricmanager --no-pager -n 40
    if [ -r /var/log/fabricmanager.log ]; then
        tail -n 45 /var/log/fabricmanager.log
    fi
    if [ -r /var/log/nvlsm.log ]; then
        tail -n 45 /var/log/nvlsm.log
    fi
    dmesg --color=never | grep -Ei 'NVSwitch:|nvidia-nvswitch|NVRM:' | tail -n 30
}
trap 'rc=$?; if [ "$rc" -ne 0 ]; then report_failure; fi' EXIT

timeout --kill-after=5 90 systemctl start nvidia-fabricmanager
# The first inventory call initializes all eight GSPs. Give it the
# remaining fabric acceptance window, including on slower runners.
deadline=$(($(date +%s) + 180))
while remaining=$((deadline - $(date +%s))) && [ "$remaining" -gt 0 ]; do
    systemctl is-active --quiet nvidia-fabricmanager
    inventory=$(timeout --kill-after=5 "$remaining" nvidia-smi \
        --query-gpu=pci.bus_id,name,fabric.state,fabric.status --format=csv,noheader) || {
        rc=$?
        printf 'nvidia-smi inventory exited with status %s\n' "$rc" >&2
        exit "$rc"
    }
    if printf '%s\n' "$inventory" | awk -v name="$gpu_name" -F ',[[:space:]]*' '
        NF == 4 && $1 ~ /^[[:xdigit:]]+:[[:xdigit:]]+:[[:xdigit:]]+\.[[:xdigit:]]+$/ &&
            $2 == name && $3 == "Completed" && $4 == "Success" {
            if (!seen[$1]++) registered++
        }
        END { exit !(NR == 8 && registered == 8) }
    '; then
        printf '%s\n' "$inventory" "$ready 8"
        # Hosted B200 reached CUDA_PEER_READY at 84 s, then hit the deadline
        # before Python exited. Allow 120 s for CUDA discovery, testing, and exit.
        printf '%s\n' CUDA_PEER_TEST_START
        timeout --verbose --kill-after=5 120 python3 -u /root/nvidia-cuda-guest.py "$model"
        nccl_package=libnccl2_2.32.7-1+cuda13.5_amd64.deb
        nccl_sha=0324a2fc8ed1b29b3bbdcd3751011f3ef52d9066766823240f1e358a8b801531
        nccl_deb=$(mktemp)
        printf '%s\n' NCCL_PACKAGE_DOWNLOAD_START
        curl -fsSL --retry 2 -o "$nccl_deb" \
            "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/$nccl_package"
        printf '%s  %s\n' "$nccl_sha" "$nccl_deb" | sha256sum --check
        printf '%s\n' NCCL_PACKAGE_EXTRACT_START
        dpkg-deb -x "$nccl_deb" /
        rm "$nccl_deb"
        printf '%s\n' NCCL_PACKAGE_EXTRACT_READY
        timeout --verbose --kill-after=5 "$3" python3 -u /root/nvidia-nccl-guest.py "$model" "$2"
        printf '%s\n' NCCL_PROCESS_EXITED
        exit 0
    fi
    sleep 2
done
exit 1
