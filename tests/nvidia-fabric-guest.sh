#!/bin/sh
set -eu

export LC_ALL=C DEBIAN_FRONTEND=noninteractive
. /root/nvidia-packages-guest.sh
. /root/nccl-packages.sh
model=$1
nccl_ranks=$2
nccl_seconds=$3
shift 3
gpu_count=${VIRTUAL_GPU_FABRIC_GPU_COUNT:?Expected the runner to supply the fabric GPU count}

apt-get update -q
case "$model" in
    hgx-b200|hgx-b300|gr100-nvlink)
        apt-get install -qy --no-install-recommends infiniband-diags
        sh /root/install-nvlsm-guest.sh
        ;;
esac
install_nvidia_driver server-open \
    "nvidia-utils-$nvidia_driver_branch-server=$nvidia_package_version" \
    "libnvidia-nscq-$nvidia_driver_branch=$nvidia_package_version"

case "$model" in
    hgx-h100|hgx-h200)
        capability=9.0
        if [ "$model" = hgx-h200 ]; then
            gpu_name='NVIDIA H200'
            ready=HGX_H200_FABRIC_READY
        else
            gpu_name='NVIDIA H100 80GB HBM3'
            ready=HGX_H100_FABRIC_READY
        fi
        test "$(find /sys/bus/pci/drivers/nvidia-nvswitch -maxdepth 1 -name '*:*' | wc -l)" -eq 4
        ;;
    hgx-b200|hgx-b300|gr100-nvlink)
        if [ "$model" = hgx-b300 ]; then
            gpu_name='NVIDIA B300 SXM6 AC'
            capability=10.3
            ready=HGX_B300_FABRIC_READY
        elif [ "$model" = gr100-nvlink ]; then
            gpu_name='NVIDIA VR NVL72'
            capability=10.7
            ready=GR100_NVLINK_FABRIC_READY
        else
            gpu_name='NVIDIA B200'
            capability=10.0
            ready=HGX_B200_FABRIC_READY
        fi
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

# The package starts Fabric Manager against the prepared driver and fabric devices.
printf '%s\n' FABRIC_MANAGER_INSTALL_START
apt-get install -qy --no-install-recommends "$nvidia_fabricmanager_package"
# The first inventory call initializes each GPU's GSP. Give it the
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
    if printf '%s\n' "$inventory" | awk -v name="$gpu_name" -v count="$gpu_count" -F ',[[:space:]]*' '
        NF == 4 && $1 ~ /^[[:xdigit:]]+:[[:xdigit:]]+:[[:xdigit:]]+\.[[:xdigit:]]+$/ &&
            $2 == name && $3 == "Completed" && $4 == "Success" {
            if (!seen[$1]++) registered++
        }
        END { exit !(NR == count && registered == count) }
    '; then
        printf '%s\n' "$inventory" "$ready $gpu_count"
        # Hosted B200 reached CUDA_PEER_READY at 84 s, then hit the deadline
        # before Python exited. Allow 120 s for CUDA discovery, testing, and exit.
        printf '%s\n' CUDA_PEER_TEST_START
        timeout --verbose --kill-after=5 120 python3 -u /root/nvidia-cuda-guest.py "$model" --gpu-count "$gpu_count"
        nccl_deb="/var/tmp/$nccl_runtime_deb"
        printf '%s\n' NCCL_PACKAGE_DOWNLOAD_START
        /usr/lib/apt/apt-helper download-file \
            "$nccl_archive/$nccl_runtime_deb" "$nccl_deb" "SHA256:$nccl_runtime_sha256"
        printf '%s\n' NCCL_PACKAGE_INSTALL_START
        apt-get install -qy --no-install-recommends "$nccl_deb"
        rm "$nccl_deb"
        printf '%s\n' NCCL_PACKAGE_INSTALL_READY
        timeout --verbose --kill-after=5 "$nccl_seconds" python3 -u /root/nvidia-nccl-guest.py "$model" "$gpu_count" "$nccl_ranks"
        printf '%s\n' NCCL_PROCESS_EXITED
        result=0
        run_samples=false
        for test_name; do
            case "$test_name" in
                cuda-compatibility.tar.gz)
                    python3 -u /root/cuda-compatibility-guest.py \
                        --fabric-gpus "${VIRTUAL_GPU_FABRIC_COMPATIBILITY_GPUS:?Expected compatibility GPU ordinals}" ||
                        result=$?
                    ;;
                cccl-suite.tar.gz) sh /root/cccl-guest.sh fabric || result=$? ;;
                deviceQuery|vectorAdd) run_samples=true ;;
                *) sh /root/upstream-cuda-guest.sh "$test_name" "$nccl_ranks" "$nccl_seconds" || result=$? ;;
            esac
        done
        if "$run_samples"; then
            gpu=0
            while [ "$gpu" -lt "$gpu_count" ]; do
                # Each sample must see only one GPU. PCI ordering lets the host
                # match that selector to its root port using deviceQuery output.
                (
                    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
                    sh /root/upstream-cuda-guest.sh deviceQuery "$gpu_name" "$capability" "$gpu"
                    sh /root/upstream-cuda-guest.sh vectorAdd "$gpu_name" "$capability" "$gpu"
                )
                gpu=$((gpu + 1))
            done
        fi
        exit "$result"
    fi
    sleep 2
done
exit 1
