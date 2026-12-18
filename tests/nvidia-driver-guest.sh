#!/bin/sh
set -eu

model=$1
case "$model" in
  gb202) expected='NVIDIA GeForce RTX 5090'; capability=12.0 ;;
  rtx-pro-6000-server) expected='NVIDIA RTX PRO 6000 Blackwell Server Edition'; capability=12.0 ;;
  rtx-pro-6000-workstation) expected='NVIDIA RTX PRO 6000 Blackwell Workstation Edition'; capability=12.0 ;;
  gb100) expected='NVIDIA B200'; capability=10.0 ;;
  gb102) expected='NVIDIA B300 SXM6 AC'; capability=10.3 ;;
  gh100) expected='NVIDIA H100 80GB HBM3'; capability=9.0 ;;
  h100-pcie) expected='NVIDIA H100 PCIe'; capability=9.0 ;;
  h200-sxm) expected='NVIDIA H200'; capability=9.0 ;;
  gr100) expected='NVIDIA VR NVL72'; capability=10.7 ;;
  *) printf 'Unknown NVIDIA model: %s\n' "$1" >&2; exit 2 ;;
esac

export DEBIAN_FRONTEND=noninteractive
. /root/nvidia-packages-guest.sh

gb202_guest_uptime() {
    if [ "$model" = gb202 ] && read -r uptime _ < /proc/uptime; then
        printf 'GB202_GUEST_UPTIME %s %s\n' "$1" "$uptime"
    fi
}

gb202_guest_uptime packages-start
apt-get update -q
install_nvidia_driver_packages "$nvidia_module_flavor" \
    "nvidia-utils-$nvidia_driver_branch$nvidia_utils_suffix=$nvidia_package_version"

for test_name do
    case "$test_name" in
        mig|mig-cuda-compatibility|mig-cccl)
            apt-get install -qy --no-install-recommends nvidia-modprobe
            break
            ;;
    esac
done

lists_expected_device() {
    if [ "$model" = gr100 ]; then
        printf '%s\n' "$devices" | awk -v expected="$expected" '
            /^GPU / { count++ }
            $0 ~ "^GPU 0: " expected " [(]UUID: GPU-[[:xdigit:]-]+[)]$" { matches++ }
            END { exit !(count == 1 && matches == 1) }
        '
    else
        printf '%s\n' "$devices" | grep -qE "^GPU [0-9]+: $expected([[:space:]]|$)"
    fi
}
check_driver_inventory() {
    result=0
    devices=$(timeout 90 nvidia-smi -L) || result=$?
    printf '%s\n' "$devices"
    printf 'nvidia-smi -L exit status: %s\n' "$result"
    if [ "$result" -ne 0 ] || ! lists_expected_device; then
        dmesg --color=never |
            grep -E 'NVRM: (Xid|.*FSP boot|.*WaitForGfwBootOk|.*RmInitAdapter|.*rm_init_adapter)' |
            tail -n 12
        printf 'Expected the stock NVIDIA driver to list %s\n' "$expected" >&2
        exit 1
    fi
}

gb202_guest_uptime driver-start
load_nvidia_driver
check_driver_inventory
if [ "$model" = rtx-pro-6000-workstation ]; then
    printf '%s\n' 'Checking the headless display status'
    # Verify cold GPU initialization separately so it does not consume the
    # display deadline that catches the stalled GSP control (#264, #273).
    display=$(timeout --kill-after=5 10 nvidia-smi --query-gpu=display_active --format=csv,noheader)
    if [ "$display" != Disabled ]; then
        printf 'Expected headless display status Disabled, got %s\n' "$display" >&2
        exit 1
    fi
    printf 'Headless display status: %s\n' "$display"
    check_driver_inventory
fi

gb202_guest_uptime cuda-start
result=0
timeout --kill-after=5 90 python3 -u /root/nvidia-cuda-guest.py "$1" || result=$?
if [ "$result" -ne 0 ]; then
    dmesg --color=never | tail -70
    exit "$result"
fi
gb202_guest_uptime cuda-end

config_errors='Malformed PCI extended capability chain'
if [ "$model" = gr100 ]; then
    config_errors="$config_errors|Unable to read NV_PF0_MSIX_CAPABILITY_HEADR_AND_CONTROL"
fi
kernel_log=$(dmesg --color=never)
if printf '%s\n' "$kernel_log" | grep -E "$config_errors"; then
    printf '%s PCIe configuration failed stock-driver validation\n' "$model" >&2
    exit 1
fi

run_mig() {
    if [ -n "${VIRTUAL_GPU_MIG_UPSTREAM:-}" ]; then
        set -- "$@" --upstream "$expected" "$capability" "$nvidia_driver_version"
    fi
    python3 -u /root/nvidia-mig-guest.py "$model" "$@"
}

shift
cccl_status=0
for test_name do
    case "$test_name" in
        mig) run_mig ;;
        mig-cuda-compatibility) run_mig --cuda-compatibility ;;
        mig-cccl) run_mig --cccl || cccl_status=$? ;;
        cccl-suite.tar.gz) sh /root/cccl-guest.sh direct || cccl_status=$? ;;
        cuda-compatibility.tar.gz) python3 -u /root/cuda-compatibility-guest.py ;;
        *) sh /root/upstream-cuda-guest.sh "$test_name" "$expected" "$capability" ;;
    esac
done
exit "$cccl_status"
