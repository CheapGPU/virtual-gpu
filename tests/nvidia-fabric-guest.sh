#!/bin/sh
set -eu

export DEBIAN_FRONTEND=noninteractive
version=580.196.07
kernel=$(uname -r)
package_version="$version-0ubuntu0.26.04.1"

# Start the packaged service explicitly after loading the packaged driver.
printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d
chmod 0755 /usr/sbin/policy-rc.d
apt-get update -q
apt-get install -qy --no-install-recommends \
    "linux-modules-nvidia-580-server-open-$kernel" \
    "nvidia-utils-580-server=$package_version" \
    "nvidia-fabricmanager-580=$package_version" \
    "libnvidia-nscq-580=$package_version"
rm /usr/sbin/policy-rc.d

test "$(modinfo -F version nvidia)" = "$version"
modprobe nvidia
test "$(find /sys/bus/pci/drivers/nvidia-nvswitch -maxdepth 1 -name '*:*' | wc -l)" -eq 4

report_failure() {
    if [ -n "${inventory:-}" ]; then printf '%s\n' "$inventory"; fi
    journalctl -b -u nvidia-fabricmanager --no-pager -n 40
    if [ -r /var/log/fabricmanager.log ]; then
        tail -n 45 /var/log/fabricmanager.log
    fi
    dmesg --color=never | grep -Ei 'NVSwitch:|nvidia-nvswitch|NVRM:' | tail -n 30
}
trap 'rc=$?; if [ "$rc" -ne 0 ]; then report_failure; fi' EXIT

timeout --kill-after=5 90 systemctl start nvidia-fabricmanager
# The first inventory call initializes eight GSPs before returning.
deadline=$(($(date +%s) + 180))
while [ "$(date +%s)" -lt "$deadline" ]; do
    systemctl is-active --quiet nvidia-fabricmanager
    inventory=$(timeout --kill-after=5 120 nvidia-smi \
        --query-gpu=pci.bus_id,name,fabric.state,fabric.status --format=csv,noheader) || exit 1
    if printf '%s\n' "$inventory" | awk -F ',[[:space:]]*' '
        NF == 4 && $1 ~ /^[[:xdigit:]]+:[[:xdigit:]]+:[[:xdigit:]]+\.[[:xdigit:]]+$/ &&
            $2 == "NVIDIA H100 80GB HBM3" && $3 == "Completed" && $4 == "Success" {
            if (!seen[$1]++) registered++
        }
        END { exit !(NR == 8 && registered == 8) }
    '; then
        printf '%s\n' "$inventory" 'HGX_H100_FABRIC_READY 8'
        exit 0
    fi
    sleep 2
done
exit 1
