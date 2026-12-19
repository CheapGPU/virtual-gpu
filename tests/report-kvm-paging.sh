#!/bin/sh
set -eu

scope=$1
cpu=$(awk -F ': *' '/^model name[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo)
flags=$(awk -F ': *' '/^flags[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo)

printf 'KVM_PAGING scope=%s cpu=%s\n' "$scope" "$cpu"
for flag in svm npt vmx ept; do
    flag_state=absent
    case " $flags " in *" $flag "*) flag_state=present ;; esac
    printf 'KVM_PAGING scope=%s cpu_flag_%s=%s\n' "$scope" "$flag" "$flag_state"
done

for parameter in kvm_amd/nested kvm_amd/npt kvm_intel/nested kvm_intel/ept; do
    driver=${parameter%/*}
    name=${parameter#*/}
    value=unavailable
    if read -r observed 2>/dev/null < "/sys/module/$driver/parameters/$name"; then
        case $observed in
            Y|N|1|0) value=$observed ;;
        esac
    fi
    printf 'KVM_PAGING scope=%s %s.%s=%s\n' "$scope" "$driver" "$name" "$value"
done
