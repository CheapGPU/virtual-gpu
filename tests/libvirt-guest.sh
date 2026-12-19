#!/bin/sh
set -eu

vendor=$1
device=$2
class=$3
model=$4
if [ "$model" != pci ]; then
    nested_cuda_timeout=$5
fi
scratch=/var/lib/libvirt/images/virtual-gpu
positive_logs=$scratch/guest.log
guest_domain=virtual-gpu-inner
devices=/sys/bus/pci/devices
inner_vcpus=$VIRTUAL_GPU_INNER_VCPUS
cpu_mode=$VIRTUAL_GPU_LIBVIRT_CPU_MODE
profile=/root/vm_cpu_profiles.py
outer_gpu_boot_case=${VIRTUAL_GPU_OUTER_GPU_BOOT_CASE:-}
initcall_case=${VIRTUAL_GPU_INITCALL_CASE:-}

python3 "$profile" cpu outer nested "$inner_vcpus"

if [ ! -c /dev/kvm ]; then
    if grep -qw vmx /proc/cpuinfo; then
        modprobe kvm_intel
    elif grep -qw svm /proc/cpuinfo; then
        modprobe kvm_amd
    else
        echo 'Nested VFIO requires KVM. The outer VM exposes neither VMX nor SVM.' >&2
        exit 1
    fi
fi
if [ ! -c /dev/kvm ]; then
    echo 'Nested VFIO requires /dev/kvm inside the outer VM.' >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends busybox-static cpio \
    pciutils libvirt-clients libvirt-daemon-system qemu-system-x86
systemctl start libvirtd
modprobe vfio_pci
modprobe e1000

isolated=
shared=
for pci in "$devices"/*; do
    [ "$(cat "$pci/vendor")" = "0x$vendor" ] &&
        [ "$(cat "$pci/device")" = "0x$device" ] &&
        [ "$(cat "$pci/class")" = "0x$class" ] || continue
    group=$(readlink -f "$pci/iommu_group")
    test -d "$group/devices"
    set -- "$group"/devices/*
    printf 'VFIO_TEST_CARD_GROUP device=%s group=%s members=%s\n' \
        "$(basename "$pci")" "$(basename "$group")" "$#"
    if [ "$#" -eq 1 ]; then
        test -z "$isolated"
        isolated=$pci
    else
        test -z "$shared"
        shared=$pci
        peer=
        for member; do
            if [ "$(basename "$(readlink "$member/driver" || true)")" = e1000 ]; then
                peer=$member
            fi
        done
        test -n "$peer"
    fi
done
if [ "$outer_gpu_boot_case" = without-gpu ]; then
    test -z "$isolated" && test -z "$shared" || {
        echo 'The outer control unexpectedly discovered a GB102 device.' >&2
        exit 1
    }
elif [ -z "$isolated" ] || [ -z "$shared" ]; then
    echo "Expected an isolated card and a card in a group with a network device"
    exit 1
fi

mkdir -p "$scratch/initramfs/bin" "$scratch/initramfs/proc" "$scratch/initramfs/sys"
install /bin/busybox "$scratch/initramfs/bin/busybox"
install -m 0644 "/boot/vmlinuz-$(uname -r)" "$scratch/vmlinuz"
cat > "$scratch/initramfs/init" <<EOF
#!/bin/busybox sh
echo VFIO_TEST_CARD_GUEST_INIT_STARTED
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sysfs /sys

memory=\$((0x200))
prefetchable_64bit=\$((memory | 0x2000 | 0x100000))
check_bar() {
    size=\$2
    mask=\$3
    set -- \$(/bin/busybox sed -n "\$((\$1 + 1))p" "\$pci/resource")
    [ "\$#" -eq 3 ] && [ "\$((\$1))" -gt 0 ] &&
        [ "\$((\$2 - \$1 + 1))" -eq "\$size" ] &&
        [ "\$((\$3 & mask))" -eq "\$mask" ]
}

for pci in /sys/bus/pci/devices/*; do
    read -r v < "\$pci/vendor"
    read -r d < "\$pci/device"
    read -r c < "\$pci/class"
    if [ "\$v:\$d:\$c" = "0x$vendor:0x$device:0x$class" ]; then
        read -r irq < "\$pci/irq"
        if [ "\$irq" -gt 0 ]; then
            echo "VFIO_TEST_CARD_GUEST_IRQ irq=\$irq"
        fi
        if [ "$model" = gb202 ] && check_bar 0 16777216 "\$memory" &&
            check_bar 1 268435456 "\$prefetchable_64bit" &&
            check_bar 3 33554432 "\$prefetchable_64bit"; then
            echo "VFIO_TEST_CARD_GUEST_GB202_BARS"
        fi
        echo "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class"
    fi
done
echo VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED
/bin/busybox poweroff -f
EOF
chmod +x "$scratch/initramfs/init"
if [ -n "$outer_gpu_boot_case" ]; then
    # Keep the archive byte-identical across the two fresh outer VMs.
    (
        cd "$scratch/initramfs"
        find . -exec touch -h -d @0 {} +
        find . | LC_ALL=C sort | cpio -o -H newc --reproducible --quiet
    ) > "$scratch/initrd"
    printf 'VFIO_PCI_BOOT_INPUTS variant=%s\n' "$outer_gpu_boot_case"
    sha256sum "$scratch/vmlinuz" "$scratch/initrd"
else
    (cd "$scratch/initramfs" && find . | cpio -o -H newc --quiet) > "$scratch/initrd"
fi

write_domain() {
    scenario=$2
    hostdev=
    if [ -n "$1" ]; then
        address=$(basename "$1")
        domain=${address%%:*}
        bus_and_slot=${address#*:}
        bus=${bus_and_slot%%:*}
        slot_and_function=${bus_and_slot#*:}
        slot=${slot_and_function%.*}
        function=${slot_and_function#*.}
        hostdev="
    <hostdev mode='subsystem' type='pci' managed='no'>
      <source>
        <address domain='0x$domain' bus='0x$bus' slot='0x$slot' function='0x$function'/>
      </source>
    </hostdev>"
    fi
    if [ "$scenario" = cuda ]; then
        # The 1-GiB KHO guest intermittently refused a contiguous GSP allocation (#274).
        memory=2048
        boot="<boot dev='hd'/>"
        storage="
    <disk type='file' device='disk'>
      <driver name='qemu' type='qcow2'/>
      <source file='$scratch/cuda.qcow2'/>
      <target dev='vda' bus='virtio'/>
    </disk>
    <disk type='file' device='disk'>
      <driver name='qemu' type='raw'/>
      <source file='$scratch/cuda-seed.iso'/>
      <target dev='vdb' bus='virtio'/>
      <readonly/>
    </disk>
    <interface type='user'><model type='virtio'/></interface>"
        serial="<serial type='dev'><source path='/dev/ttyS1'/><target port='0'/></serial>"
    else
        memory=384
        kernel_extra=
        serial="<serial type='file'><source path='$positive_logs'/><target port='0'/></serial>"
        if [ -n "$initcall_case" ]; then
            # Initcall records use KERN_DEBUG. Both boots use the same console log level.
            kernel_extra=" loglevel=8"
            if [ "$initcall_case" = traced ]; then
                kernel_extra="$kernel_extra initcall_debug"
            fi
            # Stream to the runner and keep the same bytes for phase detection in libvirt.
            serial="<serial type='dev'><source path='/dev/ttyS1'/><target port='0'/><log file='$positive_logs' append='off'/></serial>"
            printf 'VFIO_PCI_BOOT_INITCALL_CASE=%s\n' "$initcall_case"
        fi
        boot="
    <kernel>$scratch/vmlinuz</kernel>
    <initrd>$scratch/initrd</initrd>
    <cmdline>console=ttyS0 earlycon=uart8250,io,0x3f8 panic=1$kernel_extra</cmdline>"
        storage=
    fi
    cat > "$scratch/domain.xml" <<EOF
<domain type='kvm'>
  <name>$guest_domain</name>
  <memory unit='MiB'>$memory</memory>
  <vcpu>$inner_vcpus</vcpu>
  <!-- The Ubuntu 26.04 CUDA samples require x86-64-v3 CPU features. -->
  <cpu mode='$cpu_mode'/>
  <os>
    <type arch='x86_64' machine='q35'>hvm</type>
    $boot
  </os>
  <!-- The test kernel needs ACPI to power the guest off. -->
  <features><acpi/></features>
  <on_poweroff>destroy</on_poweroff>
  <on_crash>destroy</on_crash>
  <devices>$storage
    $serial
    <video><model type='none'/></video>
    $hostdev
  </devices>
</domain>
EOF
}

node_name() {
    printf 'pci_%s\n' "$(basename "$1" | tr ':.' '__')"
}

resume_verified_domain() {
    python3 "$profile" domain "$guest_domain" "$inner_vcpus" &&
        virsh resume "$guest_domain"
}

observe_pci_init() {
    if [ "$init_seconds" = not_observed ] &&
        grep -Fq VFIO_TEST_CARD_GUEST_INIT_STARTED "$positive_logs"; then
        read -r now _ < /proc/uptime
        init_seconds=$((${now%%.*} - ${shutdown_started%%.*}))
    fi
}

report_pci_shutdown() {
    read -r observed _ < /proc/uptime
    # Match markers with either LF or CRLF endings in the guest serial log.
    if [ ! -s "$positive_logs" ]; then
        phase=console_unavailable
    elif grep -Fq VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED "$positive_logs"; then
        phase=poweroff_requested
    elif grep -Fq "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class" "$positive_logs"; then
        phase=pci_device_found
    elif grep -Fq VFIO_TEST_CARD_GUEST_INIT_STARTED "$positive_logs"; then
        phase=init_started
    elif grep -Fq 'Linux version ' "$positive_logs"; then
        phase=kernel_boot
    else
        phase=early_console
    fi
    printf 'VFIO_TEST_CARD_SHUTDOWN cycle=%s outcome=%s last_phase=%s elapsed_seconds=%s poll_limit=%s\n' \
        "$cycle" "$1" "$phase" "$((${observed%%.*} - ${shutdown_started%%.*}))" "$2"
    if [ -n "$outer_gpu_boot_case" ]; then
        observe_pci_init
        printf 'VFIO_PCI_BOOT_OBSERVED variant=%s init_observed_seconds=%s elapsed_seconds=%s phase=%s outcome=%s\n' \
            "$outer_gpu_boot_case" "$init_seconds" "$((${observed%%.*} - ${shutdown_started%%.*}))" "$phase" "$1"
    fi
}

wait_for_shutdown() {
    elapsed=0
    scenario=${2:-pci}
    read -r shutdown_started _ < /proc/uptime
    while state=$(LC_ALL=C virsh domstate "$guest_domain" --reason 2>/dev/null); do
        if [ -n "$outer_gpu_boot_case" ]; then
            observe_pci_init
        fi
        if [ "$scenario" = cuda ]; then
            case "$state" in
                'shut off'|'shut off ('*)
                    printf 'VFIO_NESTED_CUDA_STATE=%s\n' "$state"
                    test "$state" = 'shut off (shutdown)'
                    return $?
                    ;;
            esac
        fi
        if [ "$elapsed" -ge "$1" ]; then
            echo "Guest did not power off" >&2
            if [ "$scenario" = cuda ]; then
                echo 'VFIO_NESTED_CUDA_STATE=timed out'
            else
                report_pci_shutdown timed_out "$1"
                virsh domstats --state --vcpu "$guest_domain" >&2 || true
                tail -c 32768 "$positive_logs" >&2 || true
            fi
            virsh destroy "$guest_domain" || true
            return 1
        fi
        elapsed=$((elapsed + 1))
        sleep 1
    done
    if [ "$scenario" = cuda ]; then
        echo 'VFIO_NESTED_CUDA_STATE=unavailable'
        virsh destroy "$guest_domain" || true
        return 1
    fi
    report_pci_shutdown domain_inactive "$1"
}

export LIBVIRT_DEFAULT_URI=qemu:///system
if [ -n "$outer_gpu_boot_case" ]; then
    cycle=1
    init_seconds=not_observed
    write_domain "" pci
    pci_status=0
    if virsh create "$scratch/domain.xml" --paused && resume_verified_domain && wait_for_shutdown 90; then
        tail -c 32768 "$positive_logs"
        if [ "$init_seconds" = not_observed ] ||
            ! grep -Fq VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED "$positive_logs" ||
            grep -Fq VFIO_TEST_CARD_GUEST_FOUND "$positive_logs"; then
            pci_status=1
        fi
    else
        virsh destroy "$guest_domain" || true
        pci_status=1
    fi
    printf 'VFIO_PCI_BOOT_RESULT variant=%s status=%s\n' "$outer_gpu_boot_case" "$pci_status"
    exit "$pci_status"
fi

node=$(node_name "$isolated")
virsh nodedev-dumpxml "$node" > "$scratch/node.xml"
grep -F "<vendor id='0x$vendor'" "$scratch/node.xml"
grep -F "<product id='0x$device'" "$scratch/node.xml"
grep -F '<iommuGroup number=' "$scratch/node.xml"
original_driver=$(readlink "$isolated/driver" || true)
write_domain "$isolated" pci

for cycle in 1 2; do
    rm -f "$positive_logs"
    virsh nodedev-detach "$node"
    test "$(basename "$(readlink "$isolated/driver")")" = vfio-pci
    pci_status=0
    if ! virsh create "$scratch/domain.xml" --paused ||
        ! resume_verified_domain || ! wait_for_shutdown 90; then
        virsh destroy "$guest_domain" || true
        pci_status=1
    elif ! grep -F "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class" "$positive_logs" ||
        ! grep -E '^VFIO_TEST_CARD_GUEST_IRQ irq=[1-9][0-9]*' "$positive_logs" ||
        { [ "$model" = gb202 ] && ! grep -F 'VFIO_TEST_CARD_GUEST_GB202_BARS' "$positive_logs"; }; then
        tail -c 32768 "$positive_logs"
        pci_status=1
    fi
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    test "$pci_status" -eq 0
    printf 'VFIO_TEST_CARD_RELEASED cycle=%s\n' "$cycle"
done

node=$(node_name "$shared")
original_driver=$(readlink "$shared/driver" || true)
write_domain "$shared" pci
virsh nodedev-detach "$node"
test "$(basename "$(readlink "$shared/driver")")" = vfio-pci
if virsh create "$scratch/domain.xml" > "$scratch/rejection.log" 2>&1; then
    echo "Expected VFIO to reject the shared IOMMU group"
    exit 1
fi
cat "$scratch/rejection.log"
grep -Eiq 'group .*(is not viable|not viable)' "$scratch/rejection.log"
virsh nodedev-reattach "$node"
test "$(readlink "$shared/driver" || true)" = "$original_driver"
test "$(basename "$(readlink "$peer/driver")")" = e1000
echo "VFIO_TEST_CARD_SHARED_GROUP_REJECTED"

if [ "$model" != pci ]; then
    apt-get -qq install -y --no-install-recommends qemu-utils
    mkdir "$scratch/cidata"
    mount -o ro /dev/disk/by-label/cidata "$scratch/cidata"
    install -m 0644 "$scratch/cidata/inner-seed.iso" "$scratch/cuda-seed.iso"
    umount "$scratch/cidata"
    # Copy the verified image exposed read-only by the outer VM, then boot
    # an overlay. The usual libvirt VFIO path assigns the same isolated card.
    cp --sparse=always /dev/disk/by-id/virtio-inner-cuda-base "$scratch/cuda-base.qcow2"
    chmod 0644 "$scratch/cuda-base.qcow2"
    qemu-img create -q -f qcow2 -F qcow2 -b "$scratch/cuda-base.qcow2" "$scratch/cuda.qcow2" 8G
    write_domain "$isolated" cuda
    node=$(node_name "$isolated")
    original_driver=$(readlink "$isolated/driver" || true)
    virsh nodedev-detach "$node"
    test "$(basename "$(readlink "$isolated/driver")")" = vfio-pci
    # A transient domain disappears on exit. Keep the definition to collect
    # the shutdown reason after the inner QEMU exits.
    virsh define "$scratch/domain.xml"
    cuda_status=0
    if virsh start "$guest_domain" --paused && resume_verified_domain; then
        echo 'VFIO_NESTED_CUDA_STARTED'
        wait_for_shutdown "$nested_cuda_timeout" cuda || cuda_status=$?
    else
        echo 'VFIO_NESTED_CUDA_STATE=start failed'
        virsh destroy "$guest_domain" || true
        cuda_status=1
    fi
    virsh undefine "$guest_domain"
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    test "$cuda_status" -eq 0
    echo 'VFIO_NESTED_CUDA_RELEASED'
fi
