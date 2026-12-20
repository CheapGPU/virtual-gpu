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
cuda_console=/var/log/libvirt/qemu/$guest_domain-serial0.log
devices=/sys/bus/pci/devices
inner_vcpus=$VIRTUAL_GPU_INNER_VCPUS
cpu_mode=$VIRTUAL_GPU_LIBVIRT_CPU_MODE
profile=/root/vm_cpu_profiles.py
topology_probe=${VIRTUAL_GPU_OUTER_TOPOLOGY_PROBE:-}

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
    if [ -n "$topology_probe" ]; then
        echo 'The outer topology probe unexpectedly discovered a GB102 device.' >&2
        exit 1
    fi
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
if [ -z "$topology_probe" ] && { [ -z "$isolated" ] || [ -z "$shared" ]; }; then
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
if [ -n "$topology_probe" ]; then
    # Rebuild the same archive bytes in each fresh supplier VM.
    (
        cd "$scratch/initramfs"
        find . -exec touch -h -d @0 {} +
        find . | LC_ALL=C sort | cpio -o -H newc --reproducible --quiet
    ) > "$scratch/initrd"
    if [ "$topology_probe" = A ]; then
        test -r /sys/firmware/acpi/tables/DMAR
    else
        test ! -e /sys/firmware/acpi/tables/DMAR
    fi
    printf 'OUTER_TOPOLOGY_INPUTS kernel=%s initramfs=%s\n' \
        "$(sha256sum "$scratch/vmlinuz" | cut -d ' ' -f 1)" \
        "$(sha256sum "$scratch/initrd" | cut -d ' ' -f 1)"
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
        serial="<serial type='dev'>
      <source path='/dev/ttyS1'/><target port='0'/>
      <log file='$cuda_console'/>
    </serial>"
    else
        memory=384
        # Each emulated UART write can exit nested KVM. Keep early boot
        # notices (including "Linux version") and warnings, omit info chatter.
        boot="
    <kernel>$scratch/vmlinuz</kernel>
    <initrd>$scratch/initrd</initrd>
    <cmdline>console=ttyS0 earlycon=uart8250,io,0x3f8 loglevel=6 panic=1</cmdline>"
        storage=
        serial="<serial type='file'><source path='$positive_logs'/><target port='0'/></serial>"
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
    <video><model type='none'/></video>$hostdev
  </devices>
</domain>
EOF
}

node_name() {
    printf 'pci_%s\n' "$(basename "$1" | tr ':.' '__')"
}

resume_domain() {
    if [ -n "$topology_probe" ]; then
        read -r resume_uptime _ < /proc/uptime
    fi
    virsh resume "$guest_domain"
}

run_domain() {
    # Keep the definition until we can verify the exit reason. A failed
    # domstate query on a transient domain could also mean a libvirt error.
    virsh define "$scratch/domain.xml" || return 1
    status=0
    if virsh start "$guest_domain" --paused &&
        python3 "$profile" domain "$guest_domain" "$inner_vcpus" &&
        resume_domain; then
        if [ "$scenario" = cuda ]; then
            echo 'VFIO_NESTED_CUDA_STARTED'
        fi
        if [ -n "$topology_probe" ]; then
            set -- "$@" --observe-init-since "$resume_uptime"
        fi
        python3 /root/wait_for_domain.py "$guest_domain" "$@" || status=$?
    else
        if [ "$scenario" = cuda ]; then
            echo 'VFIO_NESTED_CUDA_STATE=start failed'
        fi
        status=1
    fi
    if [ "$status" -ne 0 ]; then
        virsh domstats --state --vcpu "$guest_domain" >&2 || true
        virsh destroy "$guest_domain" || true
    fi
    virsh undefine "$guest_domain" || return 1
    return "$status"
}

export LIBVIRT_DEFAULT_URI=qemu:///system
if [ -n "$topology_probe" ]; then
    write_domain "" pci
    pci_status=0
    run_domain "$positive_logs" --pci-cycle 1 || pci_status=$?
    tail -c 32768 "$positive_logs" || true
    if [ "$pci_status" -eq 0 ]; then
        grep -Fq 'VFIO_TEST_CARD_GUEST_INIT_STARTED' "$positive_logs" &&
            grep -Fq 'VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED' "$positive_logs" &&
            ! grep -Fq 'VFIO_TEST_CARD_GUEST_FOUND' "$positive_logs" || pci_status=1
    fi
    printf 'OUTER_TOPOLOGY_RESULT case=%s status=%s\n' "$topology_probe" "$pci_status"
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
    if ! run_domain "$positive_logs" --pci-cycle "$cycle" ||
        ! grep -F "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class" "$positive_logs" ||
        ! grep -E '^VFIO_TEST_CARD_GUEST_IRQ irq=[1-9][0-9]*' "$positive_logs" ||
        { [ "$model" = gb202 ] && ! grep -F 'VFIO_TEST_CARD_GUEST_GB202_BARS' "$positive_logs"; }; then
        tail -c 32768 "$positive_logs" >&2 || true
        pci_status=1
    fi
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    printf 'VFIO_TEST_CARD_RELEASED cycle=%s\n' "$cycle"
    test "$pci_status" -eq 0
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
    cuda_status=0
    run_domain "$cuda_console" --cuda-timeout "$nested_cuda_timeout" || cuda_status=$?
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    echo 'VFIO_NESTED_CUDA_RELEASED'
    test "$cuda_status" -eq 0
fi
