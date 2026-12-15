#!/bin/sh
set -eu

vendor=$1
device=$2
class=$3
model=$4
scratch=/var/lib/libvirt/images/virtual-gpu
positive_logs=$scratch/guest.log
guest_domain=virtual-gpu-inner
devices=/sys/bus/pci/devices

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
if [ -z "$isolated" ] || [ -z "$shared" ]; then
    echo "Expected an isolated card and a card in a group with a network device"
    exit 1
fi

mkdir -p "$scratch/initramfs/bin" "$scratch/initramfs/proc" "$scratch/initramfs/sys"
install /bin/busybox "$scratch/initramfs/bin/busybox"
install -m 0644 "/boot/vmlinuz-$(uname -r)" "$scratch/vmlinuz"
cat > "$scratch/initramfs/init" <<EOF
#!/bin/busybox sh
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
/bin/busybox poweroff -f
EOF
chmod +x "$scratch/initramfs/init"
(cd "$scratch/initramfs" && find . | cpio -o -H newc --quiet) > "$scratch/initrd"

write_domain() {
    address=$(basename "$1")
    scenario=$2
    domain=${address%%:*}
    bus_and_slot=${address#*:}
    bus=${bus_and_slot%%:*}
    slot_and_function=${bus_and_slot#*:}
    slot=${slot_and_function%.*}
    function=${slot_and_function#*.}
    if [ "$scenario" = cuda ]; then
        memory=1024
        # Ubuntu 7.0 enables KHO by default, reserving boot memory as CMA.
        # With this 1-GiB NVIDIA guest, unmovable high-order allocations can
        # fail despite free CMA blocks (#274). Use the pinned kernel with KHO off.
        root_arg=
        for arg in $(cat /proc/cmdline); do
            case "$arg" in root=*) root_arg=$arg ;; esac
        done
        test -n "$root_arg"
        install -m 0644 /boot/microcode.cpio "$scratch/cuda-microcode.cpio"
        boot="
    <kernel>$scratch/vmlinuz</kernel>
    <initrd>$scratch/cuda-microcode.cpio</initrd>
    <cmdline>$root_arg ro console=tty1 console=ttyS0 panic=-1 kho=off</cmdline>"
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
    else
        memory=384
        boot="
    <kernel>$scratch/vmlinuz</kernel>
    <initrd>$scratch/initrd</initrd>
    <cmdline>console=ttyS0 quiet panic=1</cmdline>"
        storage=
    fi
    cat > "$scratch/domain.xml" <<EOF
<domain type='qemu'>
  <name>$guest_domain</name>
  <memory unit='MiB'>$memory</memory>
  <vcpu>1</vcpu>
  <os>
    <type arch='x86_64' machine='q35'>hvm</type>
    $boot
  </os>
  <!-- The test kernel needs ACPI to power the guest off. -->
  <features><acpi/></features>
  <on_poweroff>destroy</on_poweroff>
  <on_crash>destroy</on_crash>
  <devices>$storage
    <serial type='file'>
      <source path='$positive_logs'/>
      <target port='0'/>
    </serial>
    <video><model type='none'/></video>
    <hostdev mode='subsystem' type='pci' managed='no'>
      <source>
        <address domain='0x$domain' bus='0x$bus' slot='0x$slot' function='0x$function'/>
      </source>
    </hostdev>
  </devices>
</domain>
EOF
}

node_name() {
    printf 'pci_%s\n' "$(basename "$1" | tr ':.' '__')"
}

wait_for_shutdown() {
    elapsed=0
    scenario=${2:-pci}
    while state=$(LC_ALL=C virsh domstate "$guest_domain" --reason 2>/dev/null); do
        if [ "$scenario" = cuda ]; then
            case "$state" in
                'shut off'|'shut off ('*)
                    printf 'VFIO_NESTED_CUDA_STATE=%s\n' "$state"
                    return 0
                    ;;
            esac
        fi
        if [ "$elapsed" -ge "$1" ]; then
            echo "Guest did not power off" >&2
            if [ "$scenario" = cuda ]; then
                echo 'VFIO_NESTED_CUDA_STATE=timed out'
            else
                cat "$positive_logs" >&2 || true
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
}

export LIBVIRT_DEFAULT_URI=qemu:///system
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
    virsh create "$scratch/domain.xml"
    wait_for_shutdown 90
    if ! grep -F "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class" "$positive_logs" ||
        ! grep -E '^VFIO_TEST_CARD_GUEST_IRQ irq=[1-9][0-9]*' "$positive_logs" ||
        { [ "$model" = gb202 ] && ! grep -F 'VFIO_TEST_CARD_GUEST_GB202_BARS' "$positive_logs"; }; then
        cat "$positive_logs"
        exit 1
    fi
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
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
    positive_logs=$scratch/cuda.log
    write_domain "$isolated" cuda
    node=$(node_name "$isolated")
    original_driver=$(readlink "$isolated/driver" || true)
    virsh nodedev-detach "$node"
    test "$(basename "$(readlink "$isolated/driver")")" = vfio-pci
    # A transient domain disappears on exit. Keep this definition until the
    # shutdown reason and final serial output have been collected.
    virsh define "$scratch/domain.xml"
    cuda_status=0
    if virsh start "$guest_domain"; then
        echo 'VFIO_NESTED_CUDA_STARTED'
        wait_for_shutdown 900 cuda || cuda_status=$?
    else
        echo 'VFIO_NESTED_CUDA_STATE=start failed'
        cuda_status=1
    fi
    if [ -f "$positive_logs" ]; then
        tr -d '\r' < "$positive_logs" > "$scratch/cuda-result.log"
        cat "$scratch/cuda-result.log"
    fi
    virsh undefine "$guest_domain"
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    test "$cuda_status" -eq 0
    # The stock-driver script checks vector addition and both copies before
    # returning 0. Cloud-init can also prefix its output with timestamps.
    grep -Fxq 'GPU_NESTED_CUDA_RESULT=0' "$scratch/cuda-result.log"
    echo 'VFIO_NESTED_CUDA_RELEASED'
fi
