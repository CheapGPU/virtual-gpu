#!/bin/sh
set -eu

vendor=$1
device=$2
class=$3
profile=$4
scratch=/var/lib/libvirt/images/vfio-test-card
positive_logs=$scratch/guest.log
guest_domain=vfio-test-card-guest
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
        if [ "$profile" = gb202 ] && check_bar 0 16777216 "\$memory" &&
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
    domain=${address%%:*}
    bus_and_slot=${address#*:}
    bus=${bus_and_slot%%:*}
    slot_and_function=${bus_and_slot#*:}
    slot=${slot_and_function%.*}
    function=${slot_and_function#*.}
    cat > "$scratch/domain.xml" <<EOF
<domain type='qemu'>
  <name>$guest_domain</name>
  <memory unit='MiB'>384</memory>
  <vcpu>1</vcpu>
  <os>
    <type arch='x86_64' machine='q35'>hvm</type>
    <kernel>$scratch/vmlinuz</kernel>
    <initrd>$scratch/initrd</initrd>
    <cmdline>console=ttyS0 quiet panic=1</cmdline>
  </os>
  <!-- The test kernel needs ACPI to power the guest off. -->
  <features><acpi/></features>
  <on_poweroff>destroy</on_poweroff>
  <on_crash>destroy</on_crash>
  <devices>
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

export LIBVIRT_DEFAULT_URI=qemu:///system
node=$(node_name "$isolated")
virsh nodedev-dumpxml "$node" > "$scratch/node.xml"
grep -F "<vendor id='0x$vendor'" "$scratch/node.xml"
grep -F "<product id='0x$device'" "$scratch/node.xml"
grep -F '<iommuGroup number=' "$scratch/node.xml"
original_driver=$(readlink "$isolated/driver" || true)
write_domain "$isolated"

for cycle in 1 2; do
    rm -f "$positive_logs"
    virsh nodedev-detach "$node"
    test "$(basename "$(readlink "$isolated/driver")")" = vfio-pci
    virsh create "$scratch/domain.xml"
    elapsed=0
    while virsh domstate "$guest_domain" >/dev/null 2>&1; do
        if [ "$elapsed" -ge 90 ]; then
            echo "Guest did not power off" >&2
            cat "$positive_logs" >&2 || true
            virsh destroy "$guest_domain" || true
            exit 1
        fi
        elapsed=$((elapsed + 1))
        sleep 1
    done
    if ! grep -F "VFIO_TEST_CARD_GUEST_FOUND $vendor:$device class=$class" "$positive_logs" ||
        ! grep -E '^VFIO_TEST_CARD_GUEST_IRQ irq=[1-9][0-9]*' "$positive_logs" ||
        { [ "$profile" = gb202 ] && ! grep -F 'VFIO_TEST_CARD_GUEST_GB202_BARS' "$positive_logs"; }; then
        cat "$positive_logs"
        exit 1
    fi
    virsh nodedev-reattach "$node"
    test "$(readlink "$isolated/driver" || true)" = "$original_driver"
    printf 'VFIO_TEST_CARD_RELEASED cycle=%s\n' "$cycle"
done

node=$(node_name "$shared")
original_driver=$(readlink "$shared/driver" || true)
write_domain "$shared"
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
