#!/usr/bin/env python3
"""Boot a disposable supplier VM and check Linux VFIO through libvirt."""

import argparse
import contextlib
import json
import pathlib
import re
import subprocess
import tempfile
import time


ROOT = pathlib.Path(__file__).resolve().parent.parent


def pci_hex(value, digits):
    if not re.fullmatch(f"[0-9a-fA-F]{{{digits}}}", value):
        raise argparse.ArgumentTypeError(f"expected {digits} hex digits")
    return value.lower()


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_card(stack, work, socket, identity):
    process = subprocess.Popen(
        [ROOT / "build/vfio-test-card", socket, *identity], cwd=work
    )
    stack.callback(stop, process)
    deadline = time.monotonic() + 5
    while not (work / socket).is_socket():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"card process did not open {socket}")
        time.sleep(0.05)


def prepare_disks(work, image, identity):
    subprocess.run(
        ["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2",
         "-b", image, "supplier.qcow2", "8G"],
        cwd=work,
        check=True,
    )
    guest_script = (ROOT / "tests/libvirt-guest.sh").read_text()
    config = {
        "write_files": [
            {"path": "/root/libvirt-guest.sh", "content": guest_script},
        ],
        "runcmd": [
            f"sh /root/libvirt-guest.sh {' '.join(identity)}; rc=$?; "
            'echo "VFIO_TEST_CARD_RESULT=$rc" > /dev/ttyS0; poweroff',
        ],
        "output": {"all": "| tee -a /var/log/cloud-init-output.log /dev/ttyS0"},
    }
    (work / "user-data").write_text("#cloud-config\n" + json.dumps(config))
    (work / "meta-data").write_text("instance-id: vfio-test-card\nlocal-hostname: supplier\n")
    subprocess.run(
        ["xorriso", "-as", "mkisofs", "-quiet", "-V", "cidata", "-r", "-J",
         "-o", "seed.iso", "user-data", "meta-data"],
        cwd=work,
        check=True,
    )


def run(work, image, identity):
    prepare_disks(work, image, identity)
    qemu = [
        "qemu-system-x86_64",
        "-machine", "q35,accel=kvm,kernel-irqchip=split,memory-backend=ram",
        "-object", "memory-backend-memfd,id=ram,size=2048M,share=on",
        "-cpu", "host", "-smp", "2", "-m", "2048",
        "-nodefaults", "-display", "none", "-serial", "stdio",
        "-device", "amd-iommu,intremap=on,dma-remap=on",
        "-drive", "if=virtio,format=qcow2,file=supplier.qcow2",
        "-drive", "if=virtio,format=raw,readonly=on,file=seed.iso",
        "-smbios", "type=1,serial=ds=nocloud",
        "-nic", "user,model=virtio", "-boot", "c",
    ]
    with contextlib.ExitStack() as stack:
        for i in (1, 2):
            socket = f"card{i}.sock"
            start_card(stack, work, socket, identity)
            bus = f"root{i}"
            qemu += ["-device", f"pcie-root-port,id={bus},chassis={i},slot={i}"]
            if i == 2:
                # Conventional PCI aliases the card and NIC into the same group.
                qemu += ["-device", f"pcie-pci-bridge,bus={bus},id=shared"]
                bus = "shared"
            qemu += ["-device", json.dumps({
                "driver": "vfio-user-pci", "bus": bus, "addr": "0.0",
                "socket": {"type": "unix", "path": socket},
            })]
        qemu += ["-device", "e1000,bus=shared,addr=1.0"]
        console = work / "supplier.log"
        try:
            with console.open("w") as output:
                subprocess.run(qemu, cwd=work, stdout=output, timeout=720, check=True)
        finally:
            transcript = console.read_text(errors="replace")
            print(transcript, end="", flush=True)
        if "VFIO_TEST_CARD_RESULT=0" not in transcript.splitlines():
            raise RuntimeError("supplier VM did not report a passing result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=pathlib.Path, help="Ubuntu 24.04 minimal amd64 qcow2 image")
    parser.add_argument("--vendor", default="10de", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--device", default="1ff2", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--class-code", default="030200", type=lambda x: pci_hex(x, 6))
    args = parser.parse_args()
    image = args.image.resolve(strict=True)
    scratch = ROOT / ".work"
    with tempfile.TemporaryDirectory(prefix="libvirt-", dir=scratch) as tmp:
        run(pathlib.Path(tmp), image, [args.vendor, args.device, args.class_code])


if __name__ == "__main__":
    main()
