#!/usr/bin/env python3
"""Boot a disposable VM and check nested VFIO or the stock NVIDIA driver."""

import argparse
import contextlib
import json
import pathlib
import re
import shlex
import subprocess
import tempfile
import time


ROOT = pathlib.Path(__file__).resolve().parent.parent
UBUNTU_ARCHIVE = "https://azure.archive.ubuntu.com/ubuntu"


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


def start_card(stack, work, gpu_binary, socket, identity, model):
    arguments = [socket, *identity] if model == "pci" else [f"--{model}", socket]
    process = subprocess.Popen([gpu_binary, *arguments], cwd=work)
    stack.callback(stop, process)
    deadline = time.monotonic() + 5
    while not (work / socket).is_socket():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"card process did not open {socket}")
        time.sleep(0.05)


def prepare_disks(work, image, script, arguments):
    subprocess.run(
        ["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2",
         "-b", image, "guest.qcow2", "8G"],
        cwd=work,
        check=True,
    )
    guest_script = (ROOT / "tests" / script).read_text()
    script_path = f"/root/{script}"
    command = shlex.join(["sh", script_path, *arguments])
    mirror = [{"arches": ["default"], "uri": UBUNTU_ARCHIVE}]
    config = {
        "apt": {"primary": mirror, "security": mirror},
        "write_files": [
            {"path": script_path, "content": guest_script},
        ],
        "runcmd": [
            f"{command}; rc=$?; "
            'echo "GPU_VFIO_TEST_RESULT=$rc" > /dev/ttyS0; poweroff',
        ],
        "output": {"all": "| tee -a /var/log/cloud-init-output.log /dev/ttyS0"},
    }
    (work / "user-data").write_text("#cloud-config\n" + json.dumps(config))
    (work / "meta-data").write_text(
        "instance-id: virtual-gpu-test\nlocal-hostname: virtual-gpu-test\n"
    )
    subprocess.run(
        ["xorriso", "-as", "mkisofs", "-quiet", "-V", "cidata", "-r", "-J",
         "-o", "seed.iso", "user-data", "meta-data"],
        cwd=work,
        check=True,
    )


def run(work, image, gpu_binary, identity, model, driver):
    if model == "ls10":
        prepare_disks(work, image, "nvidia-nvswitch-guest.sh", [])
    elif driver:
        prepare_disks(work, image, "nvidia-driver-guest.sh", [model])
    else:
        prepare_disks(work, image, "libvirt-guest.sh",
                      [*identity, "gb202" if model == "gb202" else "generic"])

    qemu = [
        "qemu-system-x86_64",
        "-machine", "q35,accel=kvm,kernel-irqchip=split,memory-backend=ram",
        "-object", "memory-backend-memfd,id=ram,size=2048M,share=on",
        "-cpu", "host", "-smp", "2", "-m", "2048",
        "-nodefaults", "-display", "none", "-serial", "stdio",
        "-drive", "if=virtio,format=qcow2,file=guest.qcow2",
        "-drive", "if=virtio,format=raw,readonly=on,file=seed.iso",
        "-smbios", "type=1,serial=ds=nocloud",
        "-nic", "user,model=virtio", "-boot", "c",
    ]
    if not driver:
        qemu += ["-device", "amd-iommu,intremap=on,dma-remap=on"]

    with contextlib.ExitStack() as stack:
        for i in ((1,) if driver else (1, 2)):
            socket = f"card{i}.sock"
            start_card(stack, work, gpu_binary, socket, identity, model)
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
        if not driver:
            qemu += ["-device", "e1000,bus=shared,addr=1.0"]
        console = work / "guest.log"
        # The 76 MB firmware download took over seven minutes on a hosted
        # runner. Allow time to download all 145 MB and initialize the driver.
        timeout_seconds = 20 * 60 if driver else 12 * 60
        try:
            with console.open("w") as output:
                subprocess.run(qemu, cwd=work, stdout=output, timeout=timeout_seconds, check=True)
        finally:
            transcript = console.read_text(errors="replace")
            print(transcript, end="", flush=True)
        if "GPU_VFIO_TEST_RESULT=0" not in transcript.splitlines():
            raise RuntimeError("guest VM did not report a passing result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=pathlib.Path, help="Ubuntu 26.04 minimal amd64 qcow2 image")
    parser.add_argument("--gpu-binary", type=pathlib.Path, required=True,
                        help="path to the virtual-gpu executable")
    parser.add_argument("--profile", choices=("driver", "vfio-passthrough"), default="driver")
    parser.add_argument("--model", choices=("gb202", "gh100", "ls10", "pci"), default="gb202")
    parser.add_argument("--vendor", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--device", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--class-code", type=lambda x: pci_hex(x, 6))
    args = parser.parse_args()
    driver = args.profile == "driver"
    if driver and args.model == "pci":
        parser.error("the driver profile requires an NVIDIA GPU model")
    if not driver and args.model in ("gh100", "ls10"):
        parser.error(f"the {args.model} model supports the driver profile")
    if args.model != "pci" and any((args.vendor, args.device, args.class_code)):
        parser.error(f"the {args.model} model supplies its own PCI identity")
    identity = (["10de", "2b85", "030000"] if args.model == "gb202" else
                [args.vendor or "10de", args.device or "1ff2", args.class_code or "030200"])
    image = args.image.resolve(strict=True)
    gpu_binary = args.gpu_binary.resolve(strict=True)
    scratch = ROOT / ".work"
    with tempfile.TemporaryDirectory(prefix="vm-", dir=scratch) as tmp:
        run(pathlib.Path(tmp), image, gpu_binary, identity, args.model, driver)


if __name__ == "__main__":
    main()
