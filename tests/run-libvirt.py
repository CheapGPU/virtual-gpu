#!/usr/bin/env python3
"""Boot a disposable VM and check nested VFIO or the stock NVIDIA driver."""

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import time
from collections import Counter


ROOT = pathlib.Path(__file__).resolve().parent.parent
UBUNTU_ARCHIVE = "https://azure.archive.ubuntu.com/ubuntu"
NCCL_ARCHIVE = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64"
NCCL_PACKAGE = "libnccl2_2.32.7-1+cuda13.5_amd64.deb"
NCCL_SHA256 = "0324a2fc8ed1b29b3bbdcd3751011f3ef52d9066766823240f1e358a8b801531"
HGX_MODELS = {
    "hgx-h100": (12, "6144M"),
    "hgx-b200": (10, "8192M"),
    "hgx-b300": (10, "8192M"),
}
DRIVER_MODELS = ("gb202", "gb100", "gb102", "gh100", "ls10", *HGX_MODELS, "cx7-bridge")
NCCL_MODELS = ("hgx-b200", "hgx-b300")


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


def start_device(stack, work, gpu_binary, sockets, arguments, stderr=None, env=None):
    process = subprocess.Popen([gpu_binary, *arguments], cwd=work, stderr=stderr, env=env)
    stack.callback(stop, process)
    deadline = time.monotonic() + 5
    while not all((work / socket).is_socket() for socket in sockets):
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"device process did not open {', '.join(sockets)}")
        time.sleep(0.05)


def fetch_nccl_package(work):
    # Fetch the large package on the runner. The hosted guest's virtio
    # network transmit queue timed out while downloading it.
    package = work / "nccl.deb"
    print(f"Downloading {NCCL_PACKAGE}", flush=True)
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "-o", package, f"{NCCL_ARCHIVE}/{NCCL_PACKAGE}"],
        check=True,
    )
    with package.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != NCCL_SHA256:
            raise RuntimeError(f"Unexpected SHA-256 for {NCCL_PACKAGE}")
    return package.name


def prepare_seed(work, script, arguments, extra_files=(), seed_files=(), *,
                 name="seed.iso", result_marker="GPU_VFIO_TEST_RESULT"):
    script_path = f"/root/{script}"
    command = shlex.join(["sh", script_path, *arguments])
    mirror = [{"arches": ["default"], "uri": UBUNTU_ARCHIVE}]
    config = {
        "apt": {"primary": mirror, "security": mirror},
        "write_files": [
            {"path": f"/root/{file}", "content": (ROOT / "tests" / file).read_text()}
            for file in (script, *extra_files)
        ],
        "runcmd": [
            f'{command}; rc=$?; echo "{result_marker}=$rc" > /dev/ttyS0; poweroff',
        ],
        "output": {"all": "| tee -a /var/log/cloud-init-output.log /dev/ttyS0"},
    }
    (work / "user-data").write_text("#cloud-config\n" + json.dumps(config))
    (work / "meta-data").write_text(
        "instance-id: virtual-gpu-test\nlocal-hostname: virtual-gpu-test\n"
    )
    subprocess.run(
        ["xorriso", "-as", "mkisofs", "-quiet", "-V", "cidata", "-r", "-J",
         "-o", name, "user-data", "meta-data", *seed_files],
        cwd=work,
        check=True,
    )


def prepare_disks(work, image, script, arguments, extra_files=(), seed_files=()):
    subprocess.run(
        ["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2",
         "-b", image, "guest.qcow2", "8G"],
        cwd=work,
        check=True,
    )
    prepare_seed(work, script, arguments, extra_files, seed_files)


def run(work, image, gpu_binary, identity, model, driver, nccl_ranks):
    hgx = HGX_MODELS.get(model)
    peer_test = model in NCCL_MODELS
    nested_cuda = not driver and model == "gb202"
    # Hosted four- and eight-rank runs reached the 10-minute deadline during
    # communicator initialization. Allow ten more minutes for NCCL and leave
    # the existing time for VM setup and shutdown (#56).
    extended_nccl = peer_test and nccl_ranks > 2
    if hgx is not None:
        extra_files = ("nvidia-cuda-guest.py", "nvidia-nccl-guest.py") if peer_test else ()
        seed_files = (fetch_nccl_package(work),) if peer_test else ()
        nccl_seconds = 1200 if extended_nccl else 600
        prepare_disks(
            work, image, "nvidia-fabric-guest.sh",
            [model, str(nccl_ranks), str(nccl_seconds)], extra_files, seed_files,
        )
    elif model == "cx7-bridge":
        prepare_disks(work, image, "cx7-bridge-guest.sh", [])
    elif model == "ls10":
        prepare_disks(work, image, "nvidia-nvswitch-guest.sh", [])
    elif driver:
        extra_files = ("nvidia-cuda-guest.py",) if model in ("gb202", "gb100", "gb102", "gh100") else ()
        prepare_disks(work, image, "nvidia-driver-guest.sh", [model], extra_files)
    else:
        seed_files = ()
        if nested_cuda:
            prepare_seed(work, "nvidia-driver-guest.sh", [model], ("nvidia-cuda-guest.py",),
                         name="inner-seed.iso", result_marker="GPU_NESTED_CUDA_RESULT")
            seed_files = ("inner-seed.iso",)
        prepare_disks(work, image, "libvirt-guest.sh",
                      [*identity, "gb202" if nested_cuda else "generic"], seed_files=seed_files)

    # HGX boots eight separate GSP instances in the guest.
    memory = hgx[1] if hgx else "2048M"
    if nested_cuda:
        # Leave RAM for the supplier kernel and libvirt while VFIO pins the inner VM's RAM.
        memory = "3072M"
    cpus = "4" if hgx else "2"
    system_disk = ["-drive", "if=virtio,format=qcow2,file=guest.qcow2"]
    if nested_cuda:
        # SeaBIOS can pick the read-only inner image instead of the supplier disk.
        system_disk = [
            "-drive", "if=none,id=outer-system,format=qcow2,file=guest.qcow2",
            "-device", "virtio-blk-pci,drive=outer-system,bootindex=1",
        ]
    qemu = [
        "qemu-system-x86_64",
        "-machine", "q35,accel=kvm,kernel-irqchip=split,memory-backend=ram",
        "-object", f"memory-backend-memfd,id=ram,size={memory},share=on",
        "-cpu", "host", "-smp", cpus, "-m", memory,
        "-nodefaults", "-display", "none", "-serial", "stdio",
        *system_disk,
        "-drive", "if=virtio,format=raw,readonly=on,file=seed.iso",
        "-smbios", "type=1,serial=ds=nocloud",
        "-nic", "user,model=virtio", "-boot", "c",
    ]
    if nested_cuda:
        # AMD-IOMMU runs can fail during GB202 firmware DMA setup (#60).
        qemu += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
    elif not driver:
        qemu += ["-device", "amd-iommu,intremap=on,dma-remap=on"]
    if nested_cuda:
        qemu += [
            # Keep the assigned GB202 out of the supplier firmware's VGA role.
            "-device", "VGA",
            "-drive", f"if=none,id=inner-base,format=raw,readonly=on,file={image}",
            "-device", "virtio-blk-pci,drive=inner-base,serial=inner-cuda-base",
        ]

    with contextlib.ExitStack() as stack:
        count = hgx[0] if hgx else 1 if driver else 2
        sockets = [f"card{i}.sock" for i in range(1, count + 1)]
        if peer_test:
            device_console = work / "nvlink-copy.log"
            device_stderr = stack.enter_context(device_console.open("w"))
            env = dict(os.environ)
            # A caller's message filter must leave the acceptance trace visible.
            directives = env.get("RUST_LOG", "").partition("/")[0]
            env["RUST_LOG"] = (
                f"{directives},virtual_gpu::nvlink_copy=debug,"
                "virtual_gpu::nvlink_write=debug"
            )
            start_device(
                stack, work, gpu_binary, sockets, [f"--{model}", "."],
                stderr=device_stderr, env=env,
            )
        elif hgx:
            start_device(stack, work, gpu_binary, sockets, [f"--{model}", "."])
        for i, socket in enumerate(sockets, 1):
            if not hgx:
                args = [socket, *identity] if model == "pci" else [f"--{model}", socket]
                start_device(stack, work, gpu_binary, [socket], args)
            bus = f"root{i}"
            qemu += ["-device", f"pcie-root-port,id={bus},chassis={i},slot={i}"]
            if i == 2 and not driver and not hgx:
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
        timeout_seconds = 20 * 60 if driver or nested_cuda else 12 * 60
        if extended_nccl:
            timeout_seconds += 10 * 60
        try:
            with subprocess.Popen(["tee", console], stdin=subprocess.PIPE) as serial:
                try:
                    subprocess.run(
                        qemu, cwd=work, stdout=serial.stdin, timeout=timeout_seconds, check=True,
                    )
                finally:
                    serial.stdin.close()
                if serial.wait():
                    raise subprocess.CalledProcessError(serial.returncode, serial.args)
        finally:
            if peer_test:
                device_transcript = device_console.read_text(errors="replace")
                print(device_transcript, end="", flush=True)
        transcript = console.read_text(errors="replace")
        if "GPU_VFIO_TEST_RESULT=0" not in transcript.splitlines():
            raise RuntimeError("guest VM did not report a passing result")
        if peer_test:
            guest_copies = re.findall(
                r"\bCUDA_PEER_COPY_VERIFIED_BYTES=(\d+)$", transcript, re.MULTILINE,
            )
            device_copies = re.findall(
                r"\bNVLINK_COPY_BYTES=(\d+)$", device_transcript, re.MULTILINE,
            )
            if not guest_copies or guest_copies != device_copies:
                raise RuntimeError(
                    f"CUDA verified copies {guest_copies}, but the NVLink copy engine ran {device_copies}"
                )
            ranks = re.findall(
                r"\bNCCL_ALLREDUCE_RANK_(\d+)_ELEMENTS=(\d+)$", transcript, re.MULTILINE,
            )
            if ranks != [(str(rank), "128") for rank in range(nccl_ranks)]:
                raise RuntimeError(
                    f"Expected {nccl_ranks} NCCL ranks to verify 128 results, got {ranks}"
                )
            peer_bytes = Counter()
            for gpu, count in re.findall(
                r"\bNVLINK_WRITE_GPU=(\d+) NVLINK_WRITE_BYTES=(\d+)$",
                device_transcript, re.MULTILINE,
            ):
                peer_bytes[int(gpu)] += int(count)
            if set(peer_bytes) != set(range(nccl_ranks)) or not all(peer_bytes.values()):
                raise RuntimeError(f"Expected NVLink writes from every NCCL GPU, got {dict(peer_bytes)}")
            total_bytes = sum(peer_bytes.values())
            if total_bytes < nccl_ranks * 128 * 4:
                raise RuntimeError(f"NCCL AllReduce recorded only {total_bytes} NVLink write bytes")
            board = model.replace("-", " ").upper()
            print(f"{board} {nccl_ranks}-rank NCCL AllReduce recorded {total_bytes} NVLink write bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=pathlib.Path, help="Ubuntu 26.04 minimal amd64 qcow2 image")
    parser.add_argument("--gpu-binary", type=pathlib.Path, required=True,
                        help="path to the virtual-gpu executable")
    parser.add_argument("--profile", choices=("driver", "vfio-passthrough"), default="driver")
    parser.add_argument("--model", choices=(*DRIVER_MODELS, "pci"), default="gb202")
    parser.add_argument(
        "--nccl-ranks", type=int, choices=(2, 4, 8),
        help="NCCL ranks for an HGX B200 or B300 guest (default: 2)",
    )
    parser.add_argument("--vendor", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--device", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--class-code", type=lambda x: pci_hex(x, 6))
    args = parser.parse_args()
    driver = args.profile == "driver"
    if driver and args.model == "pci":
        parser.error("the driver profile requires a stock-driver device model")
    if not driver and args.model not in ("gb202", "pci"):
        parser.error(f"the {args.model} model supports the driver profile")
    if args.nccl_ranks is not None and args.model not in NCCL_MODELS:
        parser.error("--nccl-ranks requires hgx-b200 or hgx-b300")
    if args.model != "pci" and any((args.vendor, args.device, args.class_code)):
        parser.error(f"the {args.model} model supplies its own PCI identity")
    identity = (["10de", "2b85", "030000"] if args.model == "gb202" else
                [args.vendor or "10de", args.device or "1ff2", args.class_code or "030200"])
    image = args.image.resolve(strict=True)
    gpu_binary = args.gpu_binary.resolve(strict=True)
    scratch = ROOT / ".work"
    with tempfile.TemporaryDirectory(prefix="vm-", dir=scratch) as tmp:
        run(pathlib.Path(tmp), image, gpu_binary, identity, args.model, driver, args.nccl_ranks or 2)


if __name__ == "__main__":
    main()
