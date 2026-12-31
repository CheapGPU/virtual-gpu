#!/usr/bin/env python3
"""Boot a disposable VM and check nested VFIO or the stock NVIDIA driver."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import prod
from types import SimpleNamespace

from acceptance_matrix import (
    DRIVER_BRANCHES,
    DRIVER_MODELS,
    FABRIC_MODELS,
    MIG_MODELS,
    NCCL_RANKS,
    NESTED_CUDA_PCI_IDS,
    STANDALONE_GPU_MODELS,
    UPSTREAM_CUDA_SAMPLES,
    UPSTREAM_CUDA_TEST_MODELS,
    UPSTREAM_NCCL_TESTS,
    driver_branches,
    required_compatibility_cases,
    validate_mig_compatibility,
)
from acceptance_matrix import (
    scenario as acceptance_scenario,
)
from cuda_compatibility_cases import (
    CASE_SECONDS,
    CLUSTER_CASE,
    STANDALONE,
    case_disposition,
    case_ids,
)
from cuda_local_cases import CUDA_MODELS, FABRIC_CUDA_MODELS, LAUNCH_CASES, LOCAL_COPY_LENGTHS
from cuda_peer_cases import PEER_COPY_LENGTHS, gpu_pci_address, peer_pairs
from wait_for_domain import FirstPciTimeout

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The guest image's 7.0.0-44 NVIDIA modules require matching userspace.
# Live indexes dropped both pinned Server Open versions during #808.
UBUNTU_ARCHIVE = "https://snapshot.ubuntu.com/ubuntu/20261220T000000Z"
VM_TOOLS_URL = "https://raw.githubusercontent.com/CheapGPU/github-actions"
VM_TOOLS = json.loads(pathlib.Path(__file__).with_name("vm-tools.json").read_text())
# Both PCI cycles share the existing standalone PCI scenario budget. Counting
# 90 polls cut off the first kernel boot after 109–254 seconds in #380.
PCI_TIMEOUT_MINUTES = 12
# The outer VM also reserves this setup time before starting nested CUDA.
OUTER_SETUP_SECONDS = 300
FABRIC_COMPATIBILITY_SHARD_SIZE = 2
FABRIC_COMPATIBILITY_SHARDS = 4
GUEST_HOSTNAME = "virtual-gpu-test"
# The serial login prompt can share a line with cloud-init output. The outer
# guest's cloud-init can also prefix the inner guest's cloud-init output.
GUEST_LOG_PREFIX = re.compile(
    rf"^(?:{re.escape(GUEST_HOSTNAME)} login:[ \t]*)?"
    r"(?:\[\s*\d+\.\d+\]\s+cloud-init\[\d+\]:\s*)+"
)
PCI_WAIT_FAILURE = re.compile(
    r"VFIO_TEST_CARD_WAIT cycle=([12]) outcome=(timed_out|failed) "
    r"last_phase=(console_unavailable|early_console|kernel_boot|init_started|pci_device_found|poweroff_requested) "
    r"elapsed_seconds=(\d{1,6}\.\d{2}) shutdown_seconds=(unobserved|\d{1,6}\.\d{2})"
)
CUDA_VECTOR_ADD_READY = re.compile(r"\bCUDA_[A-Za-z0-9_]+_VECTOR_ADD_READY$", re.MULTILINE)
GB202_GUEST_UPTIME = re.compile(
    r"GB202_GUEST_UPTIME (packages-start|driver-start|cuda-start|cuda-end) (\d{1,9}\.\d{2})"
)
NESTED_CUDA_STAGES = {
    "packages-start": "Nested CUDA guest booted and began NVIDIA package installation",
    "driver-start": "Nested NVIDIA packages installed",
    "cuda-start": "Nested NVIDIA driver inventory verified",
    "cuda-end": "Nested CUDA checks completed",
}


def pci_hex(value, digits):
    if not re.fullmatch(f"[0-9a-fA-F]{{{digits}}}", value):
        raise argparse.ArgumentTypeError(f"expected {digits} hex digits")
    return value.lower()


def start_device(
    stack, runtime, work, gpu_binary, sockets, arguments, stderr=None, env=None, *, stdout=None
):
    process = stack.enter_context(
        runtime.managed_process(
            [gpu_binary, *arguments],
            role="virtual_gpu",
            stage="device",
            grace=5,
            cwd=work,
            stdout=stdout,
            stderr=stderr,
            env=env,
        )
    )
    deadline = time.monotonic() + 5
    while not all((work / socket).is_socket() for socket in sockets):
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"device process did not open {', '.join(sockets)}")
        time.sleep(0.05)


def prepare_seed(
    work,
    runtime,
    script,
    arguments,
    extra_files=(),
    seed_files=(),
    *,
    name="seed.iso",
    result_marker="GPU_VFIO_TEST_RESULT",
    driver_branch="620",
    guest_env=(),
):
    script_path = f"/root/{script}"
    command = shlex.join(
        [
            "env",
            f"NVIDIA_DRIVER_BRANCH={driver_branch}",
            *guest_env,
            "sh",
            script_path,
            *arguments,
        ]
    )
    mirror = [{"arches": ["default"], "uri": UBUNTU_ARCHIVE}]
    config = {
        "apt": {
            "primary": mirror,
            "security": mirror,
            # Avoid the IPv6 Ubuntu mirror timeouts observed on CI runners.
            "conf": 'Acquire::ForceIPv4 "true";\n',
        },
        "write_files": [
            {
                "path": f"/root/{pathlib.Path(file).name}",
                "content": (ROOT / "tests" / file).read_text(),
            }
            for file in (script, *extra_files)
        ],
    }
    inner = result_marker == "GPU_NESTED_CUDA_RESULT"
    config.update(
        runtime.serial_test(
            command,
            result=result_marker,
            started=None if inner else "VM_TEST_STARTED",
            poweroff="VFIO_NESTED_CUDA_POWEROFF_REQUESTED" if inner else "VM_POWEROFF_REQUESTED",
        )
    )
    runtime.seed_iso(
        work,
        work / name,
        "virtual-gpu-test",
        hostname=GUEST_HOSTNAME,
        config=config,
        payload=seed_files,
    )


def prepare_disks(
    work,
    runtime,
    image,
    script,
    arguments,
    extra_files=(),
    seed_files=(),
    *,
    driver_branch="620",
    guest_env=(),
):
    runtime.overlay(image, work / "guest.qcow2", size="8G")
    prepare_seed(
        work,
        runtime,
        script,
        arguments,
        extra_files,
        seed_files,
        driver_branch=driver_branch,
        guest_env=guest_env,
    )


def qemu_timeout_seconds(
    *, driver, nested_cuda, extended_nccl, compatibility_suites, verify_fabric_gpus=False
):
    if driver:
        minutes = int(os.environ.get("VIRTUAL_GPU_DRIVER_TIMEOUT_MINUTES", "20"))
        if minutes <= 0:
            raise ValueError("VIRTUAL_GPU_DRIVER_TIMEOUT_MINUTES must be positive")
    else:
        # In #287 a 63-MB R620 package took about six minutes and the next
        # 91-MB package was still pending at the 15-minute inner deadline.
        # Allow 30 minutes for the inner guest and five for its supplier.
        minutes = 35 if nested_cuda else PCI_TIMEOUT_MINUTES
    if extended_nccl:
        minutes += 10
    if compatibility_suites:
        # Allow each suite to complete all probes, including visibility verification on fabric GPUs.
        probes = len(case_ids()) + verify_fabric_gpus
        minutes += compatibility_suites * math.ceil(probes * CASE_SECONDS / 60)
    return minutes * 60


def guest_qemu(runtime, profiles, machine, memory, profile, system_disk=None, *, nested_sku=None):
    identity = "type=1,serial=ds=nocloud"
    if nested_sku is not None:
        identity += f",sku={nested_sku}"
    return runtime.qemu_command(
        machine,
        profile,
        memory=memory,
        disk="guest.qcow2",
        seed="seed.iso",
        serial="stdio",
        system_disk=system_disk,
        # Exclude routed IPv6 traffic while investigating guest queue stalls (#40).
        network=runtime.user_network(profiles, nic="user,model=virtio,ipv6=off"),
        devices=[
            "-object",
            f"memory-backend-memfd,id=ram,size={memory},share=on",
            "-smbios",
            identity,
            "-boot",
            "c",
        ],
    )


def vfio_device(socket, bus):
    return [
        "-device",
        json.dumps(
            {
                "driver": "vfio-user-pci",
                "bus": bus,
                "addr": "0.0",
                "socket": {"type": "unix", "path": socket},
            }
        ),
    ]


def load_vm_tool(work, path):
    ref = VM_TOOLS["revision"]
    checksum = VM_TOOLS["sha256"][path]
    script = work / pathlib.Path(path).name
    if os.environ.get("GITHUB_ACTIONS") == "true":
        # The pinned console action checkout also contains the CPU profile tool.
        detector = pathlib.Path(os.environ["VM_BOOT_FAILURE_DETECTOR"])
        content = (detector.parent.parent / path).read_bytes()
    else:
        # Keep the CPU profile loader's 30-second network bound for setup
        # outside the VM deadline, including standalone console tool downloads.
        with urllib.request.urlopen(f"{VM_TOOLS_URL}/{ref}/actions/{path}", timeout=30) as response:
            content = response.read(65536)
    if hashlib.sha256(content).hexdigest() != checksum:
        raise RuntimeError(f"Shared VM tool {script.name} does not match its pinned SHA256")
    script.write_bytes(content)
    return script


def load_vm_cpu_profiles(work):
    script = load_vm_tool(work, "vm-cpu-profiles/vm_cpu_profiles.py")
    return runpy.run_path(str(script))


class GuestPhaseTimeout(subprocess.TimeoutExpired):
    def __init__(self, process, timer, console):
        self.phase = timer.phase
        self.console = console
        super().__init__(process.args, timer.deadline - timer.starts[self.phase])


class GuestWait:
    """Observe the outer guest's own serial lines while QEMU is still running."""

    def __init__(self, process, serial, timer, output, record_failure, *, markers=()):
        self.record_failure = record_failure
        self.process = process
        self.serial = serial
        self.timer = timer
        self.output = output
        self.pending = b""
        self.markers = frozenset(markers)
        self.seen_markers = set()

    def poll(self):
        status = self.process.poll()
        now = time.monotonic()
        lines = self.serial.read().split(b"\n")
        if self.pending is None:
            lines.pop(0)
        else:
            lines[0] = self.pending + lines[0]
        if lines:
            partial = lines.pop()
            # Retain a split PCI record and its cloud-init prefix. Discard
            # oversized fragments without interpreting their suffix as a marker.
            self.pending = partial if len(partial) <= 512 else None
        for line in lines:
            line = line.rstrip(b"\r")
            if self.markers:
                message = guest_log_message(line.decode("utf-8", errors="replace"))
                if message in self.markers:
                    self.seen_markers.add(message)
            if line == b"VM_TEST_STARTED":
                self.timer.advance("test", now)
            elif re.fullmatch(rb"GPU_VFIO_TEST_RESULT=[0-9]{1,3}", line):
                self.timer.advance("finalize", now)
            elif line == b"VM_POWEROFF_REQUESTED":
                self.timer.advance("shutdown", now)
            elif b"VFIO_TEST_CARD_WAIT " in line:
                message = guest_log_message(line.decode(errors="replace"))
                if PCI_WAIT_FAILURE.fullmatch(message):
                    self.record_failure("inner", "pci_cycle", message)
        if status is None and now < self.timer.deadline:
            return False
        print(
            "VM_PHASE_SECONDS", json.dumps(self.timer.durations(now)), file=self.output, flush=True
        )
        if now >= self.timer.deadline:
            error = GuestPhaseTimeout(self.process, self.timer, pathlib.Path(self.serial.name))
            self.record_failure(
                "outer",
                error.phase,
                "QEMU exceeded the guest phase deadline",
                timeout_seconds=error.timeout,
            )
            raise error
        if status:
            self.record_failure("outer", self.timer.phase, "QEMU process failed", exit_code=status)
            raise subprocess.CalledProcessError(status, self.process.args)
        return True


def launch_guest(
    stack, runtime, work, qemu, stdout, stderr, output, phases, deadline, *, markers=()
):
    now = time.monotonic()
    if now >= deadline:
        raise subprocess.TimeoutExpired(qemu, 0)
    # The stock image must reach runcmd within the same five minutes allowed
    # for outer VM setup. Package installs and CUDA probes run inside runcmd.
    timer = phases(now, deadline, boot_seconds=OUTER_SETUP_SECONDS)
    console = work / "guest.log"
    console.touch()
    serial = stack.enter_context(console.open("rb"))
    process = stack.enter_context(
        runtime.managed_process(
            qemu,
            role="outer",
            stage="boot",
            grace=5,
            cwd=work,
            stdout=stdout,
            stderr=stderr,
        )
    )
    return GuestWait(process, serial, timer, output, runtime.record_failure, markers=markers)


def run_cx7_pair(
    work, image, gpu_binary, driver_branch, output, deadline, phases, profiles, runtime
):
    profile = profiles["select_profile"]("direct")
    profiles["report_cpu"]("runner", "direct", profile.vcpus)
    machine = profiles["QEMU_KVM_MACHINE"] + ",memory-backend=ram"
    endpoints = (1, 2)
    guests = [work / f"rdma-{endpoint}" for endpoint in endpoints]
    for endpoint, guest in zip(endpoints, guests):
        guest.mkdir()
        prepare_disks(
            guest,
            runtime,
            image,
            "cx7-rdma-guest.sh",
            [str(endpoint)],
            ("cx7-rdma-verify.py",),
            driver_branch=driver_branch,
        )
    try:
        with contextlib.ExitStack() as stack:
            start_device(
                stack,
                runtime,
                work,
                gpu_binary,
                ["card1.sock", "card2.sock"],
                ["--cx7-pair", "."],
                stderr=output,
                stdout=output,
            )
            waits = {}
            for endpoint, guest in zip(endpoints, guests):
                qemu = guest_qemu(runtime, profiles, machine, "2048M", profile)
                server = "on" if endpoint == 1 else "off"
                qemu += [
                    "-device",
                    "pcie-root-port,id=root1,chassis=1,slot=1",
                    *vfio_device(f"../card{endpoint}.sock", "root1"),
                    "-netdev",
                    f"stream,id=control,addr.type=unix,addr.path=../rdma.sock,server={server}",
                    "-device",
                    f"virtio-net-pci,netdev=control,mac=52:54:00:00:00:0{endpoint}",
                ]
                console = guest / "guest.log"
                log = stack.enter_context(console.open("w"))
                waits[endpoint] = launch_guest(
                    stack,
                    runtime,
                    guest,
                    qemu,
                    log,
                    log,
                    output,
                    phases,
                    deadline,
                    markers=("CX7_RDMA_LISTENING",) if endpoint == 1 else (),
                )
                if endpoint == 1:
                    # Start the client only after the server's one-shot address exchange is listening.
                    while True:
                        if waits[endpoint].poll():
                            raise RuntimeError("CX7 RC server VM exited before it began listening")
                        if "CX7_RDMA_LISTENING" in waits[endpoint].seen_markers:
                            break
                        time.sleep(0.25)
            pending = set(endpoints)
            while pending:
                for endpoint in sorted(pending):
                    guest = guests[endpoint - 1]
                    if not waits[endpoint].poll():
                        continue
                    transcript = (guest / "guest.log").read_text(errors="replace")
                    check_cx7_transfer_result(transcript, endpoint)
                    pending.remove(endpoint)
                if pending:
                    time.sleep(0.25)
    finally:
        for endpoint, guest in zip(endpoints, guests):
            console = guest / "guest.log"
            if console.exists():
                print(f"\n=== CX7 RC endpoint {endpoint} ===", file=output, flush=True)
                with console.open(errors="replace") as log:
                    shutil.copyfileobj(log, output or sys.stdout)


def run(
    work,
    image,
    gpu_binary,
    identity,
    model,
    driver,
    nccl_ranks,
    upstream_cuda_tests=(),
    cuda_compatibility_suite=None,
    *,
    driver_branch="620",
    check_mig=False,
    output=None,
    inner_console=None,
    compatibility_modules=(),
    cccl_suite=None,
    cccl_minutes=0,
    cccl_fabric_all_gpus=False,
    cccl_guest_memory_mib=None,
    cccl_lit_workers=None,
):
    started = time.monotonic()
    fabric = FABRIC_MODELS.get(model)
    nested_cuda = not driver and model in NESTED_CUDA_PCI_IDS
    nvidia_packages = ("nvidia-packages-guest.sh",)
    driver_and_cuda = (
        *nvidia_packages,
        "nvidia-cuda-guest.py",
        "cuda_local_cases.py",
        "cuda_peer_cases.py",
    )
    test_arguments = []
    upstream_names = tuple(test.name for test in upstream_cuda_tests)
    mig_upstream = check_mig and bool(upstream_names)
    seed_files = ()
    if upstream_cuda_tests:
        for test in upstream_cuda_tests:
            shutil.copy2(test, work / test.name)
        seed_files = upstream_names
        driver_and_cuda += ("upstream-cuda-guest.sh",)
        test_arguments = list(seed_files)
    if cuda_compatibility_suite:
        suite = "cuda-compatibility.tar.gz"
        shutil.copy2(cuda_compatibility_suite, work / suite)
        seed_files += (suite,)
        driver_and_cuda += ("cuda-compatibility-guest.py", "cuda_compatibility_cases.py")
        test_arguments.append(suite)
    cccl_env = ()
    if cccl_suite:
        # Default to one worker so GPU diagnostics can be attributed to a single test.
        cccl_env = (f"VIRTUAL_GPU_CCCL_LIT_WORKERS={cccl_lit_workers or 1}",)
        suite = "cccl-suite.tar.gz"
        installer = "install-upstream-cuda-toolchain.sh"
        shutil.copy2(cccl_suite, work / suite)
        shutil.copy2(ROOT / "scripts" / installer, work / installer)
        seed_files += (suite, installer)
        driver_and_cuda += ("cccl-guest.sh", "cccl-lit.sh", "cccl_executor.py", "cccl-results.py")
        if fabric and not cuda_compatibility_suite:
            driver_and_cuda += ("cuda-compatibility-guest.py", "cuda_compatibility_cases.py")
        test_arguments.append(suite)
    if check_mig:
        driver_and_cuda += ("nvidia-mig-guest.py",)
        test_arguments.append(
            "mig-cuda-compatibility"
            if cuda_compatibility_suite
            else "mig-cccl"
            if cccl_suite
            else "mig"
        )
    # Hosted four- and eight-rank runs reached the 10-minute deadline during
    # communicator initialization. Allow ten more minutes for NCCL and leave
    # the existing time for VM setup and shutdown (#56).
    extended_nccl = fabric is not None and nccl_ranks > 2
    compatibility_suites = 0
    if cuda_compatibility_suite:
        compatibility_suites = len(compatibility_modules) if fabric else 1 + check_mig
    timeout_seconds = qemu_timeout_seconds(
        driver=driver,
        nested_cuda=nested_cuda,
        extended_nccl=extended_nccl,
        compatibility_suites=compatibility_suites,
        verify_fabric_gpus=fabric is not None,
    )
    cccl_devices = len(compatibility_modules) if fabric else 1 + check_mig
    if cccl_fabric_all_gpus:
        cccl_devices = 1
    timeout_seconds += cccl_minutes * 60 * cccl_devices
    profiles = load_vm_cpu_profiles(work)
    runtime_path = load_vm_tool(work, "vm-cpu-profiles/vm_test.py")
    runtime = SimpleNamespace(**runpy.run_path(str(runtime_path)))
    profile_name = "direct" if driver else "nested"
    # Only fabric guests opt into the shared policy for trapped GPU writes.
    profile = profiles["select_profile"](
        profile_name,
        vcpus=4 if fabric else None,
        virtual_gpu=fabric is not None,
    )
    profiles["report_cpu"]("runner", profile_name, profile.vcpus)
    shutdown = load_vm_tool(work, "capture-vm-console/qemu_shutdown.py")
    phases = runpy.run_path(str(shutdown))["VmPhases"]
    if not driver:
        vm_scripts = (
            pathlib.Path(profiles["__file__"]),
            runtime_path,
            shutdown,
            "wait_for_domain.py",
        )
        kvm_env = (
            f"VIRTUAL_GPU_INNER_VCPUS={profile.inner_vcpus}",
            f"VIRTUAL_GPU_LIBVIRT_CPU_MODE={profiles['LIBVIRT_CPU_MODE']}",
            f"VIRTUAL_GPU_PCI_TIMEOUT={PCI_TIMEOUT_MINUTES * 60}",
            f"VIRTUAL_GPU_OUTER_TIMEOUT={timeout_seconds}",
        )
        if checkpoint := os.getenv("VIRTUAL_GPU_FIRST_PCI_SECONDS"):
            if not checkpoint.isdecimal() or int(checkpoint) < 1:
                raise ValueError("Expected a positive first PCI cycle limit")
            kvm_env += (f"VIRTUAL_GPU_FIRST_PCI_SECONDS={int(checkpoint)}",)
        if cccl_guest_memory_mib is not None:
            kvm_env += (f"VIRTUAL_GPU_CCCL_GUEST_MEMORY_MIB={cccl_guest_memory_mib}",)
    if fabric is not None:
        extra_files = (
            *driver_and_cuda,
            "nccl-packages.sh",
            "nvidia-nccl-guest.py",
            "install-nvlsm-guest.sh",
        )
        nccl_seconds = 1200 if extended_nccl else 600
        guest_env = [f"VIRTUAL_GPU_FABRIC_GPU_COUNT={fabric.gpus}", *cccl_env]
        if cuda_compatibility_suite:
            modules = ",".join(map(str, compatibility_modules))
            guest_env.append(f"VIRTUAL_GPU_FABRIC_COMPATIBILITY_GPUS={modules}")
        if cccl_suite:
            modules = "all" if cccl_fabric_all_gpus else " ".join(map(str, compatibility_modules))
            guest_env.append(f"VIRTUAL_GPU_FABRIC_CCCL_GPUS={modules}")
        prepare_disks(
            work,
            runtime,
            image,
            "nvidia-fabric-guest.sh",
            [model, str(nccl_ranks), str(nccl_seconds), *test_arguments],
            extra_files,
            seed_files,
            driver_branch=driver_branch,
            guest_env=guest_env,
        )
    elif model == "cx7-bridge":
        prepare_disks(
            work,
            runtime,
            image,
            "cx7-bridge-guest.sh",
            [],
            (*nvidia_packages, "install-nvlsm-guest.sh"),
            driver_branch=driver_branch,
        )
    elif model == "ls10":
        prepare_disks(
            work,
            runtime,
            image,
            "nvidia-nvswitch-guest.sh",
            [],
            nvidia_packages,
            driver_branch=driver_branch,
        )
    elif driver:
        guest_env = (
            (f"VIRTUAL_GPU_MIG_UPSTREAM={' '.join(upstream_names)}",) if mig_upstream else ()
        )
        prepare_disks(
            work,
            runtime,
            image,
            "nvidia-driver-guest.sh",
            [model, *test_arguments],
            driver_and_cuda,
            seed_files,
            driver_branch=driver_branch,
            guest_env=guest_env + cccl_env,
        )
    elif nested_cuda:
        detector = load_vm_tool(work, "capture-vm-console/systemd_boot_failure.py")
        prepare_seed(
            work,
            runtime,
            "nvidia-driver-guest.sh",
            [model, *test_arguments],
            driver_and_cuda,
            seed_files,
            name="inner-seed.iso",
            result_marker="GPU_NESTED_CUDA_RESULT",
            driver_branch=driver_branch,
            guest_env=cccl_env,
        )
        inner_timeout = timeout_seconds - OUTER_SETUP_SECONDS
        prepare_disks(
            work,
            runtime,
            image,
            "libvirt-guest.sh",
            [*identity, model, str(inner_timeout)],
            (*vm_scripts, detector),
            seed_files=("inner-seed.iso",),
            guest_env=kvm_env,
        )
    else:
        prepare_disks(
            work,
            runtime,
            image,
            "libvirt-guest.sh",
            [*identity, model],
            vm_scripts,
            guest_env=kvm_env,
        )

    # Each GPU in a fabric guest boots a separate GSP instance.
    memory = fabric.memory if fabric else "2048M"
    if nested_cuda:
        # A 3-GiB outer guest OOM-killed the 2-GiB inner QEMU before driver load (#274).
        # Reserve 4 GiB for the pinned inner RAM plus the supplier kernel and libvirt.
        memory = "4096M"
    if cccl_guest_memory_mib is not None:
        # The released copy_llm test was OOM-killed in the default 2 GiB VM
        # after allocating its host-side decode logits (#458). Preserve the
        # normal smoke size and enlarge only explicit CCCL replay guests.
        required = cccl_guest_memory_mib + (2048 if nested_cuda else 0)
        memory = f"{max(int(memory[:-1]), required)}M"
    system_disk = None
    if nested_cuda:
        # SeaBIOS can pick the read-only inner image instead of the supplier disk.
        system_disk = [
            "-drive",
            "if=none,id=outer-system,format=qcow2,file=guest.qcow2",
            "-device",
            "virtio-blk-pci,drive=outer-system,bootindex=1",
        ]
    machine = profiles["QEMU_KVM_MACHINE"] + ",memory-backend=ram"
    if not driver:
        # Interrupt remapping for nested VFIO requires the split irqchip.
        machine += ",kernel-irqchip=split"
    qemu = guest_qemu(
        runtime,
        profiles,
        machine,
        memory,
        profile,
        system_disk,
        nested_sku=profiles["NESTED_VM_SKU"] if not driver else None,
    )
    if nested_cuda:
        # AMD-IOMMU runs can fail during GB202 firmware DMA setup (#60).
        qemu += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
    elif not driver:
        qemu += ["-device", "amd-iommu,intremap=on,dma-remap=on"]
    if nested_cuda:
        qemu += [
            # Write the inner console outside the outer VM as it runs, so a
            # host deadline cannot discard the already transmitted bytes (#286).
            "-serial",
            f"file:{inner_console}",
            # Keep assigned VGA-class GPUs out of the supplier firmware's VGA role.
            "-device",
            "VGA",
            "-drive",
            f"if=none,id=inner-base,format=raw,readonly=on,file={image}",
            "-device",
            "virtio-blk-pci,drive=inner-base,serial=inner-cuda-base",
        ]

    with contextlib.ExitStack() as stack:
        count = fabric.gpus + fabric.switches if fabric else 1 if driver else 2
        sockets = [f"card{i}.sock" for i in range(1, count + 1)]
        if fabric:
            device_console = work / "nvlink-copy.log"
            device_stderr = stack.enter_context(device_console.open("w"))
            env = dict(os.environ)
            # A caller's message filter must leave the acceptance trace visible.
            directives = env.get("RUST_LOG", "").partition("/")[0]
            env["RUST_LOG"] = (
                f"{directives},virtual_gpu::nvlink_copy=debug,virtual_gpu::nvlink_write=debug"
            )
            start_device(
                stack,
                runtime,
                work,
                gpu_binary,
                sockets,
                [f"--{model}", "."],
                stderr=device_stderr,
                env=env,
            )
        for i, socket in enumerate(sockets, 1):
            if not fabric:
                args = [socket, *identity] if model == "pci" else [f"--{model}", socket]
                start_device(
                    stack, runtime, work, gpu_binary, [socket], args, stderr=output, stdout=output
                )
            bus = f"root{i}"
            qemu += ["-device", f"pcie-root-port,id={bus},chassis={i},slot={i}"]
            if i == 2 and not driver and not fabric:
                # Conventional PCI aliases the card and NIC into the same group.
                qemu += ["-device", f"pcie-pci-bridge,bus={bus},id=shared"]
                bus = "shared"
            qemu += vfio_device(socket, bus)
        if not driver:
            qemu += ["-device", "e1000,bus=shared,addr=1.0"]
        console = work / "guest.log"
        print(f"QEMU timeout: {timeout_seconds // 60} minutes", file=output, flush=True)
        try:
            with subprocess.Popen(["tee", console], stdin=subprocess.PIPE, stdout=output) as serial:
                with contextlib.ExitStack() as vm:
                    wait = launch_guest(
                        vm,
                        runtime,
                        work,
                        qemu,
                        serial.stdin,
                        output,
                        output,
                        phases,
                        time.monotonic() + timeout_seconds,
                    )
                    serial.stdin.close()
                    while not wait.poll():
                        time.sleep(0.25)
                if serial.wait():
                    raise subprocess.CalledProcessError(serial.returncode, serial.args)
        finally:
            if fabric:
                device_transcript = device_console.read_text(errors="replace")
                print(device_transcript, end="", flush=True)
        transcript = console.read_text(errors="replace")
        inner_log = inner_console.read_text(errors="replace") if nested_cuda else None
        cuda_transcript = check_guest_result(
            transcript, inner_log=inner_log, pci_fixture=model == "pci"
        )
        sample_gpus = []
        upstream_transcript = cuda_transcript
        if mig_upstream:
            upstream_transcript = check_mig_upstream_results(
                cuda_transcript, upstream_names, driver_branch
            )
        elif fabric and any(name in UPSTREAM_CUDA_SAMPLES for name in upstream_names):
            sample_gpus = check_fabric_upstream_samples(cuda_transcript, fabric.gpus)
            upstream_names = tuple(name for name in upstream_names if name in UPSTREAM_NCCL_TESTS)
        check_upstream_results(upstream_transcript, upstream_names, nccl_ranks)
        if model in STANDALONE_GPU_MODELS:
            check_standalone_cuda_results(cuda_transcript)
        if check_mig and not any(
            guest_log_message(line)
            == f"MIG_LIFECYCLE_VERIFIED model={model} driver={driver_branch}"
            for line in transcript.splitlines()
        ):
            raise RuntimeError("guest did not verify the MIG lifecycle")
        if fabric:
            check_fabric_local_cuda_results(transcript, model, fabric.gpus)
            check_cuda_peer_results(transcript, device_transcript, fabric.gpus)
            ranks = re.findall(
                r"\bNCCL_ALLREDUCE_RANK_(\d+)_ELEMENTS=(\d+)$",
                transcript,
                re.MULTILINE,
            )
            if ranks != [(str(rank), "128") for rank in range(nccl_ranks)]:
                raise RuntimeError(
                    f"Expected {nccl_ranks} NCCL ranks to verify 128 results, got {ranks}"
                )
            peer_bytes = Counter()
            for gpu, count in re.findall(
                r"\bNVLINK_WRITE_GPU=(\d+) NVLINK_WRITE_BYTES=(\d+)$",
                device_transcript,
                re.MULTILINE,
            ):
                peer_bytes[int(gpu)] += int(count)
            if set(peer_bytes) != set(range(nccl_ranks)) or not all(peer_bytes.values()):
                raise RuntimeError(
                    f"Expected NVLink writes from every NCCL GPU, got {dict(peer_bytes)}"
                )
            total_bytes = sum(peer_bytes.values())
            if total_bytes < nccl_ranks * 128 * 4:
                raise RuntimeError(f"NCCL AllReduce recorded only {total_bytes} NVLink write bytes")
            board = model.replace("-", " ").upper()
            print(
                f"{board} {nccl_ranks}-rank NCCL AllReduce recorded {total_bytes} NVLink write bytes"
            )
    if model == "cx7-bridge":
        # Management and both RC endpoints share the original acceptance budget.
        deadline = started + timeout_seconds
        if time.monotonic() >= deadline:
            raise RuntimeError("CX7 management used the acceptance budget before the RC phase")
        pair = work / "cx7-pair"
        pair.mkdir()
        run_cx7_pair(
            pair, image, gpu_binary, driver_branch, output, deadline, phases, profiles, runtime
        )
    return sample_gpus


def check_fabric_local_cuda_results(transcript, model, gpu_count):
    board, (major, minor) = CUDA_MODELS[FABRIC_CUDA_MODELS[model]]
    cases = [
        f"CUDA_{board}_COMPUTE_CAPABILITY={major}.{minor}",
        f"CUDA_{board}_VECTOR_ADD_READY",
        f"CUDA_{board}_SHARED_MEMORY_READY",
    ]
    cases.extend(
        f"CUDA_{board}_LAUNCH_{name}_READY (verified {prod(grid) * prod(block)} threads)"
        for name, grid, block in LAUNCH_CASES
    )
    cases.extend(f"CUDA_DTO_D_VERIFIED_BYTES={length}" for length in LOCAL_COPY_LENGTHS)
    expected = Counter((gpu_pci_address(gpu), case) for gpu in range(gpu_count) for case in cases)
    actual = Counter(re.findall(r"\bCUDA_LOCAL_PCI=(\S+) (.*)$", transcript, re.MULTILINE))
    if actual != expected:
        missing = sorted((expected - actual).elements())
        unexpected = sorted((actual - expected).elements())
        raise RuntimeError(
            f"CUDA local results mismatch: missing {missing}, unexpected or repeated {unexpected}"
        )
    print(f"Verified local CUDA checks on all {gpu_count} fabric GPUs.")


def check_cuda_peer_results(guest_transcript, device_transcript, gpu_count):
    pairs = peer_pairs(gpu_count)
    expected_reads = Counter((str(source), str(destination)) for source, destination in pairs)
    expected_copies = Counter(
        (str(source), str(destination), str(length))
        for source, destination in pairs
        for length in PEER_COPY_LENGTHS
    )
    checks = (
        (
            "CUDA peer reads",
            expected_reads,
            guest_transcript,
            r"\bCUDA_PEER_READ_SRC_GPU=(\d+) CUDA_PEER_READ_DST_GPU=(\d+)$",
        ),
        (
            "CUDA peer copies",
            expected_copies,
            guest_transcript,
            r"\bCUDA_PEER_COPY_SRC_GPU=(\d+) CUDA_PEER_COPY_DST_GPU=(\d+) CUDA_PEER_COPY_VERIFIED_BYTES=(\d+)$",
        ),
        (
            "NVLink device copies",
            expected_copies,
            device_transcript,
            r"\bNVLINK_COPY_SRC_GPU=(\d+) NVLINK_COPY_DST_GPU=(\d+) NVLINK_COPY_BYTES=(\d+)$",
        ),
    )
    for name, expected, transcript, pattern in checks:
        actual = Counter(re.findall(pattern, transcript, re.MULTILINE))
        if actual != expected:
            missing = sorted((expected - actual).elements())
            unexpected = sorted((actual - expected).elements())
            raise RuntimeError(
                f"{name} mismatch: missing {missing}, unexpected or repeated {unexpected}"
            )
    print(f"Verified CUDA peer reads and NVLink copies for {len(pairs)} GPU pairs.")


def guest_log_message(raw):
    return GUEST_LOG_PREFIX.sub("", raw)


def check_guest_result(transcript, *, inner_log=None, pci_fixture=False):
    lines = transcript.splitlines()
    if "GPU_VFIO_TEST_RESULT=0" not in lines:
        # Require both the controller's timeout and verified reattachment.
        # Other processes can also return EX_TEMPFAIL.
        if (
            inner_log is not None or pci_fixture
        ) and f"GPU_VFIO_TEST_RESULT={os.EX_TEMPFAIL}" in lines:
            messages = {guest_log_message(line) for line in lines}
            if "VFIO_TEST_CARD_RELEASED cycle=1" in messages and any(
                line.startswith("VFIO_TEST_CARD_WAIT cycle=1 outcome=timed_out ")
                for line in messages
            ):
                raise FirstPciTimeout()
        raise RuntimeError("guest VM did not report a passing result")
    if inner_log is None:
        return transcript
    if "VFIO_NESTED_CUDA_RELEASED" not in map(guest_log_message, lines):
        raise RuntimeError("outer VM did not confirm reattachment after nested CUDA")
    if "GPU_NESTED_CUDA_RESULT=0" not in inner_log.splitlines():
        raise RuntimeError("nested CUDA guest did not report a passing result")
    return inner_log


def check_cx7_transfer_result(transcript, endpoint):
    check_guest_result(transcript)
    markers = {
        f"CX7_RDMA_RC_VERIFIED endpoint={endpoint} bytes=262144",
        f"CX7_RDMA_PAYLOAD_VERIFIED endpoint={endpoint} bytes=8192",
    }
    if not markers.issubset(map(guest_log_message, transcript.splitlines())):
        raise RuntimeError(f"CX7 RC endpoint {endpoint} did not verify its transfer")


def check_standalone_cuda_results(transcript):
    copies = set(re.findall(r"\bCUDA_DTO_D_VERIFIED_BYTES=(\d+)$", transcript, re.MULTILINE))
    if not CUDA_VECTOR_ADD_READY.search(transcript) or copies != set(map(str, LOCAL_COPY_LENGTHS)):
        raise RuntimeError("guest did not verify CUDA vector addition and both device copies")


def check_mig_upstream_results(transcript, selected, driver_branch):
    lines = transcript.splitlines()
    messages = [guest_log_message(line) for line in lines]
    starts = [i for i, line in enumerate(messages) if line.startswith("MIG_UPSTREAM_CUDA_BEGIN ")]
    ends = [i for i, line in enumerate(messages) if line.startswith("MIG_UPSTREAM_CUDA_END ")]
    uuid = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise RuntimeError("Expected one complete MIG upstream CUDA section")
    start, end = starts[0], ends[0]
    marker = re.fullmatch(
        rf"MIG_UPSTREAM_CUDA_BEGIN (MIG-{uuid}) parent=GPU-{uuid} driver={driver_branch}\.\d+\.\d+",
        messages[start],
    )
    if marker is None or messages[end] != f"MIG_UPSTREAM_CUDA_END {marker[1]}":
        raise RuntimeError("MIG upstream CUDA identity or driver mismatch")
    mig_transcript = "\n".join(lines[start + 1 : end])
    check_upstream_results(mig_transcript, selected, nccl_ranks=None)
    return "\n".join(lines[:start] + lines[end + 1 :])


def check_upstream_results(transcript, selected, nccl_ranks):
    markers = list(
        re.finditer(
            r"\bUPSTREAM_CUDA_TEST_(START|PASSED)=([a-zA-Z_]+)$",
            transcript,
            re.MULTILINE,
        )
    )
    passed = Counter(marker[2] for marker in markers if marker[1] == "PASSED")
    if passed != Counter(selected):
        raise RuntimeError(
            f"Expected passing upstream CUDA tests {sorted(selected)}, got {sorted(passed.elements())}"
        )

    for name in (name for name in selected if name in UPSTREAM_NCCL_TESTS):
        starts = [i for i, marker in enumerate(markers) if marker.groups() == ("START", name)]
        if len(starts) != 1 or starts[0] + 1 == len(markers):
            raise RuntimeError(f"Expected one complete {name} test")
        start, end = markers[starts[0] : starts[0] + 2]
        if end.groups() != ("PASSED", name):
            raise RuntimeError(f"Expected one complete {name} test")
        check_upstream_nccl_result(name, transcript[start.end() : end.start()], nccl_ranks)


def check_upstream_nccl_result(name, transcript, nccl_ranks):
    # The pinned single-process nccl-tests prints one PCI address per rank.
    ranks = re.findall(
        r"#  Rank +(\d+) Group +\d+ Pid +\d+ on +\S+ device +\d+ \[([\da-f:]+)\]",
        transcript,
    )
    if sorted(int(rank) for rank, _ in ranks) != list(range(nccl_ranks)) or (
        len({address for _, address in ranks}) != nccl_ranks
    ):
        raise RuntimeError(f"Expected {nccl_ranks} {name} ranks on distinct GPUs, got {ranks}")

    checks = re.findall(r"# Out of bounds values +: (\d+) (\S+)$", transcript, re.MULTILINE)
    if checks != [("0", "OK")]:
        raise RuntimeError(f"Expected {name} to verify zero incorrect values, got {checks}")
    print(f"Verified upstream {name} on {nccl_ranks} ranks with zero incorrect values.")


def check_fabric_upstream_samples(transcript, gpu_count):
    markers = list(
        re.finditer(
            r"\bUPSTREAM_CUDA_TEST_(START|PASSED)=([a-zA-Z_]+) gpu=(\d+)\r?$",
            transcript,
            re.MULTILINE,
        )
    )
    expected = Counter(
        (stage, name, str(gpu))
        for stage in ("START", "PASSED")
        for name in UPSTREAM_CUDA_SAMPLES
        for gpu in range(gpu_count)
    )
    actual = Counter(marker.groups() for marker in markers)
    if actual != expected:
        missing = sorted((expected - actual).elements())
        unexpected = sorted((actual - expected).elements())
        raise RuntimeError(
            f"Fabric CUDA samples: missing {missing}, unexpected or repeated {unexpected}"
        )

    addresses = []
    for start, end in zip(markers[::2], markers[1::2]):
        _, name, gpu = start.groups()
        address = gpu_pci_address(int(gpu))
        if start[1] != "START" or end.groups() != ("PASSED", name, gpu):
            raise RuntimeError(f"Expected one complete {name} result for GPU {address}")
        lines = [
            guest_log_message(line).strip()
            for line in transcript[start.end() : end.start()].splitlines()
        ]
        if name == "deviceQuery":
            # The pinned sample prints domain, bus and slot in decimal. Each
            # GPU in this fixture is function zero on its own root port.
            pci_ids = []
            for line in lines:
                match = re.fullmatch(
                    r"Device PCI Domain ID / Bus ID / location ID:\s*(\d+) / (\d+) / (\d+)", line
                )
                if match:
                    domain, bus, slot = map(int, match.groups())
                    pci_ids.append(f"{domain:04x}:{bus:02x}:{slot:02x}.0")
            if pci_ids != [address] or "Result = PASS" not in lines:
                raise RuntimeError(
                    f"Expected deviceQuery to pass on GPU {address}, saw PCI IDs {pci_ids}"
                )
            addresses.append(pci_ids[0])
        elif "Test PASSED" not in lines:
            raise RuntimeError(f"Expected vectorAdd to pass on GPU {address}")
    return sorted(addresses)


def report_failure(console, args, error, *, inner_console=None):
    prefix = args.model.replace("-", "_").upper()
    stages = {
        "NVLSM_PACKAGE_INSTALL_START": "NVLSM package download and installation",
        "FABRIC_MANAGER_INSTALL_START": "Fabric Manager installation and startup",
        f"{prefix}_FABRIC_READY": "Fabric Manager ready",
        "CUDA_PEER_TEST_START": "CUDA peer test",
        f"{prefix}_CUDA_PEER_READY": "CUDA peer transfers verified",
        "NCCL_PACKAGE_DOWNLOAD_START": "NCCL package download and verification",
        "NCCL_PACKAGE_INSTALL_START": "NCCL package installation",
        "NCCL_PACKAGE_INSTALL_READY": "NCCL package installed",
        "NCCL_CUDA_DISCOVERY_START": "NCCL CUDA discovery",
        "NCCL_PHASE_CUDA_DISCOVERY_SECONDS": "NCCL CUDA context setup",
        "NCCL_COMM_INIT_START": "NCCL communicator initialization",
        "NCCL_PHASE_COMM_INIT_SECONDS": "NCCL communicators initialized",
        "NCCL_PHASE_BUFFER_SETUP_SECONDS": "NCCL buffers ready",
        f"{prefix}_NCCL_ALLREDUCE_START": "NCCL AllReduce",
        "NCCL_PHASE_ALLREDUCE_READBACK_SECONDS": "NCCL cleanup",
        "NCCL_PHASE_CLEANUP_SECONDS": "NCCL cleanup complete, awaiting process exit",
        f"{prefix}_NCCL_ALLREDUCE_READY": "NCCL cleanup complete, awaiting process exit",
        "NCCL_PROCESS_EXITED": "NCCL process exited",
        "UPSTREAM_CUDA_TEST_START": "Upstream CUDA test",
        "CUDA_COMPAT_START": "CUDA compatibility case",
        "CUDA_COMPAT_COMPLETE": "CUDA compatibility cases completed",
        "MIG_CUDA_COMPAT_START": "MIG CUDA compatibility case",
        "MIG_CUDA_COMPAT_COMPLETE": "MIG CUDA compatibility cases completed",
        "VFIO_TEST_CARD_GUEST_FOUND": "VFIO guest found the PCI device",
        "VFIO_TEST_CARD_RELEASED": "VFIO device released",
        "VFIO_TEST_CARD_SHARED_GROUP_REJECTED": "Shared VFIO group rejected",
        "VFIO_NESTED_CUDA_STARTED": "Nested CUDA guest started",
        "VFIO_NESTED_CUDA_RELEASED": "Nested CUDA device released and reattached",
        "NVSWITCH_DRIVER_READY": "NVSwitch driver ready",
        "CX7_BRIDGE_MANAGEMENT_READY": "ConnectX-7 management ready",
        "CX7_NVLSM_DISCOVERED": "ConnectX-7 discovered by NVLSM",
        "CX7_NVLSM_CONFIGURED": "ConnectX-7 configured by NVLSM",
    }
    stage = "Preparing the guest VM"
    nested_cuda = args.profile == "vfio-passthrough" and args.model in NESTED_CUDA_PCI_IDS
    nested_state = "unavailable"
    pci_failure = None
    exit_codes = {}
    try:
        transcript = console.read_text(errors="replace")
    except OSError:
        transcript = None
    if transcript is not None:
        stage = "Guest boot and setup" if transcript else "Launching QEMU"
        outer_lines = transcript.splitlines()
        try:
            inner_lines = (
                inner_console.read_text(errors="replace").splitlines() if inner_console else []
            )
        except OSError:
            inner_lines = []
        for is_inner, raw in [(False, raw) for raw in outer_lines] + [
            (True, raw) for raw in inner_lines
        ]:
            line = guest_log_message(raw)
            result_name = "GPU_NESTED_CUDA_RESULT" if is_inner else "GPU_VFIO_TEST_RESULT"
            if result := re.fullmatch(rf"{result_name}=(\d{{1,3}})", line):
                exit_codes[result_name] = int(result[1])
                if is_inner:
                    stage = "Nested CUDA guest exited"
                continue
            if is_inner:
                if phase := GB202_GUEST_UPTIME.fullmatch(line):
                    stage = NESTED_CUDA_STAGES[phase[1]]
                    continue
                if re.match(r"\[\s*\d+\.\d+\] Linux version ", line):
                    stage = "Nested CUDA guest booted Linux"
                    continue
            elif pci := PCI_WAIT_FAILURE.fullmatch(line):
                pci_failure = pci
                continue
            elif nested_cuda:
                if state := re.fullmatch(
                    r"VFIO_NESTED_CUDA_STATE=(shut off(?: \([a-z -]{1,24}\))?|timed out|start failed|unavailable|"
                    r"boot mount failed|required filesystem failed|systemd manager startup failed|"
                    r"boot detection failed|shutdown timed out)",
                    line,
                ):
                    nested_state = state[1]
                    continue
            if CUDA_VECTOR_ADD_READY.fullmatch(line):
                stage = "CUDA vector addition verified"
            elif re.fullmatch(r"nvidia-smi -L exit status: \d{1,3}", line):
                stage = "NVIDIA driver inventory"
            else:
                marker = re.split(r"[ \t=]", line, maxsplit=1)[0]
                stage = stages.get(marker, stage)

    if pci_failure:
        cycle, outcome, phase, elapsed, shutdown = pci_failure.groups()
        stage = f"PCI cycle {cycle} {outcome.replace('_', ' ')} after {elapsed} s ({phase})"
        if shutdown != "unobserved":
            stage += f", {shutdown} s since poweroff request"
    elif nested_state in {"boot mount failed", "required filesystem failed"}:
        stage = "Nested CUDA guest reached systemd emergency mode during boot"
    elif nested_state == "systemd manager startup failed":
        stage = "Nested CUDA guest froze during systemd manager startup"
    details = [
        "### Virtual GPU acceptance failed",
        "",
        f"- Scenario `{args.profile}` with model `{args.model}`",
        f"- Last stage **{stage}**",
    ]
    if args.model != "pci":
        details.append(f"- NVIDIA driver R{args.driver_branch}")
    if args.model in FABRIC_MODELS:
        details.append(f"- NCCL ranks {args.nccl_ranks or 2}")
    if args.upstream_cuda_test:
        names = ", ".join(f"`{test.name}`" for test in args.upstream_cuda_test)
        details.append(f"- Upstream CUDA tests {names}")
    exit_code = exit_codes.get("GPU_VFIO_TEST_RESULT", "unavailable")
    details.append(f"- Guest exit code `{exit_code}`")
    if nested_cuda and not pci_failure:
        details.append(f"- Nested CUDA domain state `{nested_state}`")
        details.append(
            f"- Nested CUDA guest exit code `{exit_codes.get('GPU_NESTED_CUDA_RESULT', 'unavailable')}`"
        )
    if isinstance(error, GuestPhaseTimeout):
        details.append(f"- VM phase `{error.phase}` timed out after {error.timeout:g} seconds")
    elif isinstance(error, subprocess.TimeoutExpired):
        details.append(f"- Host process timed out after {error.timeout:g} seconds")
    elif isinstance(error, subprocess.CalledProcessError):
        details.append(f"- Host process exit code `{error.returncode}`")
    elif exit_code == 0:
        details.append("- Host acceptance checks failed after the guest exited")

    # Export fixed stage labels and validated options and exit codes.
    publish_summary("\n".join(details))


def publish_summary(report):
    print(report, file=sys.stderr)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        try:
            with pathlib.Path(path).open("a", encoding="utf-8") as summary:
                summary.write(report + "\n")
        except OSError:
            print("Could not append the Actions summary.", file=sys.stderr)


def report_gb202_timing(console, profile, elapsed):
    try:
        transcript = console.read_text(errors="replace")
    except OSError:
        transcript = ""
    timestamps = {"boot": 0.0}
    for raw in transcript.splitlines():
        marker = GB202_GUEST_UPTIME.fullmatch(guest_log_message(raw))
        if marker:
            stage, seconds = marker.groups()
            timestamps.setdefault(stage, float(seconds))
    title = "direct stock-driver guest" if profile == "driver" else "nested CUDA guest"
    details = [f"### GB202 {title}", "", f"Host elapsed time: {elapsed:.2f} s", ""]
    for label, start, end in (
        ("Guest boot to the driver setup script", "boot", "packages-start"),
        ("APT update and NVIDIA package installation", "packages-start", "driver-start"),
        ("Driver load and inventory", "driver-start", "cuda-start"),
        ("CUDA checks", "cuda-start", "cuda-end"),
    ):
        duration = "unavailable"
        if start in timestamps and end in timestamps and timestamps[end] >= timestamps[start]:
            duration = f"{timestamps[end] - timestamps[start]:.2f} s"
        details.append(f"- {label}: {duration}")
    publish_summary("\n".join(details))


def cccl_evidence(console):
    # Preserve duplicate reports and non-PASS outcomes for matrix verification.
    lines = console.read_text(errors="replace").splitlines()

    def reports(prefix):
        return [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]

    return {
        "start": reports("CCCL_SUITE_START "),
        "ctest": sorted(line.split("\t") for line in reports("CCCL_CTEST_CASE\t")),
        "lit": sorted(line.split("\t") for line in reports("CCCL_LIT_CASE\t")),
        "result": reports("CCCL_SUITE_RESULT "),
    }


def report_cuda_compatibility(console, model, profile, modules=None):
    try:
        transcript = console.read_text(errors="replace")
    except OSError:
        transcript = ""
    device_pattern = r"([a-z0-9:.]+)"
    cases = re.findall(
        rf"\bCUDA_COMPAT_RESULT\t{device_pattern}\t([a-z]+)\t([A-Za-z0-9_ -]+)"
        r"\t(pass|fail|skip|timeout|error)\t([0-9]+\.[0-9]+)$",
        transcript,
        re.MULTILINE,
    )
    completed = Counter(
        re.findall(rf"\bCUDA_COMPAT_COMPLETE\t{device_pattern}$", transcript, re.MULTILINE)
    )
    verification = re.findall(
        rf"\bCUDA_COMPAT_GPU_VERIFIED\t{device_pattern}\tmanaged_memory=([01])\tmemory_pools=([01])$",
        transcript,
        re.MULTILINE,
    )
    verified = Counter(device for device, _, _ in verification)
    attributes = {
        device: {"managed_memory": int(managed), "memory_pools": int(pools)}
        for device, managed, pools in verification
    }
    statuses = ("pass", "fail", "skip", "timeout", "error")
    required = required_compatibility_cases(model, modules)
    expected = Counter((device, case) for device, case_ids in required.items() for case in case_ids)
    reported = Counter((device, f"{family}/{name}") for device, family, name, _, _ in cases)
    expected_completions = Counter(required.keys())
    expected_verification = Counter(device for device in required if device != STANDALONE)
    complete = (
        reported == expected
        and completed == expected_completions
        and verified == expected_verification
    )
    evidence = {device: {} for device in required}
    rows = []
    for device, family, name, status, seconds in cases:
        case = f"{family}/{name}"
        disposition = case_disposition(case, status, attributes.get(device, {}))
        rows.append((device, family, name, disposition, seconds))
        if device in evidence:
            evidence[device][case] = disposition
    counts = Counter(status for _, _, _, status, _ in cases)
    details = [
        f"### CUDA compatibility ({model}, {profile})",
        "",
        "Completed all cases." if complete else "The guest did not complete the suite.",
        ", ".join(f"{counts[key]} {key}" for key in statuses),
    ]
    if completed != expected_completions:
        details.append(f"Expected one completion per device, got {dict(completed)}.")
    if verified != expected_verification:
        details.append(f"Expected one CUDA visibility check per fabric GPU, got {dict(verified)}.")
    unavailable = [
        f"{device} {name}=0"
        for device, values in sorted(attributes.items())
        for name, value in values.items()
        if value == 0
    ]
    if unavailable:
        details.append("Missing required fabric GPU capabilities: " + ", ".join(unavailable))
    for label, identities in (
        ("Missing cases", expected - reported),
        ("Unexpected cases", reported - expected),
    ):
        if identities:
            details.append(
                f"{label}: "
                + ", ".join(f"`{device} {case}`" for device, case in sorted(identities))
            )
    if rows:
        details += [
            "",
            "| GPU PCI address | Family | Case | Result | Seconds |",
            "| --- | --- | --- | --- | ---: |",
        ]
        details += [
            f"| `{device}` | {family} | `{name}` | {status} | {seconds} |"
            for device, family, name, status, seconds in rows
        ]
    publish_summary("\n".join(details))
    if not complete or unavailable or counts["pass"] != len(cases):
        return None
    return evidence


def report_mig_cuda_compatibility(console, model, profile, branch):
    try:
        transcript = console.read_text(errors="replace")
    except OSError:
        transcript = ""
    lines = [guest_log_message(line) for line in transcript.splitlines()]
    messages = "\n".join(lines)
    cases = re.findall(
        r"^MIG_CUDA_COMPAT_RESULT\t(driver|runtime|cub|ptx)\t([A-Za-z0-9_ -]+)"
        r"\t(pass|fail|skip|timeout|error)\t([0-9]+\.[0-9]+)$",
        messages,
        re.MULTILINE,
    )
    completed = re.findall(
        r"^MIG_CUDA_COMPAT_COMPLETE\tpass=(\d+)\tfail=(\d+)\tskip=(\d+)\ttimeout=(\d+)\terror=(\d+)$",
        messages,
        re.MULTILINE,
    )
    counts = Counter(status for _, _, status, _ in cases)
    statuses = ("pass", "fail", "skip", "timeout", "error")
    expected = case_ids()
    reported = {f"{family}/{name}" for family, name, _, _ in cases}
    complete = (
        bool(expected)
        and reported == expected
        and len(reported) == len(cases)
        and len(completed) == 1
        and tuple(str(counts[key]) for key in statuses) == completed[-1]
    )
    details = [
        f"### MIG CUDA compatibility ({model}, {profile})",
        "",
        "Completed all cases." if complete else "The guest did not complete the suite.",
        ", ".join(f"{counts[key]} {key}" for key in statuses),
    ]
    for label, identities in (
        ("Missing cases", expected - reported),
        ("Unexpected cases", reported - expected),
    ):
        if identities:
            details.append(f"{label}: " + ", ".join(f"`{case}`" for case in sorted(identities)))
    if cases:
        details += ["", "| Family | Case | Result | Seconds |", "| --- | --- | --- | ---: |"]
        details += [
            f"| {family} | `{name}` | {status} | {seconds} |"
            for family, name, status, seconds in cases
        ]
    passed = complete and counts["pass"] == len(cases)
    evidence = None
    device = re.findall(r"^MIG_CUDA_COMPAT_DEVICE\t([^\n]+)$", messages, re.MULTILINE)
    cluster = re.findall(r"^MIG_CUDA_COMPAT_CLUSTER\t(\d+)$", messages, re.MULTILINE)
    parts = device[0].split("\t") if len(device) == 1 else []
    if len(parts) != 4 or len(cluster) != 1:
        passed = False
        details += ["", "Expected one MIG instance identity and one cluster capability result."]
    else:
        mig_uuid, parent_uuid, pci_address, driver_version = parts
        max_width = int(cluster[0])
        passed_cases = {f"{family}/{name}" for family, name, status, _ in cases if status == "pass"}
        if max_width == 0:
            passed_cases.discard("/".join(CLUSTER_CASE))
        evidence = {
            "mig_uuid": mig_uuid,
            "parent_uuid": parent_uuid,
            "parent_pci_address": pci_address,
            "driver_version": driver_version,
            "cluster_max_width": max_width,
            "passed_cases": sorted(passed_cases),
        }
        try:
            validate_mig_compatibility(evidence, branch)
        except ValueError as error:
            passed = False
            details += ["", str(error)]
        else:
            details += [
                "",
                f"Instance: {mig_uuid}. Parent: {parent_uuid} at {pci_address}.",
                f"Driver: {driver_version}.",
                f"Maximum cluster width: {max_width}."
                if max_width
                else "Cluster launch unavailable.",
            ]
    publish_summary("\n".join(details))
    return evidence if passed else None


def run_scenario(args, image, gpu_binary, identity, scratch, output=None):
    modules = None
    if (args.cuda_compatibility_suite or args.cccl_suite) and args.model in FABRIC_MODELS:
        if args.cuda_compatibility_shard is None:
            modules = range(FABRIC_MODELS[args.model].gpus)
        else:
            start = (args.cuda_compatibility_shard - 1) * FABRIC_COMPATIBILITY_SHARD_SIZE
            modules = range(start, start + FABRIC_COMPATIBILITY_SHARD_SIZE)
    with tempfile.TemporaryDirectory(prefix="vm-", dir=scratch) as tmp:
        work = pathlib.Path(tmp)
        console = work / "guest.log"
        inner_console = None
        if args.profile == "vfio-passthrough" and args.model in NESTED_CUDA_PCI_IDS:
            if directory := os.environ.get("VM_CONSOLE_DIR"):
                inner_console = pathlib.Path(directory).resolve() / f"{work.name}-inner.log"
            else:
                inner_console = work / "inner.log"
        cuda_console = inner_console or console
        mig_compatibility = args.mig and args.cuda_compatibility_suite is not None
        start = time.monotonic()
        try:
            sample_gpus = run(
                work,
                image,
                gpu_binary,
                identity,
                args.model,
                args.profile == "driver",
                args.nccl_ranks or 2,
                args.upstream_cuda_test,
                args.cuda_compatibility_suite,
                driver_branch=args.driver_branch,
                check_mig=args.mig,
                output=output,
                inner_console=inner_console,
                compatibility_modules=modules or (),
                cccl_suite=args.cccl_suite,
                cccl_minutes=args.cccl_minutes or 0,
                cccl_fabric_all_gpus=args.cccl_fabric_all_gpus,
                cccl_guest_memory_mib=args.cccl_guest_memory_mib,
                cccl_lit_workers=args.cccl_lit_workers,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            if isinstance(error, GuestPhaseTimeout):
                console = error.console
            report_failure(console, args, error, inner_console=inner_console)
            if args.cuda_compatibility_suite:
                report_cuda_compatibility(cuda_console, args.model, args.profile, modules)
            if mig_compatibility:
                report_mig_cuda_compatibility(
                    cuda_console, args.model, args.profile, args.driver_branch
                )
            raise
        finally:
            if args.cccl_suite and inner_console is not None and inner_console.is_file():
                # The outer VM's console does not include the inner test report.
                for line in map(
                    guest_log_message, inner_console.read_text(errors="replace").splitlines()
                ):
                    if line.startswith(("CCCL_SUITE_", "CCCL_CTEST_CASE\t", "CCCL_LIT_CASE\t")):
                        print(line, file=output)
            if args.model == "gb202" and not (
                args.upstream_cuda_test or args.cuda_compatibility_suite or args.cccl_suite
            ):
                report_gb202_timing(console, args.profile, time.monotonic() - start)
        compatibility = None
        if args.cuda_compatibility_suite:
            compatibility = report_cuda_compatibility(
                cuda_console, args.model, args.profile, modules
            )
            if compatibility is None:
                raise RuntimeError("guest VM did not report a passing CUDA compatibility suite")
        mig_evidence = None
        if mig_compatibility:
            mig_evidence = report_mig_cuda_compatibility(
                cuda_console, args.model, args.profile, args.driver_branch
            )
            if not mig_evidence:
                raise RuntimeError("guest VM did not report a passing MIG CUDA compatibility suite")
        upstream = [test.name for test in args.upstream_cuda_test]
        results = []
        if args.cccl_suite:
            result = acceptance_scenario(args.model, args.driver_branch, args.profile, mig=args.mig)
            result["cccl"] = cccl_evidence(cuda_console)
            return [result]
        if args.model in FABRIC_MODELS and upstream:
            results.extend(
                acceptance_scenario(
                    args.model,
                    args.driver_branch,
                    args.profile,
                    ranks=args.nccl_ranks or 2,
                    upstream=(test,),
                )
                for test in upstream
                if test in UPSTREAM_NCCL_TESTS
            )
            results.extend(
                acceptance_scenario(
                    args.model,
                    args.driver_branch,
                    args.profile,
                    upstream=UPSTREAM_CUDA_SAMPLES,
                    upstream_gpu=address,
                )
                for address in sample_gpus
            )
        elif upstream or compatibility is None:
            results.append(
                acceptance_scenario(
                    args.model,
                    args.driver_branch,
                    args.profile,
                    ranks=args.nccl_ranks or 2,
                    upstream=upstream,
                    mig=args.mig and not upstream,
                )
            )
        if args.mig and upstream:
            results.append(
                acceptance_scenario(
                    args.model,
                    args.driver_branch,
                    args.profile,
                    upstream=upstream,
                    mig=True,
                )
            )
        if compatibility is not None:
            result = acceptance_scenario(
                args.model,
                args.driver_branch,
                args.profile,
                ranks=args.nccl_ranks or 2,
                compatibility=compatibility,
                mig=args.mig,
            )
            if mig_compatibility:
                result["mig_compatibility"] = mig_evidence
            results.append(result)
        return results


def run_driver_and_vfio(args, image, gpu_binary, identity, scratch):
    label = args.model.upper()
    profiles = ("driver", "vfio-passthrough")
    start = time.monotonic()
    failures = {}
    completed = []
    # Both fixtures open the same verified backing image read-only. Each needs
    # its own QEMU working directory (sockets, overlay, seed and serial log).
    with (
        tempfile.TemporaryDirectory(prefix=f"{args.model}-", dir=scratch) as logs,
        contextlib.ExitStack() as stack,
        ThreadPoolExecutor(max_workers=len(profiles)) as executor,
    ):
        pending = {}
        for profile in profiles:
            scenario = argparse.Namespace(
                **dict(vars(args), profile=profile, mig=args.mig and profile == "driver"),
            )
            path = pathlib.Path(logs) / f"{profile}.log"
            output = stack.enter_context(path.open("w"))
            future = executor.submit(
                run_scenario, scenario, image, gpu_binary, identity, scratch, output
            )
            pending[future] = profile, path

        for future in as_completed(pending):
            profile, path = pending[future]
            print(f"\n=== {label} {profile} ===", flush=True)
            with path.open(errors="replace") as log:
                shutil.copyfileobj(log, sys.stdout)
            sys.stdout.flush()
            if error := future.exception():
                failures[profile] = error
                print(f"{label} {profile} failed: {error}", file=sys.stderr)
            else:
                completed.extend(future.result())

    publish_summary(f"{label} parallel acceptance wall time: {time.monotonic() - start:.2f} s")
    if failures:
        raise RuntimeError(f"{label} acceptance failed: {', '.join(failures)}") from next(
            iter(failures.values())
        )
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-only", action="store_true", help="validate test options without starting a VM"
    )
    parser.add_argument(
        "image", type=pathlib.Path, nargs="?", help="Ubuntu 26.04 minimal amd64 qcow2 image"
    )
    parser.add_argument(
        "--gpu-binary", type=pathlib.Path, help="path to the virtual-gpu executable"
    )
    parser.add_argument(
        "--profile", choices=("driver", "vfio-passthrough", "driver-and-vfio"), default="driver"
    )
    parser.add_argument("--model", choices=(*DRIVER_MODELS, "pci"), default="gb202")
    parser.add_argument(
        "--driver-branch",
        choices=DRIVER_BRANCHES,
        default="620",
        help="stock NVIDIA driver branch (default: 620)",
    )
    parser.add_argument(
        "--nccl-ranks",
        type=int,
        choices=NCCL_RANKS,
        help="NCCL ranks for a fabric guest (default: 2)",
    )
    upstream_test_names = ", ".join(UPSTREAM_CUDA_TEST_MODELS)
    parser.add_argument(
        "--upstream-cuda-test",
        type=pathlib.Path,
        action="append",
        default=[],
        help=f"path to a built upstream test (repeatable): {upstream_test_names}",
    )
    parser.add_argument(
        "--cuda-compatibility-suite",
        type=pathlib.Path,
        help="path to a built CUDA compatibility archive",
    )
    parser.add_argument(
        "--cccl-suite", type=pathlib.Path, help="path to a built upstream CCCL replay archive"
    )
    parser.add_argument(
        "--cccl-minutes", type=int, help="additional VM time in minutes per CCCL replay"
    )
    parser.add_argument(
        "--cccl-guest-memory-mib", type=int, help="system RAM in MiB for a CCCL replay guest"
    )
    parser.add_argument(
        "--cccl-lit-workers",
        type=int,
        help="parallel libcu++ lit workers per CCCL replay (default: 1)",
    )
    parser.add_argument(
        "--cccl-fabric-all-gpus",
        action="store_true",
        help="run the CCCL archive once with all fabric GPUs visible",
    )
    parser.add_argument(
        "--cuda-compatibility-shard",
        type=int,
        choices=range(1, FABRIC_COMPATIBILITY_SHARDS + 1),
        help="run one two-GPU group of an eight-GPU fabric on R580",
    )
    parser.add_argument(
        "--mig",
        action="store_true",
        help="check the MIG lifecycle and run selected CUDA tests on the instance",
    )
    parser.add_argument("--vendor", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--device", type=lambda x: pci_hex(x, 4))
    parser.add_argument("--class-code", type=lambda x: pci_hex(x, 6))
    args = parser.parse_args()
    driver = args.profile == "driver"
    if args.profile == "driver-and-vfio" and args.model not in NESTED_CUDA_PCI_IDS:
        parser.error("the driver-and-vfio profile requires a standalone CUDA GPU model")
    if driver and args.model == "pci":
        parser.error("the driver profile requires a stock-driver device model")
    if not driver and args.model not in (*NESTED_CUDA_PCI_IDS, "pci"):
        parser.error(f"the {args.model} model supports the driver profile")
    if args.driver_branch not in driver_branches(args.model):
        parser.error("R580 requires an NVIDIA device or fabric test supported on that branch")
    if args.nccl_ranks is not None:
        fabric = FABRIC_MODELS.get(args.model)
        if fabric is None:
            parser.error("--nccl-ranks requires a fabric model")
        if args.nccl_ranks > fabric.gpus:
            parser.error(f"the {args.model} model supports at most {fabric.gpus} NCCL ranks")
    if args.model != "pci" and any((args.vendor, args.device, args.class_code)):
        parser.error(f"the {args.model} model supplies its own PCI identity")
    cuda_profile = driver or args.model in NESTED_CUDA_PCI_IDS
    upstream_cuda_tests = args.upstream_cuda_test
    if len({test.name for test in upstream_cuda_tests}) != len(upstream_cuda_tests):
        parser.error("specify each upstream CUDA test at most once")
    for test in upstream_cuda_tests:
        models = UPSTREAM_CUDA_TEST_MODELS.get(test.name)
        if models is None:
            parser.error(f"--upstream-cuda-test requires one of: {upstream_test_names}")
        if not cuda_profile or args.model not in models:
            parser.error(f"{test.name} requires a CUDA profile with one of: {', '.join(models)}")
    if args.model in FABRIC_MODELS:
        samples = {test.name for test in upstream_cuda_tests}.intersection(UPSTREAM_CUDA_SAMPLES)
        if samples and len(samples) != len(UPSTREAM_CUDA_SAMPLES):
            parser.error(
                "fabric CUDA samples require both deviceQuery and vectorAdd to verify GPU identity"
            )
    if args.cuda_compatibility_suite:
        compatibility_models = (*STANDALONE_GPU_MODELS, *FABRIC_MODELS)
        if not cuda_profile or args.model not in compatibility_models:
            parser.error(
                f"--cuda-compatibility-suite requires a CUDA profile with one of: {', '.join(compatibility_models)}"
            )
    if args.cccl_suite:
        if not cuda_profile or args.model not in (*STANDALONE_GPU_MODELS, *FABRIC_MODELS):
            parser.error("--cccl-suite requires a CUDA driver or nested profile")
        if args.cuda_compatibility_suite or upstream_cuda_tests:
            parser.error("--cccl-suite runs in its own acceptance VM")
        if args.cccl_minutes is None or args.cccl_minutes <= 0:
            parser.error("--cccl-suite requires a positive --cccl-minutes")
        if args.cccl_guest_memory_mib is not None and args.cccl_guest_memory_mib <= 0:
            parser.error("--cccl-guest-memory-mib must be positive")
        if args.cccl_lit_workers is not None and args.cccl_lit_workers <= 0:
            parser.error("--cccl-lit-workers must be positive")
    elif args.cccl_minutes is not None:
        parser.error("--cccl-minutes requires --cccl-suite")
    elif args.cccl_guest_memory_mib is not None:
        parser.error("--cccl-guest-memory-mib requires --cccl-suite")
    elif args.cccl_lit_workers is not None:
        parser.error("--cccl-lit-workers requires --cccl-suite")
    if args.cccl_fabric_all_gpus and (not args.cccl_suite or args.model not in FABRIC_MODELS):
        parser.error("--cccl-fabric-all-gpus requires --cccl-suite on a fabric model")
    if args.cuda_compatibility_shard is not None and (
        not args.cuda_compatibility_suite
        or args.driver_branch != "580"
        or args.model not in FABRIC_MODELS
        or FABRIC_MODELS[args.model].gpus
        != FABRIC_COMPATIBILITY_SHARDS * FABRIC_COMPATIBILITY_SHARD_SIZE
    ):
        parser.error(
            "--cuda-compatibility-shard requires the compatibility suite on an eight-GPU R580 fabric"
        )
    if args.mig and (args.profile == "vfio-passthrough" or args.model not in MIG_MODELS):
        parser.error(f"--mig requires a direct driver test with one of: {', '.join(MIG_MODELS)}")
    if args.validate_only:
        return
    if args.image is None or args.gpu_binary is None:
        parser.error("image and --gpu-binary are required to run the test")
    for test in upstream_cuda_tests:
        if not test.is_file() or not os.access(test, os.X_OK):
            parser.error(f"--upstream-cuda-test is not an executable file: {test}")
    if args.cuda_compatibility_suite and not args.cuda_compatibility_suite.is_file():
        parser.error(f"--cuda-compatibility-suite is not a file: {args.cuda_compatibility_suite}")
    if args.cccl_suite and not args.cccl_suite.is_file():
        parser.error(f"--cccl-suite is not a file: {args.cccl_suite}")
    identity = NESTED_CUDA_PCI_IDS.get(
        args.model,
        (args.vendor or "10de", args.device or "1ff2", args.class_code or "030200"),
    )
    image = args.image.resolve(strict=True)
    gpu_binary = args.gpu_binary.resolve(strict=True)
    scratch = ROOT / ".work"
    if args.profile == "driver-and-vfio":
        results = run_driver_and_vfio(args, image, gpu_binary, identity, scratch)
    else:
        results = run_scenario(args, image, gpu_binary, identity, scratch)
    if result_path := os.environ.get("VIRTUAL_GPU_ACCEPTANCE_RESULT"):
        pathlib.Path(result_path).write_text(
            json.dumps(
                {
                    "revision": os.environ["GITHUB_SHA"],
                    "scenarios": results,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    try:
        main()
    except FirstPciTimeout:
        # The workflow can hand this case off only after normal outer QEMU exit.
        raise SystemExit(os.EX_TEMPFAIL)
