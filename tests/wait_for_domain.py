"""Wait for a guest-initiated shutdown inside the disposable libvirt host."""

import argparse
import os
from pathlib import Path
import subprocess
import time


def uptime():
    # Both PCI cycles and CUDA run in the same Linux host. Its boot clock
    # includes setup time even across separate invocations of this script.
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def guest_phase(console, detect_boot_failure):
    try:
        log = console.read_bytes()
    except FileNotFoundError:
        return "console_unavailable"
    if detect_boot_failure is not None:
        if b"VFIO_NESTED_CUDA_POWEROFF_REQUESTED" in log:
            return "poweroff_requested"
        return detect_boot_failure(console) or "running"

    if b"VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED" in log:
        return "poweroff_requested"
    if b"VFIO_TEST_CARD_GUEST_FOUND " in log:
        return "pci_device_found"
    if b"VFIO_TEST_CARD_GUEST_INIT_STARTED" in log:
        return "init_started"
    if b"Linux version " in log:
        return "kernel_boot"
    return "early_console" if log else "console_unavailable"


def wait_for_domain(domain, console, deadline, exit_timeout, *, cycle=None, detect_boot_failure=None,
                    observe_init_since=None):
    started = uptime()
    phase = "console_unavailable"
    poweroff = None
    init_observed = None
    state = "timed out"
    try:
        while (remaining := deadline - uptime()) > 0:
            result = subprocess.run(
                ["virsh", "domstate", domain, "--reason"], check=True, text=True,
                stdout=subprocess.PIPE, timeout=remaining, env={**os.environ, "LC_ALL": "C"},
            )
            observed = uptime()
            if observed >= deadline:
                break
            if poweroff is None:
                phase = guest_phase(console, detect_boot_failure)
                if observe_init_since is not None and init_observed is None and phase in {
                    "init_started", "pci_device_found", "poweroff_requested",
                }:
                    init_observed = observed - observe_init_since
                if phase in {"boot mount failed", "required filesystem failed", "systemd manager startup failed"}:
                    state = phase
                    break
                if phase == "poweroff_requested":
                    poweroff = observed
                    deadline = min(deadline, poweroff + exit_timeout)
            if result.stdout.startswith("shut off"):
                state = result.stdout.strip()
                break
            time.sleep(max(0, min(1, deadline - uptime())))
    except subprocess.TimeoutExpired:
        state = "timed out"
    except subprocess.CalledProcessError:
        state = "unavailable"
    except OSError:
        state = "boot detection failed"

    if state == "timed out":
        outcome = "timed_out"
        if poweroff is not None:
            state = "shutdown timed out"
    elif state == "shut off (shutdown)":
        outcome = "shutdown"
    else:
        outcome = "failed"
        print(f"Guest did not complete normally: {state}")
    finished = uptime()
    exit_wait = "unobserved" if poweroff is None else f"{finished - poweroff:.2f}"
    timing = f"elapsed_seconds={finished - started:.2f} shutdown_seconds={exit_wait}"
    if cycle:
        print(f"VFIO_TEST_CARD_WAIT cycle={cycle} outcome={outcome} last_phase={phase} {timing}")
    else:
        print(f"VFIO_NESTED_CUDA_WAIT outcome={outcome} {timing}")
        print(f"VFIO_NESTED_CUDA_STATE={state}")
    if observe_init_since is not None:
        seconds = "not_observed" if init_observed is None else f"{init_observed:.2f}"
        print(f"OUTER_TOPOLOGY_INIT elapsed_seconds={seconds} last_phase={phase} outcome={outcome}")
    return outcome == "shutdown"


def main():
    # These verified public helpers are installed with the outer VM's seed.
    from qemu_shutdown import QEMU_EXIT_TIMEOUT_SECONDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("console", type=Path)
    scenario = parser.add_mutually_exclusive_group(required=True)
    scenario.add_argument("--pci-cycle", type=int, choices=(1, 2))
    scenario.add_argument("--cuda-timeout", type=int)
    parser.add_argument("--observe-init-since", type=float)
    args = parser.parse_args()
    if args.observe_init_since is not None and args.pci_cycle is None:
        parser.error("--observe-init-since requires a PCI cycle")
    # Leave one exit window for VFIO reattachment and outer poweroff. The
    # runner enforces the original hard limit independently of guest clocks.
    deadline = int(os.environ["VIRTUAL_GPU_OUTER_TIMEOUT"]) - QEMU_EXIT_TIMEOUT_SECONDS
    detector = None
    if args.pci_cycle:
        deadline = min(deadline, int(os.environ["VIRTUAL_GPU_PCI_TIMEOUT"]))
    else:
        from systemd_boot_failure import detect_boot_failure

        detector = detect_boot_failure
        deadline = min(deadline, uptime() + args.cuda_timeout)
    return wait_for_domain(args.domain, args.console, deadline, QEMU_EXIT_TIMEOUT_SECONDS,
                           cycle=args.pci_cycle, detect_boot_failure=detector,
                           observe_init_since=args.observe_init_since)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
