"""Wait for a guest-initiated shutdown inside the disposable libvirt host."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


class FirstPciTimeout(RuntimeError):
    """The shorter CI budget for the first GPU PCI cycle expired."""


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


def report_domain_stats(domain, timeout):
    """Log the pre-destroy snapshot and verify VIR_DOMAIN_RUNNING."""
    try:
        stats = subprocess.check_output(
            ["virsh", "domstats", "--state", "--vcpu", domain],
            text=True,
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError) as error:
        print(f"Could not confirm domain state before cleanup: {error}", file=sys.stderr)
        return False
    print(stats, end="", file=sys.stderr)
    # state.state is the numeric virDomainState, independent of vCPU states.
    states = [
        line.strip() for line in stats.splitlines() if line.lstrip().startswith("state.state=")
    ]
    return states == ["state.state=1"]


def wait_for_domain(
    domain,
    console,
    deadline,
    exit_timeout,
    *,
    cycle=None,
    detect_boot_failure=None,
    first_pci_seconds=None,
):
    started = uptime()
    # Only the shared VFIO workflow supplies this checkpoint. The original
    # scenario budget can expire first, in which case retrying is inappropriate.
    wait_until = deadline
    if cycle == 1 and first_pci_seconds is not None:
        wait_until = min(deadline, started + first_pci_seconds)
    phase = "console_unavailable"
    poweroff = None
    state = "timed out"
    try:
        while (remaining := wait_until - uptime()) > 0:
            result = subprocess.run(
                ["virsh", "domstate", domain, "--reason"],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                timeout=remaining,
                env={**os.environ, "LC_ALL": "C"},
            )
            observed = uptime()
            if observed >= wait_until:
                if not result.stdout.startswith("running"):
                    state = "domain not running at deadline"
                break
            if poweroff is None:
                phase = guest_phase(console, detect_boot_failure)
                if phase in {
                    "boot mount failed",
                    "required filesystem failed",
                    "systemd manager startup failed",
                }:
                    state = phase
                    break
                if phase == "poweroff_requested":
                    poweroff = observed
                    deadline = min(deadline, poweroff + exit_timeout)
                    wait_until = min(wait_until, deadline)
            if result.stdout.startswith("shut off"):
                state = result.stdout.strip()
                break
            time.sleep(max(0, min(1, wait_until - uptime())))
    except subprocess.TimeoutExpired:
        print("Timed out querying the libvirt domain state")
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
    if outcome == "shutdown":
        return True

    # The last poll can time out at the checkpoint. Use the same snapshot
    # we collect before destroy, never the last successful poll, for retries.
    checkpoint = outcome == "timed_out" and wait_until <= finished < deadline
    # Bound cleanup diagnostics by the exit window. A retry must also fit
    # within the original scenario and poweroff deadlines.
    timeout = min(exit_timeout, deadline - finished) if checkpoint else exit_timeout
    running = report_domain_stats(domain, timeout)
    if checkpoint and running and uptime() < deadline:
        raise FirstPciTimeout()
    return False


def main():
    # These verified public helpers are installed with the outer VM's seed.
    import vm_cpu_profiles
    import vm_test
    from qemu_shutdown import QEMU_EXIT_TIMEOUT_SECONDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--vcpus", type=int, required=True)
    parser.add_argument("console", type=Path)
    scenario = parser.add_mutually_exclusive_group(required=True)
    scenario.add_argument("--pci-cycle", type=int, choices=(1, 2))
    scenario.add_argument("--cuda-timeout", type=int)
    args = parser.parse_args()

    def virsh(*arguments):
        return subprocess.check_output(
            ["virsh", *arguments], text=True, env={**os.environ, "LC_ALL": "C"}
        )

    if args.cuda_timeout:
        vm_test.overlay(
            args.directory / "cuda-base.qcow2", args.directory / "cuda.qcow2", size="8G"
        )
    # Keep the definition until we have verified the exit reason.
    virsh("define", str(args.directory / "domain.xml"))
    try:
        try:
            vm_test.start_domain(
                virsh, args.domain, vm_cpu_profiles.require_domain, args.vcpus, paused=True
            )
        except Exception:
            if args.cuda_timeout:
                print("VFIO_NESTED_CUDA_STATE=start failed", flush=True)
            report_domain_stats(args.domain, QEMU_EXIT_TIMEOUT_SECONDS)
            raise
        if args.cuda_timeout:
            print("VFIO_NESTED_CUDA_STARTED", flush=True)
        return wait_for_scenario(args, QEMU_EXIT_TIMEOUT_SECONDS)
    finally:
        # A cleanup error supersedes a retryable first PCI timeout.
        vm_test.remove_domain(virsh, args.domain)


def wait_for_scenario(args, exit_timeout):
    # Leave one exit window for VFIO reattachment and outer poweroff. The
    # runner enforces the original hard limit independently of guest clocks.
    deadline = int(os.environ["VIRTUAL_GPU_OUTER_TIMEOUT"]) - exit_timeout
    detector = None
    if args.pci_cycle:
        deadline = min(deadline, int(os.environ["VIRTUAL_GPU_PCI_TIMEOUT"]))
    else:
        from systemd_boot_failure import detect_boot_failure

        detector = detect_boot_failure
        deadline = min(deadline, uptime() + args.cuda_timeout)
    checkpoint = os.environ.get("VIRTUAL_GPU_FIRST_PCI_SECONDS")
    return wait_for_domain(
        args.domain,
        args.console,
        deadline,
        exit_timeout,
        cycle=args.pci_cycle,
        detect_boot_failure=detector,
        first_pci_seconds=int(checkpoint) if checkpoint else None,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(0 if main() else 1)
    except FirstPciTimeout:
        raise SystemExit(os.EX_TEMPFAIL)
