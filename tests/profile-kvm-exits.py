"""Measure the first 120 seconds of KVM exit handling for a test domain."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
from threading import Timer


SAMPLE_SECONDS = 120


def finish_recording(recorder):
    if recorder.poll() is None:
        recorder.send_signal(signal.SIGINT)
    try:
        recorder.wait(timeout=10)
    except subprocess.TimeoutExpired:
        recorder.kill()
        recorder.wait()


def begin_recording(resources, pid, recording, diagnostics):
    input_fd, output_fd = os.pipe()
    control_input = resources.enter_context(os.fdopen(input_fd, "rb", buffering=0))
    control_output = resources.enter_context(os.fdopen(output_fd, "wb", buffering=0))
    input_fd, output_fd = os.pipe()
    ack_input = resources.enter_context(os.fdopen(input_fd, "rb", buffering=0))
    ack_output = resources.enter_context(os.fdopen(output_fd, "wb", buffering=0))
    output = resources.enter_context(diagnostics.open("w"))
    child_descriptors = (control_input.fileno(), ack_output.fileno())
    recorder = subprocess.Popen(
        ["perf", "kvm", "stat", "record", "-p", str(pid), "-m", "1M",
         "-D", "-1", "--control", f"fd:{child_descriptors[0]},{child_descriptors[1]}",
         "-o", recording],
        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, pass_fds=child_descriptors,
    )
    resources.callback(finish_recording, recorder)
    control_input.close()
    ack_output.close()
    control_output.write(b"enable\n")
    if not select.select([ack_input], [], [], 5)[0] or ack_input.read(32).rstrip(b"\0\n") != b"ack":
        raise OSError("perf did not acknowledge the trace enable request")
    return recorder


def record_wait(domain, scenario, wait_args, output):
    label = f"pci-{wait_args[-1]}" if scenario == "pci" else scenario
    print(f"KVM_VMEXIT begin phase={label} window_seconds={SAMPLE_SECONDS}", flush=True)
    recording = output / "perf.data"
    diagnostics = output / "perf.log"
    with ExitStack() as resources:
        try:
            pid = int(Path(f"/run/libvirt/qemu/{domain}.pid").read_text())
            recorder = begin_recording(resources, pid, recording, diagnostics)
        except (OSError, ValueError) as exc:
            resources.close()
            print(f"KVM_VMEXIT unavailable phase={label}: {exc}", flush=True)
        else:
            # Close the trace after the startup window even when boot is still in progress.
            stop = Timer(SAMPLE_SECONDS, recorder.send_signal, args=(signal.SIGINT,))
            stop.daemon = True
            stop.start()
            resources.callback(stop.cancel)

        started = subprocess.run(["virsh", "resume", domain], check=False)
        if started.returncode:
            if scenario == "cuda":
                print("VFIO_NESTED_CUDA_STATE=start failed", flush=True)
            return started.returncode
        if scenario == "cuda":
            print("VFIO_NESTED_CUDA_STARTED", flush=True)
        result = subprocess.run(
            [sys.executable, "/root/wait_for_domain.py", domain, *wait_args], check=False,
        )

    if diagnostics.exists():
        print(diagnostics.read_text(errors="replace"), end="", flush=True)
    if recording.exists():
        for event in ("vmexit", "ioport"):
            print(f"KVM_PERF_REPORT phase={label} event={event}", flush=True)
            report = subprocess.run(
                ["perf", "kvm", "-i", recording, "stat", "report", "--stdio", f"--event={event}"],
                check=False,
            )
            if report.returncode:
                print(f"KVM_PERF_REPORT failed phase={label} event={event}", flush=True)
    print(f"KVM_VMEXIT end phase={label}", flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("scenario", choices=("pci", "cuda"))
    parser.add_argument("wait_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="kvm-exits.") as output:
        return record_wait(args.domain, args.scenario, args.wait_args, Path(output))


if __name__ == "__main__":
    sys.exit(main())
