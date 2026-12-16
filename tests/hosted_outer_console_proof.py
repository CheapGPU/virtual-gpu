"""Exercise the real QEMU serial stream through the GitHub acceptance action."""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


CHECKPOINT = "OUTER_VM_CONSOLE_CHECKPOINT_294"
VALUE = "synthetic-outer-console-proof-value-294"
PAYLOAD = json.dumps({"event": CHECKPOINT, "password": VALUE})


def seed_outer_console(config):
    mode = os.environ.get("OUTER_CONSOLE_PROOF")
    if mode:
        config["runcmd"].insert(0, f"printf '%s\\n' {shlex.quote(PAYLOAD)} > /dev/ttyS0")
    if mode == "timeout":
        # The outer guest stays up until the host has taken the deadline.
        config["runcmd"].insert(1, "sleep 8")


def run_qemu(command, *, cwd, stdout, stderr, timeout, check):
    if os.environ.get("OUTER_CONSOLE_PROOF") != "timeout":
        return subprocess.run(command, cwd=cwd, stdout=stdout, stderr=stderr, timeout=timeout, check=check)
    serial_log = cwd / "guest.log"
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, cwd=cwd, stdout=stdout, stderr=stderr) as vm:
        try:
            while vm.poll() is None and time.monotonic() < deadline:
                if serial_log.exists() and PAYLOAD.encode() in serial_log.read_bytes():
                    print("Outer guest checkpoint reached the runner.", flush=True)
                    vm.wait(timeout=1)
                    raise RuntimeError("The outer guest exited before its forced deadline")
                time.sleep(0.1)
            raise RuntimeError("The outer guest checkpoint did not arrive")
        finally:
            if vm.poll() is None:
                vm.kill()


def verify(mode, log):
    if VALUE in log:
        raise SystemExit("The job log exposed the synthetic console value.")
    for line in log.splitlines():
        if CHECKPOINT in line and "{" in line:
            try:
                event, _ = json.JSONDecoder().raw_decode(line[line.index("{"):])
            except ValueError:
                continue
            if event == {"event": CHECKPOINT, "password": "[REDACTED]"}:
                break
    else:
        raise SystemExit("The job log did not contain the redacted outer checkpoint.")
    expected = "Host process timed out after 1 seconds" if mode == "timeout" else "GPU_VFIO_TEST_RESULT=0"
    if expected not in log:
        raise SystemExit(f"The job log did not preserve the VM result for {mode}.")
    print(f"{mode}: the GitHub log preserved the VM result and redacted the outer console.")


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]).read_text(errors="replace"))
