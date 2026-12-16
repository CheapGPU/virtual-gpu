"""One-shot hosted proof of nested VFIO console capture on an outer deadline."""

import importlib.util
import json
import pathlib
import shlex
import subprocess
import sys
import time
from unittest.mock import patch


ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECKPOINT = "VFIO_TIMEOUT_HOSTED_CHECKPOINT"
SYNTHETIC_VALUE = "synthetic-hosted-vfio-private-value-286"
PAYLOAD = json.dumps({"event": CHECKPOINT, "password": SYNTHETIC_VALUE})
run = subprocess.run


def run_with_test_deadline(command, *args, **kwargs):
    if command[0] == "xorriso" and command[command.index("-o") + 1] == "inner-seed.iso":
        seed = pathlib.Path(kwargs["cwd"]) / "user-data"
        cloud_config = json.loads(seed.read_text().split("\n", 1)[1])
        # Arm the deadline only after the checkpoint crossed the real inner UART.
        cloud_config["runcmd"].insert(0, f"printf '%s\\n' {shlex.quote(PAYLOAD)} > /dev/ttyS0; sleep 8")
        seed.write_text("#cloud-config\n" + json.dumps(cloud_config))
    if command[0] != "qemu-system-x86_64":
        return run(command, *args, **kwargs)

    serial_argument, = (option for option in command if option.startswith("file:") and option.endswith("-inner.log"))
    console = pathlib.Path(serial_argument.removeprefix("file:"))
    deadline = time.monotonic() + kwargs["timeout"]
    with subprocess.Popen(command, cwd=kwargs["cwd"], stdout=kwargs["stdout"], stderr=kwargs["stderr"]) as vm:
        try:
            while vm.poll() is None and time.monotonic() < deadline:
                if console.exists() and PAYLOAD.encode() in console.read_bytes():
                    print("Inner guest checkpoint reached the runner before the deadline.", flush=True)
                    vm.wait(timeout=1)
                    raise RuntimeError("Outer VM exited before its injected deadline")
                time.sleep(0.1)
            raise RuntimeError("Inner guest checkpoint was not captured")
        finally:
            if vm.poll() is None:
                vm.kill()
                vm.wait()


def verify_log(file):
    log = file.read_text(errors="replace")
    if SYNTHETIC_VALUE in log:
        raise SystemExit("The GitHub log exposed the synthetic credential")
    if "Host process timed out after 1 seconds" not in log:
        raise SystemExit("The GitHub log is missing the outer deadline result")
    for line in log.splitlines():
        if CHECKPOINT not in line or "{" not in line:
            continue
        try:
            event = json.loads(line[line.find("{"):])
        except ValueError:
            continue
        if event == {"event": CHECKPOINT, "password": "[REDACTED]"}:
            print("The GitHub job log retained the inner checkpoint and masked its synthetic credential.")
            return
    raise SystemExit("The GitHub log is missing the redacted inner guest checkpoint")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "verify-log":
        verify_log(pathlib.Path(sys.argv[2]))
    else:
        sys.path.insert(0, str(ROOT / "tests"))
        spec = importlib.util.spec_from_file_location("run_libvirt", ROOT / "tests/run-libvirt.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with patch.object(runner.subprocess, "run", run_with_test_deadline):
            runner.main()
