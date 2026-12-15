"""Forward GitHub Action inputs to the test runner."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    inputs = json.loads(os.environ["VIRTUAL_GPU_ACTION_INPUTS"])
    options = {
        "profile": "profile",
        "model": "model",
        "nccl-ranks": "nccl-ranks",
        "driver-branch": "driver-branch",
        "vendor-id": "vendor",
        "device-id": "device",
        "class-code": "class-code",
    }
    flags = []
    for name, option in options.items():
        if name in inputs and (inputs[name] != "" or name in {"profile", "model"}):
            flags.append(f"--{option}={inputs[name]}")
    mig = inputs.get("mig", "false")
    if mig not in ("true", "false"):
        parser.error("mig must be true or false")
    if mig == "true":
        flags.append("--mig")
    root = Path(__file__).resolve().parents[1]
    if args.validate_only:
        runner = str(root / "tests/run-libvirt.py")
        os.execv(sys.executable, [sys.executable, runner, "--validate-only", *flags])
    script = str(root / "scripts/smoke-test.sh")
    os.execv(script, [script, "--gpu-binary", str(root / "build/virtual-gpu"), *flags])


if __name__ == "__main__":
    main()
