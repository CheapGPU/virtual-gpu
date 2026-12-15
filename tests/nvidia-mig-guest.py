"""Exercise the stock NVIDIA MIG lifecycle in a disposable guest."""

import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


GPU_INSTANCE_PROFILE = re.compile(r"^\|\s*0\s+MIG (\S+)\s+(\d+)\s+([1-9]\d*)\s*/", re.MULTILINE)
MIG_DEVICE = re.compile(
    r"^\s+MIG (\S+)\s+Device\s+\d+:\s+\(UUID: (MIG-[\da-fA-F-]+)\)$", re.MULTILINE,
)


def nvidia_smi(*arguments):
    result = subprocess.run(
        ["nvidia-smi", *arguments], capture_output=True, text=True, timeout=30,
    )
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    return result.stdout


def require_mode(expected):
    mode = nvidia_smi(
        "-i", "0", "--query-gpu=mig.mode.current,mig.mode.pending", "--format=csv,noheader",
    ).strip()
    if mode != f"{expected}, {expected}":
        raise RuntimeError(f"Expected current and pending MIG mode {expected}, got {mode!r}")


def remove_instances():
    try:
        nvidia_smi("mig", "-i", "0", "-dci")
    finally:
        nvidia_smi("mig", "-i", "0", "-dgi")
    if MIG_DEVICE.search(nvidia_smi("-L")):
        raise RuntimeError("MIG device is still listed after destroying its instances")
    print("MIG_INSTANCES_REMOVED")


def disable_mig():
    nvidia_smi("-i", "0", "-mig", "0")
    require_mode("Disabled")
    print("MIG_MODE_RESTORED")


def main(model):
    cuda_test = Path(__file__).with_name("nvidia-cuda-guest.py")
    if model == "rtx-pro-6000-workstation":
        display = nvidia_smi("-i", "0", "--query-gpu=display_active", "--format=csv,noheader").strip()
        if display != "Disabled":
            raise RuntimeError(f"Expected an inactive display on the MIG Workstation, got {display!r}")
    require_mode("Disabled")
    nvidia_smi("-i", "0", "-mig", "1")
    with ExitStack() as cleanup:
        cleanup.callback(disable_mig)
        require_mode("Enabled")

        profiles = nvidia_smi("mig", "-i", "0", "-lgip")
        profile = GPU_INSTANCE_PROFILE.search(profiles)
        if profile is None:
            raise RuntimeError("No available GPU instance profile on GPU 0")
        profile_name, profile_id, _ = profile.groups()
        cleanup.callback(remove_instances)
        nvidia_smi("mig", "-i", "0", "-cgi", profile_id, "-C")
        devices = MIG_DEVICE.findall(nvidia_smi("-L"))
        if len(devices) != 1 or devices[0][0] != profile_name:
            raise RuntimeError(f"Expected one MIG {profile_name} device, got {devices!r}")

        _, uuid = devices[0]
        capability_root = Path("/proc/driver/nvidia/capabilities")
        capabilities = list(capability_root.glob("gpu*/mig/gi*/ci*/access"))
        if len(capabilities) != 1:
            raise RuntimeError(f"Expected one compute-instance capability, got {capabilities!r}")
        capability = capabilities[0]
        subprocess.run(
            ["nvidia-modprobe", "-f", capability.parent.parent / "access", "-f", capability],
            check=True, timeout=30,
        )
        subprocess.run(
            [sys.executable, "-u", cuda_test, model, uuid],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid},
            check=True, timeout=90,
        )
    subprocess.run([sys.executable, "-u", cuda_test, model], check=True, timeout=90)
    print(f"MIG_LIFECYCLE_VERIFIED model={model} driver={os.environ['NVIDIA_DRIVER_BRANCH']}")


if __name__ == "__main__":
    main(sys.argv[1])
