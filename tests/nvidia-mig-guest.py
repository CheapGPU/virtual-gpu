"""Exercise the stock NVIDIA MIG lifecycle in a disposable guest."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

GPU_INSTANCE_PROFILE = re.compile(r"^\|\s*0\s+MIG (\S+)\s+(\d+)\s+([1-9]\d*)\s*/", re.MULTILINE)
MIG_DEVICE = re.compile(
    r"^\s+MIG (\S+)\s+Device\s+\d+:\s+\(UUID: (MIG-[\da-fA-F-]+)\)$",
    re.MULTILINE,
)


def nvidia_smi(*arguments):
    result = subprocess.run(
        ["nvidia-smi", *arguments],
        capture_output=True,
        text=True,
        timeout=30,
    )
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    return result.stdout


def require_mode(expected):
    mode = nvidia_smi(
        "-i",
        "0",
        "--query-gpu=mig.mode.current,mig.mode.pending",
        "--format=csv,noheader",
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


def run_upstream_samples(samples, env, cuda_result, parent_name, capability, driver_version):
    inventory = nvidia_smi(
        "-i",
        "0",
        "--query-gpu=name,uuid,driver_version",
        "--format=csv,noheader",
    ).strip()
    name, parent_uuid, version = inventory.split(", ")
    devices = nvidia_smi("-L").splitlines()
    uuid = env["CUDA_VISIBLE_DEVICES"]
    if (
        name != parent_name
        or version != driver_version
        or not re.fullmatch(r"GPU-[\da-fA-F-]{36}", parent_uuid)
        or [line for line in devices if line.startswith("GPU ")]
        != [f"GPU 0: {name} (UUID: {parent_uuid})"]
        or [device for _, device in MIG_DEVICE.findall("\n".join(devices))] != [uuid]
    ):
        raise RuntimeError(f"Unexpected parent GPU or driver for {uuid}: {inventory!r}")

    names = re.findall(r"^MIG_CUDA_DEVICE_NAME=(.+)$", cuda_result, re.MULTILINE)
    if len(names) != 1:
        raise RuntimeError(f"Expected one CUDA device name for {uuid}, got {names!r}")
    wrapper = Path(__file__).with_name("upstream-cuda-guest.sh")
    print(f"MIG_UPSTREAM_CUDA_BEGIN {uuid} parent={parent_uuid} driver={version}", flush=True)
    for sample in samples:
        subprocess.run(["sh", wrapper, sample, names[0], capability], env=env, check=True)
    print(f"MIG_UPSTREAM_CUDA_END {uuid}", flush=True)


def main(model, upstream=(), samples=(), *, cuda_compatibility=False, cccl=False):
    cuda_test = Path(__file__).with_name("nvidia-cuda-guest.py")
    status = 0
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
            check=True,
            timeout=30,
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}
        command = [sys.executable, "-u", cuda_test, model, uuid]
        if upstream:
            # Retain the CUDA output on failures and timeouts while reading the
            # runtime device name from the same UUID check.
            with tempfile.TemporaryFile(mode="w+t") as output:
                try:
                    subprocess.run(
                        [*command, "--report-mig-name"],
                        env=env,
                        stdout=output,
                        check=True,
                        timeout=90,
                    )
                finally:
                    output.seek(0)
                    cuda_result = output.read()
                    print(cuda_result, end="", flush=True)
            run_upstream_samples(samples, env, cuda_result, *upstream)
        else:
            subprocess.run(command, env=env, check=True, timeout=90)
        if cuda_compatibility:
            parent = (
                nvidia_smi(
                    "-i",
                    "0",
                    "--query-gpu=uuid,pci.bus_id,driver_version",
                    "--format=csv,noheader",
                )
                .strip()
                .split(", ")
            )
            parent_uuid, pci_address, version = parent
            print(
                f"MIG_CUDA_COMPAT_DEVICE\t{uuid}\t{parent_uuid}\t{pci_address}\t{version}",
                flush=True,
            )
            subprocess.run(
                [sys.executable, "-u", cuda_test.with_name("cuda-compatibility-guest.py"), "--mig"],
                env=env,
                check=True,
            )
        if cccl:
            status = subprocess.run(
                ["sh", cuda_test.with_name("cccl-guest.sh"), uuid],
                env=env,
                check=False,
            ).returncode
    subprocess.run([sys.executable, "-u", cuda_test, model], check=True, timeout=90)
    print(f"MIG_LIFECYCLE_VERIFIED model={model} driver={os.environ['NVIDIA_DRIVER_BRANCH']}")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cuda-compatibility", action="store_true")
    parser.add_argument("--cccl", action="store_true")
    parser.add_argument(
        "--upstream", nargs=3, default=(), metavar=("PARENT_NAME", "CAPABILITY", "DRIVER_VERSION")
    )
    args = parser.parse_args()
    samples = os.environ.get("VIRTUAL_GPU_MIG_UPSTREAM", "").split()
    if args.upstream and (not samples or set(samples) - {"deviceQuery", "vectorAdd"}):
        parser.error("--upstream requires staged deviceQuery or vectorAdd samples")
    raise SystemExit(
        main(
            args.model,
            args.upstream,
            samples,
            cuda_compatibility=args.cuda_compatibility,
            cccl=args.cccl,
        )
    )
