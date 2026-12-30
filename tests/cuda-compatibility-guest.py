#!/usr/bin/env python3
"""Run pinned CUDA compatibility cases independently in the stock-driver guest."""

import argparse
import ctypes as c
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from xml.etree import ElementTree

from cuda_compatibility_cases import (
    CASE_SECONDS,
    CLUSTER_CASE,
    CLUSTER_WIDTHS,
    FABRIC_ATTRIBUTES,
    STANDALONE,
    cases,
)
from cuda_peer_cases import gpu_pci_address

PTX_MAX_INPUTS = 1024


def read_cluster_status(result, mig):
    if result.returncode != 0:
        return "fail"
    widths = [
        int(width)
        for width in re.findall(r"^CUDA cluster width (\d+) passed$", result.stdout, re.M)
    ]
    if not mig:
        return "pass" if widths == list(CLUSTER_WIDTHS) else "fail"

    limits = re.findall(r"^CUDA MIG cluster maximum: (\d+)$", result.stdout, re.M)
    if len(limits) != 1:
        return "error"
    max_width = int(limits[0])
    if widths != [width for width in CLUSTER_WIDTHS if width <= max_width]:
        return "fail"
    print(f"MIG_CUDA_COMPAT_CLUSTER\t{max_width}", flush=True)
    return "pass"


def read_status(family, name, result, report, *, mig):
    if (family, name) == CLUSTER_CASE:
        return read_cluster_status(result, mig)

    if family == "ptx":
        lines = result.stdout.splitlines()
        if result.returncode == 0 and f"{name}: OK" in lines:
            return "pass"
        if result.returncode == 1 and any(line.startswith(f"{name}: FAIL -") for line in lines):
            return "fail"
        return "error"

    try:
        xml = ElementTree.parse(report)
    except (OSError, ElementTree.ParseError):
        return "error"
    if family != "cub":
        tests = xml.findall(".//testcase")
        if len(tests) != 1 or tests[0].get("name") != name or tests[0].find("error") is not None:
            return "error"
        if tests[0].find("skipped") is not None:
            return "skip" if result.returncode == 0 else "error"
        if tests[0].find("failure") is not None:
            return "fail"
        return "pass" if result.returncode == 0 else "error"

    tests = xml.findall(".//TestCase")
    assertions = xml.find("OverallResults")
    totals = xml.find("OverallResultsCases")
    if (
        len(tests) != 1
        or not tests[0].get("name", "").startswith(f'"{name}"(')
        or assertions is None
        or totals is None
    ):
        return "error"
    if totals.get("failures") == "1":
        return "fail"
    if totals.get("skips") == "1":
        return "skip"
    if (
        result.returncode == 0
        and totals.get("successes") == "1"
        and int(assertions.get("successes", 0)) > 0
    ):
        return "pass"
    return "error"


def run_case(suite, env, device, family, name, command, *, mig):
    prefix = "MIG_CUDA_COMPAT" if mig else "CUDA_COMPAT"
    identity = f"{family}\t{name}" if mig else f"{device}\t{family}\t{name}"
    if mig and (family, name) == CLUSTER_CASE:
        command = [*command, "--mig"]
    report = suite / "result.xml"
    report.unlink(missing_ok=True)
    print(f"{prefix}_START\t{identity}", flush=True)
    start = time.monotonic()
    try:
        result = subprocess.run(
            command,
            cwd=suite,
            env=env,
            timeout=CASE_SECONDS,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        print((error.stdout or b"").decode("utf-8", errors="replace"), end="")
        status = "timeout"
    except OSError as error:
        print(error)
        status = "error"
    else:
        print(result.stdout, end="")
        status = read_status(family, name, result, report, mig=mig)
        if family == "cub" and status != "pass" and report.is_file():
            print(report.read_text(errors="replace"), end="")
    print(f"\n{prefix}_RESULT\t{identity}\t{status}\t{time.monotonic() - start:.1f}", flush=True)
    return status


def verify_visible_gpu(expected_pci):
    cuda = c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(cuda, name)(*args)
        if status:
            label = c.c_char_p()
            cuda.cuGetErrorName(status, c.byref(label))
            raise RuntimeError(f"{expected_pci}: {name} returned {status} ({label.value!r})")

    call("cuInit", 0)
    count = c.c_int()
    call("cuDeviceGetCount", c.byref(count))
    if count.value != 1:
        raise RuntimeError(
            f"{expected_pci}: expected exactly one visible CUDA GPU, got {count.value}"
        )
    device = c.c_int()
    call("cuDeviceGet", c.byref(device), 0)
    pci = c.create_string_buffer(32)
    call("cuDeviceGetPCIBusId", pci, len(pci), device)
    actual = pci.value.decode("ascii").lower()
    if actual != expected_pci:
        raise RuntimeError(f"Expected visible CUDA GPU at {expected_pci}, got {actual}")
    attributes = {}
    for name, attribute in FABRIC_ATTRIBUTES.items():
        value = c.c_int()
        call("cuDeviceGetAttribute", c.byref(value), attribute, device)
        if value.value not in (0, 1):
            raise RuntimeError(
                f"{expected_pci}: expected a Boolean {name} attribute, got {value.value}"
            )
        attributes[name] = value.value
    return attributes


def run_suite(suite, env, device, *, mig=False):
    failed = False
    counts = Counter()
    for family, name, command in cases():
        status = run_case(suite, env, device, family, name, command, mig=mig)
        failed |= status != "pass"
        counts[status] += 1
    if mig:
        statuses = ("pass", "fail", "skip", "timeout", "error")
        print(
            "MIG_CUDA_COMPAT_COMPLETE\t" + "\t".join(f"{key}={counts[key]}" for key in statuses),
            flush=True,
        )
    else:
        print(f"CUDA_COMPAT_COMPLETE\t{device}", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fabric-gpus", type=lambda value: tuple(map(int, value.split(","))))
    mode.add_argument("--verify-pci")
    mode.add_argument("--mig", action="store_true")
    args = parser.parse_args()
    if args.verify_pci:
        print(json.dumps(verify_visible_gpu(args.verify_pci)))
        return 0
    if args.fabric_gpus is not None and (
        min(args.fabric_gpus) < 0 or len(set(args.fabric_gpus)) != len(args.fabric_gpus)
    ):
        parser.error("--fabric-gpus must contain distinct, nonnegative CUDA ordinals")

    with tempfile.TemporaryDirectory(prefix="cuda-compatibility-") as work:
        seed = pathlib.Path(work) / "seed"
        seed.mkdir()
        suite = pathlib.Path(work) / "suite"
        suite.mkdir()
        subprocess.run(["mount", "-o", "ro", "/dev/disk/by-label/cidata", seed], check=True)
        try:
            subprocess.run(
                ["tar", "-xzf", seed / "cuda-compatibility.tar.gz", "-C", suite], check=True
            )
        finally:
            subprocess.run(["umount", seed], check=True)

        env = dict(
            os.environ,
            LC_ALL="C",
            LD_LIBRARY_PATH=str(suite / "lib"),
            PYTHONPATH=str(suite / "python"),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            PTX_TEST_MAX_INPUTS=str(PTX_MAX_INPUTS),
        )
        if args.fabric_gpus is None:
            return int(run_suite(suite, env, STANDALONE, mig=args.mig))

        failed = False
        for module in args.fabric_gpus:
            address = gpu_pci_address(module)
            # Each case expects device 0. Order the fabric by PCI bus so the
            # visibility mask selects the module wired to this guest root port.
            device_env = dict(env, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(module))
            try:
                verified = subprocess.run(
                    [sys.executable, __file__, "--verify-pci", address],
                    env=device_env,
                    timeout=CASE_SECONDS,
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                attributes = json.loads(verified.stdout)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(
                    f"CUDA compatibility GPU verification failed at {address}: {error}", flush=True
                )
                failed = True
                continue
            print(
                f"CUDA_COMPAT_GPU_VERIFIED\t{address}\tmanaged_memory={attributes['managed_memory']}"
                f"\tmemory_pools={attributes['memory_pools']}",
                flush=True,
            )
            failed |= 0 in attributes.values()
            failed |= run_suite(suite, device_env, address)
        return int(failed)


if __name__ == "__main__":
    sys.exit(main())
