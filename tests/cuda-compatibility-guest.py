#!/usr/bin/env python3
"""Run pinned CUDA compatibility cases independently in the stock-driver guest."""

import argparse
import ctypes as c
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree


from cuda_compatibility_cases import (
    CASE_SECONDS, FABRIC_ATTRIBUTES, STANDALONE, case_disposition, case_qualified, cases,
)
from cuda_peer_cases import gpu_pci_address


PTX_MAX_INPUTS = 1024


def read_status(family, name, result, report):
    if (family, name) == ("runtime", "thread_block_clusters"):
        passed = {"CUDA cluster width 1 passed", "CUDA cluster width 2 passed"}
        return "pass" if result.returncode == 0 and passed <= set(result.stdout.splitlines()) else "fail"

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
    if (len(tests) != 1 or not tests[0].get("name", "").startswith(f'"{name}"(')
            or assertions is None or totals is None):
        return "error"
    if totals.get("failures") == "1":
        return "fail"
    if totals.get("skips") == "1":
        return "skip"
    if (result.returncode == 0 and totals.get("successes") == "1"
            and int(assertions.get("successes", 0)) > 0):
        return "pass"
    return "error"


def run_case(suite, env, device, family, name, command):
    report = suite / "result.xml"
    report.unlink(missing_ok=True)
    print(f"CUDA_COMPAT_START\t{device}\t{family}\t{name}", flush=True)
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=suite, env=env, timeout=CASE_SECONDS,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", check=False)
    except subprocess.TimeoutExpired as error:
        print((error.stdout or b"").decode("utf-8", errors="replace"), end="")
        status = "timeout"
    except OSError as error:
        print(error)
        status = "error"
    else:
        print(result.stdout, end="")
        status = read_status(family, name, result, report)
        if family == "cub" and status != "pass" and report.is_file():
            print(report.read_text(errors="replace"), end="")
    print(f"\nCUDA_COMPAT_RESULT\t{device}\t{family}\t{name}\t{status}\t{time.monotonic() - start:.1f}",
          flush=True)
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
        raise RuntimeError(f"{expected_pci}: expected exactly one visible CUDA GPU, got {count.value}")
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
            raise RuntimeError(f"{expected_pci}: expected a Boolean {name} attribute, got {value.value}")
        attributes[name] = value.value
    return attributes


def run_suite(suite, env, device, attributes):
    failed = False
    for family, name, command in cases():
        status = run_case(suite, env, device, family, name, command)
        case = f"{family}/{name}"
        disposition = case_disposition(case, status, attributes)
        failed |= not case_qualified(device, case, disposition)
    print(f"CUDA_COMPAT_COMPLETE\t{device}", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fabric-gpus", type=lambda value: tuple(map(int, value.split(","))))
    mode.add_argument("--verify-pci")
    args = parser.parse_args()
    if args.verify_pci:
        print(json.dumps(verify_visible_gpu(args.verify_pci)))
        return 0
    if args.fabric_gpus is not None and (min(args.fabric_gpus) < 0 or len(set(args.fabric_gpus)) != len(args.fabric_gpus)):
        parser.error("--fabric-gpus must contain distinct, nonnegative CUDA ordinals")

    with tempfile.TemporaryDirectory(prefix="cuda-compatibility-") as work:
        seed = pathlib.Path(work) / "seed"
        seed.mkdir()
        suite = pathlib.Path(work) / "suite"
        suite.mkdir()
        subprocess.run(["mount", "-o", "ro", "/dev/disk/by-label/cidata", seed], check=True)
        try:
            subprocess.run(["tar", "-xzf", seed / "cuda-compatibility.tar.gz", "-C", suite], check=True)
        finally:
            subprocess.run(["umount", seed], check=True)

        env = dict(os.environ, LC_ALL="C", LD_LIBRARY_PATH=str(suite / "lib"),
                   PYTHONPATH=str(suite / "python"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                   PTX_TEST_MAX_INPUTS=str(PTX_MAX_INPUTS))
        if args.fabric_gpus is None:
            return int(run_suite(suite, env, STANDALONE, {}))

        failed = False
        for module in args.fabric_gpus:
            address = gpu_pci_address(module)
            # Each case expects device 0. Order the fabric by PCI bus so the
            # visibility mask selects the module wired to this guest root port.
            device_env = dict(env, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(module))
            try:
                verified = subprocess.run([sys.executable, __file__, "--verify-pci", address],
                                          env=device_env, timeout=CASE_SECONDS, check=True,
                                          stdout=subprocess.PIPE, text=True)
                attributes = json.loads(verified.stdout)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"CUDA compatibility GPU verification failed at {address}: {error}", flush=True)
                failed = True
                continue
            print(f"CUDA_COMPAT_GPU_VERIFIED\t{address}\tmanaged_memory={attributes['managed_memory']}"
                  f"\tmemory_pools={attributes['memory_pools']}", flush=True)
            failed |= run_suite(suite, device_env, address, attributes)
        return int(failed)


if __name__ == "__main__":
    sys.exit(main())
