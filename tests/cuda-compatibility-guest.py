#!/usr/bin/env python3
"""Run pinned CUDA compatibility cases independently in the stock-driver guest."""

import os
import pathlib
import subprocess
import sys
import tempfile
import time
from collections import Counter
from xml.etree import ElementTree


BINDINGS_CASES = {
    "driver": (
        "test_cuda_memcpy",
        "test_cuda_array",
        "test_cuda_cuModuleLoadDataEx",
        "test_cuda_pointer_attr",
        "test_cuda_mem_range_attr",
        "test_cuda_graphMem_attr",
    ),
    "runtime": (
        "test_cudart_memcpy",
        "test_cudart_hostRegister",
        "test_cudart_cudaStreamGetCaptureInfo",
        "test_cudart_MemPool_attr",
        "test_cudart_cudaMemcpy3DAsync",
        "test_cudart_cudaGraphAddMemcpyNode1D",
        "test_cudart_cudaGraphAddMemsetNode",
    ),
}
CUB_CASES = {
    "warp_scan_api": (
        "Warp array-based inclusive scan works with initial value",
        "Warp array-based inclusive scan aggregate works with initial value",
    ),
    "block_scan_api": (
        "Block array-based inclusive scan works with initial value",
        "Block array-based inclusive scan with block aggregate works with initial value",
    ),
}
PTX_CASES = (
    "addc_cc_u32",
    "subc_cc_u32",
    "bfe_rng_u32",
    "prmt",
    "shf_l_wrap_b32",
    "cvt_f32_f16",
    "cvt_rn_f16_f32",
    "fma_rn_f32",
    "div_rn_f32",
    "sqrt_approx",
)
CASE_SECONDS = 35
PTX_MAX_INPUTS = 1024


def cases():
    for family, tests in BINDINGS_CASES.items():
        file = "test_cuda.py" if family == "driver" else "test_cudart.py"
        for name in tests:
            yield family, name, [sys.executable, "-m", "pytest", "-q", "-rs",
                                 "--junitxml=result.xml", f"bindings-tests/{file}::{name}"]
    for binary, tests in CUB_CASES.items():
        for name in tests:
            yield "cub", name, [f"bin/{binary}", "--reporter", "xml::out=result.xml", f"*{name}*"]
    for name in PTX_CASES:
        yield "ptx", name, ["bin/ptx_tests", "--fail-fast", "--filter", f"^{name}$", "libcuda.so.1"]


def read_status(family, name, result, report):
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


def run_case(suite, env, family, name, command):
    report = suite / "result.xml"
    report.unlink(missing_ok=True)
    print(f"CUDA_COMPAT_START\t{family}\t{name}", flush=True)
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
    print(f"\nCUDA_COMPAT_RESULT\t{family}\t{name}\t{status}\t{time.monotonic() - start:.1f}", flush=True)
    return status


def main():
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
        counts = Counter(run_case(suite, env, *case) for case in cases())
        statuses = ("pass", "fail", "skip", "timeout", "error")
        print("CUDA_COMPAT_COMPLETE\t" + "\t".join(f"{key}={counts[key]}" for key in statuses),
              flush=True)
        return int(any(counts[key] for key in statuses if key != "pass"))


if __name__ == "__main__":
    sys.exit(main())
