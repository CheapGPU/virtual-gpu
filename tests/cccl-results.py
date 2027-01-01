"""Check native CCCL reports against the expected workload inventory."""

import json
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

MAX_CTEST_DIAGNOSTIC_BYTES = 32 * 1024


def no_cuda_device(output):
    return "cudaErrorNoDevice" in output or "no CUDA-capable device is detected" in output


def catch2_outcome(name, output):
    # Catch2 can exit successfully even when every case skipped. A case can
    # skip after passing assertions, and generators can print SKIPPED repeatedly.
    summary = re.search(r"^test cases: +(\d+)\b.*\| +(\d+) skipped\b", output, re.MULTILINE)
    if summary and int(summary[2]):
        return "skipped" if int(summary[2]) == int(summary[1]) else "partial"
    # CCCL v3.6.1 shared_memory_barrier.cu returns before launching either
    # section on unsupported drivers or devices. Other tests legitimately
    # exercise the GPU without Catch2 assertions.
    if name == "libcudacxx.test.cuda.barrier.shared_memory_barrier" and re.search(
        r"^assertions: +- none - *$", output, re.MULTILINE
    ):
        return "skipped"
    return "passed"


roster, ctest, lit_roster, lit = map(Path, sys.argv[1:])
expected = Counter(roster.read_text().splitlines())
actual = Counter()
unexercised = []
diagnostic_bytes = 0
omitted_diagnostics = 0
deferred_diagnostics = []
for test in ElementTree.parse(ctest).getroot().iter("testcase"):
    name = test.attrib["name"]
    actual[name] += 1
    if name in expected:
        outcome = test.attrib.get("status", "missing")
        failure = test.find("failure")
        error = test.find("error")
        skipped = test.find("skipped")
        output = test.findtext("system-out") or ""
        if failure is not None and failure.get("message") == "Timeout":
            outcome = "timeout"
        elif outcome in ("notrun", "disabled", "missing") or skipped is not None:
            outcome = "skipped" if skipped is not None else outcome
            unexercised.append(name)
        elif no_cuda_device(output):
            outcome = "no-device"
            unexercised.append(name)
        elif "No tests ran" in output or "No test cases matched" in output:
            outcome = "no-cases"
            unexercised.append(name)
        elif failure is not None:
            outcome = "failed"
        elif error is not None:
            outcome = "error"
        elif outcome == "run":
            outcome = catch2_outcome(name, output)
            if outcome != "passed":
                unexercised.append(name)
        print(f"CCCL_CTEST_CASE\t{name}\t{outcome}")
        if (
            outcome in ("failed", "error", "timeout", "no-cases", "no-device", "partial", "skipped")
            and output
        ):
            # Keep the first error and final summary without replaying a large
            # CTest failure body over the VM's serial console (#499).
            excerpt = (
                output[:4096] + "\n...[truncated]...\n" + output[-4096:]
                if len(output) > 8192
                else output
            )
            diagnostic = f"CCCL_CTEST_DIAGNOSTIC\t{name}\t{json.dumps(excerpt)}"
            size = len((diagnostic + "\n").encode("utf-8"))
            # Hundreds of failures otherwise fill the serial stream before
            # the case roster and suite result reach the host (#518). Emit
            # the first failure now; defer later diagnostics until after the
            # CTest and lit markers, and bound their aggregate bytes.
            if diagnostic_bytes == 0:
                print(diagnostic)
                diagnostic_bytes += size
            elif diagnostic_bytes + size <= MAX_CTEST_DIAGNOSTIC_BYTES:
                deferred_diagnostics.append(diagnostic)
                diagnostic_bytes += size
            else:
                omitted_diagnostics += 1
missing = expected - actual
if not expected or missing:
    sys.exit(f"Missing expected CCCL CTest results: {dict(missing)}")
results = [test for test in json.loads(lit.read_text())["tests"] if test["code"] != "EXCLUDED"]
expected_lit = Counter(lit_roster.read_text().splitlines())
actual_lit = Counter(test["name"] for test in results)
if not expected_lit or expected_lit != actual_lit:
    sys.exit(
        f"Incomplete libcu++ lit results: missing {dict(expected_lit - actual_lit)}, "
        f"unexpected {dict(actual_lit - expected_lit)}"
    )
for test in results:
    outcome = test["code"]
    # A lit runfail case can otherwise pass just because the previous
    # workload left the driver with no device (#325).
    if no_cuda_device(test["output"]):
        outcome = "NO_DEVICE"
        unexercised.append(test["name"])
    elif outcome in ("UNSUPPORTED", "UNRESOLVED"):
        unexercised.append(test["name"])
    print(f"CCCL_LIT_CASE\t{test['name']}\t{outcome}")
for diagnostic in deferred_diagnostics:
    print(diagnostic)
if omitted_diagnostics:
    print(f"CCCL_CTEST_DIAGNOSTICS_OMITTED\t{omitted_diagnostics}")
if unexercised:
    sys.exit(f"Unexercised CCCL cases: {len(unexercised)}")
