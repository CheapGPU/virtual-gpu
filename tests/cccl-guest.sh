#!/bin/sh
set -eu

export DEBIAN_FRONTEND=noninteractive
if [ ! -f /run/cccl-suite-root ]; then
    seed=$(mktemp -d)
    mount -o ro /dev/disk/by-label/cidata "$seed"
    trap 'umount "$seed"; rmdir "$seed"' EXIT
    archive="$seed/cccl-suite.tar.gz"
    root=$(tar -xOf "$archive" cccl-root)
    # CTest and lit generate absolute paths. Recreate the build path inside
    # this disposable guest instead of rewriting the upstream test files.
    case "$root" in
        /*/.work/cccl-*) ;;
        *) printf 'Unexpected CCCL build root: %s\n' "$root" >&2; exit 2 ;;
    esac
    test "$root" = "$(realpath -m "$root")"
    mkdir -p "$root"
    tar -xf "$archive" -C "$root" --no-same-owner --no-same-permissions
    apt-get install -qy --no-install-recommends cmake build-essential llvm-21-tools python3-psutil
    sh "$seed/install-upstream-cuda-toolchain.sh"
    apt-get install -qy --no-install-recommends cuda-nvrtc-13-5=13.5.79-1 libcurand-13-5=10.4.5.76-1
    printf '%s\n' "$root" > /run/cccl-suite-root
    umount "$seed"
    rmdir "$seed"
    trap - EXIT
fi
root=$(cat /run/cccl-suite-root)
build="$root/$(cat "$root/cccl-build")"
architecture=$(cat "$root/cccl-architecture")
guest_architecture=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u)
if [ "$architecture" != "$guest_architecture" ]; then
    printf 'CCCL archive targets SM%s but the guest reports SM%s\n' "$architecture" "$guest_architecture" >&2
    exit 2
fi
export PATH="/usr/local/cuda-13.5/bin:/usr/lib/llvm-21/bin:$PATH"
export LIBCUDACXX_SITE_CONFIG="$build/libcudacxx/test/libcudacxx/lit.site.cfg"

run_suite() {
    printf 'CCCL_SUITE_START %s sm=%s\n' "$1" "$architecture"
    ctest_status=0
    lit_status=0
    report=$(mktemp -d)
    # On GB202 the vendor's scan-by-key workload can hang after a launch
    # failure. Give CTest and lit the same per-case bound as the reproducer.
    ctest --test-dir "$build" --no-tests=error \
        --tests-from-file "$root/ctest-tests.txt" --timeout 120 -j 1 \
        --output-on-failure --output-junit "$report/ctest.xml" || ctest_status=$?
    lit -Dtest_executable_mode=replay --filter "$(cat "$root/lit-filter")" \
        --timeout 120 -j 1 --output "$report/lit.json" \
        "$root/source/libcudacxx/test/libcudacxx" || lit_status=$?

    # CTest ignores names missing from --tests-from-file. Reconcile its native
    # result with the requested list before accepting the run.
    python3 - "$root/ctest-tests.txt" "$report/ctest.xml" "$root/lit-tests.txt" "$report/lit.json" <<'PY' || return
from collections import Counter
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

roster, ctest, lit_roster, lit = map(Path, sys.argv[1:])
expected = Counter(roster.read_text().splitlines())
actual = Counter()
for test in ElementTree.parse(ctest).getroot().iter("testcase"):
    name = test.attrib["name"]
    actual[name] += 1
    if name in expected:
        outcome = test.attrib.get("status", "missing")
        failure = test.find("failure")
        if failure is not None and failure.get("message") == "Timeout":
            outcome = "timeout"
        elif failure is not None and "cudaErrorNoDevice" in (test.findtext("system-out") or ""):
            outcome = "no-device"
        print(f"CCCL_CTEST_CASE\t{name}\t{outcome}")
missing = expected - actual
if not expected or missing:
    sys.exit(f"Missing expected CCCL CTest results: {dict(missing)}")
results = [test for test in json.loads(lit.read_text())["tests"] if test["code"] != "EXCLUDED"]
expected_lit = Counter(lit_roster.read_text().splitlines())
actual_lit = Counter(test["name"] for test in results)
if not expected_lit or expected_lit != actual_lit:
    sys.exit(f"Incomplete libcu++ lit results: missing {dict(expected_lit - actual_lit)}, "
             f"unexpected {dict(actual_lit - expected_lit)}")
for test in results:
    outcome = test["code"]
    if outcome == "FAIL" and "cudaErrorNoDevice" in test["output"]:
        outcome = "NO_DEVICE"
    print(f"CCCL_LIT_CASE\t{test['name']}\t{outcome}")
PY
    printf 'CCCL_SUITE_RESULT %s ctest=%s lit=%s\n' "$1" "$ctest_status" "$lit_status"
    rm -r "$report"
    test "$ctest_status" -eq 0 && test "$lit_status" -eq 0
}

if [ "$1" != fabric ]; then
    run_suite "$1"
    exit
fi

status=0
for gpu in ${VIRTUAL_GPU_FABRIC_CCCL_GPUS:?Expected CCCL GPU ordinals}; do
    (
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
        export PYTHONPATH=/root
        pci=$(python3 -c 'import sys; from cuda_peer_cases import gpu_pci_address; print(gpu_pci_address(int(sys.argv[1])))' "$gpu") || exit
        python3 /root/cuda-compatibility-guest.py --verify-pci "$pci" || exit
        run_suite "$pci"
    ) || status=$?
done
exit "$status"
