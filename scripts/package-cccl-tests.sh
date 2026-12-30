#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
    printf 'Usage: %s CCCL_ROOT BUILD_NAME CTEST_TESTS LIT_FILTER OUTPUT_ARCHIVE\n' "$0" >&2
    exit 2
fi

root=$(realpath "$1")
build=$2
cases=$(realpath "$3")
lit_filter=$4
output=$(realpath -m "$5")
test -s "$cases"
test -n "$lit_filter"
case "$root" in
    /*/.work/cccl-*) ;;
    *) printf 'Place the CCCL source and build in a task-owned .work/cccl-* directory.\n' >&2; exit 2 ;;
esac
case "$build" in
    ""|.|..|*/*) printf 'BUILD_NAME must name a directory inside CCCL_ROOT.\n' >&2; exit 2 ;;
esac
cd "$root"
test -f "$build/CMakeCache.txt"
test -f "$build/libcudacxx/test/libcudacxx/lit.site.cfg"
test -d source/libcudacxx/test/libcudacxx
architecture=$(sed -n 's/^CMAKE_CUDA_ARCHITECTURES:[^=]*=\([0-9][0-9]*\)-real$/\1/p' "$build/CMakeCache.txt")
dialect=$(sed -n 's/^CMAKE_CUDA_STANDARD:[^=]*=\(17\|20\)$/\1/p' "$build/CMakeCache.txt")
if [ -z "$architecture" ]; then
    printf 'Build CCCL with one native CUDA architecture (for example, 120-real).\n' >&2
    exit 2
fi
if [ -z "$dialect" ]; then
    printf 'Configure a C++17 or C++20 CCCL build.\n' >&2
    exit 2
fi

stage=$(mktemp -d "$root/package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
printf '%s\n' "$root" > "$stage/cccl-root"
printf '%s\n' "$build" > "$stage/cccl-build"
printf '%s\n' "$architecture" > "$stage/cccl-architecture"
printf '%s\n' "$dialect" > "$stage/cccl-dialect"
cp "$cases" "$stage/ctest-tests.txt"
printf '%s\n' "$lit_filter" > "$stage/lit-filter"

# Use the same CMake test metadata and precompiled lit executables as the
# upstream CCCL artifact. CTest also needs the generated RAPIDS GPU fixture.
find "$build" -path "$build/_deps" -prune -o -name CTestTestfile.cmake -print > "$stage/files"
/usr/bin/ctest --test-dir "$build" --tests-from-file "$cases" --show-only=json-v1 > "$stage/ctest-selection.json"
python3 - "$root" "$build" "$stage" >> "$stage/files" <<'PY'
import json
from pathlib import Path
import sys

root, build, stage = map(Path, sys.argv[1:])
tests = json.loads((stage / "ctest-selection.json").read_text())["tests"]
expected = set((stage / "ctest-tests.txt").read_text().splitlines())
# CTest adds setup fixtures to the selected list. A missing fixture would
# prevent every dependent test in the guest from running.
expected.update(test["name"] for test in tests)
ready = {test["name"] for test in tests if test.get("command")}
if missing := expected - ready:
    sys.exit(f"Unknown or unbuilt CTest cases: {sorted(missing)}")
bin_dir = root / build / "bin"
debuggers = set()
for test in tests:
    command = test.get("command", [])
    # An existing build may have been configured with a runner-only CMake.
    launcher = Path(command[0])
    if launcher.name == "cmake" and launcher != Path("/usr/bin/cmake"):
        sys.exit(f"{test['name']} launches {launcher}, but the guest uses /usr/bin/cmake. "
                 "Reconfigure with scripts/configure-cccl-tests.sh before packaging.")
    if "--debugger-executable" in command:
        debugger = Path(command[command.index("--debugger-executable") + 1]).name
        if debugger not in ("gdb", "lldb"):
            sys.exit(f"Unknown CCCL debugger: {debugger}")
        debuggers.add(debugger)
    # RAPIDS wraps a GPU test in CMake and passes its path through a list
    # argument. CUB, Thrust and debugger tests can also name a binary whose
    # basename is different from the registered CTest name.
    for argument in command:
        for value in argument.split(";"):
            binary = Path(value.split("=", 1)[-1])
            if binary.is_relative_to(bin_dir):
                if not binary.is_file():
                    sys.exit(f"Unbuilt CTest executable for {test['name']}: {binary}")
                print(binary.relative_to(root))
(stage / "cccl-debuggers").write_text(" ".join(sorted(debuggers)) + "\n")
PY
lit_site="$build/libcudacxx/test/libcudacxx"
printf '%s\n' "$lit_site/lit.site.cfg" >> "$stage/files"
# Ask lit which tests its filter selects without executing them. Keep the
# selected binaries so a small guest replay does not carry the full build.
LIBCUDACXX_SITE_CONFIG="$root/$lit_site/lit.site.cfg" \
    lit --no-execute --filter "$lit_filter" --output "$stage/lit-selection.json" \
    "$root/source/libcudacxx/test/libcudacxx"
python3 - "$lit_site" "$stage" >> "$stage/files" <<'PY'
import json
from pathlib import Path
import sys

site, stage = map(Path, sys.argv[1:])
selection = json.loads((stage / "lit-selection.json").read_text())["tests"]
names = sorted(test["name"] for test in selection if test["code"] != "EXCLUDED")
if not names:
    sys.exit("No libcu++ tests selected")
(stage / "lit-tests.txt").write_text("\n".join(names) + "\n")
for name in names:
    case = Path(name.split(" :: ", 1)[1])
    binary = site / "test" / case.parent / "Output" / (case.name + ".exe")
    if binary.is_file():
        print(binary)
PY
if [ -d "$build/lib" ]; then
    find "$build/lib" -name '*.so*' -print >> "$stage/files"
fi
for target in "$build/cub/rapids-cmake" source build-inputs/dlpack/include; do
    if [ -d "$target" ]; then
        find "$target" -mindepth 1 -print >> "$stage/files"
    fi
done
sort -u -o "$stage/files" "$stage/files"
tar -czf "$output" --no-recursion -T "$stage/files" \
    -C "$stage" cccl-root cccl-build cccl-architecture cccl-dialect cccl-debuggers ctest-tests.txt lit-filter lit-tests.txt
