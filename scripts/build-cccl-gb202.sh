#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Build only the native C++17 regression subset. The CUB control also
# requires the upstream RAPIDS resource fixture in the guest.
ctest_cases=tests/cccl-gb202-ctest.txt
lit_cases=tests/cccl-gb202-lit.txt
mapfile -t targets < "$ctest_cases"
filter=$(python3 scripts/cccl-lit-runtime-filter.py 17 --roster "$lit_cases")
root=$(scripts/configure-cccl-tests.sh 120 17)
python3 tests/check-cccl-timeout.py "$root"
/usr/bin/cmake --build "$root/sm120" --target "${targets[@]}" generate_ctest_json
LIBCUDACXX_SITE_CONFIG="$root/sm120/libcudacxx/test/libcudacxx/lit.site.cfg" \
    lit '-Dexecutor=NoopExecutor()' -Dtest_executable_mode=build \
        --filter "$filter" "$root/source/libcudacxx/test/libcudacxx"

# Every selected test must ship an executable. The general-purpose packager
# also supports compile-only tests that have no replay binary.
while IFS= read -r name; do
    test_path=${name#* :: }
    binary="$root/sm120/libcudacxx/test/libcudacxx/test/${test_path%/*}/Output/${test_path##*/}.exe"
    if [[ ! -s "$binary" ]]; then
        printf 'Missing CCCL executable for %s\n' "$name" >&2
        exit 1
    fi
done < "$lit_cases"

mkdir -p build
archive=build/cccl-gb202.tar.gz
scripts/package-cccl-tests.sh "$root" sm120 "$ctest_cases" "$filter" "$archive"
# lit discovery may omit a requested case without failing the build.
tar -xOf "$archive" lit-tests.txt | diff -u "$lit_cases" -
