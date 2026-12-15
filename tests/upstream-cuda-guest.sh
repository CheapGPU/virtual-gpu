#!/bin/sh
set -eu

export LC_ALL=C
test_name=$1
scratch=$(mktemp -d)
seed="$scratch/seed"
output="$scratch/output"
mkdir "$seed"
trap 'rmdir "$seed"; rm -f "$output"; rmdir "$scratch"' EXIT
mount -o ro /dev/disk/by-label/cidata "$seed"
trap 'umount "$seed"; rmdir "$seed"; rm -f "$output"; rmdir "$scratch"' EXIT

run_test() {
    # The separate upstream process initializes CUDA again before running its test.
    timeout --kill-after=5 180 stdbuf -oL -eL "$seed/$test_name" "$@"
}

printf 'UPSTREAM_CUDA_TEST_START=%s\n' "$test_name"
case "$test_name" in
    deviceQuery)
        result=0
        run_test >"$output" 2>&1 || result=$?
        cat "$output"
        test "$result" -eq 0 || exit "$result"
        # deviceQuery can return success with zero CUDA devices.
        grep -Fxq 'Detected 1 CUDA Capable device(s)' "$output"
        grep -Fxq "Device 0: \"$2\"" "$output"
        awk -v expected="$3" '
            /CUDA Capability Major\/Minor version number:/ && $NF == expected { found = 1 }
            END { exit !found }
        ' "$output"
        ;;
    vectorAdd) run_test ;;
    all_reduce_perf)
        # Match the existing per-rank payload and INT32 sum. One timed and one
        # checked iteration keep this a data-correctness test for CPU emulation.
        run_test -b 512 -e 512 -g "$2" -d int32 -o sum -w 0 -n 1 -c 1
        ;;
    *) exit 2 ;;
esac
printf 'UPSTREAM_CUDA_TEST_PASSED=%s\n' "$test_name"
