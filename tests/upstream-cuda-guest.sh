#!/bin/sh
set -eu

export LC_ALL=C
test_name=$1
gpu=${4:-}
device=
if [ -n "$gpu" ]; then
    device=" gpu=$gpu"
fi
timeout_seconds=180
scratch=$(mktemp -d)
seed="$scratch/seed"
output="$scratch/output"
mkdir "$seed"
trap 'rmdir "$seed"; rm -f "$output"; rmdir "$scratch"' EXIT
mount -o ro /dev/disk/by-label/cidata "$seed"
trap 'umount "$seed"; rmdir "$seed"; rm -f "$output"; rmdir "$scratch"' EXIT

run_test() {
    # The separate upstream process initializes CUDA again before running its test.
    timeout --verbose --kill-after=5 "$timeout_seconds" stdbuf -oL -eL "$seed/$test_name" "$@"
}

printf 'UPSTREAM_CUDA_TEST_START=%s%s\n' "$test_name" "$device"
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
    all_reduce_perf|all_gather_perf|reduce_scatter_perf)
        # Hosted four- and eight-rank runs hit the standalone deadline, even
        # after reporting zero errors. Use the fabric deadline at every rank (#254).
        timeout_seconds=$3
        # Use a 512-byte INT32 payload, with sum for the reduction operations.
        # One timed and one checked iteration keep this a correctness test.
        run_test -b 512 -e 512 -g "$2" -d int32 -o sum -w 0 -n 1 -c 1
        ;;
    *) exit 2 ;;
esac
printf 'UPSTREAM_CUDA_TEST_PASSED=%s%s\n' "$test_name" "$device"
