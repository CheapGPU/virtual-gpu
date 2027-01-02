#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

CI_LINE_MINIMUM=76
# The lowest sampled main report measured 78.07% functions (merge queue for #228).
CI_FUNCTION_MINIMUM=77
PRE_PUSH_MARGIN=1
case "${1:-}" in
    thresholds)
        printf 'lines=%s\nfunctions=%s\n' "$CI_LINE_MINIMUM" "$CI_FUNCTION_MINIMUM"
        exit 0
        ;;
    pre-push) margin=$PRE_PUSH_MARGIN ;;
    *) printf 'Usage: %s thresholds|pre-push\n' "$0" >&2; exit 2 ;;
esac
line_minimum=$((CI_LINE_MINIMUM + margin))
function_minimum=$((CI_FUNCTION_MINIMUM + margin))

mkdir -p build
exec 9>build/coverage.lock
if ! flock -n 9; then
    printf 'Coverage is already running in this checkout.\n' >&2
    exit 1
fi

printf 'Rust coverage minimums: %s%% lines, %s%% functions\n' "$line_minimum" "$function_minimum"
# A cached instrumented binary can keep coverage mappings from an older source
# revision; workspace-only cleanup leaves that binary in target/debug/deps.
cargo llvm-cov clean --locked
cargo llvm-cov --locked --html --output-dir build/coverage
exec cargo llvm-cov report --summary-only \
    --fail-under-lines "$line_minimum" --fail-under-functions "$function_minimum"
