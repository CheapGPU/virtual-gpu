#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

CI_LINE_MINIMUM=76
PRE_PUSH_MARGIN=1
case "${1:-}" in
    ci) minimum=$CI_LINE_MINIMUM ;;
    pre-push) minimum=$((CI_LINE_MINIMUM + PRE_PUSH_MARGIN)) ;;
    *) printf 'Usage: %s ci|pre-push\n' "$0" >&2; exit 2 ;;
esac

mkdir -p build
exec 9>build/coverage.lock
if ! flock -n 9; then
    printf 'Coverage is already running in this checkout.\n' >&2
    exit 1
fi

printf 'Rust line coverage minimum: %s%%\n' "$minimum"
cargo llvm-cov --locked --html --output-dir build/coverage
exec cargo llvm-cov report --summary-only --fail-under-lines "$minimum"
