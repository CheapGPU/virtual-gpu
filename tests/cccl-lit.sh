#!/bin/sh
set -eu

# lit applies --timeout after CCCL has already configured its executor.
# Pass the same integer to the native executor and to lit's shell tests.
seconds=$1
shift
case "$seconds" in
    ""|0*|*[!0-9]*) echo "Expected positive integer seconds" >&2; exit 2 ;;
esac
export PYTHONPATH="$(dirname "$0")${PYTHONPATH:+:$PYTHONPATH}"
exec lit --verbose -Dtest_executable_mode=replay --timeout "$seconds" \
    "-Dexecutor=__import__('cccl_executor').ReplayExecutor($seconds)" "$@"
