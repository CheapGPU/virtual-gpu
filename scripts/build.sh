#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

set --
if [ "${VIRTUAL_GPU_ACCEPTANCE_COVERAGE:-}" = 1 ]; then
    # Instrument the device binary only. The VM harness terminates it with
    # SIGTERM, so LLVM's continuous mode keeps profiles available on exit.
    set -- -C instrument-coverage -C llvm-args=-runtime-counter-relocation
fi
# Keep the Cargo output in the directory restored by the CI cache.
cargo rustc --locked --release --target-dir target -- "$@"
mkdir -p build
install -m 0755 target/release/virtual-gpu build/virtual-gpu
