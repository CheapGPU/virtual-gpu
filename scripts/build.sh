#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

set --
if [ "${VIRTUAL_GPU_ACCEPTANCE_COVERAGE:-}" = 1 ]; then
    # Instrument the device binary only. The VM harness terminates it with
    # SIGTERM, so LLVM's continuous mode keeps profiles available on exit.
    set -- -C instrument-coverage -C llvm-args=-runtime-counter-relocation
fi
cargo rustc --locked --release --target-dir build/cargo -- "$@"
install -m 0755 build/cargo/release/virtual-gpu build/virtual-gpu
