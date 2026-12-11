#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

cargo build --locked --release --target-dir build/cargo
install -m 0755 build/cargo/release/virtual-gpu build/virtual-gpu
