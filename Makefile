.PHONY: all test
all:
	./scripts/build.sh

test:
	cargo test --locked --target-dir build/cargo
