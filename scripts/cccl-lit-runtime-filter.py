#!/usr/bin/env python3
"""Print the pinned CCCL v3.6.1 libcu++ GPU runtime lit filter."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpp_standard", choices=("17", "20"))
    parser.add_argument(
        "--roster", type=Path, help="restrict the filter to these exact GPU test names"
    )
    args = parser.parse_args()

    inventory = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/cccl-v3.6.1-gpu-inventory.json").read_text()
    )
    lit = inventory["lit"]
    unsupported = {
        case["name"]
        for case in lit["unsupported_by_cpp_standard"][args.cpp_standard]["unsupported"]
    }
    groups = lit["groups"]
    runtime = set().union(
        groups["runtime_gpu_kernel"],
        groups["runtime_expected_failure"],
        groups["shell_custom_pending"],
    )
    all_names = set().union(*groups.values())
    excluded = "|".join(re.escape(name) for name in sorted(unsupported))
    pattern = (
        rf"^(?!(?:{excluded})$)libcu\+\+ :: "
        r"(?!cuda/ptx/.*\.compile\.pass\.cpp$)"
        r".*(?:\.pass\.cpp|\.runfail\.cpp|\.sh\.cpp)$"
    )
    selected = {name for name in all_names if re.search(pattern, name)}
    if selected != runtime - unsupported:
        parser.error("the stored inventory does not match the runtime lit filter")
    if args.roster:
        names = args.roster.read_text().splitlines()
        if not names or len(set(names)) != len(names):
            parser.error("expected a nonempty roster with unique libcu++ tests")
        if unknown := set(names) - selected:
            parser.error(f"inapplicable libcu++ GPU tests: {sorted(unknown)}")
        pattern = "^(?:" + "|".join(map(re.escape, names)) + ")$"
    print(pattern)


if __name__ == "__main__":
    main()
