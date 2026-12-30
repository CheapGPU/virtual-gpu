#!/usr/bin/env python3
"""Print applicable pinned CCCL v3.6.1 GPU CTest names for one configuration."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", help="for example, sm120-cpp17")
    parser.add_argument("--unexercised", action="store_true", help="print known empty selections")
    args = parser.parse_args()

    inventory = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/cccl-v3.6.1-gpu-inventory.json").read_text()
    )
    match = re.fullmatch(r"sm(\d+)-cpp(\d+)", args.configuration)
    architectures = {row["sm"] for row in inventory["scenario_rows_per_cpp_standard"]}
    if (
        not match
        or int(match[1]) not in architectures
        or int(match[2]) not in inventory["cpp_standards"]
    ):
        parser.error("configuration is absent from the pinned CCCL inventory")

    ctest = inventory["ctest"]
    candidates = set(ctest["gpu_runtime_names"])
    if len(candidates) != len(ctest["gpu_runtime_names"]):
        parser.error("duplicate CTest names in the pinned inventory")
    exclusions = ctest["unexercised_by_configuration"]
    valid_configs = {
        f"sm{architecture}-cpp{cpp}"
        for architecture in architectures
        for cpp in inventory["cpp_standards"]
    }
    for config, details in exclusions.items():
        names = details["case_names"]
        if (
            config not in valid_configs
            or len(names) != len(set(names))
            or not set(names) <= candidates
        ):
            parser.error(f"invalid unexercised CTest names for {config}")
    unexercised = set(exclusions.get(args.configuration, {}).get("case_names", []))
    selected = unexercised if args.unexercised else candidates - unexercised
    if selected:
        print("\n".join(sorted(selected)))


if __name__ == "__main__":
    main()
