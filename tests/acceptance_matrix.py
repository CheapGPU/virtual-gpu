"""Model applicability and required acceptance evidence for GPU CI."""

import argparse
import json
import pathlib
import re
from collections import Counter
from typing import NamedTuple

from cuda_compatibility_cases import CLUSTER_CASE, STANDALONE, case_ids
from cuda_peer_cases import gpu_pci_address


class FabricScenario(NamedTuple):
    gpus: int
    switches: int
    memory: str


FABRIC_MODELS = {
    "hgx-h100": FabricScenario(8, 4, "6144M"),
    "hgx-h200": FabricScenario(8, 4, "6144M"),
    "hgx-b200": FabricScenario(8, 2, "8192M"),
    "hgx-b300": FabricScenario(8, 2, "8192M"),
    # Two GR100 GSPs boot in one guest while Fabric Manager and NVLSM run.
    "gr100-nvlink": FabricScenario(2, 2, "4096M"),
}
STANDALONE_GPU_MODELS = (
    "gb202",
    "gb100",
    "gb102",
    "gh100",
    "h100-pcie",
    "h200-sxm",
    "gr100",
    "rtx-pro-6000-server",
    "rtx-pro-6000-workstation",
)
MIG_MODELS = (
    "gh100",
    "h100-pcie",
    "h200-sxm",
    "gb100",
    "gb102",
    "rtx-pro-6000-server",
    "rtx-pro-6000-workstation",
    "gr100",
)
DRIVER_MODELS = (*STANDALONE_GPU_MODELS, "ls10", *FABRIC_MODELS, "cx7-bridge")
DRIVER_BRANCHES = ("580", "620")
NCCL_RANKS = (2, 4, 8)
# Expected PCI identities at the VFIO boundary, independently of the device model.
NESTED_CUDA_PCI_IDS = {
    "gb202": ("10de", "2b85", "030000"),
    "gb100": ("10de", "2901", "030200"),
    "gb102": ("10de", "3182", "030200"),
    "gh100": ("10de", "2330", "030200"),
    "h100-pcie": ("10de", "2331", "030200"),
    "h200-sxm": ("10de", "2335", "030200"),
    "gr100": ("10de", "3041", "030200"),
    "rtx-pro-6000-server": ("10de", "2bb5", "030200"),
    "rtx-pro-6000-workstation": ("10de", "2bb1", "030000"),
}
UPSTREAM_CUDA_SAMPLES = ("deviceQuery", "vectorAdd")
UPSTREAM_NCCL_TESTS = ("all_reduce_perf", "all_gather_perf", "reduce_scatter_perf")
UPSTREAM_CUDA_TEST_MODELS = {
    **dict.fromkeys(UPSTREAM_CUDA_SAMPLES, (*STANDALONE_GPU_MODELS, *FABRIC_MODELS)),
    **dict.fromkeys(UPSTREAM_NCCL_TESTS, tuple(FABRIC_MODELS)),
}


def required_compatibility_cases(model, modules=None):
    fabric = FABRIC_MODELS.get(model)
    if fabric:
        devices = [
            gpu_pci_address(module)
            for module in (range(fabric.gpus) if modules is None else modules)
        ]
    else:
        devices = [STANDALONE]
    # Require every case on each applicable PCI device.
    roster = sorted(case_ids())
    return {device: roster.copy() for device in devices}


def driver_branches(model):
    if model in ("gr100", "gr100-nvlink", "pci"):
        return ("620",)
    return DRIVER_BRANCHES


def scenario(
    model,
    branch,
    profile="driver",
    *,
    ranks=None,
    upstream=(),
    compatibility=None,
    mig=False,
    upstream_gpu=None,
):
    row = {
        "model": model,
        "driver_branch": branch,
        "profile": profile,
        "nccl_ranks": ranks if model in FABRIC_MODELS else None,
        "upstream": sorted(upstream),
        "cuda_compatibility": compatibility,
        "mig": mig,
    }
    if upstream_gpu is not None:
        row["upstream_gpu"] = upstream_gpu
    return row


def required_gb202_cccl():
    # Reconcile both stock drivers against the checked-in selection independently
    # of the archive, which could itself be missing a test.
    directory = pathlib.Path(__file__).parent
    return {
        "start": ["direct sm=120 cxx=17"],
        "ctest": [
            [name, "passed"]
            for name in (directory / "cccl-gb202-ctest.txt").read_text().splitlines()
        ],
        "lit": [
            [name, "PASS"] for name in (directory / "cccl-gb202-lit.txt").read_text().splitlines()
        ],
        "result": ["direct ctest=0 lit=0 verification=0"],
    }


def required_scenarios(*, include_vfio=False):
    # These are the supported acceptance combinations. GitHub Actions schedules
    # them independently, so a missing job cannot reduce the expected set.
    for model in DRIVER_MODELS:
        fabric = FABRIC_MODELS.get(model)
        rank_counts = (
            tuple(ranks for ranks in NCCL_RANKS if ranks <= fabric.gpus) if fabric else (None,)
        )
        for branch in driver_branches(model):
            for ranks in rank_counts:
                yield scenario(model, branch, ranks=ranks, mig=model in MIG_MODELS)
            if model == "gb202":
                yield dict(scenario(model, branch), cccl=required_gb202_cccl())
            if include_vfio and model in NESTED_CUDA_PCI_IDS:
                yield scenario(model, branch, "vfio-passthrough")
            upstream = [
                name for name, models in UPSTREAM_CUDA_TEST_MODELS.items() if model in models
            ]
            if fabric:
                for gpu in range(fabric.gpus):
                    yield scenario(
                        model,
                        branch,
                        upstream=UPSTREAM_CUDA_SAMPLES,
                        upstream_gpu=gpu_pci_address(gpu),
                    )
                for ranks in rank_counts:
                    for test in UPSTREAM_NCCL_TESTS:
                        yield scenario(model, branch, ranks=ranks, upstream=(test,))
            elif upstream:
                yield scenario(model, branch, upstream=upstream)
                if model in MIG_MODELS:
                    yield scenario(model, branch, upstream=upstream, mig=True)
            if fabric or model in STANDALONE_GPU_MODELS:
                compatibility = required_compatibility_cases(model)
                yield scenario(
                    model,
                    branch,
                    ranks=rank_counts[0],
                    compatibility=compatibility,
                    mig=model in MIG_MODELS,
                )


def validate_mig_compatibility(evidence, branch):
    if not isinstance(evidence, dict):
        raise ValueError("Missing MIG CUDA compatibility evidence")

    uuid = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    identities = {
        "mig_uuid": f"MIG-{uuid}",
        "parent_uuid": f"GPU-{uuid}",
        "parent_pci_address": r"(?:[0-9a-fA-F]{4}){1,2}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]",
        "driver_version": r"\d+(?:\.\d+){1,2}",
    }
    for field, pattern in identities.items():
        value = evidence.get(field)
        if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
            raise ValueError(f"Invalid MIG CUDA compatibility {field}: {value!r}")
    if evidence["driver_version"].partition(".")[0] != branch:
        raise ValueError(f"MIG CUDA compatibility driver_version must be on R{branch}")

    max_width = evidence.get("cluster_max_width")
    if type(max_width) is not int or max_width < 0:
        raise ValueError(f"Invalid MIG CUDA compatibility cluster maximum: {max_width!r}")
    expected = case_ids()
    if max_width == 0:
        expected.remove("/".join(CLUSTER_CASE))
    cases = evidence.get("passed_cases")
    if (
        not isinstance(cases, list)
        or any(not isinstance(case, str) for case in cases)
        or Counter(cases) != Counter(expected)
    ):
        raise ValueError(f"Incomplete or unexpected MIG CUDA compatibility case IDs: {cases!r}")


def verify_results(directory, revision, *, include_vfio=False):
    expected = Counter(
        json.dumps(row, sort_keys=True) for row in required_scenarios(include_vfio=include_vfio)
    )
    actual = Counter()
    compatibility = {}
    for path in sorted(directory.glob("acceptance-result-*/acceptance.json")):
        record = json.loads(path.read_text())
        if record["revision"] != revision:
            raise ValueError(f"{path}: expected results for {revision}, got {record['revision']}")
        for row in record["scenarios"]:
            if (evidence := row["cuda_compatibility"]) is not None:
                if row["mig"]:
                    row = dict(row)
                    try:
                        validate_mig_compatibility(
                            row.pop("mig_compatibility", None), row["driver_branch"]
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"{path}: {row['model']} R{row['driver_branch']}: {error}"
                        ) from error
                if (
                    not isinstance(evidence, dict)
                    or not evidence
                    or any(not isinstance(outcomes, dict) for outcomes in evidence.values())
                ):
                    raise ValueError(
                        f"{path}: expected CUDA compatibility outcomes keyed by device and case"
                    )
                key = json.dumps(dict(row, cuda_compatibility=None), sort_keys=True)
                devices = compatibility.setdefault(key, {})
                for device, outcomes in evidence.items():
                    if device in devices:
                        raise ValueError(
                            f"{path}: duplicate CUDA compatibility evidence for {row['model']} "
                            f"R{row['driver_branch']} {row['profile']} {device}"
                        )
                    for case, disposition in outcomes.items():
                        if disposition != "pass":
                            raise ValueError(
                                f"{path}: {row['model']} R{row['driver_branch']} {device} {case}: "
                                f"invalid CUDA compatibility disposition {disposition!r}"
                            )
                    devices[device] = sorted(outcomes)
            else:
                actual[json.dumps(row, sort_keys=True)] += 1

    for key, devices in compatibility.items():
        row = dict(json.loads(key), cuda_compatibility=devices)
        actual[json.dumps(row, sort_keys=True)] += 1

    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        details = [f"Missing acceptance: {row}" for row in sorted(missing.elements())]
        details.extend(
            f"Unexpected or duplicate acceptance: {row}" for row in sorted(unexpected.elements())
        )
        raise ValueError("\n".join(details))
    return actual.total()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("revision")
    parser.add_argument(
        "--include-vfio",
        action="store_true",
        help="Require the nested VFIO results used for releases",
    )
    args = parser.parse_args()
    try:
        count = verify_results(args.directory, args.revision, include_vfio=args.include_vfio)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified all {count} required GPU acceptance scenarios.")
