"""Exercise the pinned libcu++ executor without a GPU or changes to the build."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
site = root / "sm120/libcudacxx/test/libcudacxx/lit.site.cfg"
suite = root / "source/libcudacxx/test/libcudacxx"
slow = "cuda/iterators/shuffle_iterator/subscript.pass.cpp"
exception = "cuda/iterators/shuffle_iterator/uniformity.pass.cpp"
control = "cuda/numeric/isclose/isclose.pass.cpp"

with tempfile.TemporaryDirectory(dir=root) as directory:
    # Redirect only the object tree. Discover and execute through the same CCCL
    # configuration as the guest, keeping the real executables out of this probe.
    work = Path(directory)
    config = work / "lit.site.cfg"
    config.write_text(site.read_text() + f"\nconfig.libcudacxx_obj_root = {str(work)!r}\n")
    for name in (slow, exception, control):
        case = Path(name)
        exe = work / "test" / case.parent / "Output" / (case.name + ".exe")
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("#!/bin/sh\n" + ("exit 0\n" if name == control else "exec sleep 3\n"))
        exe.chmod(0o755)

    report = work / "lit.json"
    pattern = "|".join(re.escape(name) for name in (slow, exception, control))
    run = subprocess.run(
        [
            "sh",
            Path(__file__).with_name("cccl-lit.sh"),
            "1",
            "-j",
            "1",
            "--order=lexical",
            "--filter",
            rf"^libcu\+\+ :: (?:{pattern})$",
            "--output",
            report,
            suite,
        ],
        env={**os.environ, "LIBCUDACXX_SITE_CONFIG": str(config)},
        # Keep the expected error out of successful CI logs.
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    if not report.is_file():
        sys.exit(run.stdout)
    results = json.loads(report.read_text())["tests"]
    actual = {test["name"]: test["code"] for test in results}
    expected = {
        f"libcu++ :: {slow}": "UNRESOLVED",
        f"libcu++ :: {exception}": "PASS",
        f"libcu++ :: {control}": "PASS",
    }
    if run.returncode != 1 or actual != expected or len(results) != len(expected):
        sys.exit(f"Unexpected libcu++ timeout probe exit {run.returncode}\n{run.stdout}")
    failed = next(test for test in results if test["code"] == "UNRESOLVED")
    output = failed["output"]
    if "Reached timeout of 1 seconds" not in output or Path(slow).name not in output:
        sys.exit(f"Missing executor timeout diagnostic for {slow}\n{run.stdout}")
    print("libcu++ timeout stopped the slow case and both subsequent cases passed")
