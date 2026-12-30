"""Check that a failing CCCL shard keeps its complete serial result roster."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree


class CcclResultsTests(unittest.TestCase):
    def test_many_failures_keep_case_markers_and_bounded_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = [f"case-{index}" for index in range(100)]
            (root / "ctest-tests.txt").write_text("\n".join(names) + "\n")
            (root / "lit-tests.txt").write_text("libcu++ :: control.pass.cpp\n")
            (root / "lit.json").write_text(
                json.dumps(
                    {
                        "tests": [
                            {"name": "libcu++ :: control.pass.cpp", "code": "PASS", "output": ""}
                        ]
                    }
                )
            )
            suite = ElementTree.Element("testsuite")
            for name in names:
                test = ElementTree.SubElement(suite, "testcase", name=name, status="run")
                ElementTree.SubElement(test, "failure", message="assertion")
                ElementTree.SubElement(test, "system-out").text = (
                    "first failure token\n" + "x" * 16000
                )
            ElementTree.ElementTree(suite).write(root / "ctest.xml")

            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("cccl-results.py")),
                    str(root / "ctest-tests.txt"),
                    str(root / "ctest.xml"),
                    str(root / "lit-tests.txt"),
                    str(root / "lit.json"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            lines = result.stdout.splitlines()
            cases = [line for line in lines if line.startswith("CCCL_CTEST_CASE\t")]
            diagnostics = [line for line in lines if line.startswith("CCCL_CTEST_DIAGNOSTIC\t")]
            self.assertEqual(len(cases), len(names))
            self.assertIn("CCCL_LIT_CASE\tlibcu++ :: control.pass.cpp\tPASS", lines)
            self.assertGreaterEqual(len(diagnostics), 1)
            self.assertIn("first failure token", diagnostics[0])
            self.assertLess(lines.index(diagnostics[0]), lines.index(cases[-1]))
            self.assertLess(lines.index(cases[-1]), lines.index(diagnostics[1]))
            self.assertLess(
                lines.index("CCCL_LIT_CASE\tlibcu++ :: control.pass.cpp\tPASS"),
                lines.index(diagnostics[1]),
            )
            self.assertLessEqual(
                sum(len((line + "\n").encode()) for line in diagnostics), 32 * 1024
            )
            self.assertIn(f"CCCL_CTEST_DIAGNOSTICS_OMITTED\t{len(names) - len(diagnostics)}", lines)


if __name__ == "__main__":
    unittest.main()
