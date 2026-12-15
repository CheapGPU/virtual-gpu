import contextlib
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_libvirt", ROOT / "tests/run-libvirt.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class TestQemuTimeout(unittest.TestCase):
    def test_hosted_budget_applies_only_to_the_direct_driver_guest(self):
        cases = (
            (True, False, False, False, 50),
            (True, False, True, False, 60),
            (True, False, False, True, 67),
            (False, True, False, False, 20),
            (False, False, False, False, 12),
        )
        with patch.dict(os.environ, {"VIRTUAL_GPU_DRIVER_TIMEOUT_MINUTES": "50"}):
            for driver, nested_cuda, extended_nccl, compatibility_suite, minutes in cases:
                with self.subTest(minutes=minutes):
                    self.assertEqual(
                        runner.qemu_timeout_seconds(
                            driver=driver,
                            nested_cuda=nested_cuda,
                            extended_nccl=extended_nccl,
                            compatibility_suite=compatibility_suite,
                        ),
                        minutes * 60,
                    )

    def test_direct_driver_uses_the_local_budget_without_an_override(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(
                runner.qemu_timeout_seconds(
                    driver=True,
                    nested_cuda=False,
                    extended_nccl=False,
                    compatibility_suite=False,
                ),
                20 * 60,
            )


class TestActionInputs(unittest.TestCase):
    def validate(self, inputs):
        env = {**os.environ, "VIRTUAL_GPU_ACTION_INPUTS": json.dumps(inputs)}
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/action-test.py"), "--validate-only"],
            env=env, capture_output=True, text=True,
        )

    def test_validation_accepts_modes_before_build(self):
        for inputs in (
            {"model": "hgx-h100", "nccl-ranks": "8"},
            {"model": "hgx-h100", "nccl-ranks": "8", "driver-branch": "580"},
            {"profile": "vfio-passthrough", "model": "gb202", "driver-branch": "580"},
            {"profile": "vfio-passthrough", "model": "pci", "vendor-id": "1002",
             "device-id": "73bF", "class-code": "030000"},
        ):
            with self.subTest(inputs=inputs):
                result = self.validate(inputs)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_combinations_and_identity_are_rejected(self):
        for inputs, message in (
            ({"model": "pci"}, "the driver profile requires a stock-driver device model"),
            ({"profile": ""}, "argument --profile: invalid choice"),
            ({"model": "gb202", "nccl-ranks": "4"}, "--nccl-ranks requires an HGX model"),
            ({"model": "gr100", "driver-branch": "580"}, "R580 requires an NVIDIA device"),
            ({"model": "gb202", "driver-branch": "595"}, "argument --driver-branch: invalid choice"),
            ({"profile": "vfio-passthrough", "model": "pci", "vendor-id": "100"},
             "argument --vendor: expected 4 hex digits"),
        ):
            with self.subTest(inputs=inputs):
                result = self.validate(inputs)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)


class TestFailureSummary(unittest.TestCase):
    def report(self, transcript, *, profile="driver", model="hgx-b200", error=None, upstream=()):
        error = error or RuntimeError("guest test failed")

        def fail(work, *_args, **_kwargs):
            if transcript is not None:
                (work / "guest.log").write_bytes(transcript.encode())
            raise error

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / ".work").mkdir()
            image = root / "image"
            binary = root / "binary"
            image.touch()
            binary.touch()
            summary = root / "summary.md"
            argv = ["run-libvirt.py", str(image), "--gpu-binary", str(binary),
                    "--profile", profile, "--model", model]
            if model.startswith("hgx-"):
                argv.extend(("--nccl-ranks", "8"))
            for name in upstream:
                test = root / name
                test.touch(mode=0o755)
                argv.extend(("--upstream-cuda-test", str(test)))
            stderr = io.StringIO()
            with (
                patch.object(runner, "ROOT", root),
                patch.object(runner, "run", fail),
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(summary)),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(type(error)) as caught,
            ):
                runner.main()
            self.assertIs(caught.exception, error)
            report = summary.read_text()
            self.assertEqual(report, stderr.getvalue())
            return report

    def test_nccl_cleanup_and_exit_code_are_reported_from_serial_output(self):
        report = self.report(
            "[  320.200] cloud-init[272]: NCCL_COMM_INIT_START\r\n"
            "[  340.300] cloud-init[272]: NCCL_PHASE_CLEANUP_SECONDS=8.0\r\n"
            "[  340.400] cloud-init[272]: HGX_B200_NCCL_ALLREDUCE_READY\r\n"
            "unrelated fixture credential=synthetic-secret\r\n"
            "GPU_VFIO_TEST_RESULT=137\r\n"
        )
        self.assertIn("NCCL cleanup complete, awaiting process exit", report)
        self.assertIn("Guest exit code `137`", report)
        self.assertIn("NCCL ranks 8", report)
        self.assertNotIn("synthetic-secret", report)

    def test_single_gpu_reports_the_last_cuda_milestone(self):
        report = self.report(
            "nvidia-smi -L exit status: 0\nCUDA_RTX5090_VECTOR_ADD_READY\n"
            "GPU_VFIO_TEST_RESULT=1\n",
            model="gb202",
        )
        self.assertIn("CUDA vector addition verified", report)
        self.assertIn("Guest exit code `1`", report)

    def test_failure_summary_lists_the_selected_upstream_tests(self):
        report = self.report(
            "UPSTREAM_CUDA_TEST_START=deviceQuery\nUPSTREAM_CUDA_TEST_START=vectorAdd\n"
            "GPU_VFIO_TEST_RESULT=1\n",
            model="gh100", upstream=("deviceQuery", "vectorAdd"),
        )
        self.assertIn("Upstream CUDA tests `deviceQuery`, `vectorAdd`", report)

    def test_nested_exit_and_host_timeout_have_separate_results(self):
        report = self.report(
            "[   10.110] cloud-init[12]: [ 4.200] cloud-init[20]: GPU_NESTED_CUDA_RESULT=137\n",
            profile="vfio-passthrough", model="gb202",
            error=subprocess.TimeoutExpired(["qemu-system-x86_64"], 1800),
        )
        self.assertIn("Nested CUDA guest exited", report)
        self.assertIn("Nested CUDA guest exit code `137`", report)
        self.assertIn("Guest exit code `unavailable`", report)
        self.assertIn("Host process timed out after 1800 seconds", report)


class TestCudaCompatibilitySummary(unittest.TestCase):
    def test_reports_each_case_and_rejects_incomplete_or_nonpassing_results(self):
        case = "[   10.0] cloud-init[20]: CUDA_COMPAT_RESULT\tptx\taddc_cc_u32\t{}\t3.1\r\n"
        completion = "CUDA_COMPAT_COMPLETE\tpass={}\tfail=0\tskip={}\ttimeout=0\terror=0\r\n"
        for transcript, passed, message in (
            (case.format("pass") + completion.format(1, 0), True, "Completed all cases."),
            (case.format("skip") + completion.format(0, 1), False, "| `addc_cc_u32` | skip |"),
            (case.format("pass") + completion.format(2, 0), False, "did not complete the suite"),
        ):
            with self.subTest(transcript=transcript), tempfile.TemporaryDirectory() as tmp:
                console = pathlib.Path(tmp) / "guest.log"
                console.write_bytes(transcript.encode())
                with patch.object(runner, "publish_summary") as summary:
                    self.assertEqual(runner.report_cuda_compatibility(console, "gh100"), passed)
                self.assertIn(message, summary.call_args.args[0])


class TestUpstreamCudaInputs(unittest.TestCase):
    def test_builder_validates_target_independently_of_guest_driver_branch(self):
        env = {name: value for name, value in os.environ.items() if name != "NVIDIA_DRIVER_BRANCH"}
        result = subprocess.run(
            [str(ROOT / "scripts/build-upstream-cuda-tests.sh"), "unused", "invalid"],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Unsupported CUDA sample target: invalid", result.stderr)

    def validate(self, model, profile, *names, suite=False):
        command = [sys.executable, str(ROOT / "tests/run-libvirt.py"), "--validate-only",
                   "--profile", profile, "--model", model]
        for name in names:
            command.extend(("--upstream-cuda-test", name))
        if suite:
            command.extend(("--cuda-compatibility-suite", "cuda-compatibility.tar.gz"))
        return subprocess.run(command, capture_output=True, text=True)

    def test_upstream_test_requires_its_stock_driver_model(self):
        for name, profile, model, status in (
            ("deviceQuery", "driver", "gh100", 0),
            ("vectorAdd", "driver", "gr100", 0),
            ("vectorAdd", "driver", "gb202", 0),
            ("all_reduce_perf", "driver", "hgx-h100", 0),
            ("all_reduce_perf", "driver", "gb202", 2),
            ("deviceQuery", "vfio-passthrough", "gb202", 2),
            ("device-query", "driver", "gh100", 2),
        ):
            with self.subTest(name=name, profile=profile, model=model):
                result = self.validate(model, profile, name)
                self.assertEqual(result.returncode, status, result.stderr)

    def test_compatibility_suite_accepts_models_with_native_cub_targets(self):
        for model, profile, status in (
            ("gh100", "driver", 0),
            ("gb100", "driver", 0),
            ("gb102", "driver", 0),
            ("gb202", "driver", 0),
            ("gr100", "driver", 0),
            ("hgx-h100", "driver", 2),
            ("gb202", "vfio-passthrough", 2),
        ):
            with self.subTest(model=model, profile=profile):
                result = self.validate(model, profile, suite=True)
                self.assertEqual(result.returncode, status, result.stderr)

    def test_repeated_options_validate_every_executable(self):
        result = self.validate("gh100", "driver", "deviceQuery", "vectorAdd")
        self.assertEqual(result.returncode, 0, result.stderr)

        incompatible = self.validate("gh100", "driver", "deviceQuery", "all_reduce_perf")
        self.assertEqual(incompatible.returncode, 2)
        self.assertIn("all_reduce_perf requires", incompatible.stderr)
        duplicate = self.validate("gh100", "driver", "deviceQuery", "other/deviceQuery")
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("specify each upstream CUDA test at most once", duplicate.stderr)


if __name__ == "__main__":
    unittest.main()
