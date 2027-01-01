import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from argparse import Namespace
from unittest.mock import Mock, call, patch

import acceptance_matrix
import wait_for_domain
from cuda_compatibility_cases import (
    CLUSTER_CASE,
    STANDALONE,
    case_ids,
)
from cuda_compatibility_cases import (
    cases as compatibility_cases,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_libvirt", ROOT / "tests/run-libvirt.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def mig_evidence(branch, max_width=2):
    passed = case_ids()
    if max_width == 0:
        passed.remove("/".join(CLUSTER_CASE))
    return {
        "mig_uuid": "MIG-00000000-0000-0000-0000-000000000001",
        "parent_uuid": "GPU-00000000-0000-0000-0000-000000000002",
        "parent_pci_address": "00000000:01:00.0",
        "driver_version": f"{branch}.1.2",
        "cluster_max_width": max_width,
        "passed_cases": sorted(passed),
    }


class TestCcclResults(unittest.TestCase):
    def test_cccl_replay_options(self):
        command = [sys.executable, ROOT / "tests/run-libvirt.py", "--validate-only"]
        archive = ("--cccl-suite", "cccl.tar.gz", "--cccl-minutes", "5")
        for model, inputs, expected in (
            ("hgx-h100", (*archive, "--cccl-fabric-all-gpus"), 0),
            ("hgx-h100", ("--cccl-fabric-all-gpus",), 2),
            ("gb202", (*archive, "--cccl-fabric-all-gpus"), 2),
            ("gb202", (*archive, "--cccl-lit-workers", "2"), 0),
            ("gb202", ("--cccl-lit-workers", "2"), 2),
            ("gb202", (*archive, "--cccl-lit-workers", "0"), 2),
            ("gb202", (*archive, "--cccl-lit-workers", "-1"), 2),
        ):
            with self.subTest(model=model, inputs=inputs):
                result = subprocess.run(
                    [*command, "--model", model, *inputs],
                    check=False,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_a_native_success_can_still_leave_workloads_unexercised(self):
        name = "libcu++ :: cuda/managed_accessor.1.runfail.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            ctest_roster = work / "ctest-tests.txt"
            ctest_roster.write_text("cub.test.block.scan_api\n")
            ctest = work / "ctest.xml"
            lit_roster = work / "lit-tests.txt"
            lit_roster.write_text(f"{name}\n")
            lit = work / "lit.json"
            command = [
                sys.executable,
                ROOT / "tests/cccl-results.py",
                ctest_roster,
                ctest,
                lit_roster,
                lit,
            ]
            for ctest_status, lit_status, device_output, expected_status, expected_lit in (
                ("run", "PASS", "Exited after the expected device assertion", 0, "PASS"),
                (
                    "run",
                    "PASS",
                    "CUDA ERROR: cudaErrorNoDevice: no CUDA-capable device is detected",
                    1,
                    "NO_DEVICE",
                ),
                ("notrun", "PASS", "Exited after the expected device assertion", 1, "PASS"),
                ("disabled", "PASS", "Exited after the expected device assertion", 1, "PASS"),
                ("run", "UNSUPPORTED", "", 1, "UNSUPPORTED"),
                ("run", "UNRESOLVED", "", 1, "UNRESOLVED"),
            ):
                with self.subTest(ctest=ctest_status, lit=lit_status):
                    ctest.write_text(
                        f'<testsuite><testcase name="cub.test.block.scan_api" '
                        f'status="{ctest_status}"/></testsuite>'
                    )
                    lit.write_text(
                        json.dumps(
                            {"tests": [{"name": name, "code": lit_status, "output": device_output}]}
                        )
                    )
                    result = subprocess.run(command, check=False, text=True, capture_output=True)
                    self.assertEqual(result.returncode, expected_status, result.stderr)
                    reported_ctest = "passed" if ctest_status == "run" else ctest_status
                    self.assertIn(
                        f"CCCL_CTEST_CASE\tcub.test.block.scan_api\t{reported_ctest}", result.stdout
                    )
                    self.assertIn(f"CCCL_LIT_CASE\t{name}\t{expected_lit}", result.stdout)
            scan = "cub.test.block.scan_api"
            barrier = "libcudacxx.test.cuda.barrier.shared_memory_barrier"
            no_assertions = (
                "<system-out>test cases: 1 | 1 passed\nassertions: - none -</system-out>"
            )
            for case, junit_detail, expected_case, expected_status in (
                (scan, '<failure message="Assertion failed"/>', "failed", 0),
                (scan, '<failure message="Timeout"/>', "timeout", 0),
                (scan, '<error message="Setup failed"/>', "error", 0),
                (scan, "<skipped/>", "skipped", 1),
                (scan, "<system-out>cudaErrorNoDevice</system-out>", "no-device", 1),
                (scan, "<system-out>No tests ran</system-out>", "no-cases", 1),
                (
                    scan,
                    "<system-out>test cases:  2 |  1 passed | 1 skipped\n"
                    "assertions: 90 | 90 passed</system-out>",
                    "partial",
                    1,
                ),
                (
                    scan,
                    "<system-out>test cases: 2 | 2 skipped\nassertions: - none -</system-out>",
                    "skipped",
                    1,
                ),
                (
                    scan,
                    "<system-out>test cases:  1 |  0 passed | 1 skipped\n"
                    "assertions: 56 | 56 passed</system-out>",
                    "skipped",
                    1,
                ),
                (scan, no_assertions, "passed", 0),
                (barrier, no_assertions, "skipped", 1),
                (
                    barrier,
                    "<system-out>All tests passed (2 assertions in 1 test case)</system-out>",
                    "passed",
                    0,
                ),
                (
                    scan,
                    '<failure message="Assertion failed"/>'
                    "<system-out>test cases: 2 | 1 failed | 1 skipped</system-out>",
                    "failed",
                    0,
                ),
            ):
                with self.subTest(case=case, junit_detail=junit_detail):
                    ctest_roster.write_text(f"{case}\n")
                    ctest.write_text(
                        f'<testsuite><testcase name="{case}" '
                        f'status="run">{junit_detail}</testcase></testsuite>'
                    )
                    lit.write_text(
                        json.dumps(
                            {
                                "tests": [
                                    {
                                        "name": name,
                                        "code": "PASS",
                                        "output": "Expected device assertion",
                                    }
                                ]
                            }
                        )
                    )
                    result = subprocess.run(command, check=False, text=True, capture_output=True)
                    self.assertEqual(result.returncode, expected_status, result.stderr)
                    self.assertIn(f"CCCL_CTEST_CASE\t{case}\t{expected_case}", result.stdout)


class TestVmToolLoader(unittest.TestCase):
    def test_ci_uses_pinned_action_checkout_for_cpu_profiles(self):
        content = b"PROFILE_SOURCE = 'pinned action checkout'\n"
        path = "vm-cpu-profiles/vm_cpu_profiles.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            actions = root / "actions"
            detector = actions / "capture-vm-console/systemd_boot_failure.py"
            detector.parent.mkdir(parents=True)
            detector.touch()
            profile = actions / path
            profile.parent.mkdir()
            profile.write_bytes(content)
            work = root / "work"
            work.mkdir()
            with (
                patch.dict(
                    os.environ,
                    {"GITHUB_ACTIONS": "true", "VM_BOOT_FAILURE_DETECTOR": str(detector)},
                ),
                patch.object(
                    runner,
                    "VM_TOOLS",
                    {"revision": "pinned", "sha256": {path: hashlib.sha256(content).hexdigest()}},
                ),
                patch.object(
                    runner.urllib.request,
                    "urlopen",
                    side_effect=AssertionError("CI fetched the tool again"),
                ),
            ):
                self.assertEqual(
                    runner.load_vm_cpu_profiles(work)["PROFILE_SOURCE"], "pinned action checkout"
                )
                profile.write_bytes(b"changed after pinning\n")
                with self.assertRaisesRegex(RuntimeError, "pinned SHA256"):
                    runner.load_vm_cpu_profiles(work)


class TestQemuTimeout(unittest.TestCase):
    def test_hosted_budget_applies_only_to_the_direct_driver_guest(self):
        cases = (
            (True, False, False, 0, False, 50),
            (True, False, True, 0, True, 60),
            (True, False, False, 1, False, 67),
            (True, False, False, 2, False, 84),
            (True, False, False, 2, True, 84),
            (True, False, False, 8, True, 186),
            (False, True, False, 0, False, 35),
            (False, True, False, 1, False, 52),
            (False, False, False, 0, False, 12),
        )
        with patch.dict(os.environ, {"VIRTUAL_GPU_DRIVER_TIMEOUT_MINUTES": "50"}):
            for (
                driver,
                nested_cuda,
                extended_nccl,
                compatibility_suites,
                verify_fabric_gpus,
                minutes,
            ) in cases:
                with self.subTest(minutes=minutes):
                    self.assertEqual(
                        runner.qemu_timeout_seconds(
                            driver=driver,
                            nested_cuda=nested_cuda,
                            extended_nccl=extended_nccl,
                            compatibility_suites=compatibility_suites,
                            verify_fabric_gpus=verify_fabric_gpus,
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
                    compatibility_suites=0,
                ),
                20 * 60,
            )


class TestOuterVmWait(unittest.TestCase):
    def test_cx7_ready_marker_split_across_serial_reads(self):
        serial = Mock()
        serial.read.side_effect = [
            b"[   17.355225] cloud-init[211]: CX7_RDMA_LIST",
            b"ENING\r\n",
        ]
        timer = Mock(deadline=1000)
        process = Mock()
        process.poll.return_value = None
        wait = runner.GuestWait(
            process, serial, timer, io.StringIO(), Mock(), markers=("CX7_RDMA_LISTENING",)
        )
        with patch.object(runner.time, "monotonic", side_effect=[1, 2]):
            self.assertFalse(wait.poll())
            self.assertEqual(wait.seen_markers, set())
            self.assertFalse(wait.poll())
            self.assertEqual(wait.seen_markers, {"CX7_RDMA_LISTENING"})

    def test_only_complete_outer_markers_change_the_phase(self):
        serial = Mock()
        serial.read.side_effect = [
            b"VM_TEST_STARTED\r\nGPU_NESTED_CUDA_RESULT=0\nGPU_VFIO_TEST_RESULT=0",
            b"\r\ncloud-init[123]: VM_POWEROFF_REQUESTED\nVM_POWER",
            b"OFF_REQUESTED\r\n",
        ]
        timer = Mock(deadline=1000)
        process = Mock()
        process.poll.return_value = None
        wait = runner.GuestWait(process, serial, timer, io.StringIO(), Mock())
        with patch.object(runner.time, "monotonic", side_effect=[1, 10, 13]):
            for _ in range(3):
                self.assertFalse(wait.poll())
        self.assertEqual(
            timer.advance.call_args_list,
            [
                call("test", 1),
                call("finalize", 10),
                call("shutdown", 13),
            ],
        )

    def test_first_pci_failure_is_captured_before_a_later_qemu_failure(self):
        error = (
            "VFIO_TEST_CARD_WAIT cycle=1 outcome=timed_out last_phase=kernel_boot "
            "elapsed_seconds=60.00 shutdown_seconds=unobserved"
        )
        prefix = b"[ 60.1] cloud-init[12]: [ 16.8] cloud-init[7]: "
        line = prefix + error.encode()
        serial = Mock()
        serial.read.side_effect = [
            b"x" * 600,
            error.encode() + b"\n" + line[:140],
            line[140:] + b"\n",
            b"",
        ]
        process = Mock(args=["qemu"])
        process.poll.side_effect = [None, None, None, 1]
        timer = Mock(phase="test", deadline=1000)
        timer.durations.return_value = {"test": 90}
        wait = runner.GuestWait(process, serial, timer, io.StringIO(), Mock())
        with patch.object(runner.time, "monotonic", return_value=90):
            self.assertFalse(wait.poll())
            self.assertFalse(wait.poll())
            wait.record_failure.assert_not_called()
            self.assertFalse(wait.poll())
            wait.record_failure.assert_called_once_with("inner", "pci_cycle", error)
            with self.assertRaises(subprocess.CalledProcessError):
                wait.poll()
            self.assertEqual(
                wait.record_failure.call_args_list[0], call("inner", "pci_cycle", error)
            )

    def test_passing_script_still_requires_clean_exit_before_deadline(self):
        for status, expected in (
            (None, runner.GuestPhaseTimeout),
            (1, subprocess.CalledProcessError),
        ):
            with self.subTest(status=status):
                process = Mock(args=["qemu"])
                process.poll.return_value = status
                timer = Mock(phase="shutdown", starts={"shutdown": 10}, deadline=100)
                timer.durations.return_value = {"shutdown": 90}
                serial = io.BytesIO(b"GPU_VFIO_TEST_RESULT=0\n")
                serial.name = "guest.log"
                wait = runner.GuestWait(process, serial, timer, io.StringIO(), Mock())
                with (
                    patch.object(
                        runner.time, "monotonic", return_value=100 if status is None else 20
                    ),
                    self.assertRaises(expected) as caught,
                ):
                    wait.poll()
                if status is None:
                    self.assertEqual(
                        (caught.exception.phase, caught.exception.timeout), ("shutdown", 90)
                    )


class TestNestedVmWait(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.console = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "serial.log"
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(wait_for_domain, "uptime", lambda: self.now))
        self.enterContext(patch.object(time, "sleep", self.advance))
        self.query = self.enterContext(patch.object(subprocess, "run"))
        self.stats = self.enterContext(patch.object(subprocess, "check_output"))
        self.stats.return_value = "Domain: 'vm'\n  state.state=1\n  vcpu.0.state=1\n"
        self.diagnostics = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def advance(self, seconds):
        self.now += seconds

    def test_pci_boot_can_outlast_exit_allowance_and_still_shut_down(self):
        def query(command, **kwargs):
            if self.now < 120:
                self.advance(30)
                return subprocess.CompletedProcess(command, 0, "running")
            self.console.write_bytes(b"VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED\r\n")
            return subprocess.CompletedProcess(command, 0, "shut off (shutdown)\n")

        self.query.side_effect = query
        self.assertTrue(wait_for_domain.wait_for_domain("vm", self.console, 300, 90, cycle=1))
        self.assertIn("last_phase=poweroff_requested", self.output.getvalue())
        self.stats.assert_not_called()

    def test_first_pci_checkpoint_starts_when_the_controller_begins_waiting(self):
        self.now = 200
        self.console.write_bytes(b"Linux version 6.17\n")
        self.query.return_value.stdout = "running"
        with self.assertRaises(wait_for_domain.FirstPciTimeout):
            wait_for_domain.wait_for_domain(
                "vm", self.console, 720, 90, cycle=1, first_pci_seconds=60
            )
        self.assertEqual(self.now, 260)
        self.assertIn(
            "cycle=1 outcome=timed_out last_phase=kernel_boot elapsed_seconds=60.00",
            self.output.getvalue(),
        )
        self.stats.assert_called_once()

    def test_poll_timeout_at_first_pci_checkpoint_uses_pre_destroy_state(self):
        def query(command, *, timeout, **kwargs):
            self.advance(timeout)
            raise subprocess.TimeoutExpired(command, timeout)

        self.query.side_effect = query
        with self.assertRaises(wait_for_domain.FirstPciTimeout):
            wait_for_domain.wait_for_domain(
                "vm", self.console, 720, 90, cycle=1, first_pci_seconds=60
            )
        self.assertEqual(self.now, 60)
        self.stats.assert_called_once()
        self.assertIn("vcpu.0.state=1", self.diagnostics.getvalue())

    def test_late_shutdown_cannot_pass_or_request_a_retry(self):
        def query(command, *, timeout, **kwargs):
            self.advance(timeout)
            return subprocess.CompletedProcess(command, 0, "shut off (shutdown)")

        self.query.side_effect = query
        self.assertFalse(
            wait_for_domain.wait_for_domain(
                "vm",
                self.console,
                720,
                90,
                cycle=1,
                first_pci_seconds=60,
            )
        )

    def test_a_running_poll_cannot_replace_missing_or_nonrunning_pre_destroy_state(self):
        self.query.return_value.stdout = "running"
        for stats in (
            "",
            "vcpu.0.state=1",
            "state.state=3",
            "state.state=5",
            "state.state=6",
            "state.state=1\nstate.state=6",
            "state.state=10",
            subprocess.CalledProcessError(1, ["virsh"], output="state.state=1"),
            subprocess.TimeoutExpired(["virsh"], 1),
            OSError(),
        ):
            with self.subTest(stats=stats):
                self.now = 0
                self.stats.side_effect = [stats]
                self.assertFalse(
                    wait_for_domain.wait_for_domain(
                        "vm",
                        self.console,
                        720,
                        90,
                        cycle=1,
                        first_pci_seconds=60,
                    )
                )

    def test_first_pci_checkpoint_cannot_extend_the_scenario_deadline(self):
        self.query.return_value.stdout = "running"

        def stats(command, *, timeout, **kwargs):
            self.advance(timeout)
            return "state.state=1"

        self.stats.side_effect = stats
        self.assertFalse(
            wait_for_domain.wait_for_domain(
                "vm",
                self.console,
                61,
                90,
                cycle=1,
                first_pci_seconds=60,
            )
        )
        self.assertEqual(self.now, 61)

    def test_other_deadlines_and_libvirt_failures_do_not_request_a_retry(self):
        self.query.return_value.stdout = "running"
        for cycle, deadline in ((1, 50), (1, 60), (2, 720), (None, 1800)):
            with self.subTest(cycle=cycle, deadline=deadline):
                self.now = 0
                self.assertFalse(
                    wait_for_domain.wait_for_domain(
                        "vm",
                        self.console,
                        deadline,
                        90,
                        cycle=cycle,
                        first_pci_seconds=60,
                    )
                )
                self.assertEqual(self.now, deadline)
        self.now = 0
        self.query.side_effect = subprocess.TimeoutExpired(["virsh"], 60)
        self.assertFalse(
            wait_for_domain.wait_for_domain(
                "vm",
                self.console,
                720,
                90,
                cycle=1,
                first_pci_seconds=60,
            )
        )

    def test_poweroff_marker_starts_one_bounded_exit_wait(self):
        self.console.write_bytes(b"VFIO_NESTED_CUDA_POWEROFF_REQUESTED\n")
        self.query.return_value.stdout = "running"
        self.assertFalse(
            wait_for_domain.wait_for_domain(
                "vm",
                self.console,
                300,
                90,
                detect_boot_failure=lambda path: None,
            )
        )
        self.assertEqual(self.now, 90)
        self.assertIn("VFIO_NESTED_CUDA_STATE=shutdown timed out", self.output.getvalue())

    def test_terminal_boot_failure_ends_the_wait_while_the_domain_is_running(self):
        self.console.write_bytes(b"booting\n")
        self.query.return_value = subprocess.CompletedProcess([], 0, "running")
        reason = "systemd manager startup failed"
        self.assertFalse(
            wait_for_domain.wait_for_domain(
                "vm",
                self.console,
                1800,
                90,
                detect_boot_failure=lambda path: reason,
            )
        )
        self.assertEqual(self.now, 0)
        self.assertIn(f"VFIO_NESTED_CUDA_STATE={reason}", self.output.getvalue())

    def test_virsh_uses_only_the_time_remaining_in_the_second_cycle(self):
        self.now = 719
        self.query.side_effect = subprocess.TimeoutExpired(["virsh"], 1)
        self.assertFalse(wait_for_domain.wait_for_domain("vm", self.console, 720, 90, cycle=2))
        self.assertEqual(self.query.call_args.kwargs["timeout"], 1)
        self.assertIn("cycle=2 outcome=timed_out", self.output.getvalue())

    def test_pci_poweroff_request_requires_clean_shutdown_evidence(self):
        self.console.write_bytes(b"VFIO_TEST_CARD_GUEST_POWEROFF_REQUESTED\n")
        self.query.side_effect = [
            subprocess.CalledProcessError(1, ["virsh"]),
            subprocess.CompletedProcess(["virsh"], 0, "shut off (crashed)\n"),
        ]
        for reason in ("unavailable", "crashed"):
            with self.subTest(reason=reason):
                self.assertFalse(
                    wait_for_domain.wait_for_domain(
                        "vm",
                        self.console,
                        720,
                        90,
                        cycle=1,
                        first_pci_seconds=60,
                    )
                )
                self.assertIn(reason, self.output.getvalue())


class TestActionInputs(unittest.TestCase):
    def validate(self, inputs):
        env = {**os.environ, "VIRTUAL_GPU_ACTION_INPUTS": json.dumps(inputs)}
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/action-test.py"), "--validate-only"],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_validation_accepts_modes_before_build(self):
        for inputs in (
            {"model": "hgx-h100", "nccl-ranks": "8"},
            {"model": "hgx-h100", "nccl-ranks": "8", "driver-branch": "580"},
            {"model": "hgx-h200", "nccl-ranks": "4", "driver-branch": "620"},
            {"model": "hgx-h200", "nccl-ranks": "8", "driver-branch": "580"},
            {"model": "gh100", "driver-branch": "580", "mig": "true"},
            {"model": "gr100-nvlink"},
            {"model": "gr100-nvlink", "nccl-ranks": "2", "driver-branch": "620"},
            {"profile": "vfio-passthrough", "model": "gb202", "driver-branch": "580"},
            {"profile": "driver-and-vfio", "model": "gh100", "driver-branch": "580", "mig": "true"},
            {"profile": "vfio-passthrough", "model": "gr100", "driver-branch": "620"},
            {
                "profile": "vfio-passthrough",
                "model": "pci",
                "vendor-id": "1002",
                "device-id": "73bF",
                "class-code": "030000",
            },
        ):
            with self.subTest(inputs=inputs):
                result = self.validate(inputs)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_combinations_and_identity_are_rejected(self):
        for inputs, message in (
            ({"model": "pci"}, "the driver profile requires a stock-driver device model"),
            ({"profile": ""}, "argument --profile: invalid choice"),
            (
                {"profile": "driver-and-vfio", "model": "pci"},
                "requires a standalone CUDA GPU model",
            ),
            ({"profile": "vfio-passthrough", "model": "hgx-h100"}, "supports the driver profile"),
            (
                {"profile": "vfio-passthrough", "model": "gh100", "mig": "true"},
                "requires a direct driver test",
            ),
            (
                {"profile": "vfio-passthrough", "model": "gr100", "driver-branch": "580"},
                "R580 requires an NVIDIA device",
            ),
            ({"model": "gb202", "nccl-ranks": "4"}, "--nccl-ranks requires a fabric model"),
            ({"model": "gr100", "driver-branch": "580"}, "R580 requires an NVIDIA device"),
            ({"model": "gr100-nvlink", "driver-branch": "580"}, "R580 requires an NVIDIA device"),
            ({"model": "gr100-nvlink", "nccl-ranks": "4"}, "supports at most 2 NCCL ranks"),
            (
                {"model": "gb202", "driver-branch": "595"},
                "argument --driver-branch: invalid choice",
            ),
            (
                {"profile": "vfio-passthrough", "model": "pci", "vendor-id": "100"},
                "argument --vendor: expected 4 hex digits",
            ),
        ):
            with self.subTest(inputs=inputs):
                result = self.validate(inputs)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)


class TestGuestResult(unittest.TestCase):
    def test_inner_and_outer_guests_report_distinct_results_and_poweroff(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", pathlib.Path(tmp)):
            work = pathlib.Path(tmp)
            (work / "tests").mkdir()
            (work / "tests/check.sh").write_text("exit 0\n")
            runtime = Mock()
            runtime.serial_test.return_value = {}
            for result, started, poweroff in (
                ("GPU_VFIO_TEST_RESULT", "VM_TEST_STARTED", "VM_POWEROFF_REQUESTED"),
                ("GPU_NESTED_CUDA_RESULT", None, "VFIO_NESTED_CUDA_POWEROFF_REQUESTED"),
            ):
                with self.subTest(result=result):
                    runner.prepare_seed(work, runtime, "check.sh", [], result_marker=result)
                    runtime.serial_test.assert_called_with(
                        "env NVIDIA_DRIVER_BRANCH=620 sh /root/check.sh",
                        result=result,
                        started=started,
                        poweroff=poweroff,
                    )

    def test_cx7_transfer_accepts_both_serial_prefixes(self):
        transfer = (
            "[   13.727593] cloud-init[226]: CX7_RDMA_RC_VERIFIED endpoint=2 bytes=262144\n"
            "[   13.741744] cloud-init[226]: CX7_RDMA_PAYLOAD_VERIFIED endpoint=2 bytes=8192\n"
            "GPU_VFIO_TEST_RESULT=0\n"
        )
        for prompt in ("", "virtual-gpu-test login: "):
            with self.subTest(prompt=prompt):
                runner.check_cx7_transfer_result(prompt + transfer, 2)

    def test_cx7_transfer_requires_both_exact_markers_and_guest_success(self):
        rc = "CX7_RDMA_RC_VERIFIED endpoint=2 bytes=262144\n"
        payload = "CX7_RDMA_PAYLOAD_VERIFIED endpoint=2 bytes=8192\n"
        result = "GPU_VFIO_TEST_RESULT=0\n"
        prefix = "virtual-gpu-test login: [   13.727593] cloud-init[226]: "
        for transcript in (
            payload + result,
            prefix + rc + result,
            prefix + rc.replace("endpoint=2", "endpoint=1") + payload + result,
            prefix + rc.replace("bytes=262144", "bytes=262145") + payload + result,
            prefix + rc + payload.replace("endpoint=2", "endpoint=1") + result,
            prefix + rc + payload.replace("bytes=8192", "bytes=8193") + result,
            "virtual-gpu-test login: " + rc + payload + result,
            "unrelated output " + prefix + rc + payload + result,
        ):
            with (
                self.subTest(transcript=transcript),
                self.assertRaisesRegex(
                    RuntimeError, "CX7 RC endpoint 2 did not verify its transfer"
                ),
            ):
                runner.check_cx7_transfer_result(transcript, 2)
        for unsuccessful in ("", "GPU_VFIO_TEST_RESULT=1\n"):
            with (
                self.subTest(result=unsuccessful),
                self.assertRaisesRegex(RuntimeError, "guest VM did not report a passing result"),
            ):
                runner.check_cx7_transfer_result(prefix + rc + payload + unsuccessful, 2)

    def test_retry_requires_first_pci_timeout_and_reattachment_in_outer_log(self):
        result = "GPU_VFIO_TEST_RESULT=75\n"
        timeout = (
            "[ 60.1] cloud-init[12]: VFIO_TEST_CARD_WAIT cycle=1 outcome=timed_out "
            "last_phase=kernel_boot elapsed_seconds=60.00 shutdown_seconds=unobserved\n"
        )
        released = "[ 60.2] cloud-init[12]: VFIO_TEST_CARD_RELEASED cycle=1\n"
        with self.assertRaises(wait_for_domain.FirstPciTimeout):
            runner.check_guest_result(timeout + result + released, inner_log="")
        with self.assertRaises(wait_for_domain.FirstPciTimeout):
            runner.check_guest_result(timeout + result + released, pci_fixture=True)
        with self.assertRaisesRegex(RuntimeError, "did not report a passing result"):
            runner.check_guest_result(timeout + result + released)
        for outer in (
            result + released,
            timeout + result,
            timeout + released + "GPU_VFIO_TEST_RESULT=1\n",
            timeout.replace("cycle=1", "cycle=2") + result + released,
        ):
            with (
                self.subTest(outer=outer),
                self.assertRaisesRegex(RuntimeError, "did not report a passing result"),
            ):
                runner.check_guest_result(outer, inner_log=timeout + released + result)

    def test_nested_guest_requires_success_and_reattachment_results(self):
        outer = "GPU_VFIO_TEST_RESULT=0\n"
        inner = "GPU_NESTED_CUDA_RESULT=0\n"
        released = "[ 10.20] cloud-init[12]: VFIO_NESTED_CUDA_RELEASED\n"
        self.assertEqual(runner.check_guest_result(outer + released, inner_log=inner), inner)
        runner.check_guest_result(outer)
        with self.assertRaisesRegex(RuntimeError, "did not confirm reattachment"):
            runner.check_guest_result(outer, inner_log=inner + released)

        for captured in (
            "",
            "GPU_NESTED_CUDA_RES",
            "CUDA_RTX5090_VECTOR_ADD_READY\nGPU_NESTED_CUDA_RESULT=1\n",
        ):
            with self.subTest(captured=captured):
                with self.assertRaisesRegex(
                    RuntimeError, "nested CUDA guest did not report a passing result"
                ):
                    runner.check_guest_result(outer + inner + released, inner_log=captured)
        with self.assertRaisesRegex(RuntimeError, "^guest VM did not report a passing result$"):
            runner.check_guest_result("GPU_VFIO_TEST_RESULT=1\n", inner_log=inner + outer)

    def test_fabric_local_cuda_requires_each_case_at_each_expected_pci_address(self):
        for model, board, capability, gpu_count in (
            ("hgx-h100", "H100", "9.0", 8),
            ("hgx-h200", "H200", "9.0", 8),
            ("hgx-b200", "B200", "10.0", 8),
            ("hgx-b300", "B300", "10.3", 8),
            ("gr100-nvlink", "GR100", "10.7", 2),
        ):
            cases = (
                f"CUDA_{board}_COMPUTE_CAPABILITY={capability}",
                f"CUDA_{board}_VECTOR_ADD_READY",
                f"CUDA_{board}_SHARED_MEMORY_READY",
                f"CUDA_{board}_LAUNCH_2D_READY (verified 210 threads)",
                f"CUDA_{board}_LAUNCH_Z_READY (verified 72 threads)",
                f"CUDA_{board}_LAUNCH_3D_READY (verified 432 threads)",
                "CUDA_DTO_D_VERIFIED_BYTES=65536",
                "CUDA_DTO_D_VERIFIED_BYTES=65532",
            )
            results = [
                f"[ 44.50] cloud-init[12]: CUDA_LOCAL_PCI=0000:{bus:02x}:00.0 {case}"
                for bus in range(1, gpu_count + 1)
                for case in cases
            ]
            with self.subTest(model=model):
                runner.check_fabric_local_cuda_results("\n".join(results), model, gpu_count)

        # Two-GPU GR100 output. Every corrupted log retains evidence from GPU 0.
        first, second = results[: len(cases)], results[len(cases) :]
        for label, incomplete in (
            ("missing GPU", first),
            ("duplicate GPU", first + first),
            ("wrong compute capability", first + [second[0].replace("10.7", "10.3")] + second[1:]),
            ("missing Z launch", first + [line for line in second if "_LAUNCH_Z_" not in line]),
            ("missing short copy", results[:-1]),
            (
                "unexpected PCI address",
                first + [line.replace("0000:02:", "0000:03:") for line in second],
            ),
            ("duplicate copy result", results + [results[-1]]),
        ):
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(RuntimeError, "CUDA local results mismatch"),
            ):
                runner.check_fabric_local_cuda_results("\n".join(incomplete), "gr100-nvlink", 2)

    def test_peer_results_require_every_directed_pair_and_both_copy_lengths(self):
        pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0)]
        reads = "\n".join(
            f"CUDA_PEER_READ_SRC_GPU={src} CUDA_PEER_READ_DST_GPU={dst}" for src, dst in pairs
        )
        guest_copies = "\n".join(
            f"CUDA_PEER_COPY_SRC_GPU={src} CUDA_PEER_COPY_DST_GPU={dst} CUDA_PEER_COPY_VERIFIED_BYTES={length}"
            for src, dst in pairs
            for length in (65536, 65532)
        )
        device_copies = "\n".join(
            f"NVLINK_COPY_SRC_GPU={src} NVLINK_COPY_DST_GPU={dst} NVLINK_COPY_BYTES={length}"
            for src, dst in pairs
            for length in (65536, 65532)
        )
        guest = reads + "\n" + guest_copies
        runner.check_cuda_peer_results(guest, device_copies, 8)
        for label, guest_log, device_log, error in (
            (
                "missing GPU 7 read",
                guest.replace("CUDA_PEER_READ_SRC_GPU=7 CUDA_PEER_READ_DST_GPU=0", ""),
                device_copies,
                "CUDA peer reads mismatch",
            ),
            (
                "missing short copy",
                guest.replace(
                    "CUDA_PEER_COPY_SRC_GPU=6 CUDA_PEER_COPY_DST_GPU=7 CUDA_PEER_COPY_VERIFIED_BYTES=65532",
                    "",
                ),
                device_copies,
                "CUDA peer copies mismatch",
            ),
            (
                "swapped device direction",
                guest,
                device_copies.replace(
                    "NVLINK_COPY_SRC_GPU=7 NVLINK_COPY_DST_GPU=0",
                    "NVLINK_COPY_SRC_GPU=0 NVLINK_COPY_DST_GPU=7",
                ),
                "NVLink device copies mismatch",
            ),
            (
                "duplicated device result",
                guest,
                device_copies + "\n" + device_copies.splitlines()[0],
                "unexpected or repeated",
            ),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(RuntimeError, error):
                runner.check_cuda_peer_results(guest_log, device_log, 8)


class TestFailureSummary(unittest.TestCase):
    def report(
        self, transcript, *, profile="driver", model="hgx-b200", error=None, upstream=(), inner=None
    ):
        error = error or RuntimeError("guest test failed")

        def fail(work, *_args, **_kwargs):
            if isinstance(error, runner.GuestPhaseTimeout):
                error.console = work / "guest.log"
            if transcript is not None:
                (work / "guest.log").write_bytes(transcript.encode())
            if inner is not None:
                _kwargs["inner_console"].write_bytes(inner.encode())
            raise error

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / ".work").mkdir()
            image = root / "image"
            binary = root / "binary"
            image.touch()
            binary.touch()
            summary = root / "summary.md"
            argv = [
                "run-libvirt.py",
                str(image),
                "--gpu-binary",
                str(binary),
                "--profile",
                profile,
                "--model",
                model,
            ]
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

    def test_finalization_timeout_preserves_the_guest_result(self):
        error = runner.GuestPhaseTimeout(
            Mock(args=["qemu"]),
            Mock(phase="finalize", starts={"finalize": 100}, deadline=190),
            None,
        )
        report = self.report("GPU_VFIO_TEST_RESULT=0\n", error=error)
        self.assertIn("Guest exit code `0`", report)
        self.assertIn("VM phase `finalize` timed out after 90 seconds", report)

    def test_single_gpu_reports_the_last_cuda_milestone(self):
        report = self.report(
            "nvidia-smi -L exit status: 0\nCUDA_RTX5090_VECTOR_ADD_READY\nGPU_VFIO_TEST_RESULT=1\n",
            model="gb202",
        )
        self.assertIn("CUDA vector addition verified", report)
        self.assertIn("Guest exit code `1`", report)

    def test_failure_summary_lists_the_selected_upstream_tests(self):
        report = self.report(
            "UPSTREAM_CUDA_TEST_START=deviceQuery\nUPSTREAM_CUDA_TEST_START=vectorAdd\n"
            "GPU_VFIO_TEST_RESULT=1\n",
            model="gh100",
            upstream=("deviceQuery", "vectorAdd"),
        )
        self.assertIn("Upstream CUDA tests `deviceQuery`, `vectorAdd`", report)

    def test_nested_exit_and_host_timeout_have_separate_results(self):
        report = self.report(
            "VFIO_NESTED_CUDA_STARTED\nGPU_NESTED_CUDA_RESULT=0\n",
            inner="[ 4.200] cloud-init[20]: GPU_NESTED_CUDA_RESULT=137\n"
            "GPU_VFIO_TEST_RESULT=0\nsample password=synthetic-secret\n",
            profile="vfio-passthrough",
            model="gb202",
            error=subprocess.TimeoutExpired(["qemu-system-x86_64"], 1800),
        )
        self.assertIn("Nested CUDA guest exited", report)
        self.assertIn("Nested CUDA guest exit code `137`", report)
        self.assertIn("Guest exit code `unavailable`", report)
        self.assertIn("Host process timed out after 1800 seconds", report)
        self.assertNotIn("synthetic-secret", report)

    def test_missing_cuda_result_reports_the_inner_phase_and_shutdown_reason(self):
        report = self.report(
            "[ 40.10] cloud-init[12]: VFIO_TEST_CARD_SHARED_GROUP_REJECTED\n"
            "[ 41.10] cloud-init[12]: VFIO_NESTED_CUDA_STARTED\n"
            "GPU_VFIO_TEST_RESULT=1\n"
            "[ 90.10] cloud-init[12]: VFIO_NESTED_CUDA_STATE=shut off (crashed)\n",
            inner="[ 33.20] cloud-init[20]: GB202_GUEST_UPTIME packages-start 30.00\n",
            profile="vfio-passthrough",
            model="gb202",
        )
        self.assertIn(
            "Last stage **Nested CUDA guest booted and began NVIDIA package installation**", report
        )
        self.assertIn("Nested CUDA domain state `shut off (crashed)`", report)
        self.assertIn("Nested CUDA guest exit code `unavailable`", report)
        self.assertIn("Guest exit code `1`", report)

    def test_nested_boot_failure_is_reported_without_a_cuda_result(self):
        for reason, detail in (
            ("boot mount failed", "reached systemd emergency mode during boot"),
            ("systemd manager startup failed", "froze during systemd manager startup"),
        ):
            with self.subTest(reason=reason):
                report = self.report(
                    f"VFIO_NESTED_CUDA_STARTED\nVFIO_NESTED_CUDA_STATE={reason}\n"
                    "VFIO_NESTED_CUDA_RELEASED\nGPU_VFIO_TEST_RESULT=1\n",
                    inner="[ 3.0] Linux version 7.0.0-test\n",
                    profile="vfio-passthrough",
                    model="gb202",
                )
                self.assertIn(f"Last stage **Nested CUDA guest {detail}**", report)
                self.assertIn(f"Nested CUDA domain state `{reason}`", report)
                self.assertIn("Nested CUDA guest exit code `unavailable`", report)

    def test_pre_init_timeout_identifies_pci_cycle_and_elapsed_time(self):
        report = self.report(
            "[ 720.11] cloud-init[12]: VFIO_TEST_CARD_WAIT cycle=2 outcome=timed_out "
            "last_phase=kernel_boot elapsed_seconds=254.21 shutdown_seconds=unobserved\r\n"
            "GPU_VFIO_TEST_RESULT=1\n",
            profile="vfio-passthrough",
            model="gb202",
        )
        self.assertIn("PCI cycle 2 timed out after 254.21 s (kernel_boot)", report)
        self.assertNotIn("Nested CUDA domain state", report)


class TestCombinedAcceptance(unittest.TestCase):
    def test_mig_evidence_belongs_to_the_direct_driver_scenario(self):
        basic = [
            acceptance_matrix.scenario("gh100", "620", mig=True),
            acceptance_matrix.scenario("gh100", "620", "vfio-passthrough"),
        ]
        samples = ("deviceQuery", "vectorAdd")
        upstream = [
            acceptance_matrix.scenario("gh100", "620", upstream=samples),
            acceptance_matrix.scenario("gh100", "620", upstream=samples, mig=True),
            acceptance_matrix.scenario("gh100", "620", "vfio-passthrough", upstream=samples),
        ]
        evidence = mig_evidence("620")
        outcomes = {STANDALONE: dict.fromkeys(case_ids(), "pass")}
        compatibility = [
            dict(
                acceptance_matrix.scenario("gh100", "620", compatibility=outcomes, mig=True),
                mig_compatibility=evidence,
            ),
            acceptance_matrix.scenario("gh100", "620", "vfio-passthrough", compatibility=outcomes),
        ]
        archive = pathlib.Path("cuda-compatibility.tar.gz")
        for selected, suite, expected in (
            ((), None, basic),
            (samples, None, upstream),
            ((), archive, compatibility),
            (samples, archive, upstream + compatibility),
        ):
            args = Namespace(
                profile="driver-and-vfio",
                model="gh100",
                driver_branch="620",
                nccl_ranks=None,
                upstream_cuda_test=list(map(pathlib.Path, selected)),
                cuda_compatibility_suite=suite,
                cccl_suite=None,
                cccl_minutes=None,
                cccl_fabric_all_gpus=False,
                cccl_guest_memory_mib=None,
                cccl_lit_workers=None,
                mig=True,
            )
            with (
                self.subTest(samples=selected, suite=suite),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(runner, "run") as run,
                patch.object(runner, "publish_summary"),
                patch.object(runner, "report_cuda_compatibility", return_value=outcomes),
                patch.object(runner, "report_mig_cuda_compatibility", return_value=evidence),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                results = runner.run_driver_and_vfio(
                    args,
                    pathlib.Path("image"),
                    pathlib.Path("device"),
                    ("10de", "2330", "030200"),
                    pathlib.Path(tmp),
                )
                self.assertCountEqual(
                    [(call.args[5], call.kwargs["check_mig"]) for call in run.call_args_list],
                    [(True, True), (False, False)],
                )
                self.assertCountEqual(results, expected)

    def test_both_scenarios_run_with_separate_guest_state_even_when_one_fails(self):
        ready = threading.Barrier(2, timeout=5)
        workdirs = {}

        def run(work, _image, _binary, _identity, _model, driver, *_args, **_kwargs):
            workdirs[driver] = work
            (work / "guest.log").write_text("GPU_VFIO_TEST_RESULT=0\n")
            ready.wait()
            if driver:
                raise RuntimeError("direct driver failed")

        args = Namespace(
            profile="driver-and-vfio",
            model="gb202",
            driver_branch="580",
            nccl_ranks=None,
            upstream_cuda_test=[],
            cuda_compatibility_suite=None,
            cccl_suite=None,
            cccl_minutes=None,
            cccl_fabric_all_gpus=False,
            cccl_guest_memory_mib=None,
            cccl_lit_workers=None,
            mig=False,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "run", run),
            patch.object(runner, "publish_summary") as summary,
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "GB202 acceptance failed: driver"),
        ):
            runner.run_driver_and_vfio(
                args,
                pathlib.Path("image"),
                pathlib.Path("device"),
                ("10de", "2b85", "030000"),
                pathlib.Path(tmp),
            )
        self.assertNotEqual(workdirs[True], workdirs[False])
        self.assertIn("GB202 driver", output.getvalue())
        self.assertIn("GB202 vfio-passthrough", output.getvalue())
        self.assertTrue(
            any("GB202 nested CUDA guest" in call.args[0] for call in summary.call_args_list)
        )

    def test_nested_timing_uses_inner_uptime_and_reports_unfinished_phases(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "publish_summary") as summary,
        ):
            console = pathlib.Path(tmp) / "guest.log"
            console.write_text(
                "[ 256.00] cloud-init[22]: [ 120.00] cloud-init[65]: GB202_GUEST_UPTIME packages-start 120.00\n"
                "[ 257.00] cloud-init[22]: [ 180.00] cloud-init[65]: GB202_GUEST_UPTIME driver-start 180.00\n"
                "[ 258.00] cloud-init[22]: GB202_GUEST_UPTIME cuda-start 191.50\n"
            )
            runner.report_gb202_timing(console, "vfio-passthrough", 260.0)
        report = summary.call_args.args[0]
        self.assertIn("Guest boot to the driver setup script: 120.00 s", report)
        self.assertIn("APT update and NVIDIA package installation: 60.00 s", report)
        self.assertIn("Driver load and inventory: 11.50 s", report)
        self.assertIn("CUDA checks: unavailable", report)


class TestCudaCompatibilitySummary(unittest.TestCase):
    @staticmethod
    def transcript(cases, *, device=STANDALONE, failed=None, omit_footer=False, managed_memory=1):
        lines = (
            []
            if device == STANDALONE
            else [
                f"CUDA_COMPAT_GPU_VERIFIED\t{device}\tmanaged_memory={managed_memory}\tmemory_pools=1",
            ]
        )
        for family, name in cases:
            status = "skip" if name == failed else "pass"
            lines.append(f"CUDA_COMPAT_RESULT\t{device}\t{family}\t{name}\t{status}\t3.1")
        if not omit_footer:
            lines.append(f"CUDA_COMPAT_COMPLETE\t{device}")
        return "\r\n".join(lines) + "\r\n"

    def test_requires_the_exact_case_roster_and_passing_results(self):
        transcript = self.transcript
        required = [(family, name) for family, name, _ in compatibility_cases()]
        first_name = required[0][1]
        for name, log, passed, message in (
            ("complete", transcript(required), True, "Completed all cases."),
            ("skip", transcript(required, failed=first_name), False, "| skip |"),
            ("missing", transcript(required[1:]), False, f"driver/{first_name}"),
            (
                "substituted",
                transcript([("driver", "unrelated"), *required[1:]]),
                False,
                "Unexpected cases",
            ),
            (
                "missing footer",
                transcript(required, omit_footer=True),
                False,
                "did not complete the suite",
            ),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                console = pathlib.Path(tmp) / "guest.log"
                console.write_bytes(log.encode())
                with patch.object(runner, "publish_summary") as summary:
                    self.assertEqual(
                        bool(runner.report_cuda_compatibility(console, "gh100", "driver")), passed
                    )
                self.assertIn(message, summary.call_args.args[0])
                # A complete roster on the outer console cannot fill missing inner cases.
                console.write_bytes(transcript(required).encode())
                nested = pathlib.Path(tmp) / "inner.log"
                nested.write_bytes(log.encode())
                with patch.object(runner, "publish_summary") as summary:
                    self.assertEqual(
                        bool(runner.report_cuda_compatibility(nested, "gh100", "vfio-passthrough")),
                        passed,
                    )
                self.assertIn(message, summary.call_args.args[0])

    def test_fabric_requires_every_case_on_every_verified_gpu(self):
        cases = [(family, name) for family, name, _ in compatibility_cases()]
        first, second = "0000:01:00.0", "0000:02:00.0"
        first_log = self.transcript(cases, device=first)
        second_log = self.transcript(cases, device=second)
        expected = {f"{family}/{name}": "pass" for family, name in cases}
        wrong_pci = second_log.replace(
            f"CUDA_COMPAT_GPU_VERIFIED\t{second}", f"CUDA_COMPAT_GPU_VERIFIED\t{first}"
        )
        managed_skip = self.transcript(
            cases, device=second, failed="test_cuda_pointer_attr", managed_memory=0
        )
        supported_skip = managed_skip.replace("managed_memory=0", "managed_memory=1")
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "publish_summary"):
            serial = pathlib.Path(tmp) / "fabric.log"
            for label, log, evidence in (
                ("complete", first_log + second_log, {first: expected, second: expected}),
                ("omitted GPU", first_log, None),
                ("repeated GPU", first_log + first_log, None),
                ("missing case", first_log + self.transcript(cases[1:], device=second), None),
                (
                    "repeated case",
                    first_log + self.transcript([cases[0], *cases], device=second),
                    None,
                ),
                ("wrong visible GPU", first_log + wrong_pci, None),
                (
                    "skip",
                    first_log + self.transcript(cases, device=second, failed=cases[0][1]),
                    None,
                ),
                ("managed memory unavailable", first_log + managed_skip, None),
                (
                    "memory pools unavailable",
                    first_log + second_log.replace("memory_pools=1", "memory_pools=0"),
                    None,
                ),
                ("skip despite support", first_log + supported_skip, None),
                (
                    "unrelated skip without managed memory",
                    first_log
                    + self.transcript(cases, device=second, failed=cases[0][1], managed_memory=0),
                    None,
                ),
            ):
                with self.subTest(label=label):
                    serial.write_text(log)
                    self.assertEqual(
                        runner.report_cuda_compatibility(serial, "gr100-nvlink", "driver"), evidence
                    )

    def test_mig_requires_the_instance_identity_and_its_own_complete_case_results(self):
        roster = [(family, name) for family, name, _ in compatibility_cases()]
        evidence = mig_evidence("580", max_width=0)
        device = "MIG_CUDA_COMPAT_DEVICE\t" + "\t".join(
            evidence[key]
            for key in ("mig_uuid", "parent_uuid", "parent_pci_address", "driver_version")
        )
        capability = "MIG_CUDA_COMPAT_CLUSTER\t0"
        results = [
            f"MIG_CUDA_COMPAT_RESULT\t{family}\t{name}\tpass\t0.1" for family, name in roster
        ]
        footer = f"MIG_CUDA_COMPAT_COMPLETE\tpass={len(roster)}\tfail=0\tskip=0\ttimeout=0\terror=0"
        whole = self.transcript(roster).splitlines()
        valid = [device, capability, *results, footer]
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "publish_summary"):
            console = pathlib.Path(tmp) / "guest.log"
            for lines, expected in (
                ([*whole, *valid], evidence),
                ([*whole, *valid[1:]], None),
                ([*whole, device, *valid[2:]], None),
                ([*whole, device, capability, *results[1:], footer], None),
                ([*whole, *valid, results[0]], None),
                ([*whole, *valid, device], None),
            ):
                with self.subTest(lines=len(lines), expected=expected is not None):
                    console.write_text(
                        "".join(f"[ 44.00] cloud-init[210]: {line}\n" for line in lines)
                    )
                    self.assertEqual(
                        runner.report_mig_cuda_compatibility(console, "gh100", "driver", "580"),
                        expected,
                    )

    def test_mig_cluster_probe_verifies_all_widths_supported_by_the_instance(self):
        guest_spec = importlib.util.spec_from_file_location(
            "cuda_compatibility_guest",
            ROOT / "tests/cuda-compatibility-guest.py",
        )
        guest = importlib.util.module_from_spec(guest_spec)
        guest_spec.loader.exec_module(guest)
        for maximum, widths, status in (
            (0, (), "pass"),
            (1, (1,), "pass"),
            (8, (1, 2), "pass"),
            (0, (1,), "fail"),
            (1, (1, 2), "fail"),
            (8, (1,), "fail"),
        ):
            with (
                self.subTest(maximum=maximum, widths=widths),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                output = [f"CUDA MIG cluster maximum: {maximum}"]
                output.extend(f"CUDA cluster width {width} passed" for width in widths)
                result = subprocess.CompletedProcess([], 0, "\n".join(output))
                self.assertEqual(guest.read_cluster_status(result, True), status)

    def test_standalone_cuda_accepts_the_h100_pcie_result_marker(self):
        log = (
            "[ 44.227617] cloud-init[210]: CUDA_H100PCIe_VECTOR_ADD_READY\n"
            "[ 44.290990] cloud-init[210]: CUDA_DTO_D_VERIFIED_BYTES=65536\n"
            "[ 44.347493] cloud-init[210]: CUDA_DTO_D_VERIFIED_BYTES=65532\n"
        )
        runner.check_standalone_cuda_results(log)
        for missing in ("CUDA_H100PCIe_VECTOR_ADD_READY", "CUDA_DTO_D_VERIFIED_BYTES=65532"):
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(RuntimeError, "guest did not verify CUDA"),
            ):
                runner.check_standalone_cuda_results(log.replace(missing, ""))

    def test_upstream_start_does_not_satisfy_a_required_result(self):
        selected = ["deviceQuery", "vectorAdd"]
        log = "UPSTREAM_CUDA_TEST_PASSED=deviceQuery\nUPSTREAM_CUDA_TEST_START=vectorAdd\n"
        with self.assertRaisesRegex(RuntimeError, "vectorAdd"):
            runner.check_upstream_results(log, selected, 2)
        runner.check_upstream_results(log + "UPSTREAM_CUDA_TEST_PASSED=vectorAdd\n", selected, 2)
        outer = "UPSTREAM_CUDA_TEST_PASSED=vectorAdd\nGPU_VFIO_TEST_RESULT=0\nVFIO_NESTED_CUDA_RELEASED\n"
        inner = log + "GPU_NESTED_CUDA_RESULT=0\n"
        with self.assertRaisesRegex(RuntimeError, "vectorAdd"):
            runner.check_upstream_results(
                runner.check_guest_result(outer, inner_log=inner), selected, 2
            )

    def test_mig_results_require_both_samples_inside_the_verified_instance(self):
        selected = ("deviceQuery", "vectorAdd")
        mig = "MIG-12345678-1234-1234-1234-123456789abc"
        parent = "GPU-87654321-4321-4321-4321-123456789abc"
        start = f"MIG_UPSTREAM_CUDA_BEGIN {mig} parent={parent} driver=580.196.07\n"
        end = f"MIG_UPSTREAM_CUDA_END {mig}\n"
        query, vector = (f"UPSTREAM_CUDA_TEST_PASSED={name}\n" for name in selected)
        whole_gpu = query + vector
        runner.check_upstream_results(
            runner.check_mig_upstream_results(
                whole_gpu + start + query + vector + end, selected, "580"
            ),
            selected,
            2,
        )
        with self.assertRaisesRegex(RuntimeError, "Expected passing upstream CUDA tests"):
            runner.check_mig_upstream_results(whole_gpu + start + query + end, selected, "580")
        with self.assertRaisesRegex(RuntimeError, "Expected one complete MIG"):
            runner.check_mig_upstream_results(whole_gpu, selected, "580")
        with self.assertRaisesRegex(RuntimeError, "Expected passing upstream CUDA tests"):
            runner.check_upstream_results(
                runner.check_mig_upstream_results(start + query + vector + end, selected, "580"),
                selected,
                2,
            )
        for invalid_start, invalid_end in (
            (start.replace("driver=580", "driver=620"), end),
            (start.replace(parent, mig), end),
            (start, end.replace(mig, parent)),
        ):
            with self.assertRaisesRegex(RuntimeError, "identity or driver mismatch"):
                runner.check_mig_upstream_results(
                    invalid_start + whole_gpu + invalid_end, selected, "580"
                )

    def test_each_upstream_nccl_test_requires_its_own_distinct_gpus_and_verified_output(self):
        ranks = [
            f"[ 44.00] cloud-init[210]: #  Rank  {i} Group  0 Pid    352 on      guest device  {i}"
            f" [0000:{i + 1:02x}:00] NVIDIA B300\n"
            for i in range(4)
        ]
        result = "# Out of bounds values : 0 OK\n"
        selected = acceptance_matrix.UPSTREAM_NCCL_TESTS

        def section(name, output):
            return f"UPSTREAM_CUDA_TEST_START={name}\n{output}UPSTREAM_CUDA_TEST_PASSED={name}\n"

        good_output = "".join(ranks) + result
        prefix = section("all_reduce_perf", good_output) + section("all_gather_perf", good_output)
        runner.check_upstream_results(
            prefix + section("reduce_scatter_perf", good_output), selected, 4
        )
        for log, error in (
            ("".join(ranks[:2]) + result, "4 reduce_scatter_perf ranks"),
            ("".join(ranks).replace("[0000:04:00]", "[0000:01:00]") + result, "distinct GPUs"),
            ("".join(ranks), "zero incorrect values"),
            ("".join(ranks) + result.replace("0 OK", "1 FAILED"), "zero incorrect values"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                runner.check_upstream_results(
                    prefix + section("reduce_scatter_perf", log), selected, 4
                )

    def test_fabric_upstream_samples_require_both_results_on_each_expected_gpu(self):
        def sample(name, gpu, *output):
            return "".join(
                f"[  12.25] cloud-init[210]: {line}\r\n"
                for line in (
                    f"UPSTREAM_CUDA_TEST_START={name} gpu={gpu}",
                    *output,
                    f"UPSTREAM_CUDA_TEST_PASSED={name} gpu={gpu}",
                )
            )

        transcript = "".join(
            sample(
                "deviceQuery",
                gpu,
                f"  Device PCI Domain ID / Bus ID / location ID:   0 / {gpu + 1} / 0",
                "Result = PASS",
            )
            + sample("vectorAdd", gpu, "Test PASSED")
            for gpu in range(2)
        )
        self.assertEqual(
            runner.check_fabric_upstream_samples(transcript, 2), ["0000:01:00.0", "0000:02:00.0"]
        )
        for log, error in (
            (transcript.replace("vectorAdd gpu=1", "vectorAdd gpu=0"), "unexpected or repeated"),
            (transcript.replace("UPSTREAM_CUDA_TEST_PASSED=vectorAdd gpu=1", ""), "missing"),
            (
                transcript.replace("0 / 2 / 0", "0 / 1 / 0"),
                "deviceQuery to pass on GPU 0000:02:00.0",
            ),
            (transcript.replace("Test PASSED", "Done"), "vectorAdd to pass"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                runner.check_fabric_upstream_samples(log, 2)


class TestAcceptanceMatrix(unittest.TestCase):
    def test_required_scenarios_account_for_model_profile_driver_and_rank(self):
        required = list(acceptance_matrix.required_scenarios())
        release = list(acceptance_matrix.required_scenarios(include_vfio=True))
        nested = acceptance_matrix.scenario("gh100", "580", "vfio-passthrough")
        hgx = acceptance_matrix.scenario("hgx-b300", "620", ranks=8)
        upstream = acceptance_matrix.scenario(
            "hgx-b300", "620", ranks=8, upstream=("all_reduce_perf",)
        )
        mig = acceptance_matrix.scenario("gh100", "620", mig=True)
        self.assertIn(hgx, required)
        for branch in ("580", "620"):
            for ranks in (2, 4, 8):
                self.assertIn(acceptance_matrix.scenario("hgx-h200", branch, ranks=ranks), required)
            self.assertIn(
                acceptance_matrix.scenario(
                    "hgx-h200", branch, ranks=2, upstream=("all_reduce_perf",)
                ),
                required,
            )
        rubin = acceptance_matrix.scenario("gr100-nvlink", "620", ranks=2)
        collectives = ("all_reduce_perf", "all_gather_perf", "reduce_scatter_perf")
        rubin_upstream = [
            acceptance_matrix.scenario("gr100-nvlink", "620", ranks=2, upstream=(test,))
            for test in collectives
        ]
        rubin_compatibility = acceptance_matrix.scenario(
            "gr100-nvlink",
            "620",
            ranks=2,
            compatibility=acceptance_matrix.required_compatibility_cases("gr100-nvlink"),
        )
        self.assertEqual(
            [
                row
                for row in required
                if row["model"] == "gr100-nvlink" and "upstream_gpu" not in row
            ],
            [rubin, *rubin_upstream, rubin_compatibility],
        )
        self.assertEqual(
            {
                (
                    row["model"],
                    row["driver_branch"],
                    row["profile"],
                    row["nccl_ranks"],
                    len(row["cuda_compatibility"]),
                )
                for row in required
                if row["model"] in acceptance_matrix.FABRIC_MODELS and row["cuda_compatibility"]
            },
            {
                (model, branch, "driver", 2, 8)
                for model in ("hgx-h100", "hgx-h200", "hgx-b200", "hgx-b300")
                for branch in ("580", "620")
            }
            | {("gr100-nvlink", "620", "driver", 2, 2)},
        )
        samples = ("deviceQuery", "vectorAdd")
        fabric_cases = (
            *(
                (model, ("580", "620"), 8)
                for model in ("hgx-h100", "hgx-h200", "hgx-b200", "hgx-b300")
            ),
            ("gr100-nvlink", ("620",), 2),
        )
        self.assertCountEqual(
            [
                row
                for row in required
                if row["model"] in acceptance_matrix.FABRIC_MODELS
                and set(row["upstream"]).intersection(samples)
            ],
            [
                acceptance_matrix.scenario(
                    model, branch, upstream=samples, upstream_gpu=f"0000:{bus:02x}:00.0"
                )
                for model, branches, gpu_count in fabric_cases
                for branch in branches
                for bus in range(1, gpu_count + 1)
            ],
        )
        mig_compat = acceptance_matrix.scenario(
            "gr100",
            "620",
            compatibility=acceptance_matrix.required_compatibility_cases("gr100"),
            mig=True,
        )
        self.assertIn(mig_compat, required)
        self.assertEqual(
            {
                (row["model"], row["driver_branch"])
                for row in required
                if row["mig"] and row["cuda_compatibility"]
            },
            {
                (model, branch)
                for model in acceptance_matrix.MIG_MODELS
                for branch in acceptance_matrix.driver_branches(model)
            },
        )
        for model in acceptance_matrix.STANDALONE_GPU_MODELS:
            for branch in acceptance_matrix.driver_branches(model):
                self.assertIn(
                    acceptance_matrix.scenario(
                        model,
                        branch,
                        upstream=("deviceQuery", "vectorAdd"),
                    ),
                    required,
                )
                self.assertIn(
                    acceptance_matrix.scenario(
                        model,
                        branch,
                        compatibility=acceptance_matrix.required_compatibility_cases(model),
                        mig=model in acceptance_matrix.MIG_MODELS,
                    ),
                    required,
                )
        self.assertCountEqual(
            release,
            required
            + [
                acceptance_matrix.scenario(model, branch, "vfio-passthrough")
                for model in acceptance_matrix.STANDALONE_GPU_MODELS
                for branch in acceptance_matrix.driver_branches(model)
            ],
        )
        self.assertFalse(
            any(row["model"] == "gr100" and row["driver_branch"] == "580" for row in required)
        )
        self.assertEqual(
            {
                (row["model"], row["driver_branch"], row["profile"], tuple(row["upstream"]))
                for row in required
                if row["mig"] and row["upstream"]
            },
            {
                (model, branch, "driver", ("deviceQuery", "vectorAdd"))
                for model in acceptance_matrix.MIG_MODELS
                for branch in acceptance_matrix.driver_branches(model)
            },
        )
        self.assertEqual(
            {
                (model, branch, ranks, (test,))
                for model in ("hgx-h100", "hgx-h200", "hgx-b200", "hgx-b300")
                for branch in ("580", "620")
                for ranks in (2, 4, 8)
                for test in collectives
            },
            {
                (row["model"], row["driver_branch"], row["nccl_ranks"], tuple(row["upstream"]))
                for row in required
                if row["model"].startswith("hgx-") and row["nccl_ranks"] and row["upstream"]
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = pathlib.Path(tmp)
            artifact = directory / "acceptance-result-ci"
            artifact.mkdir()
            result = artifact / "acceptance.json"

            def verify(rows, revision="candidate", *, include_vfio=False):
                observed = []
                for row in rows:
                    roster = row["cuda_compatibility"]
                    if roster is not None:
                        outcomes = {
                            device: dict.fromkeys(cases, "pass")
                            if isinstance(cases, list)
                            else cases
                            for device, cases in roster.items()
                        }
                        row = dict(row, cuda_compatibility=outcomes)
                        if row["mig"] and "mig_compatibility" not in row:
                            row["mig_compatibility"] = mig_evidence(row["driver_branch"])
                    observed.append(row)
                result.write_text(json.dumps({"revision": revision, "scenarios": observed}))
                return acceptance_matrix.verify_results(
                    directory, "candidate", include_vfio=include_vfio
                )

            self.assertEqual(verify(required), len(required))
            self.assertEqual(verify(release, include_vfio=True), len(release))
            with self.assertRaisesRegex(
                ValueError, "Unexpected or duplicate acceptance:.*vfio-passthrough"
            ):
                verify(release)
            with self.assertRaisesRegex(ValueError, "Missing acceptance:.*vfio-passthrough"):
                verify([row for row in release if row != nested], include_vfio=True)
            cccl = [row for row in required if "cccl" in row]
            self.assertCountEqual(
                [(row["model"], row["driver_branch"]) for row in cccl],
                [("gb202", "580"), ("gb202", "620")],
            )
            other = [row for row in required if row != cccl[0]]
            with self.assertRaisesRegex(ValueError, "Missing acceptance:.*cccl"):
                verify(other)
            console = directory / "guest.log"
            lit = [
                f"CCCL_LIT_CASE\t{name}\tPASS"
                for name in (ROOT / "tests/cccl-gb202-lit.txt").read_text().splitlines()
            ]

            def replay(markers):
                console.write_text(
                    "\n".join(
                        [
                            "CCCL_SUITE_START direct sm=120 cxx=17",
                            "CCCL_CTEST_CASE\tcub.test.block.histogram.bins_32\tpassed",
                            *markers,
                            "CCCL_SUITE_RESULT direct ctest=0 lit=0 verification=0",
                        ]
                    )
                )
                return verify([*other, dict(cccl[0], cccl=runner.cccl_evidence(console))])

            self.assertEqual(replay(reversed(lit)), len(required))
            for markers in (
                lit[1:],
                lit + [lit[0]],
                [lit[0].replace("PASS", "UNSUPPORTED"), *lit[1:]],
            ):
                with self.assertRaisesRegex(ValueError, "Missing acceptance:.*cccl"):
                    replay(markers)
            direct_suite = acceptance_matrix.scenario(
                "gb202",
                "580",
                compatibility=acceptance_matrix.required_compatibility_cases("gb202"),
            )
            with self.assertRaisesRegex(ValueError, 'Missing acceptance:.*"profile": "driver"'):
                verify(
                    [row for row in required if row != direct_suite]
                    + [dict(direct_suite, profile="vfio-passthrough")]
                )
            hgx_r580 = acceptance_matrix.scenario(
                "hgx-h100",
                "580",
                ranks=2,
                compatibility=acceptance_matrix.required_compatibility_cases("hgx-h100"),
            )
            shards = [
                dict(
                    hgx_r580,
                    cuda_compatibility=acceptance_matrix.required_compatibility_cases(
                        "hgx-h100", modules
                    ),
                )
                for modules in (range(0, 2), range(2, 4), range(4, 6), range(6, 8))
            ]
            without_hgx_compatibility = [row for row in required if row != hgx_r580]
            self.assertEqual(verify([*without_hgx_compatibility, *shards]), len(required))
            with self.assertRaisesRegex(ValueError, "Missing acceptance:.*0000:08:00.0"):
                verify([*without_hgx_compatibility, *shards[:-1]])
            with self.assertRaisesRegex(ValueError, "duplicate CUDA compatibility evidence"):
                verify([*without_hgx_compatibility, *shards[:-1], shards[0]])

            compatibility = rubin_compatibility["cuda_compatibility"]
            device = "0000:02:00.0"
            for incomplete in (
                {key: cases for key, cases in compatibility.items() if key != device},
                dict(compatibility, **{device: compatibility[device][1:]}),
            ):
                with self.assertRaisesRegex(
                    ValueError, 'Missing acceptance:.*"model": "gr100-nvlink"'
                ):
                    verify(
                        [row for row in required if row != rubin_compatibility]
                        + [dict(rubin_compatibility, cuda_compatibility=incomplete)]
                    )
            failed_dispositions = dict.fromkeys(compatibility[device], "pass")
            outcomes = dict(compatibility, **{device: failed_dispositions})
            others = [row for row in required if row != rubin_compatibility]
            for disposition in ("managed_memory=0", "skip"):
                failed_dispositions["driver/test_cuda_pointer_attr"] = disposition
                with self.assertRaisesRegex(ValueError, "invalid CUDA compatibility disposition"):
                    verify([*others, dict(rubin_compatibility, cuda_compatibility=outcomes)])
            with self.assertRaisesRegex(ValueError, "Missing acceptance:.*nccl_ranks"):
                verify([row for row in required if row != hgx] + [dict(hgx, nccl_ranks=2)])
            with self.assertRaisesRegex(ValueError, "Missing acceptance:.*all_reduce_perf"):
                verify(
                    [row for row in required if row != upstream] + [dict(upstream, nccl_ranks=2)]
                )
            for row in rubin_upstream:
                with self.assertRaisesRegex(
                    ValueError, f"Missing acceptance:.*gr100-nvlink.*{row['upstream'][0]}"
                ):
                    verify([result for result in required if result != row])
            gpu_sample = acceptance_matrix.scenario(
                "hgx-b300", "620", upstream=samples, upstream_gpu="0000:08:00.0"
            )
            without_gpu = [row for row in required if row != gpu_sample]
            for replacement in ([], [dict(gpu_sample, upstream_gpu="0000:01:00.0")]):
                with self.assertRaisesRegex(ValueError, "Missing acceptance:.*0000:08:00.0"):
                    verify(without_gpu + replacement)
            with self.assertRaisesRegex(ValueError, 'Missing acceptance:.*"mig": true'):
                verify([row for row in required if row != mig] + [dict(mig, mig=False)])
            with self.assertRaisesRegex(ValueError, 'Missing acceptance:.*"mig": true'):
                verify(
                    [row for row in required if row != mig_compat] + [dict(mig_compat, mig=False)]
                )
            other_rows = [row for row in required if row != mig_compat]
            self.assertEqual(
                verify(
                    [
                        *other_rows,
                        dict(mig_compat, mig_compatibility=mig_evidence("620", max_width=0)),
                    ]
                ),
                len(required),
            )
            for evidence, message in (
                (None, "Missing MIG CUDA compatibility evidence"),
                (mig_evidence("580"), "driver_version"),
                (
                    dict(mig_evidence("620"), mig_uuid=mig_evidence("620")["parent_uuid"]),
                    "mig_uuid",
                ),
                (
                    dict(
                        mig_evidence("620"), passed_cases=mig_evidence("620")["passed_cases"][:-1]
                    ),
                    "case IDs",
                ),
                (dict(mig_evidence("620"), cluster_max_width=0), "case IDs"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    verify([*other_rows, dict(mig_compat, mig_compatibility=evidence)])
            mig_samples = acceptance_matrix.scenario(
                "gh100",
                "580",
                upstream=("deviceQuery", "vectorAdd"),
                mig=True,
            )
            with self.assertRaisesRegex(
                ValueError, 'Missing acceptance:.*"mig": true.*deviceQuery'
            ):
                verify(
                    [row for row in required if row != mig_samples] + [dict(mig_samples, mig=False)]
                )
            with self.assertRaisesRegex(ValueError, "Unexpected or duplicate acceptance"):
                verify([*required, nested])
            with self.assertRaisesRegex(ValueError, "expected results for candidate"):
                verify(required, revision="older")


class TestUpstreamCudaInputs(unittest.TestCase):
    def test_upstream_all_reduce_uses_the_fabric_deadline_at_every_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = pathlib.Path(tmp)
            for name, body in (
                ("mount", "exit 0"),
                ("umount", "exit 0"),
                ("timeout", 'while [ "${1#-}" != "$1" ]; do shift; done\nprintf "%s\\n" "$1"'),
            ):
                command = bin_dir / name
                command.write_text(f"#!/bin/sh\n{body}\n")
                command.chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", TMPDIR=tmp)

            for args, seconds in (
                (("vectorAdd",), "180"),
                (("all_reduce_perf", "2", "600"), "600"),
                (("all_reduce_perf", "4", "1200"), "1200"),
                (("all_reduce_perf", "8", "1200"), "1200"),
            ):
                with self.subTest(args=args):
                    result = subprocess.run(
                        ["sh", str(ROOT / "tests/upstream-cuda-guest.sh"), *args],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertIn(seconds, result.stdout.splitlines())

    def test_builder_validates_target_independently_of_guest_driver_branch(self):
        env = {name: value for name, value in os.environ.items() if name != "NVIDIA_DRIVER_BRANCH"}
        result = subprocess.run(
            [str(ROOT / "scripts/build-upstream-cuda-tests.sh"), "unused", "invalid"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Unsupported CUDA sample target: invalid", result.stderr)

    def validate(self, model, profile, *names, suite=False):
        command = [
            sys.executable,
            str(ROOT / "tests/run-libvirt.py"),
            "--validate-only",
            "--profile",
            profile,
            "--model",
            model,
        ]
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
            ("all_reduce_perf", "driver", "hgx-h200", 0),
            ("all_reduce_perf", "driver", "gr100-nvlink", 0),
            ("all_reduce_perf", "driver", "gb202", 2),
            ("all_gather_perf", "driver", "hgx-b300", 0),
            ("reduce_scatter_perf", "driver", "gr100-nvlink", 0),
            ("reduce_scatter_perf", "driver", "gr100", 2),
            ("deviceQuery", "vfio-passthrough", "gb202", 0),
            ("vectorAdd", "driver-and-vfio", "gr100", 0),
            ("deviceQuery", "vfio-passthrough", "pci", 2),
            ("device-query", "driver", "gh100", 2),
        ):
            with self.subTest(name=name, profile=profile, model=model):
                result = self.validate(model, profile, name)
                self.assertEqual(result.returncode, status, result.stderr)

    def test_fabric_samples_require_the_paired_identity_check(self):
        for model in ("hgx-h100", "hgx-h200", "hgx-b200", "hgx-b300", "gr100-nvlink"):
            with self.subTest(model=model):
                result = self.validate(
                    model, "driver", "deviceQuery", "vectorAdd", "all_reduce_perf"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
        result = self.validate("hgx-h100", "driver", "vectorAdd")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("require both deviceQuery and vectorAdd", result.stderr)

    def test_compatibility_suite_accepts_models_with_native_cub_targets(self):
        for model, profile, status in (
            ("gh100", "driver", 0),
            ("gb100", "driver", 0),
            ("gb102", "driver", 0),
            ("gb202", "driver", 0),
            ("gr100", "driver", 0),
            ("hgx-h100", "driver", 0),
            ("hgx-h100", "vfio-passthrough", 2),
            ("gr100-nvlink", "driver", 0),
            ("gb202", "vfio-passthrough", 0),
            ("gr100", "driver-and-vfio", 0),
            ("pci", "vfio-passthrough", 2),
        ):
            with self.subTest(model=model, profile=profile):
                result = self.validate(model, profile, suite=True)
                self.assertEqual(result.returncode, status, result.stderr)

    def test_compatibility_shard_requires_a_matching_fabric_suite(self):
        base = [sys.executable, str(ROOT / "tests/run-libvirt.py"), "--validate-only"]
        shard = ["--cuda-compatibility-shard", "4"]
        suite = ["--cuda-compatibility-suite", "cuda-compatibility.tar.gz"]
        for model, branch, options, expected in (
            ("hgx-h100", "580", suite, 0),
            ("hgx-h100", "580", [], 2),
            ("hgx-h100", "620", suite, 2),
            ("gh100", "580", suite, 2),
        ):
            with self.subTest(model=model, branch=branch, options=options):
                result = subprocess.run(
                    [*base, "--model", model, "--driver-branch", branch, *shard, *options],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_mig_requires_an_applicable_standalone_device_and_driver(self):
        for model, branch, status in (
            ("gh100", "580", 0),
            ("gr100", "620", 0),
            ("gr100", "580", 2),
            ("gb202", "620", 2),
            ("hgx-h100", "620", 2),
        ):
            with self.subTest(model=model, branch=branch):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tests/run-libvirt.py"),
                        "--validate-only",
                        "--model",
                        model,
                        "--driver-branch",
                        branch,
                        "--mig",
                    ],
                    capture_output=True,
                    text=True,
                )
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
