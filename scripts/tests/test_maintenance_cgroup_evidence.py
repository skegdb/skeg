# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-maintenance-cgroup.py"


def load_counters():
    path = ROOT / "scripts" / "cgroup-evidence.py"
    spec = importlib.util.spec_from_file_location("maintenance_cgroup_counters", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LinuxUname:
    sysname = "Linux"


class MaintenanceCgroupEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.output = self.path / "evidence"
        self.binary = self.path / "maintenance_cgroup"
        self.binary.write_bytes(b"gate binary")

    @staticmethod
    def kernel_output(limit_mib):
        maximum = limit_mib * 1024 * 1024
        return (
            "running 1 test\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored\n"
            "memory.current:\n4194304\n"
            f"memory.max:\n{maximum}\n"
            "memory.peak:\n8388608\n"
            "memory.events:\n"
            "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\noom_group_kill 0\n"
        )

    def run_gate(self, *, dirty=False, change_after_first_case=False, gate_returncode=0):
        source_before = "a" * 40
        source_after = "b" * 40
        state = {"docker_runs": 0, "limit": 256, "commands": []}
        cargo_event = json.dumps(
            {"executable": str(self.binary), "target": {"name": "maintenance_cgroup"}}
        )

        def fake_run(command, **kwargs):
            state["commands"].append(command)
            if command[0] == "cargo":
                return subprocess.CompletedProcess(command, 0, stdout=cargo_event + "\n", stderr="")
            if command[:2] == ["docker", "run"]:
                state["docker_runs"] += 1
                memory = next(value for value in command if value.startswith("--memory="))
                state["limit"] = int(memory.removeprefix("--memory=").removesuffix("m"))
                return subprocess.CompletedProcess(
                    command,
                    gate_returncode,
                    stdout=self.kernel_output(state["limit"]),
                    stderr="",
                )
            if command[:2] == ["docker", "inspect"]:
                maximum = state["limit"] * 1024 * 1024
                inspected = [{
                    "State": {"OOMKilled": False},
                    "HostConfig": {"Memory": maximum, "MemorySwap": maximum},
                }]
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(inspected), stderr="")
            if command[:2] == ["docker", "rm"]:
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected subprocess: {command}")

        def fake_check_output(command, **kwargs):
            if command[0:3] == ["git", "rev-parse", "HEAD"]:
                changed = change_after_first_case and state["docker_runs"] > 0
                return (source_after if changed else source_before) + "\n"
            if command[0:2] == ["git", "status"]:
                return " M crates/skeg-core/src/cache.rs\n" if dirty else ""
            raise AssertionError(f"unexpected check_output: {command}")

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = 0
        error = ""
        environment = {"SKEG_CGROUP_EVIDENCE": str(self.output)}
        with (
            mock.patch.dict(os.environ, environment, clear=False),
            mock.patch("os.uname", return_value=LinuxUname()),
            mock.patch("subprocess.run", side_effect=fake_run),
            mock.patch("subprocess.check_output", side_effect=fake_check_output),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                runpy.run_path(str(SCRIPT), run_name="__main__")
            except SystemExit as exc:
                exit_code = exc.code if isinstance(exc.code, int) else 1
                error = str(exc)

        transcript = "\n".join((stdout.getvalue(), stderr.getvalue(), error))
        return exit_code, transcript, state

    def test_kernel_evidence_requires_and_returns_memory_current(self):
        counters = load_counters()
        parsed = counters.validate(self.kernel_output(256), 256)
        self.assertEqual(parsed["memory_current_bytes"], 4 * 1024 * 1024)

        without_current = self.kernel_output(256).replace("memory.current:\n4194304\n", "")
        with self.assertRaisesRegex(AssertionError, "current"):
            counters.validate(without_current, 256)

    def test_runner_requests_and_retains_memory_current(self):
        exit_code, transcript, state = self.run_gate()
        self.assertEqual(exit_code, 0, transcript)
        docker_runs = [command for command in state["commands"] if command[:2] == ["docker", "run"]]
        self.assertTrue(docker_runs)
        self.assertTrue(all("memory.current" in command[-1] for command in docker_runs))
        proof = json.loads((self.output / "256.json").read_text())
        self.assertEqual(proof["memory_current_bytes"], 4 * 1024 * 1024)

    def test_dirty_checkout_is_refused_before_building_the_gate(self):
        exit_code, transcript, state = self.run_gate(dirty=True)
        self.assertNotEqual(exit_code, 0, transcript)
        self.assertIn("uncommitted", transcript)
        self.assertFalse(any(command[0] == "cargo" for command in state["commands"]))
        self.assertEqual(state["docker_runs"], 0)

    def test_source_change_during_gate_invalidates_the_evidence(self):
        exit_code, transcript, _state = self.run_gate(change_after_first_case=True)
        self.assertNotEqual(exit_code, 0, transcript)
        self.assertIn("changed", transcript)

    def test_nonempty_evidence_directory_is_refused_without_overwriting_it(self):
        self.output.mkdir(parents=True)
        retained = self.output / "256.json"
        retained.write_text('{"status":"failed","marker":"keep me"}\n')

        exit_code, transcript, state = self.run_gate()

        self.assertNotEqual(exit_code, 0, transcript)
        self.assertIn("not empty", transcript)
        self.assertFalse(any(command[0] == "cargo" for command in state["commands"]))
        self.assertEqual(
            retained.read_text(),
            '{"status":"failed","marker":"keep me"}\n',
            "a retry must not overwrite retained Linux evidence",
        )

    def test_a_failed_case_still_records_a_source_change(self):
        exit_code, transcript, _state = self.run_gate(
            change_after_first_case=True,
            gate_returncode=1,
        )
        self.assertNotEqual(exit_code, 0, transcript)
        proof = json.loads((self.output / "256.json").read_text())
        self.assertEqual(proof["source_sha_after"], "b" * 40)
        self.assertTrue(proof["source_changed_during_run"])

    def test_a_binary_from_another_checkout_is_not_executed_as_this_commit(self):
        self.binary.write_bytes(
            b"\x00/private/tmp/other-skeg/tree/crates/skeg-server\x00"
        )

        exit_code, transcript, state = self.run_gate()

        self.assertNotEqual(exit_code, 0, transcript)
        self.assertEqual(
            state["docker_runs"],
            0,
            "a binary carrying another checkout must be refused before Docker runs",
        )


if __name__ == "__main__":
    unittest.main()
