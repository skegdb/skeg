# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""A Compose receipt must distinguish an unhealthy service from a failed probe."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "compose_gate", ROOT / "scripts/check-compose-healthcheck.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class ComposeEvidenceTests(unittest.TestCase):
    def exercise(self, *, dirty=False, changed=False, negative=None, positive=None):
        cases = []
        projects = []
        before, after = "a" * 40, "b" * 40
        immutable = "sha256:" + "c" * 64

        def provenance():
            return {"source_sha": after if changed and cases else before,
                    "source_dirty": dirty}

        def case(image, project, work, **kwargs):
            cases.append(image)
            projects.append(project)
            if len(cases) == 1:
                return positive if positive is not None else {"health": "healthy", "dependent_started": True,
                        "dependent_status": "exited", "dependent_exit": 0}
            return negative if negative is not None else {
                "health": "unhealthy", "dependent_started": False,
                "dependent_status": "created", "dependent_exit": 0}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "evidence"
            with (
                patch.object(gate, "provenance", side_effect=provenance),
                patch.object(gate, "case", side_effect=case),
                patch.object(gate.shutil, "which", return_value="/test/docker"),
                # A stand-in for docker answers each command in its own shape:
                # `sha256sum` returns a digest, not an image id.
                patch.object(gate, "run", side_effect=lambda *args, **kwargs:
                    subprocess.CompletedProcess(
                        args, 0,
                        ("d" * 64 + "  /usr/local/bin/skeg\n")
                        if args[:2] == ("docker", "run") else immutable + "\n",
                        "")),
                patch("sys.argv", ["gate", "--image", "skeg:mutable",
                                   "--output", str(output)]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    code = gate.main()
                except SystemExit as exc:
                    code = exc.code
            self.projects = projects
            return code, cases, immutable

    def test_complete_positive_and_negative_evidence_passes(self):
        self.assertEqual(self.exercise()[0], 0)

    def test_a_missing_unready_container_is_not_a_negative_control(self):
        code, _, _ = self.exercise(negative={
            "health": None, "dependent_started": False,
            "dependent_status": "absent"})
        self.assertNotEqual(code, 0, "no container and no check were accepted as evidence")

    def test_a_running_dependent_with_default_exit_zero_has_not_succeeded(self):
        code, _, _ = self.exercise(positive={
            "health": "healthy", "dependent_started": True,
            "dependent_status": "running", "dependent_exit": 0})
        self.assertNotEqual(code, 0, "ExitCode=0 while still running proves no completed probe")

    def test_dirty_sources_cannot_launch_certifying_cases(self):
        code, cases, _ = self.exercise(dirty=True)
        self.assertNotEqual(code, 0, "a dirty source received a passing certificate")
        self.assertEqual(cases, [], "dirty sources must be refused before Compose")

    def test_source_changes_during_compose_invalidate_the_receipt(self):
        code, _, _ = self.exercise(changed=True)
        self.assertNotEqual(code, 0, "only the starting SHA was consulted")

    def test_cases_run_the_resolved_image_not_a_mutable_tag(self):
        _, cases, immutable = self.exercise()
        self.assertEqual(cases, [immutable, immutable],
                         "inspected image and executed image can differ after a retag")

    def test_independent_gate_runs_do_not_own_the_same_compose_projects(self):
        self.exercise()
        first = set(self.projects)
        self.exercise()
        self.assertTrue(first.isdisjoint(self.projects),
                        "another gate's down --volumes can delete this gate's services")

    def test_failed_cleanup_cannot_return_a_successful_case(self):
        def docker(*args, **kwargs):
            if "down" in args:
                return subprocess.CompletedProcess(args, 1, "", "daemon unavailable")
            if "inspect" in args:
                body = json.dumps({"Status": "exited", "ExitCode": 0,
                                   "StartedAt": "2026-09-13T00:00:00Z"})
            elif "ps" in args:
                body = "dependent-id\n"
            else:
                body = ""
            return subprocess.CompletedProcess(args, 0, body, "")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gate, "run", side_effect=docker),
            patch.object(gate, "health_of", return_value="healthy"),
        ):
            try:
                receipt = gate.case("sha256:abc", "owned-project", Path(tmp),
                                    6379, None, 1)
            except (RuntimeError, subprocess.SubprocessError):
                return
            self.assertTrue(receipt.get("problems") or receipt.get("cleanup_error"),
                            "failed down --volumes was discarded; containers may survive")


if __name__ == "__main__":
    unittest.main()
