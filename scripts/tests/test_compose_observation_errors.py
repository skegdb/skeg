# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Collection errors must not become successful negative observations."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "compose_observations", Path(__file__).resolve().parents[1] / "check-compose-healthcheck.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class ObservationTests(unittest.TestCase):
    def negative(self, fail_listing):
        def docker(argv, **kwargs):
            if "ps" in argv and argv[-1] == "dependent":
                return subprocess.CompletedProcess(
                    argv, 1 if fail_listing else 0, "", "daemon unavailable" if fail_listing else ""
                )
            if "ps" in argv:
                return subprocess.CompletedProcess(argv, 0, "server-id\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        state = {"Status": "running", "Health": {
            "Status": "starting", "FailingStreak": 2,
            "Log": [{"ExitCode": 1, "Output": "connection refused"}],
        }}
        into = {}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gate.subprocess, "run", side_effect=docker),
            patch.object(gate, "state_of", return_value=state),
            patch.object(gate, "image_of", return_value="sha256:" + "a" * 64),
            patch.object(gate, "health_of", return_value="starting"),
            patch.object(gate, "up_while_watching", return_value=(
                subprocess.CompletedProcess([], 1, "", ""), {"starting"})),
        ):
            try:
                negative = gate.case("image", "negative", Path(tmp), 6379, None, 1,
                                     idle=True, watch_seconds=0, into=into)
            except RuntimeError:
                return True, into
        positive = dict(health="healthy", dependent_started=True,
                        dependent_status="exited", dependent_exit=0)
        return bool(gate.judge(positive, negative)), negative

    def test_observed_absence_is_a_valid_negative_control(self):
        failed, _ = self.negative(False)
        self.assertFalse(failed)

    def test_failed_listing_cannot_prove_the_dependent_did_not_start(self):
        failed, receipt = self.negative(True)
        self.assertTrue(failed, f"failed Docker query accepted as absence: {receipt}")

    def test_first_case_log_survives_failure_of_second_case(self):
        def scenario(image, project, work, **kwargs):
            if kwargs.get("idle"):
                raise subprocess.TimeoutExpired("docker inspect", 60)
            (work / f"{project}.log").write_text("completed positive case\n")
            return kwargs["into"]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evidence"
            with patch.object(gate, "case", side_effect=scenario):
                with self.assertRaises(subprocess.TimeoutExpired):
                    gate.run_cases("image", "test", SimpleNamespace(
                        unready_wait=1, unready_watch=0), out)
            self.assertTrue((out / "skegreadytest.log").exists(),
                            "the temporary directory discarded the completed case's log")


if __name__ == "__main__":
    unittest.main()
