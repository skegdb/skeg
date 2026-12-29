# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence must survive Docker errors and reject contradictory observations."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "compose_replay", Path(__file__).resolve().parents[1] / "check-compose-healthcheck.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class EvidenceTests(unittest.TestCase):
    def test_a_negative_control_with_a_successful_check_is_rejected(self):
        ready = dict(health="healthy", dependent_started=True,
                     dependent_status="exited", dependent_exit=0)
        negative = dict(health="starting", server_status="running",
                        failing_checks=1, passing_checks=1,
                        health_log=[{"exit_code": 0}, {"exit_code": 1}],
                        dependent_started=False)
        self.assertTrue(gate.judge(ready, negative),
                        "a successful negative check was ignored")

    def test_docker_timeout_keeps_a_failed_receipt_and_final_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evidence"
            with (
                patch("sys.argv", ["gate", "--image", "candidate", "--output", str(out)]),
                patch.object(gate.shutil, "which", return_value="docker"),
                patch.object(gate, "provenance", return_value={
                    "source_sha": "a" * 40, "source_dirty": False}),
                patch.object(gate, "run", return_value=subprocess.CompletedProcess(
                    [], 0, "sha256:" + "b" * 64, "")),
                patch.object(gate, "case", side_effect=subprocess.TimeoutExpired("docker", 180)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    gate.main()
                except (subprocess.SubprocessError, RuntimeError, SystemExit):
                    pass
            receipt = out / "compose-healthcheck.json"
            self.assertTrue(receipt.exists(), "Docker timeout lost the evidence entirely")
            result = json.loads(receipt.read_text())
            self.assertTrue(result["problems"])
            self.assertIn("source_sha_after", result)

    def test_source_label_is_read_from_the_image_that_will_run(self):
        commands = []
        image = "sha256:" + "b" * 64
        def run(*args, **kwargs):
            commands.append(args)
            if args[:2] == ("docker", "cp"):
                Path(args[-1]).write_bytes(b"skeg")
                output = ""
            elif any(".Config.Labels" in str(a) for a in args):
                output = "a" * 40
            else:
                output = image
            return subprocess.CompletedProcess(args, 0, output, "")
        ready = dict(health="healthy", dependent_started=True,
                     dependent_status="exited", dependent_exit=0,
                     server_image=image, dependent_image=image)
        negative = dict(health="starting", server_status="running",
                        failing_checks=1, passing_checks=0, dependent_started=False,
                        server_image=image, dependent_image=image)
        with (
            patch("sys.argv", ["gate", "--image", "mutable"]),
            patch.object(gate.shutil, "which", return_value="docker"),
            patch.object(gate, "run", side_effect=run),
            patch.object(gate, "run_cases", return_value=(ready, negative)),
            patch.object(gate, "provenance", return_value={
                "source_sha": "a" * 40, "source_dirty": False}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(gate.main(), 0)
        labels = [c for c in commands if any(".Config.Labels" in str(a) for a in c)]
        self.assertEqual(len(labels), 1, "source label was never inspected")
        self.assertEqual(labels[0][-1], image,
                         "a retag can attach another image's source label to the resolved ID")


if __name__ == "__main__":
    unittest.main()
