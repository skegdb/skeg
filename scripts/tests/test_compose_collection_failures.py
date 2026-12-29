# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""The evidence envelope covers collection too, before Compose starts."""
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
    "compose_collection", Path(__file__).resolve().parents[1] / "check-compose-healthcheck.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class CollectionTests(unittest.TestCase):
    def exercise(self, *, dirty=False, hash_fails=False, hash_timeout=False):
        calls = []
        sha = "a" * 40
        image = "sha256:" + "b" * 64
        def run(*args, **kwargs):
            calls.append(args)
            if args[:2] == ("docker", "cp"):
                if hash_timeout:
                    raise subprocess.TimeoutExpired(args, 120)
                if not hash_fails:
                    Path(args[-1]).write_bytes(b"skeg")
                return subprocess.CompletedProcess(args, int(hash_fails), "", "copy failed")
            text = sha if any(".Config.Labels" in str(a) for a in args) else image
            return subprocess.CompletedProcess(args, 0, text, "")
        ready = dict(health="healthy", dependent_started=True, dependent_status="exited",
                     dependent_exit=0, server_image=image, dependent_image=image)
        negative = dict(health="starting", server_status="running", failing_checks=5,
                        passing_checks=0, dependent_started=False,
                        server_image=image, dependent_image=image)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evidence"
            with (
                patch("sys.argv", ["gate", "--image", "candidate", "--output", str(out)]),
                patch.object(gate.shutil, "which", return_value="docker"),
                patch.object(gate, "provenance", return_value={"source_sha": sha, "source_dirty": dirty}),
                patch.object(gate, "run", side_effect=run),
                patch.object(gate, "run_cases", return_value=(ready, negative)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    code = gate.main()
                except subprocess.TimeoutExpired:
                    code = 1
            path = out / "compose-healthcheck.json"
            receipt = json.loads(path.read_text()) if path.exists() else None
        return code, receipt, calls

    def test_successful_collection_is_a_positive_control(self):
        self.assertEqual(self.exercise()[0], 0)

    def test_dirty_source_starts_no_container_including_the_hash_probe(self):
        code, _, calls = self.exercise(dirty=True)
        self.assertNotEqual(code, 0)
        self.assertFalse([c for c in calls if c[:2] in (("docker", "run"), ("docker", "create"))],
                         "dirty refusal happened after a container was created")

    def test_failed_hash_collection_cannot_certify_the_artifact(self):
        code, receipt, _ = self.exercise(hash_fails=True)
        self.assertNotEqual(code, 0, f"hash failure certified as success: {receipt}")

    def test_hash_timeout_preserves_failure_and_final_provenance(self):
        _, receipt, _ = self.exercise(hash_timeout=True)
        self.assertIsNotNone(receipt, "hash container timeout lost the entire receipt")
        self.assertTrue(receipt["problems"])
        self.assertIn("source_sha_after", receipt)


if __name__ == "__main__":
    unittest.main()
