# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the local qualification harness (no Cargo/CI needed)."""
import importlib.util
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import unittest

SPEC = importlib.util.spec_from_file_location(
    "parallel_suite", Path(__file__).resolve().parents[1] / "check-parallel-suite.py")
suite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(suite)


class BudgetTests(unittest.TestCase):
    def test_workspace_budget_includes_thousand_socket_contract(self):
        self.assertGreaterEqual(suite.fd_budget(1), 1256)

    def test_insufficient_limit_does_not_promise_one_thread(self):
        for limit in (239, 256, 1024, 1263):
            self.assertEqual(suite.threads_within(limit), 0)

    def test_boundary_and_normal_limits(self):
        for limit, expected in [(1264, 1), (1280, 1), (1312, 2), (1696, 10)]:
            with self.subTest(limit=limit):
                self.assertEqual(suite.threads_within(limit), expected)

    def test_auto_threads_respect_soft_limit(self):
        self.assertEqual(suite.choose_threads(0, False, 1280, 10), 1)

    def test_explicit_threads_cannot_silently_raise_limit(self):
        with self.assertRaises(ValueError):
            suite.choose_threads(10, False, 1280, 10)

    def test_unlimited_limit_and_invalid_requests(self):
        self.assertEqual(suite.choose_threads(0, False, resource.RLIM_INFINITY, 4), 4)
        for requested, serial, limit in [(-1, False, 256), (0, False, 239), (2, True, 256)]:
            with self.assertRaises(ValueError):
                suite.choose_threads(requested, serial, limit, 4)


class ProcessTests(unittest.TestCase):
    def test_open_file_adds_one_numeric_descriptor(self):
        before = suite.open_fds(os.getpid())
        self.assertIsNotNone(before)
        with tempfile.TemporaryFile():
            self.assertEqual(suite.open_fds(os.getpid()), before + 1)

    def test_deadline_preserves_output_and_reaps_child(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            start = time.monotonic()
            result = suite.run_bounded(
                [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
                os.environ.copy(), out / "run.log", out / "timeout.json", 0.3)
            self.assertTrue(result["timed_out"])
            self.assertLess(time.monotonic() - start, 10)
            self.assertIn("started", (out / "run.log").read_text())
            self.assertTrue((out / "timeout.json").exists())
            self.assertIsNotNone(result["exit_code"])

    def test_reparented_child_is_detected_and_cleaned(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            # Child inherits the session and output file, but outlives its parent.
            code = "import subprocess,sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])"
            result = suite.run_bounded([sys.executable, "-c", code], os.environ.copy(),
                                       out / "run.log", out / "timeout.json", 5)
            self.assertFalse(result["timed_out"])
            self.assertTrue(result["surviving_processes"])
            self.assertFalse(result["remaining_processes"])


if __name__ == "__main__":
    unittest.main()
