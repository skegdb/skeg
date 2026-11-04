# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence must fail when fixture teardown fails after successful assertions."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "smoke-resp3-artifact.py"
spec = importlib.util.spec_from_file_location("artifact_cleanup_test", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class ArtifactCleanupTests(unittest.TestCase):
    def test_failed_container_removal_keeps_ownership_for_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            server = smoke.Server(Path(folder), image="sha256:test-image")
            server.container = "owned-container"
            with patch.object(smoke, "run", side_effect=RuntimeError("docker unavailable")):
                with self.assertRaisesRegex(RuntimeError, "docker unavailable"):
                    server.stop()
            self.assertEqual(server.container, "owned-container")

    def test_reclaim_is_scoped_and_refuses_a_running_server(self):
        with tempfile.TemporaryDirectory() as folder:
            server = smoke.Server(Path(folder), image="sha256:test-image")
            server.container = "still-running"
            with patch.object(smoke, "run") as external:
                with self.assertRaisesRegex(AssertionError, "stop before reclaim"):
                    server.reclaim_fixture()
                external.assert_not_called()
                server.container = None
                server.reclaim_fixture()
                args = external.call_args.args
            self.assertIn("type=bind,src=" + folder + "/data,dst=/data", args)
            self.assertIn("type=bind,src=" + folder + "/auth,dst=/auth", args)
            self.assertEqual(args[args.index("--network") + 1], "none")
            self.assertEqual(args[args.index("--entrypoint") + 1], "chown")
            self.assertEqual(args[-2:], ("/data", "/auth"))
            self.assertIn("-hR", args)

    def test_native_fixture_needs_no_privileged_helper(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(smoke, "run") as external:
            smoke.Server(Path(folder), executable=Path("/not-started")).reclaim_fixture()
            external.assert_not_called()

    def test_cleanup_failure_cannot_leave_passed_evidence(self):
        real_temporary_directory = tempfile.TemporaryDirectory

        @contextmanager
        def failing_cleanup(**kwargs):
            with real_temporary_directory(**kwargs) as folder:
                yield folder
                raise PermissionError("fixture cleanup denied")

        def external(*args):
            if "rev-parse" in args:
                return "a" * 40
            if "status" in args:
                return ""
            return "--tenant-auth --tenant-strict"

        with real_temporary_directory() as folder:
            output = Path(folder) / "proof.json"
            with patch("sys.argv", [str(SCRIPT), "--binary", __file__,
                                    "--evidence", str(output)]), \
                 patch.object(smoke, "run", side_effect=external), \
                 patch.object(smoke, "exercise", return_value={}), \
                 patch.object(smoke.tempfile, "TemporaryDirectory", failing_cleanup):
                with self.assertRaisesRegex(PermissionError, "cleanup denied"):
                    smoke.main()
            self.assertEqual(json.loads(output.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
