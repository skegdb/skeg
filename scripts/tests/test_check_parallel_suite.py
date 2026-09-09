"""Evidence certifies a commit: the runner must know which one, and must refuse
to produce evidence from a checkout that is not that commit."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "check-parallel-suite.py"
spec = importlib.util.spec_from_file_location("check_parallel_suite", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def git(repo, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                   cwd=repo, check=True, capture_output=True)


class RepoCase(unittest.TestCase):
    """A one-commit repository standing in for the checkout under test."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "src.rs").write_text("fn a() {}\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "base")
        self.saved_root = runner.ROOT
        runner.ROOT = self.repo

    def tearDown(self):
        runner.ROOT = self.saved_root
        self.tmp.cleanup()


class ProvenanceTests(RepoCase):
    def test_a_clean_checkout_names_its_commit_and_is_not_dirty(self):
        sha, dirty = runner.provenance(self.repo / "evidence")
        self.assertEqual(len(sha), 40)
        self.assertFalse(dirty)

    def test_a_modified_tracked_file_is_dirty(self):
        (self.repo / "src.rs").write_text("fn a() { 1; }\n")
        _, dirty = runner.provenance(self.repo / "evidence")
        self.assertTrue(dirty)

    def test_the_runners_own_evidence_directory_is_not_dirt(self):
        # The earlier version created the output first and then read the
        # status, so its own untracked evidence made every run report a
        # dirty source. Untracked entries under the output path are ignored.
        out = self.repo / "evidence" / "run"
        out.mkdir(parents=True)
        (out / "old.json").write_text("{}")
        _, dirty = runner.provenance(out)
        self.assertFalse(dirty)

    def test_an_untracked_file_elsewhere_is_dirt(self):
        (self.repo / "new.rs").write_text("fn b() {}\n")
        _, dirty = runner.provenance(self.repo / "evidence")
        self.assertTrue(dirty)

    def test_a_tracked_file_modified_under_the_output_path_is_dirt(self):
        # `--output crates` must not launder a source change: only untracked
        # entries under the output are the runner's own.
        (self.repo / "crates").mkdir()
        (self.repo / "crates" / "lib.rs").write_text("fn b() {}\n")
        git(self.repo, "add", "crates")
        git(self.repo, "commit", "-qm", "crates")
        (self.repo / "crates" / "lib.rs").write_text("fn b() { 3; }\n")
        _, dirty = runner.provenance(self.repo / "crates")
        self.assertTrue(dirty)

    def test_an_output_outside_evidence_is_refused(self):
        sys.argv = ["x", "--serial", "--output", str(self.repo / "crates")]
        with patch.object(runner.resource, "getrlimit", return_value=(1 << 20, 1 << 20)):
            with self.assertRaises(SystemExit) as refused:
                runner.main()
        self.assertEqual(refused.exception.code, 2)

    def test_a_dirty_source_is_refused_before_anything_runs(self):
        (self.repo / "src.rs").write_text("fn a() { 2; }\n")
        out = self.repo / "evidence"
        sys.argv = ["x", "--serial", "--output", str(out)]
        # The FD check runs first and depends on the shell; pin it so the
        # test reaches the provenance refusal on a 256-descriptor macOS shell too.
        with patch.object(runner.resource, "getrlimit", return_value=(1 << 20, 1 << 20)):
            self.assertEqual(runner.main(), 2)
        self.assertFalse(out.exists(), "the refusal must come before the output directory is created")


class ForeignBinaryTests(unittest.TestCase):
    ROOT = "/Users/me/skeg"

    def test_a_binary_built_here_is_not_foreign(self):
        data = b"\x00/Users/me/skeg/crates/skeg-server\x00/opt/homebrew/bin/cargo\x00"
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))

    def test_a_binary_built_in_another_checkout_is_named(self):
        # The real case: a review worktree under /private/tmp sharing the
        # target directory, gone by the time the suite runs.
        data = b"\x00/private/tmp/skeg-a254-verify.AHw9jd/tree/crates/skeg-multi-tenant\x00"
        self.assertEqual(runner.baked_foreign_path(data, self.ROOT),
                         "/private/tmp/skeg-a254-verify.AHw9jd/tree/crates/skeg-multi-tenant")

    def test_packed_literals_before_our_path_do_not_make_it_foreign(self):
        # Measured in engine_alignment: env!("CARGO"), "-p", the crate name
        # and env!("CARGO_MANIFEST_DIR") share one run of bytes.
        data = (b"/Users/me/.rustup/toolchains/stable/bin/cargo-pskeg-multi-tenant-enormal"
                b"/Users/me/skeg/crates/skeg-multi-tenant\x00")
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))

    def test_a_foreign_path_packed_after_ours_is_still_named(self):
        data = (b"/Users/me/skeg/crates/skeg-server"
                b"/private/tmp/other/tree/crates/skeg-core\x00")
        self.assertEqual(runner.baked_foreign_path(data, self.ROOT),
                         "/private/tmp/other/tree/crates/skeg-core")

    def test_a_relative_path_from_file_macro_is_not_a_checkout(self):
        # Measured in handle_robustness: file!() yields a workspace-relative
        # path, packed after another literal.
        data = b"some literalvendor/skeg-rigging/crates/skeg-rigging/src/lib.rs\x00"
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))

    def test_a_sibling_checkout_sharing_our_prefix_is_foreign(self):
        data = b"\x00/Users/me/skeg-old/crates/skeg-server\x00"
        self.assertEqual(runner.baked_foreign_path(data, self.ROOT),
                         "/Users/me/skeg-old/crates/skeg-server")

    def test_a_checkout_on_an_external_volume_is_foreign(self):
        data = b"\x00/Volumes/build/tree/crates/skeg-core\x00"
        self.assertEqual(runner.baked_foreign_path(data, self.ROOT),
                         "/Volumes/build/tree/crates/skeg-core")

    def test_documented_limit_a_foreign_path_containing_ours_passes(self):
        # Packed literals have no separator, so this cannot be told apart
        # from the cargo-path-then-ours packing above. Written down as the
        # scanner's limit; target/qualify is the primary defense.
        data = b"\x00/private/tmp/cache/Users/me/skeg/crates/foreign\x00"
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))

    def test_vendored_crates_under_this_checkout_are_ours(self):
        data = b"\x00/Users/me/skeg/vendor/skeg-rigging/crates/skeg-rigging\x00"
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))

    def test_the_registry_is_not_mistaken_for_a_checkout(self):
        data = b"\x00/Users/me/.cargo/registry/src/index.crates.io-6f17d22bba15001f/tokio-1.0\x00"
        self.assertIsNone(runner.baked_foreign_path(data, self.ROOT))


class ProvenanceAfterRunTests(RepoCase):
    """The runner reads the source twice; a change between the two readings
    is a failed run. Exercised through main() with the suite itself stubbed."""

    def run_with_change_during_suite(self, change):
        out = self.repo / "evidence"
        sys.argv = ["x", "--serial", "--output", str(out), "--deadline", "60"]
        result = {"exit_code": 0, "timed_out": False, "fd_peak_observed": 10, "fd_peak_pid": 1,
                  "fd_samples": 1, "sampler_errors": [], "sampler_stopped": True,
                  "surviving_processes": {}, "remaining_processes": {}}

        def fake_suite(command, environment, log, diagnostic, deadline):
            change()
            log.write_text("test result: ok. 1 passed; 0 failed; 0 ignored\n")
            return result

        # The failing branch keeps its TMPDIR for inspection; make it under
        # this test's directory so teardown collects it.
        with patch.object(runner.resource, "getrlimit", return_value=(1 << 20, 1 << 20)), \
             patch.object(runner, "foreign_test_binaries", return_value=[]), \
             patch.object(runner, "run_bounded", fake_suite), \
             patch.object(runner.tempfile, "mkdtemp", lambda prefix: str(self.repo / "suite-tmp")):
            (self.repo / "suite-tmp").mkdir()
            code = runner.main()
        evidence = next(out.glob("*.json"))
        return code, __import__("json").loads(evidence.read_text())

    def test_an_edit_during_the_run_fails_it_and_is_recorded(self):
        code, evidence = self.run_with_change_during_suite(
            lambda: (self.repo / "src.rs").write_text("fn a() { 9; }\n"))
        self.assertEqual(code, 1)
        self.assertTrue(evidence["source_changed_during_run"])
        self.assertTrue(evidence["source_dirty"])

    def test_a_commit_during_the_run_fails_it_and_names_both_shas(self):
        def commit():
            (self.repo / "src.rs").write_text("fn a() { 9; }\n")
            git(self.repo, "commit", "-qam", "during")
        code, evidence = self.run_with_change_during_suite(commit)
        self.assertEqual(code, 1)
        self.assertNotEqual(evidence["source_sha"], evidence["source_sha_after"])

    def test_an_unchanged_source_passes(self):
        code, evidence = self.run_with_change_during_suite(lambda: None)
        self.assertEqual(code, 0)
        self.assertFalse(evidence["source_changed_during_run"])
        self.assertEqual(evidence["source_sha"], evidence["source_sha_after"])


if __name__ == "__main__":
    unittest.main()
