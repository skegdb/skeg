# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence certifies a commit: the runner must know which one, and must refuse
to produce evidence from a checkout that is not that commit."""
import importlib.util
import itertools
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
                  "fd_own_limit_observed": {}, "fd_samples": 1, "sampler_errors": [], "sampler_stopped": True,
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


class SamplerTests(unittest.TestCase):
    """The FD peak is the measurement this gate exists to take. One process that
    cannot be inspected must not end the taking; nothing inspected at all must
    not pass for a measurement."""

    def test_an_inspection_that_times_out_answers_cannot_be_inspected(self):
        # `lsof` on a loaded macOS host can take seconds. The answer for that
        # process is "unknown", the same as for one that has exited - not an
        # exception that ends the sampling of every other process.
        timeout = subprocess.TimeoutExpired(cmd=["lsof"], timeout=3)
        with (
            patch.object(runner.sys, "platform", "darwin"),
            patch.object(runner.subprocess, "run", side_effect=timeout),
        ):
            self.assertIsNone(runner.open_fds(4242))

    def test_a_pid_that_cannot_be_inspected_is_skipped_not_fatal(self):
        sampler = runner.Sampler(parent_pid=1, interval=0)
        # Cycled, not a finite iterator: the sweep runs until the test stops it,
        # and a fixture that runs out of answers raises inside the sampler -
        # which is a failure of the fixture masquerading as one of the code.
        answers = itertools.cycle([None, 41, None, 97])
        with (
            patch.object(runner, "open_fds", side_effect=lambda _pid: next(answers)),
            patch.object(runner.Sampler, "descendants", return_value={11: "t", 12: "t"}),
        ):
            sampler.start()
            while sampler.samples < 2 and sampler.is_alive():
                pass
            sampler.stopped.set()
            sampler.join(timeout=5)

        self.assertEqual(sampler.peak_fd, 97, "the sweeps that worked must count")
        self.assertEqual(sampler.errors, [], "a pid that would not answer is not a fault")
        self.assertGreaterEqual(sampler.skipped, 2, "and must be reported as skipped")

    def test_a_fixture_that_raises_its_own_limit_is_judged_against_that_limit(self):
        # A declared fixture raises its own descriptor limit: its peak is held
        # against that limit, per process, not added to the suite's.
        (crate, name), limit = next(iter(runner.FD_OWN_LIMIT.items()))
        child = f"/t/target/qualify/release/deps/{crate}-0123456789abcdef {name} --exact --nocapture"
        sampler = runner.Sampler(parent_pid=1, interval=0)
        counts = {11: 41, 12: limit + 1}
        with (
            patch.object(runner, "open_fds", side_effect=lambda pid: counts[pid]),
            patch.object(runner.Sampler, "descendants",
                         return_value={11: f"/t/deps/{crate}-0123456789abcdef", 12: child}),
        ):
            sampler.start()
            while sampler.samples < 2 and sampler.is_alive():
                pass
            sampler.stopped.set()
            sampler.join(timeout=5)

        self.assertEqual(sampler.peak_fd, 41, "the fixture's own peak is not the suite's")
        observed = sampler.own_limit[name][12]
        self.assertEqual(observed["peak"], limit + 1)
        self.assertGreaterEqual(observed["samples"], 2, "each sample of the child is counted")
        report = runner.own_limit_report(sampler.own_limit, f"test {name} ... ok\n")
        self.assertEqual(report[name]["status"], "measured")
        self.assertEqual(runner.own_limit_overruns(report),
                         [f"{name} pid 12 peaked at {limit + 1} descriptors, past its own limit {limit}"])
        at_limit = runner.own_limit_report({name: {12: {"peak": limit, "samples": 1}}}, "")
        self.assertEqual(runner.own_limit_overruns(at_limit), [])

    def test_only_the_binary_running_that_one_test_exactly_has_its_own_limit(self):
        (crate, name), _ = next(iter(runner.FD_OWN_LIMIT.items()))
        binary = f"/t/deps/{crate}-0123456789abcdef"
        self.assertEqual(runner.own_limit_fixture(f"{binary} {name} --exact --test-threads=1"), name)
        for command in [
            f"{binary} {name}_slow --exact",            # a similar name
            f"{binary} {name}",                          # a filter, not that test alone
            f"{binary} --exact --skip={name}",           # the name inside another argument
            f"/t/deps/skeg_core-0123456789abcdef {name} --exact",  # another crate's binary
            f"/t/deps/{crate} {name} --exact",           # not a test binary
            f"{binary} --test-threads=10",               # the suite's own run of the binary
            "",
        ]:
            self.assertIsNone(runner.own_limit_fixture(command), command)

    def test_a_declared_test_that_ran_unseen_is_not_observed_not_measured(self):
        (_, name), _ = next(iter(runner.FD_OWN_LIMIT.items()))
        ran = runner.own_limit_report({}, f"running 3 tests\ntest {name} ... ok\n")
        self.assertEqual(ran[name]["status"], "not observed")
        self.assertEqual(ran[name]["processes"], {})
        self.assertEqual(runner.own_limit_report({}, f"test {name}_slow ... ok\n")[name]["status"],
                         "not run")

    def test_a_fault_listing_the_processes_still_stops_the_sampler(self):
        # The other half: if the sweep cannot even learn which processes to look
        # at, it is blind and says so rather than reporting a peak of nothing.
        sampler = runner.Sampler(parent_pid=1, interval=0)
        with patch.object(
            runner.Sampler, "descendants", side_effect=OSError("ps unavailable")
        ):
            sampler.start()
            sampler.join(timeout=5)

        self.assertFalse(sampler.is_alive())
        self.assertTrue(sampler.errors, "a blind sampler must report why")

    def test_nothing_inspected_at_all_is_not_a_measurement(self):
        sampler = runner.Sampler(parent_pid=1, interval=0)
        with (
            patch.object(runner, "open_fds", return_value=None),
            patch.object(runner.Sampler, "descendants", return_value={11: "t"}),
        ):
            sampler.start()
            while sampler.samples < 1 and sampler.is_alive():
                pass
            sampler.stopped.set()
            sampler.join(timeout=5)

        # The gate's own rule: no peak, no evidence.
        self.assertEqual(sampler.peak_fd, 0)

    def test_an_unexpected_inspection_failure_cannot_die_unreported(self):
        sampler = runner.Sampler(parent_pid=1, interval=0)
        escaped = []

        def capture_thread_failure(args):
            escaped.append(args.exc_value)

        with (
            patch.object(
                runner,
                "open_fds",
                side_effect=[41, RuntimeError("inspection exploded")],
            ),
            patch.object(runner.Sampler, "descendants", return_value={11: "t"}),
            patch.object(runner.threading, "excepthook", side_effect=capture_thread_failure),
        ):
            sampler.start()
            sampler.join(timeout=5)

        self.assertFalse(sampler.is_alive())
        self.assertEqual(
            sampler.errors,
            ["inspection exploded"],
            "an unexpected sampler failure must make the evidence fail",
        )
        self.assertEqual(escaped, [], "the sampler failure must not escape its accounting")


class EvidenceRetentionTests(RepoCase):
    def test_a_nonempty_output_directory_is_refused_before_the_suite_runs(self):
        out = self.repo / "evidence" / "attempt"
        out.mkdir(parents=True)
        retained = out / "suite-1-threads.json"
        retained.write_text('{"status":"failed","marker":"keep me"}\n')
        sys.argv = ["x", "--serial", "--output", str(out), "--deadline", "60"]
        suite_ran = False

        def fake_suite(command, environment, log, diagnostic, deadline):
            nonlocal suite_ran
            suite_ran = True
            log.write_text("test result: ok. 1 passed; 0 failed; 0 ignored\n")
            return {
                "exit_code": 0,
                "timed_out": False,
                "fd_peak_observed": 10,
                "fd_peak_pid": 1,
                "fd_own_limit_observed": {},
                "fd_samples": 1,
                "sampler_errors": [],
                "sampler_stopped": True,
                "surviving_processes": {},
                "remaining_processes": {},
            }

        with (
            patch.object(runner.resource, "getrlimit", return_value=(1 << 20, 1 << 20)),
            patch.object(runner, "foreign_test_binaries", return_value=[]),
            patch.object(runner, "run_bounded", fake_suite),
            patch.object(
                runner.tempfile,
                "mkdtemp",
                side_effect=lambda prefix: str(self.repo / "suite-tmp"),
            ),
        ):
            (self.repo / "suite-tmp").mkdir()
            code = runner.main()

        self.assertEqual(code, 2, "existing evidence must require a fresh output path")
        self.assertFalse(suite_ran, "the refusal must happen before cargo test starts")
        self.assertEqual(
            retained.read_text(),
            '{"status":"failed","marker":"keep me"}\n',
            "a retry must not overwrite the retained attempt",
        )


if __name__ == "__main__":
    unittest.main()
