# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""The comment checker must catch what a comment should not say, and must
not trip on code that merely looks like it."""
import importlib.util
from pathlib import Path
import subprocess
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "check-comments.py"
spec = importlib.util.spec_from_file_location("check_comments", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = __import__("tempfile").TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        self.saved = checker.ROOT
        checker.ROOT = self.repo

    def tearDown(self):
        checker.ROOT = self.saved
        self.tmp.cleanup()

    def write(self, body):
        (self.repo / "a.rs").write_text(body)
        subprocess.run(["git", "add", "a.rs"], cwd=self.repo, check=True)
        return list(checker.findings())

    def test_a_commit_hash_in_a_comment_is_a_finding(self):
        found = self.write("// Fixed on 73d318c for good.\nfn a() {}\n")
        self.assertEqual(len(found), 1, found)
        self.assertIn("commit hash", found[0])

    def test_an_attribution_is_a_finding(self):
        for body in [
            "// Found by review: it fell open.\n",
            "/// Reproduced by the reviewer: twice.\n",
            "// audit/17 A2: the refusal.\n",
            "// Round 5 on the same shard.\n",
        ]:
            self.assertEqual(len(self.write(body + "fn a() {}\n")), 1, body)

    def test_process_shorthand_is_a_finding(self):
        for body in [
            "// audit 20 B1 named this case.\n",
            "/// The auditor measured the allocation.\n",
            "//! Certified against the pre-split revision.\n",
            "// This branch changed the maintenance path.\n",
            "// Recorded in the commit that cut the module.\n",
        ]:
            self.assertEqual(len(self.write(body + "fn a() {}\n")), 1, body)

    def test_a_fragment_left_by_an_edit_is_a_finding(self):
        for body in ["// .\n", "// ).\n", "// the shard (\n", "// , and the rest.\n"]:
            self.assertEqual(len(self.write(body + "fn a() {}\n")), 1, body)

    def test_code_that_looks_like_a_hash_is_not_a_finding(self):
        # Hex constants, all-letter words and all-digit runs are not hashes,
        # and `succeeded` is not an audit.
        clean = (
            "// The magic is 0xCBF29CE484222325 and the marker deadbeef.\n"
            "// 00000000 is the empty offset; the flush succeeded.\n"
            "// A round trip through the encoder, around 100 KiB.\n"
            "let x = 0x5449_4552; // TIER\n"
        )
        self.assertEqual(self.write(clean), [])

    def test_a_prose_continuation_is_not_a_fragment(self):
        self.assertEqual(self.write("// ...and the tombstone stays.\nfn a() {}\n"), [])


if __name__ == "__main__":
    unittest.main()
