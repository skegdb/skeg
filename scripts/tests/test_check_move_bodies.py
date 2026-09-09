"""The move checker must catch every way a "pure move" can lie: a method
deleted, a body edited, homonyms across impls, a method added, a brace hidden
in a literal or comment, a revision that does not exist reading as empty, a
path absent on both sides, a file with no methods to compare, a block
comment spanning lines, which it cannot parse - and a doc block that did
not travel with its method."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "check-move-bodies.py"
spec = importlib.util.spec_from_file_location("check_move_bodies", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

BEFORE = """\
impl Alpha {
    pub fn shared(&self) -> u32 {
        1
    }

    fn only_here(&self) -> u32 {
        2
    }
}

impl Beta {
    fn shared(&self) -> u32 {
        // a different body under the same name
        3
    }
}

#[cfg(test)]
mod tests {
    fn free_helper() -> u32 {
        4
    }
}
"""


class MoveCheckerTests(unittest.TestCase):
    def test_a_deleted_method_is_reported_as_lost(self):
        after = BEFORE.replace("    fn only_here(&self) -> u32 {\n        2\n    }\n", "")
        changed, lost, new = checker.compare(checker.method_bodies(BEFORE), checker.method_bodies(after))
        self.assertEqual(lost, [("Alpha", "only_here")])
        self.assertEqual(changed, [])

    def test_a_modified_body_is_reported_as_changed(self):
        after = BEFORE.replace("        2\n", "        20\n")
        changed, lost, new = checker.compare(checker.method_bodies(BEFORE), checker.method_bodies(after))
        self.assertEqual(changed, [("Alpha", "only_here")])
        self.assertEqual(lost, [])

    def test_two_methods_of_the_same_name_on_different_types_are_distinct(self):
        bodies = checker.method_bodies(BEFORE)
        self.assertIn(("Alpha", "shared"), bodies)
        self.assertIn(("Beta", "shared"), bodies)
        self.assertNotEqual(bodies[("Alpha", "shared")], bodies[("Beta", "shared")])
        # and changing one must not be masked by the other's presence
        after = BEFORE.replace("        3\n", "        30\n")
        changed, _, _ = checker.compare(bodies, checker.method_bodies(after))
        self.assertEqual(changed, [("Beta", "shared")])

    def test_widening_visibility_is_not_a_change(self):
        after = BEFORE.replace("    fn only_here(", "    pub(super) fn only_here(")
        changed, lost, new = checker.compare(checker.method_bodies(BEFORE), checker.method_bodies(after))
        self.assertEqual((changed, lost, new), ([], [], []))

    def test_a_brace_inside_a_string_or_comment_does_not_hide_later_methods(self):
        # Before this was handled, a stray "}" in a literal closed the impl
        # early and every method after it silently left the perimeter - so a
        # mutation to one of them came back as "changed: none".
        tricky = """\
impl Gamma {
    fn first(&self) -> &str {
        "a literal with a } brace"  // and a comment with one too }
    }

    fn second(&self) -> char {
        '}'
    }

    fn third(&self) -> u32 {
        5
    }
}
"""
        bodies = checker.method_bodies(tricky)
        self.assertEqual(sorted(name for _, name in bodies), ["first", "second", "third"])
        mutated = tricky.replace("        5\n", "        50\n")
        changed, _, _ = checker.compare(bodies, checker.method_bodies(mutated))
        self.assertEqual(changed, [("Gamma", "third")])

    def test_an_added_method_fails_unless_explicitly_allowed(self):
        after = BEFORE.replace("impl Beta {\n", "impl Beta {\n    fn extra(&self) -> u32 {\n        9\n    }\n\n")
        _, _, new = checker.compare(checker.method_bodies(BEFORE), checker.method_bodies(after))
        self.assertEqual(new, [("Beta", "extra")])
        with TemporaryDirectory() as tmp, self.subTest("exit code"):
            path = Path(tmp) / "x.rs"
            path.write_text(BEFORE)
            repo = self._repo_with(path, BEFORE)
            path.write_text(after)
            self.assertEqual(self._run(repo, ["HEAD", "WT", str(path)]), 1)
            self.assertEqual(self._run(repo, ["--allow-new", "HEAD", "WT", str(path)]), 0)

    def test_a_missing_revision_is_an_error_not_an_empty_before(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.rs"
            repo = self._repo_with(path, BEFORE)
            self.assertEqual(self._run(repo, ["no-such-rev", "WT", str(path)]), 2)

    def test_a_path_absent_from_both_revisions_is_an_error_not_a_pass(self):
        # A typo in the path used to compare nothing with nothing and exit 0.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.rs"
            repo = self._repo_with(path, BEFORE)
            self.assertEqual(self._run(repo, ["HEAD", "WT", "no-such-file.rs"]), 2)

    def test_a_single_line_block_comment_does_not_hide_later_methods(self):
        # `{ /* nothing to do */ }` is idiomatic and appears in shard/mod.rs;
        # the brace inside it must not count as structure.
        inline = BEFORE.replace("        1\n", "        { /* a } here */ }\n        1\n")
        bodies = checker.method_bodies(inline)
        self.assertEqual(sorted(name for _, name in bodies), ["only_here", "shared", "shared"])

    def test_a_nested_block_comment_does_not_hide_later_methods(self):
        # Rust nests block comments. A regex that stops at the first */ leaves
        # ` c */ }` behind, and the brace in it closed the impl early - a
        # mutation to a later method came back as "changed: none".
        nested = BEFORE.replace("        1\n", "        /* a /* b */ c } */ 1\n")
        bodies = checker.method_bodies(nested)
        self.assertEqual(sorted(name for _, name in bodies), ["only_here", "shared", "shared"])
        mutated = nested.replace("        2\n", "        20\n")
        changed, _, _ = checker.compare(bodies, checker.method_bodies(mutated))
        self.assertEqual(changed, [("Alpha", "only_here")])

    def test_a_multi_line_block_comment_is_refused_not_misread(self):
        # A brace inside a /* that closes on a later line would close the impl
        # early and hide every later method; refusing the file is the only
        # honest answer until that is handled.
        with_block = BEFORE.replace("    fn only_here(", "    /* a }\n       here */\n    fn only_here(")
        with self.assertRaises(checker.UnsupportedSource):
            checker.method_bodies(with_block)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.rs"
            repo = self._repo_with(path, with_block)
            self.assertEqual(self._run(repo, ["HEAD", "WT", str(path)]), 2)

    def test_a_file_with_no_methods_on_either_side_is_an_error_not_a_pass(self):
        # Cargo.toml exists in both revisions and holds no impl: comparing it
        # used to certify nothing and exit 0.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "Cargo.toml"
            repo = self._repo_with(path, '[package]\nname = "x"\n')
            self.assertEqual(self._run(repo, ["HEAD", "WT", str(path)]), 2)

    def test_a_signature_rustfmt_rewrapped_is_not_a_change(self):
        # Widening `fn` to `pub(super) fn` can push a signature past the width
        # limit, and rustfmt then breaks it across lines. The body is the same.
        rewrapped = BEFORE.replace(
            "    fn only_here(&self) -> u32 {",
            "    pub(super) fn only_here(\n        &self,\n    ) -> u32 {",
        )
        changed, lost, new = checker.compare(checker.method_bodies(BEFORE), checker.method_bodies(rewrapped))
        self.assertEqual((changed, lost, new), ([], [], []))

    def test_whitespace_inside_a_string_in_the_parameter_list_is_a_change(self):
        # The canonical signature collapses the whitespace rustfmt rewraps;
        # a string literal or a comment inside the list is not that.
        before = 'impl A {\n    fn f(#[cfg(feature = "a  b")] x: u32) -> u32 {\n        x\n    }\n}\n'
        after = before.replace('"a  b"', '"a b"')
        changed, _, _ = checker.compare(checker.method_bodies(before), checker.method_bodies(after))
        self.assertEqual(changed, [("A", "f")])
        commented = 'impl A {\n    fn f(x: u32, /* a  b */ y: u32) -> u32 {\n        x\n    }\n}\n'
        changed, _, _ = checker.compare(checker.method_bodies(commented),
                                        checker.method_bodies(commented.replace("/* a  b */", "/* a b */")))
        self.assertEqual(changed, [("A", "f")])

    def test_a_comma_inside_a_string_literal_is_a_change(self):
        # The earlier normalisation collapsed whitespace across the whole body,
        # so "a, b" and "a,b" hashed the same. Literals are byte-exact now.
        before = BEFORE.replace("        1\n", '        let _ = "a, b";\n        1\n')
        after = before.replace('"a, b"', '"a,b"')
        changed, _, _ = checker.compare(checker.method_bodies(before), checker.method_bodies(after))
        self.assertEqual(changed, [("Alpha", "shared")])

    def test_a_trailing_comma_in_the_body_is_a_change(self):
        # (1,) is a one-tuple and (1) is a scalar; dropping ",)" globally hid
        # exactly that. Only the signature's own trailing comma may go.
        before = BEFORE.replace("        1\n", "        let _ = (1,);\n        1\n")
        after = before.replace("(1,)", "(1)")
        changed, _, _ = checker.compare(checker.method_bodies(before), checker.method_bodies(after))
        self.assertEqual(changed, [("Alpha", "shared")])

    def test_a_tuple_type_inside_the_parameter_list_keeps_its_comma(self):
        # The one trailing comma the normaliser drops is at depth zero of the
        # parameter list. A one-tuple parameter type sits at depth one, and
        # its comma is a type, not formatting.
        before = BEFORE.replace("    fn only_here(&self) -> u32 {", "    fn only_here(&self, t: (u32,)) -> u32 {")
        after = before.replace("(u32,)", "(u32)")
        changed, _, _ = checker.compare(checker.method_bodies(before), checker.method_bodies(after))
        self.assertEqual(changed, [("Alpha", "only_here")])

    # ── the doc block above each method travels with it, unchanged ──────────

    DOCUMENTED = """\
impl Alpha {
    /// Shared does one thing.
    pub fn shared(&self) -> u32 {
        1
    }

    /// Only-here does another.
    ///
    /// # Errors
    ///
    /// It cannot, actually.
    fn only_here(&self) -> u32 {
        2
    }
}
"""

    def test_a_doc_block_that_lands_on_the_next_method_is_reported(self):
        # The vindex cut's failure shape: the extractor's span carried a
        # method's doc onto the method after it. The body check passes; the
        # doc check must not.
        moved = self.DOCUMENTED.replace("    /// Shared does one thing.\n", "").replace(
            "    /// Only-here does another.\n",
            "    /// Shared does one thing.\n    /// Only-here does another.\n",
        )
        docs = checker.compare_docs(checker.method_docs(self.DOCUMENTED), checker.method_docs(moved))
        self.assertEqual(docs, [("Alpha", "only_here"), ("Alpha", "shared")])

    def test_a_deleted_doc_block_is_reported(self):
        gone = self.DOCUMENTED.replace("    /// Shared does one thing.\n", "")
        docs = checker.compare_docs(checker.method_docs(self.DOCUMENTED), checker.method_docs(gone))
        self.assertEqual(docs, [("Alpha", "shared")])

    def test_two_doc_blocks_swapped_are_both_reported(self):
        swapped = (self.DOCUMENTED
                   .replace("    /// Shared does one thing.\n", "    /// TEMP\n")
                   .replace("    /// Only-here does another.\n", "    /// Shared does one thing.\n")
                   .replace("    /// TEMP\n", "    /// Only-here does another.\n"))
        docs = checker.compare_docs(checker.method_docs(self.DOCUMENTED), checker.method_docs(swapped))
        self.assertEqual(docs, [("Alpha", "only_here"), ("Alpha", "shared")])

    def test_a_moved_doc_fails_the_run_even_with_identical_bodies(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.rs"
            repo = self._repo_with(path, self.DOCUMENTED)
            path.write_text(self.DOCUMENTED.replace("    /// Shared does one thing.\n", ""))
            self.assertEqual(self._run(repo, ["HEAD", "WT", str(path)]), 1)

    def _repo_with(self, path, content):
        repo = path.parent
        path.write_text(content)
        for cmd in (["git", "init", "-q"], ["git", "add", "."],
                    ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"]):
            subprocess.run(cmd, cwd=repo, check=True, capture_output=True)
        return repo

    def _run(self, repo, args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo, capture_output=True).returncode

    def test_a_function_nested_in_a_module_is_outside_the_perimeter(self):
        bodies = checker.method_bodies(BEFORE)
        self.assertNotIn(("Beta", "free_helper"), bodies, "a function after an impl was attributed to it")
        self.assertNotIn(("fn", "free_helper"), bodies, "a function inside `mod tests` is not a free function")
        self.assertEqual(len(bodies), 3)

    # Free functions at column zero: in the perimeter since the process split,
    # keyed ("fn", name), with their doc blocks, and never merged silently.

    FREE = "fn helper(x: u32) -> u32 {\n    x + 1\n}\n"

    def _two_files(self, tmp, before, after):
        repo = Path(tmp)
        for name, content in before.items():
            (repo / name).write_text(content)
        self._repo_with(repo / next(iter(before)), before[next(iter(before))])
        for name in before:
            if name not in after:
                (repo / name).unlink()
        for name, content in after.items():
            (repo / name).write_text(content)
        return repo

    def test_a_free_function_moved_between_files_is_certified(self):
        with TemporaryDirectory() as tmp:
            repo = self._two_files(tmp, {"a.rs": self.FREE}, {"a.rs": "", "b.rs": self.FREE})
            self.assertEqual(self._run(repo, ["HEAD", "WT", "a.rs", "b.rs"]), 0)

    def test_a_free_function_whose_body_changed_fails(self):
        with TemporaryDirectory() as tmp:
            repo = self._two_files(tmp, {"a.rs": self.FREE}, {"a.rs": "", "b.rs": self.FREE.replace("x + 1", "x + 2")})
            self.assertEqual(self._run(repo, ["HEAD", "WT", "a.rs", "b.rs"]), 1)

    def test_a_free_function_and_a_method_of_the_same_name_are_distinct(self):
        src = "fn go() -> u32 {\n    1\n}\nimpl S {\n    fn go(&self) -> u32 {\n        2\n    }\n}\n"
        bodies = checker.method_bodies(src)
        self.assertEqual(sorted(bodies), [("S", "go"), ("fn", "go")])
        self.assertNotEqual(bodies[("S", "go")], bodies[("fn", "go")])

    def test_a_free_functions_doc_block_that_stayed_behind_fails(self):
        documented = "/// Adds one.\n" + self.FREE
        with TemporaryDirectory() as tmp:
            repo = self._two_files(tmp, {"a.rs": documented}, {"a.rs": "", "b.rs": self.FREE})
            self.assertEqual(self._run(repo, ["HEAD", "WT", "a.rs", "b.rs"]), 1)

    def test_a_visibility_restricted_to_a_module_path_is_stripped_like_any_other(self):
        before = checker.method_bodies(self.FREE)
        after = checker.method_bodies(self.FREE.replace("fn helper", "pub(in crate::shard) fn helper"))
        self.assertEqual(before, after)
        method = "impl S {\n    fn go(&self) {\n        1;\n    }\n}\n"
        self.assertEqual(checker.method_bodies(method),
                         checker.method_bodies(method.replace("    fn go", "    pub(in crate::shard) fn go")))

    def test_the_same_free_function_in_two_files_is_a_tool_error(self):
        with TemporaryDirectory() as tmp:
            repo = self._two_files(tmp, {"a.rs": self.FREE}, {"a.rs": self.FREE, "b.rs": self.FREE})
            run = subprocess.run([sys.executable, str(SCRIPT), "HEAD", "WT", "a.rs", "b.rs"],
                                 cwd=repo, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("fn::helper", run.stderr, "the collision must be named, not hidden by a later update()")
            self.assertIn("a.rs", run.stderr)
            self.assertIn("b.rs", run.stderr)


if __name__ == "__main__":
    unittest.main()
