"""A region moved verbatim passes; one line changed fails; widening to
pub(super) is the one allowed difference and is listed."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "check-region-move.py"
spec = importlib.util.spec_from_file_location("check_region_move", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

REGION = ["struct S {", "    a: u32,", "}", "", "fn f() -> u32 {", "    1", "}"]


class RegionMoveTests(unittest.TestCase):
    def test_verbatim_passes(self):
        diff, widened = checker.compare(REGION, list(REGION))
        self.assertEqual((diff, widened), ([], []))

    def test_a_changed_line_fails(self):
        moved = list(REGION)
        moved[5] = "    2"
        diff, _ = checker.compare(REGION, moved)
        self.assertTrue(diff)

    def test_widening_is_allowed_and_listed(self):
        moved = list(REGION)
        moved[0] = "pub(super) struct S {"
        moved[1] = "    pub(super) a: u32,"
        diff, widened = checker.compare(REGION, moved)
        self.assertEqual(diff, [])
        self.assertEqual(widened, ["pub(super) struct S {", "pub(super) a: u32,"])

    # Reproduced by the reviewer on 5c05739: the first version dropped the
    # token anywhere in the line, on both sides, so these three passed.

    def test_removing_an_existing_visibility_fails(self):
        region = ["pub(super) fn f() -> u32 {", "    1", "}"]
        moved = ["fn f() -> u32 {", "    1", "}"]
        diff, _ = checker.compare(region, moved)
        self.assertTrue(diff, "a narrowing is a change, not a normalisation")

    def test_the_token_added_inside_a_string_fails(self):
        region = ['fn f() -> &str {', '    "x"', "}"]
        moved = ['fn f() -> &str {', '    "pub(super) x"', "}"]
        diff, _ = checker.compare(region, moved)
        self.assertTrue(diff, "a string literal changed; dropping the token hid it")

    def test_the_token_added_inside_a_comment_fails(self):
        region = ["fn f() {", "    // note", "}"]
        moved = ["fn f() {", "    // pub(super) note", "}"]
        diff, _ = checker.compare(region, moved)
        self.assertTrue(diff, "a comment changed; dropping the token hid it")

    def test_the_token_anywhere_but_after_the_indent_fails(self):
        moved = list(REGION)
        moved[1] = "    a: pub(super) u32,"
        diff, _ = checker.compare(REGION, moved)
        self.assertTrue(diff)

    def test_a_signature_rewrapped_by_the_widening_is_identical_after_rustfmt(self):
        # Measured on the blobs move: sweep_prefix's signature crossed 100
        # columns once it gained pub(super), and rustfmt put one parameter
        # per line. The move checker certifies that; this checker must not
        # call it a difference. Both sides go through rustfmt at unlimited
        # width, which joins the rewrapped signature back, then the strict
        # rule applies.
        region = [
            "async fn sweep(vlog: &VLog, prefix: &[u8], durability: Durability) -> Result<u64, String> {",
            "    Ok(0)",
            "}",
        ]
        moved = [
            "pub(super) async fn sweep(",
            "    vlog: &VLog,",
            "    prefix: &[u8],",
            "    durability: Durability,",
            ") -> Result<u64, String> {",
            "    Ok(0)",
            "}",
        ]
        diff, widened, reflowed = checker.compare_modulo_rustfmt(region, moved)
        self.assertEqual(diff, [])
        self.assertEqual(len(widened), 1)
        self.assertTrue(reflowed)

    def test_rustfmt_does_not_hide_a_token_in_a_string(self):
        region = ['fn f() -> &str {', '    "x"', "}"]
        moved = ['fn f() -> &str {', '    "pub(super) x"', "}"]
        diff, _, _ = checker.compare_modulo_rustfmt(region, moved)
        self.assertTrue(diff)

    def test_the_prologue_is_skipped(self):
        new = ["//! header", "", "use std::x;", "use super::{", "    A,", "};", ""] + REGION + [""]
        self.assertEqual(checker.body_after_prologue(new), REGION)


if __name__ == "__main__":
    unittest.main()
