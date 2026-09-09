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

    def test_the_prologue_is_skipped(self):
        new = ["//! header", "", "use std::x;", "use super::{", "    A,", "};", ""] + REGION + [""]
        self.assertEqual(checker.body_after_prologue(new), REGION)


if __name__ == "__main__":
    unittest.main()
