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

    REWRAPPED_REGION = [
        "async fn sweep(vlog: &VLog, prefix: &[u8], durability: Durability) -> Result<u64, String> {",
        "    Ok(0)",
        "}",
        "",
        "const N: u32 = 1;",
        "const XS: [u32; 2] = [1, 2];",
    ]
    REWRAPPED_MOVED = [
        "pub(super) async fn sweep(",
        "    vlog: &VLog,",
        "    prefix: &[u8],",
        "    durability: Durability,",
        ") -> Result<u64, String> {",
        "    Ok(0)",
        "}",
        "",
        "const N: u32 = 1;",
        "const XS: [u32; 2] = [1, 2];",
    ]

    def test_a_signature_rewrapped_by_the_widening_is_the_one_allowed_reflow(self):
        # Measured on the blobs move: sweep_prefix's signature crossed 100
        # columns once it gained pub(super), and rustfmt put one parameter
        # per line. The move checker certifies that through its canonical
        # signature; this checker does the same for exactly that signature
        # and keeps every other line under the strict rule.
        diff, widened = checker.compare(self.REWRAPPED_REGION, self.REWRAPPED_MOVED)
        self.assertEqual(diff, [])
        self.assertEqual(len(widened), 1)
        self.assertIn("sweep(", widened[0])

    def test_a_rewrapped_signature_does_not_license_whitespace_elsewhere(self):
        # Reproduced by the reviewer on 072a40a: with rustfmt run over the
        # whole region, `const N:u32=1;` compared equal to its formatted
        # form whenever some signature had been rewrapped.
        region = list(self.REWRAPPED_REGION)
        region[4] = "const N:u32=1;"
        diff, _ = checker.compare(region, self.REWRAPPED_MOVED)
        self.assertTrue(diff, "a formatting change outside the signature is a difference")

    def test_a_rewrapped_signature_does_not_license_a_token_elsewhere(self):
        moved = list(self.REWRAPPED_MOVED)
        moved[9] = "const XS: [u32; 2] = [1, 2,];"
        diff, _ = checker.compare(self.REWRAPPED_REGION, moved)
        self.assertTrue(diff, "a trailing comma in a literal is a token, not a reflow")

    def test_a_rewrapped_signature_with_a_changed_parameter_fails(self):
        moved = list(self.REWRAPPED_MOVED)
        moved[2] = "    prefix: &[u16],"
        diff, _ = checker.compare(self.REWRAPPED_REGION, moved)
        self.assertTrue(diff)

    # Reproduced by the reviewer on 069fed9: the canonical signature
    # collapsed whitespace inside string literals and comments too.

    def test_a_rewrapped_signature_keeps_a_cfg_string_byte_exact(self):
        region = [
            'async fn sweep(#[cfg(feature = "a  b")] vlog: &VLog, durability: Durability) -> Result<u64, String> {',
            "    Ok(0)",
            "}",
        ]
        moved = [
            "pub(super) async fn sweep(",
            '    #[cfg(feature = "a b")] vlog: &VLog,',
            "    durability: Durability,",
            ") -> Result<u64, String> {",
            "    Ok(0)",
            "}",
        ]
        diff, _ = checker.compare(region, moved)
        self.assertTrue(diff, "two spaces became one inside a string literal")
        moved[1] = '    #[cfg(feature = "a  b")] vlog: &VLog,'
        diff, widened = checker.compare(region, moved)
        self.assertEqual(diff, [])
        self.assertEqual(len(widened), 1)

    def test_a_rewrapped_signature_keeps_a_comment_byte_exact(self):
        region = [
            "async fn sweep(vlog: &VLog, /* a  b */ durability: Durability) -> Result<u64, String> {",
            "    Ok(0)",
            "}",
        ]
        moved = [
            "pub(super) async fn sweep(",
            "    vlog: &VLog,",
            "    /* a b */ durability: Durability,",
            ") -> Result<u64, String> {",
            "    Ok(0)",
            "}",
        ]
        diff, _ = checker.compare(region, moved)
        self.assertTrue(diff, "two spaces became one inside a comment")

    def test_a_rewrap_without_a_widening_is_a_difference(self):
        # Only a signature that gained pub(super) may be rewrapped; rustfmt
        # would not have touched an unchanged one.
        moved = list(self.REWRAPPED_MOVED)
        moved[0] = "async fn sweep("
        diff, widened = checker.compare(self.REWRAPPED_REGION, moved)
        self.assertTrue(diff)
        self.assertEqual(widened, [])

    def test_the_prologue_is_skipped(self):
        new = ["//! header", "", "use std::x;", "use super::{", "    A,", "};", ""] + REGION + [""]
        self.assertEqual(checker.body_after_prologue(new), REGION)


if __name__ == "__main__":
    unittest.main()
