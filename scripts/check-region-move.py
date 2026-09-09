#!/usr/bin/env python3
"""Prove that a contiguous region of one file became the body of another
file, line for line.

    check-region-move.py <rev> <source-file> <start> <end> <new-file>

Reads lines start..end (1-based, inclusive) of <source-file> at <rev> and
the body of <new-file> in the worktree: everything after its leading `//!`
header and the `use` prologue that follows it. A line must be identical to
its counterpart, or be it with `pub(super) ` inserted right after the
indentation and nothing else; those lines are listed. The token anywhere
else, or a visibility removed, is a difference. When the strict comparison
differs, both sides are re-emitted by rustfmt at unlimited width and
compared strictly again: a signature rustfmt wrapped only because the
widening pushed it past 100 columns is joined back, and nothing else is
normalised. The move checker certifies function
and method bodies; this covers the structs, enums, constants and impl
blocks that travel with them, which it does not see.

Exit 0 identical, 1 different, 2 tool error.
"""
import difflib
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

MOVE = Path(__file__).resolve().parent / "check-move-bodies.py"
spec = importlib.util.spec_from_file_location("check_move_bodies", MOVE)
move = importlib.util.module_from_spec(spec)
spec.loader.exec_module(move)


def body_after_prologue(lines):
    i = 0
    while i < len(lines) and lines[i].startswith("//!"):
        i += 1
    while i < len(lines) and (lines[i] == "" or lines[i].startswith(("use ", "    ", "};"))):
        i += 1
    body = lines[i:]
    while body and not body[-1]:
        body.pop()
    return body


def widened(before, after):
    """True when `after` is `before` with `pub(super) ` inserted right after
    the indentation, and nothing else: the one difference a move may add.
    Inserted anywhere else, inside a string or a comment, or removed, is a
    change. One direction only: a visibility taken away is a change too."""
    indent = len(before) - len(before.lstrip(" "))
    return after == before[:indent] + "pub(super) " + before[indent:]


def compare(region, body):
    """(differing lines, lines that gained pub(super)). A line matches its
    counterpart when identical or widened as above; anything else, and any
    difference in length, is reported as a unified diff of the raw text."""
    if len(region) != len(body):
        diff = [l for l in difflib.unified_diff(region, body, lineterm="", n=0)
                if not l.startswith(("---", "+++", "@@"))]
        return diff, []
    diff, gained = [], []
    for number, (before, after) in enumerate(zip(region, body), 1):
        if before == after:
            continue
        if widened(before, after):
            gained.append(after.strip())
        else:
            diff.append(f"line {number}: -{before}")
            diff.append(f"line {number}: +{after}")
    return diff, gained


def rustfmt_unwrapped(lines):
    """`lines` re-emitted by rustfmt at unlimited width: a signature that
    rustfmt wrapped only because a widening pushed it past 100 columns is
    joined back, so the strict rule can see the one token it gained. The
    same formatter runs on both sides; strings and comments are not its
    business, so a token hidden in one stays a difference."""
    manifest = Path("Cargo.toml")
    edition = re.search(r'^edition\s*=\s*"(\d+)"', manifest.read_text(), re.M) if manifest.exists() else None
    try:
        run = subprocess.run(
            ["rustfmt", "--edition", edition.group(1) if edition else "2024",
             "--config", "max_width=100000", "--emit", "stdout"],
            input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=30,
        )
    except FileNotFoundError:
        raise RuntimeError("rustfmt is not on PATH")
    if run.returncode != 0:
        raise RuntimeError(f"rustfmt refused the text: {run.stderr.strip()[:200]}")
    out = run.stdout.split("\n")
    while out and not out[-1]:
        out.pop()
    return out


def compare_modulo_rustfmt(region, body):
    """(differences, widened lines, whether rustfmt was needed). Strict
    first; only when that differs are both sides reformatted at unlimited
    width and compared strictly again."""
    diff, gained = compare(region, body)
    if not diff:
        return diff, gained, False
    diff, gained = compare(rustfmt_unwrapped(region), rustfmt_unwrapped(body))
    return diff, gained, True


def main(argv):
    if len(argv) != 6:
        print(__doc__, file=sys.stderr)
        return 2
    rev, source, start, end, new = argv[1], argv[2], int(argv[3]), int(argv[4]), argv[5]
    try:
        text = move.read(rev, source)
    except move.RevisionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if text is None:
        print(f"error: {source} is absent from {rev}", file=sys.stderr)
        return 2
    lines = text.split("\n")
    if not 1 <= start <= end <= len(lines):
        print(f"error: {start}..{end} is outside {source} ({len(lines)} lines)", file=sys.stderr)
        return 2
    region = lines[start - 1 : end]
    body = body_after_prologue(Path(new).read_text().split("\n"))
    try:
        diff, widened, reflowed = compare_modulo_rustfmt(region, body)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"region: {len(region)} lines at {rev}:{source}:{start}-{end}   body: {len(body)} lines in {new}")
    print("compared: " + ("after rustfmt at unlimited width (a widened signature was rewrapped)" if reflowed else "byte for byte"))
    print(f"differences beyond a pub(super) widening: {len(diff)}")
    for line in diff[:20]:
        print("  " + line)
    print(f"lines that gained pub(super): {len(widened)}")
    for line in widened:
        print("  " + line[:100])
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
