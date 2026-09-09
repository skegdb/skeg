#!/usr/bin/env python3
"""Prove that a contiguous region of one file became the body of another
file, line for line.

    check-region-move.py <rev> <source-file> <start> <end> <new-file>

Reads lines start..end (1-based, inclusive) of <source-file> at <rev> and
the body of <new-file> in the worktree: everything after its leading `//!`
header and the `use` prologue that follows it. The two must be identical
after one normalisation, a leading `pub(super) ` dropped from a line, and
the lines that gained it are listed. The move checker certifies function
and method bodies; this covers the structs, enums, constants and impl
blocks that travel with them, which it does not see.

Exit 0 identical, 1 different, 2 tool error.
"""
import difflib
import importlib.util
from pathlib import Path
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


def compare(region, body):
    """(differences after normalisation, lines that gained pub(super))."""
    norm = lambda l: l.replace("pub(super) ", "", 1)
    diff = [l for l in difflib.unified_diff([norm(l) for l in region], [norm(l) for l in body], lineterm="", n=0)
            if not l.startswith(("---", "+++", "@@"))]
    widened = [b.strip() for a, b in zip(region, body) if a != b] if len(region) == len(body) else []
    return diff, widened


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
    diff, widened = compare(region, body)
    print(f"region: {len(region)} lines at {rev}:{source}:{start}-{end}   body: {len(body)} lines in {new}")
    print(f"differences after dropping pub(super): {len(diff)}")
    for line in diff[:20]:
        print("  " + line)
    print(f"lines that gained pub(super): {len(widened)}")
    for line in widened:
        print("  " + line[:100])
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
