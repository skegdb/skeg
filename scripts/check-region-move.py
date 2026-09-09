#!/usr/bin/env python3
"""Prove that a contiguous region of one file became the body of another
file, line for line.

    check-region-move.py <rev> <source-file> <start> <end> <new-file>

Reads lines start..end (1-based, inclusive) of <source-file> at <rev> and
the body of <new-file> in the worktree: everything after its leading `//!`
header and the `use` prologue that follows it. A line must be identical to
its counterpart, or be it with `pub(super) ` inserted right after the
indentation and nothing else; those lines are listed. The token anywhere
else, or a visibility removed, is a difference. One more shape is
accepted, for the one thing a widening makes rustfmt do: a signature that
gained the token and crossed 100 columns is rewrapped one parameter per
line, and is compared in the move checker's canonical signature form,
parameter list only. Every other line stays strict; nothing is
reformatted. The move checker certifies function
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


def widened(before, after):
    """True when `after` is `before` with `pub(super) ` inserted right after
    the indentation, and nothing else: the one difference a move may add.
    Inserted anywhere else, inside a string or a comment, or removed, is a
    change. One direction only: a visibility taken away is a change too."""
    indent = len(before) - len(before.lstrip(" "))
    return after == before[:indent] + "pub(super) " + before[indent:]


def signature_span(lines, start):
    """The index one past the line that closes the signature opened at
    `start`: the first line whose code ends with `{`. None if there is
    no such line within a signature's worth of text."""
    for k in range(start, min(start + 64, len(lines))):
        if move.code_only(lines[k]).rstrip().endswith("{"):
            return k + 1
    return None


def rewrapped_widening(region_line, body_lines, j):
    """When rustfmt rewrapped a signature that gained pub(super): the body
    lines from `j` up to the one ending with `{` are the widened region
    line, in the move checker's canonical signature form. Returns the
    number of body lines consumed, or 0."""
    indent = len(region_line) - len(region_line.lstrip(" "))
    if "(" not in region_line:
        return 0
    # The body line must open the same signature: indent, the token, and
    # the region's text up to its parameter list, byte for byte.
    head = region_line[:indent] + "pub(super) " + region_line[indent:].split("(")[0] + "("
    if not body_lines[j].startswith(head):
        return 0
    if not move.code_only(region_line).rstrip().endswith("{"):
        return 0
    end = signature_span(body_lines, j)
    if end is None or end == j + 1:
        return 0
    # Canonicalise with the visibility stripped, as the move checker does:
    # the parameter list is what rustfmt rewraps, and `pub(super)` carries
    # a parenthesis of its own that would be taken for it.
    joined = "\n".join(body_lines[j:end])
    prefix = region_line[:indent] + "pub(super) "
    if not joined.startswith(prefix):
        return 0
    if move.canonical_signature(joined[len(prefix) :]) == move.canonical_signature(region_line[indent:]):
        return end - j
    return 0


def compare(region, body):
    """(differing lines, lines that gained pub(super)). Lines are walked in
    step. A line matches its counterpart when identical, or widened as
    above. One more shape is accepted: a signature that gained pub(super)
    and was rewrapped by rustfmt because it crossed 100 columns, compared
    in the canonical form the move checker uses, parameter list only.
    Every other line stays under the strict rule; nothing is reformatted."""
    diff, gained = [], []
    i = j = 0
    while i < len(region) and j < len(body):
        before, after = region[i], body[j]
        if before == after:
            i += 1
            j += 1
            continue
        if widened(before, after):
            gained.append(after.strip())
            i += 1
            j += 1
            continue
        consumed = rewrapped_widening(before, body, j)
        if consumed:
            gained.append(" ".join(l.strip() for l in body[j : j + consumed]))
            i += 1
            j += consumed
            continue
        diff.append(f"region line {i + 1}: -{before}")
        diff.append(f"body line {j + 1}: +{after}")
        i += 1
        j += 1
    for k in range(i, len(region)):
        diff.append(f"region line {k + 1}: -{region[k]}")
    for k in range(j, len(body)):
        diff.append(f"body line {k + 1}: +{body[k]}")
    return diff, gained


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
    print(f"differences beyond a pub(super) widening: {len(diff)}")
    for line in diff[:20]:
        print("  " + line)
    print(f"lines that gained pub(super): {len(widened)}")
    for line in widened:
        print("  " + line[:100])
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
