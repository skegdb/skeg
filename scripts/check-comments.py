#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Comments document the code, not the process that produced it.

Run by hand, before a commit that touched comments. Deliberately NOT a CI
gate: it is a writing aid, and a repository that fails it is not a broken
build.

Refuses a comment that names a commit, an audit, a review round or a
reviewer, and one the mechanical removal of those left broken. Reads only
comment lines, so a function called `succeeded()` or a hex constant in
code is not a finding.

Exit 0 when clean, 1 with the offending lines otherwise.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMENT = re.compile(r"^\s*(?://!|///|//)\s?(.*)$")
# A commit hash: seven or more hex digits with at least one letter and one
# digit, so `00000000` and `deadbeef` in a code sample do not trip it.
SHA = re.compile(r"\b(?=[a-f0-9]*[a-f])(?=[a-f0-9]*[0-9])[a-f0-9]{7,40}\b")
PROCESS = re.compile(
    r"\b(found|reported|reproduced|measured|seen|caught)\s+by\s+(the\s+)?"
    r"(code\s+|security\s+)?(review|reviewer|self-audit|audit)"
    r"|\baudit(?:/|\s+)\d+\b"
    r"|\bauditor\b"
    r"|\bround \d+\b"
    r"|\bthe reviewer\b"
    r"|\bcertified against\b"
    r"|\bpre-split revision\b"
    r"|\bthis branch\b"
    r"|\bthe commit that (?:cut|moved|split)\b",
    re.IGNORECASE,
)
# What a botched deletion leaves behind.
BROKEN = re.compile(r"^[,;:)]|\s\($|\(found by$")


def findings():
    files = subprocess.run(
        ["git", "ls-files", "*.rs"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    for name in files:
        path = ROOT / name
        for n, line in enumerate(path.read_text().splitlines(), 1):
            m = COMMENT.match(line)
            if not m:
                continue
            body = m.group(1).strip()
            if not body or body.startswith("..."):
                continue
            for what, pattern in (("a commit hash", SHA), ("the process", PROCESS)):
                if pattern.search(body):
                    yield f"{name}:{n}: names {what}: {body[:80]}"
            if body in (".", ").", ")", ",") or BROKEN.search(body):
                yield f"{name}:{n}: left broken by an edit: {body[:80]}"


def main():
    found = list(findings())
    for line in found:
        print(line)
    if found:
        print(f"\n{len(found)} comment(s) document the process, not the code.")
        return 1
    print("comments: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
