#!/usr/bin/env python3
"""Prove that a refactor moved method bodies without changing them.

Perimeter, stated so a reviewer can reproduce the number:

  - only methods: `fn` items at four-space indentation inside an `impl` block;
    free functions, nested modules and test modules are outside the perimeter
  - keyed by (impl type, method name), so two methods with the same name on
    different types are two entries, never one
  - the body is the method's lines from the signature to its balanced closing
    brace, with blank lines and `//` comments dropped
  - the visibility on the signature line is stripped before hashing: a move
    is allowed to widen `fn` to `pub(super) fn`, and only that
  - formatting is normalised: whitespace collapses to one space, spaces
    around brackets and commas are removed, and a trailing comma before a
    closing bracket is dropped - so a signature rustfmt re-wraps after a
    widening is the same body, while any change to the tokens is not

Usage:
  check-move-bodies.py BEFORE_REV AFTER_REV FILE...
    AFTER_REV may be `WT` for the working tree.

Exit 0 when every method present before is present after with the same body
and nothing was added; exit 1 on any changed, lost or new method (pass
--allow-new when additions are intended); exit 2 when a revision does not
resolve, when a path is absent from both revisions, when a path holds no
method in the perimeter on either side, or when a file uses block comments -
none of which may read as "nothing to compare".
"""
import hashlib
import re
import subprocess
import sys

IMPL = re.compile(r"^impl(?:<[^>]+>)?\s+(?:[A-Za-z_][\w:]*\s+for\s+)?([A-Za-z_][\w]*)")
METHOD = re.compile(r"^    (?:pub(?:\([a-z()]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)")
VISIBILITY = re.compile(r"^pub(?:\([a-z()]+\))?\s+")


class RevisionError(Exception):
    """The revision itself does not resolve. A file missing from a revision
    that exists is normal for a move - the new file has no 'before' - and reads
    as empty; a revision that does not exist must never read as empty, because
    empty-before makes every method 'new' and the check passes vacuously."""


def read(rev, path):
    """The file's text, or None when it is absent from that revision."""
    if rev == "WT":
        try:
            with open(path, encoding="utf-8") as handle:
                return handle.read()
        except FileNotFoundError:
            return None
    resolved = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
                              capture_output=True, text=True)
    if resolved.returncode != 0:
        raise RevisionError(f"revision {rev!r} does not resolve")
    shown = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True)
    return shown.stdout if shown.returncode == 0 else None


class UnsupportedSource(Exception):
    """Source this checker cannot read safely. Block comments are the one
    known case: a brace inside one would close an impl early and drop every
    later method from the perimeter, so the file is refused rather than
    checked wrongly."""


STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
CHAR = re.compile(r"'(?:[^'\\]|\\.)'")


def strip_block_comments(line):
    """Blank every `/* ... */` on this line, nesting included - Rust nests
    block comments, so `/* a /* b */ c */` is one comment, and a regex that
    stops at the first `*/` would leave ` c */` and any brace in it as code.
    Returns the stripped line and the nesting depth left open at its end; a
    depth above zero means the comment continues on the next line."""
    out = []
    depth = 0
    i = 0
    while i < len(line):
        pair = line[i : i + 2]
        if pair == "/*":
            depth += 1
            i += 2
        elif pair == "*/" and depth > 0:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(line[i])
            i += 1
    return "".join(out), depth


def code_only(line):
    """The line with string and char literals blanked, block comments that
    close on this line removed, and any `//` comment removed, so a brace inside
    any of them does not count as structure. A block comment left open at the
    end of the line is not handled here; `method_bodies` refuses the file."""
    line = STRING.sub('""', line)
    line = CHAR.sub("' '", line)
    line, _ = strip_block_comments(line)
    return line.split("//", 1)[0]


def brace_delta(line):
    stripped = code_only(line)
    return stripped.count("{") - stripped.count("}"), "{" in stripped


def method_bodies(source):
    """Map (impl type, method name) -> digest of the normalised body."""
    for line in source.split("\n"):
        stripped = CHAR.sub("' '", STRING.sub('""', line))
        if strip_block_comments(stripped)[1] > 0:
            raise UnsupportedSource("a block comment spanning lines is not handled; "
                                    "this checker reads // comments and /* */ closed on the same line")
    lines = source.split("\n")
    out = {}
    impl_type = None
    impl_depth = 0
    impl_opened = False
    for index, line in enumerate(lines):
        if impl_type is None:
            header = IMPL.match(line)
            if not header:
                continue
            impl_type, impl_depth, impl_opened = header.group(1), 0, False
        delta, opens = brace_delta(line)
        impl_depth += delta
        if opens:
            impl_opened = True
        if impl_opened and impl_depth <= 0:
            # The impl closed on this line. Anything after it is outside the
            # perimeter until the next `impl` header - this is the reset that
            # keeps free functions from being attributed to the last impl seen.
            impl_type = None
            continue
        method = METHOD.match(line)
        if not method:
            continue
        depth = 0
        opened = False
        end = index
        for end in range(index, len(lines)):
            delta, opens = brace_delta(lines[end])
            depth += delta
            if opens:
                opened = True
            if opened and depth <= 0:
                break
        body = [text.strip() for text in lines[index : end + 1]]
        body = [text for text in body if text and not text.startswith("//")]
        body[0] = VISIBILITY.sub("", body[0], count=1)
        # Formatting is normalised before hashing, so a signature rustfmt
        # re-wraps - which widening to pub(super) does once the line crosses
        # 100 columns - is not reported as a changed body. Whitespace collapses
        # to one space, spaces around brackets and commas go, and the trailing
        # comma rustfmt adds to a broken argument list goes with them. Tokens
        # stay separated, so `a b` and `ab` still differ.
        normalised = re.sub(r"\s+", " ", " ".join(body))
        normalised = re.sub(r"\s*([(),<>\[\]])\s*", r"\1", normalised)
        normalised = normalised.replace(",)", ")").replace(",>", ">").replace(",]", "]")
        out[(impl_type, method.group(1))] = hashlib.sha256(normalised.encode()).hexdigest()
    return out


def compare(before, after):
    changed = sorted(key for key in before if key in after and before[key] != after[key])
    lost = sorted(key for key in before if key not in after)
    new = sorted(key for key in after if key not in before)
    return changed, lost, new


def main(argv):
    allow_new = "--allow-new" in argv
    argv = [arg for arg in argv if arg != "--allow-new"]
    if len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    before_rev, after_rev, files = argv[1], argv[2], argv[3:]
    before, after = {}, {}
    try:
        for path in files:
            texts = (read(before_rev, path), read(after_rev, path))
            if texts == (None, None):
                raise RevisionError(f"{path} exists in neither {before_rev} nor {after_rev}: "
                                    "a path absent on both sides certifies nothing")
            found_before = method_bodies(texts[0] or "")
            found_after = method_bodies(texts[1] or "")
            if not found_before and not found_after:
                raise RevisionError(f"{path} has no methods in the perimeter on either side: "
                                    "there is nothing this checker can certify about it")
            before.update(found_before)
            after.update(found_after)
    except (RevisionError, UnsupportedSource) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    changed, lost, new = compare(before, after)
    identical = len(before) - len(changed) - len(lost)
    print(f"methods before: {len(before)}  identical after: {identical}")
    for label, keys in (("changed", changed), ("lost", lost), ("new", new)):
        print(f"{label}: " + (", ".join(f"{impl}::{name}" for impl, name in keys) if keys else "none"))
    if changed or lost:
        return 1
    if new and not allow_new:
        print("error: a pure move adds no methods; pass --allow-new if that is intended", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
