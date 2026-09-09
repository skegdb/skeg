#!/usr/bin/env python3
"""Prove that a refactor moved method bodies without changing them.

Perimeter, stated so a reviewer can reproduce the number:

  - methods: `fn` items at four-space indentation inside an `impl` block,
    keyed by (impl type, method name), so two methods with the same name on
    different types are two entries, never one
  - free functions: `fn` items at column zero, keyed by ("fn", name); a
    function nested in a module (test modules included) is outside the
    perimeter, and a helper nested in a body is part of that body
  - a key seen in two of the files given is an error, never a merge: the
    last file would otherwise win silently
  - the body is the method's lines from the signature to its balanced closing
    brace, with blank lines and `//` comments dropped
  - the visibility on the signature line is stripped before hashing: a move
    is allowed to widen `fn` to `pub(super) fn` or `pub(in crate::shard) fn`,
    and only that
  - only the signature is normalised, and only its code: whitespace between
    tokens collapses in the parameter list and in the return type, and one
    trailing comma at depth zero of the parameter list is dropped, which is
    what rustfmt does when a widening pushes the line past 100 columns and
    it re-wraps the arguments. Literals and comments inside the signature,
    the body, and every literal in it are compared byte-exact after the
    per-line trim: "a, b" is not "a,b" and (1,) is not (1)

Usage:
  check-move-bodies.py BEFORE_REV AFTER_REV FILE...
    AFTER_REV may be `WT` for the working tree.

Exit 0 when every method present before is present after with the same body
and the same doc block above it, and nothing was added; exit 1 on any
changed, lost or new method, or on a doc block that changed - moved onto
another method, edited, or dropped; a deliberate doc edit in a move commit
shows here and is for the reviewer to read (pass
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
METHOD = re.compile(r"^    (?:pub(?:\([a-z:\s()]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)")
VISIBILITY = re.compile(r"^pub(?:\([a-z:\s()]+\))?\s+")
FREE_FN = re.compile(r"^(?:pub(?:\([a-z:\s()]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)")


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


def canonical_signature(text):
    """Normalise ONLY the parameter list of the signature - the part rustfmt
    re-wraps when a widening pushes the line past 100 columns - and leave
    everything else byte-exact. Inside the outermost parentheses of the
    signature, whitespace collapses and one trailing comma at depth zero is
    dropped, because rustfmt adds exactly that when it breaks the list. The
    return type, the body, and any literal in it are untouched: "a, b" is not
    "a,b", and (1,) is not (1)."""
    head_end = text.find("{")
    open_at = text.find("(")
    if head_end < 0 or open_at < 0 or open_at > head_end:
        return text
    depth = 0
    close_at = -1
    for i in range(open_at, head_end):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                close_at = i
                break
    if close_at < 0:
        return text
    params = collapse_code_whitespace(text[open_at + 1 : close_at]).strip()
    if params.endswith(","):
        params = params[:-1].rstrip()
    rest = collapse_code_whitespace(text[close_at + 1 : head_end]).strip()
    return f"{text[:open_at]}({params}) {rest}".rstrip() + text[head_end:]


def collapse_code_whitespace(text):
    """Runs of whitespace become one space in code; inside a string, a raw
    string, a char literal, a line comment or a block comment they are
    kept byte for byte. rustfmt rewraps code, not literals: two spaces in
    a `cfg` value or in a comment are a change, not a reflow."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            while i < n and text[i].isspace():
                i += 1
            out.append(" ")
            continue
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            out.append(text[i:end])
            i = end
            continue
        if text.startswith("/*", i):
            depth = 0
            j = i
            while j < n:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            out.append(text[i:j])
            i = j
            continue
        raw = re.match(r"b?r(#*)\"", text[i:])
        if raw:
            close = '"' + raw.group(1)
            end = text.find(close, i + len(raw.group(0)))
            end = n if end < 0 else end + len(close)
            out.append(text[i:end])
            i = end
            continue
        if c == '"' or (c == "b" and text.startswith('b"', i)):
            j = i + (2 if c == "b" else 1)
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
            continue
        if c == "'" and i + 2 < n and (text[i + 2] == "'" or (text[i + 1] == "\\" and "'" in text[i + 2 : i + 6])):
            # a char literal, escaped or not; a lifetime has no closing quote
            j = text.find("'", i + 2 if text[i + 1] != "\\" else i + 3)
            out.append(text[i : j + 1])
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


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
    skip_until = -1
    for index, line in enumerate(lines):
        if index <= skip_until:
            continue
        if impl_type is None:
            free = FREE_FN.match(line)
            if free:
                end = item_end(lines, index)
                out[("fn", free.group(1))] = body_digest(lines, index, end)
                skip_until = end
                continue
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
        end = item_end(lines, index)
        out[(impl_type, method.group(1))] = body_digest(lines, index, end)
    return out


def item_end(lines, index):
    """Index of the line closing the item that starts at `index`."""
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
    return end


def body_digest(lines, index, end):
    body = [text.strip() for text in lines[index : end + 1]]
    body = [text for text in body if text and not text.startswith("//")]
    body[0] = VISIBILITY.sub("", body[0], count=1)
    normalised = canonical_signature("\n".join(body))
    return hashlib.sha256(normalised.encode()).hexdigest()


def method_docs(source):
    """Map (impl type, method name) -> the `///` block directly above it.

    A move must carry each method's own doc with it. The extractor takes a
    method's span up to the next item, and the vindex cut showed what that
    can do at the seam: a contract landing above the wrong function, Errors
    section included, on a function that returns (). The body check cannot
    see that; this can."""
    lines = source.split("\n")
    out = {}
    impl_type = None
    impl_depth = 0
    impl_opened = False
    skip_until = -1
    for index, line in enumerate(lines):
        if index <= skip_until:
            continue
        if impl_type is None:
            free = FREE_FN.match(line)
            if free:
                out[("fn", free.group(1))] = doc_block(lines, index)
                skip_until = item_end(lines, index)
                continue
            header = IMPL.match(line)
            if not header:
                continue
            impl_type, impl_depth, impl_opened = header.group(1), 0, False
        delta, opens = brace_delta(line)
        impl_depth += delta
        if opens:
            impl_opened = True
        if impl_opened and impl_depth <= 0:
            impl_type = None
            continue
        method = METHOD.match(line)
        if not method:
            continue
        out[(impl_type, method.group(1))] = doc_block(lines, index)
    return out


def doc_block(lines, index):
    start = index
    while start > 0 and lines[start - 1].strip().startswith(("///", "#[")):
        start -= 1
    return tuple(text.strip() for text in lines[start:index] if text.strip().startswith("///"))


def compare_docs(before, after):
    """Methods present on both sides whose doc block differs."""
    return sorted(key for key in before if key in after and before[key] != after[key])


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
    docs_before, docs_after = {}, {}
    origin = {"before": {}, "after": {}}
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
            for side, found, into in (("before", found_before, before), ("after", found_after, after)):
                collisions = sorted(set(found) & set(into))
                if collisions:
                    names = ", ".join(f"{impl}::{name} (in {origin[side][key]} and {path})"
                                      for key in collisions for impl, name in [key])
                    raise RevisionError(f"{names} on the {side} side: two definitions certify nothing")
                into.update(found)
                origin[side].update(dict.fromkeys(found, path))
            docs_before.update(method_docs(texts[0] or ""))
            docs_after.update(method_docs(texts[1] or ""))
    except (RevisionError, UnsupportedSource) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    changed, lost, new = compare(before, after)
    identical = len(before) - len(changed) - len(lost)
    print(f"methods before: {len(before)}  identical after: {identical}")
    for label, keys in (("changed", changed), ("lost", lost), ("new", new)):
        print(f"{label}: " + (", ".join(f"{impl}::{name}" for impl, name in keys) if keys else "none"))
    docs_moved = compare_docs(docs_before, docs_after)
    print("doc changed: " + (", ".join(f"{impl}::{name}" for impl, name in docs_moved) if docs_moved else "none"))
    if changed or lost or docs_moved:
        return 1
    if new and not allow_new:
        print("error: a pure move adds no methods; pass --allow-new if that is intended", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
