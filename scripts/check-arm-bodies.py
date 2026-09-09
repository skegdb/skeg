#!/usr/bin/env python3
"""Prove that the arms of one match became handler functions with the same
bodies.

    check-arm-bodies.py <base-rev> <file> <fn> <handler-dir> [--allow-missing]

Reads `fn <fn>` in <file> at <base-rev> (a git revision, never the
worktree: after the first cut the worktree holds delegations, not bodies)
and takes the arms of its first `match` directly in the function body, at
brace depth one, one per variant; a match nested in a block above the
dispatcher is not the dispatcher. Reads
every `on_*` function under <handler-dir> in the worktree. Compares the
two by variant name.

What is compared, and only this:

  - an arm's body: for `Variant(..) => {` the lines between that brace and
    its match; for `Variant(..) => <expr>,` the text after `=>` up to the
    arm's closing comma. The body is dedented by the common leading
    whitespace of its lines (an expression's first fragment is stripped)
  - a handler's body: the function body, minus a first statement that
    starts with `let WorkerCx {` up to and including the `;` that closes
    it, however many lines rustfmt gave it, and one blank line after it.
    Dedented the same way
  - byte-exact after that, or failing that, equal after both sides have
    been through rustfmt as the body of a function at the same depth: an
    arm at twelve columns wraps lines that fit at four, and rustfmt drops
    the braces of a match arm whose body became one expression. rustfmt
    is the project's formatter with the project's edition; nothing else
    rewrites a body, and the report says how many matches were byte-exact
    and how many needed rustfmt. rustfmt missing is a tool error

Exit 0 when every arm has a handler with the same body and every handler
has an arm; 1 when a body changed, a handler is missing or has no arm;
2 when the tool cannot answer (revision unresolvable, function or match
not found, two handlers for one variant). `--allow-missing` reports
missing handlers as a count instead of a failure, for the cuts in
between; a changed body or a handler without an arm fails regardless.

Variant to handler: CamelCase to snake_case with `on_` in front, so
`VindexCreate` is `on_vindex_create` and `LiveIds` is `on_live_ids`.
"""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

MOVE = Path(__file__).resolve().parent / "check-move-bodies.py"
spec = importlib.util.spec_from_file_location("check_move_bodies", MOVE)
move = importlib.util.module_from_spec(spec)
spec.loader.exec_module(move)
read, brace_delta, code_only, RevisionError = move.read, move.brace_delta, move.code_only, move.RevisionError

FN = re.compile(r"^(?:pub(?:\([a-z:\s()]+\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")
ARM = re.compile(r"^(\s*)[A-Za-z_][\w:]*::([A-Z]\w*)")
HANDLER = re.compile(r"^(?:pub(?:\([a-z:\s()]+\))?\s+)?(?:async\s+)?fn\s+(on_[a-z0-9_]+)\s*\(")


class ToolError(Exception):
    pass


def handler_name(variant):
    return "on_" + re.sub(r"(?<!^)(?=[A-Z])", "_", variant).lower()


def variant_name(handler):
    return "".join(part.capitalize() for part in handler.removeprefix("on_").split("_"))


def dedent(lines):
    """Strip the common leading whitespace; blank lines stay blank."""
    indents = [len(l) - len(l.lstrip()) for l in lines if l.strip()]
    cut = min(indents) if indents else 0
    return [l[cut:] if l.strip() else "" for l in lines]


def block_end(lines, start):
    """Index of the line where the braces opened from `start` close."""
    depth = 0
    opened = False
    for i in range(start, len(lines)):
        delta, opens = brace_delta(lines[i])
        depth += delta
        if opens:
            opened = True
        if opened and depth <= 0:
            return i
    raise ToolError(f"unbalanced braces from line {start + 1}")


def find_fn(lines, name):
    for i, line in enumerate(lines):
        m = FN.match(line)
        if m and m.group(1) == name:
            return i, block_end(lines, i)
    raise ToolError(f"fn {name} not found")


def dispatcher_line(lines, start, end):
    """The first `match` statement directly in the function body: brace
    depth one relative to the function, so a match nested in an `if` above
    the dispatcher is not taken for it."""
    depth = 0
    opened = False
    for i in range(start, end):
        delta, opens = brace_delta(lines[i])
        if opens:
            opened = True
        # depth before this line's own braces is the nesting of its start
        if opened and depth == 1 and re.match(r"^\s*match\b.*\{\s*$", code_only(lines[i])):
            return i
        depth += delta
    raise ToolError("no match directly in the function body")


def arm_bodies(source, fn_name):
    """Map variant -> dedented body text of its arm in fn_name's first match."""
    lines = source.split("\n")
    start, end = find_fn(lines, fn_name)
    match_line = dispatcher_line(lines, start, end)
    match_end = block_end(lines, match_line)
    if match_end > end:
        raise ToolError(f"the match in fn {fn_name} closes outside the function")
    arm_indent = len(lines[match_line]) - len(lines[match_line].lstrip()) + 4
    out = {}
    i = match_line + 1
    while i < match_end:
        m = ARM.match(lines[i])
        if not m or len(m.group(1)) != arm_indent:
            i += 1
            continue
        variant = m.group(2)
        # The pattern may span lines; the arrow is on the line where the
        # pattern's own brackets are balanced.
        arrow = i
        while "=>" not in code_only(lines[arrow]):
            arrow += 1
        head, _, tail = lines[arrow].partition("=>")
        # Braces are counted from the fragment after `=>`, never from the
        # whole arrow line: a multi-line pattern ends in `} => {`, whose
        # delta is zero, and a walk from the line start would close there.
        depth = brace_delta(tail)[0]
        last = arrow
        while depth > 0:
            last += 1
            depth += brace_delta(lines[last])[0]
        if code_only(tail).strip() == "{":
            body = dedent(lines[arrow + 1 : last])
        else:
            # Expression arm: the fragment after `=>` and the lines up to the
            # one that brings the depth back to zero, trailing comma dropped.
            fragment = tail.strip()
            rest = lines[arrow + 1 : last + 1]
            if rest:
                rest[-1] = rest[-1].rstrip()
                if rest[-1].endswith(","):
                    rest[-1] = rest[-1][:-1]
                body = [fragment] + dedent(rest)
            else:
                body = [fragment[:-1] if fragment.endswith(",") else fragment]
        if variant in out:
            raise ToolError(f"two arms for {variant}")
        out[variant] = "\n".join(body).rstrip()
        i = last + 1
    if not out:
        raise ToolError(f"the match in fn {fn_name} has no arms")
    return out


def handler_bodies(directory):
    """Map variant -> (dedented body, file) for every on_* function found."""
    out = {}
    for path in sorted(Path(directory).rglob("*.rs")):
        lines = path.read_text().split("\n")
        for i, line in enumerate(lines):
            m = HANDLER.match(line)
            if not m:
                continue
            # The body opens on the signature's last line, the one whose
            # code ends with `{`; rustfmt puts nothing after it.
            opening = i
            while not code_only(lines[opening]).rstrip().endswith("{"):
                opening += 1
            close = block_end(lines, opening)
            body = lines[opening + 1 : close]
            body = skip_destructure(body)
            variant = variant_name(m.group(1))
            if variant in out:
                raise ToolError(f"two handlers for {variant}: {m.group(1)} in {out[variant][1]} and {path}")
            out[variant] = ("\n".join(dedent(body)).rstrip(), str(path))
    return out


def skip_destructure(body):
    first = next((k for k, l in enumerate(body) if l.strip()), None)
    if first is None or not body[first].strip().startswith("let WorkerCx {"):
        return body
    depth = 0
    for k in range(first, len(body)):
        code = code_only(body[k])
        depth += brace_delta(body[k])[0]
        if depth <= 0 and code.rstrip().endswith(";"):
            rest = body[k + 1 :]
            if rest and not rest[0].strip():
                rest = rest[1:]
            return rest
    raise ToolError("a `let WorkerCx {` statement that never ends")


def rustfmt(body):
    """`body` re-emitted by rustfmt as the body of a function, dedented.
    The edition comes from the workspace manifest so the two sides are
    formatted the way the tree is."""
    manifest = Path("Cargo.toml")
    edition = re.search(r'^edition\s*=\s*"(\d+)"', manifest.read_text(), re.M) if manifest.exists() else None
    source = "async fn f() {\n" + "\n".join(("    " + l) if l else "" for l in body.split("\n")) + "\n}\n"
    try:
        run = subprocess.run(["rustfmt", "--edition", edition.group(1) if edition else "2024", "--emit", "stdout"],
                             input=source, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        raise ToolError("rustfmt is not on PATH; bodies cannot be compared modulo formatting")
    if run.returncode != 0:
        raise ToolError(f"rustfmt refused a body: {run.stderr.strip()[:200]}")
    lines = run.stdout.split("\n")
    inner = lines[1 : max(i for i, l in enumerate(lines) if l == "}")]
    return "\n".join(dedent(inner)).rstrip()


def main(argv):
    allow_missing = "--allow-missing" in argv
    argv = [a for a in argv if a != "--allow-missing"]
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    base_rev, path, fn_name, directory = argv[1:]
    try:
        source = read(base_rev, path)
        if source is None:
            raise ToolError(f"{path} is absent from {base_rev}")
        arms = arm_bodies(source, fn_name)
        handlers = handler_bodies(directory)
    except (RevisionError, ToolError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    exact = sorted(v for v in arms if v in handlers and handlers[v][0] == arms[v])
    reflowed, changed = [], []
    try:
        for v in sorted(arms):
            if v in handlers and v not in exact:
                (reflowed if rustfmt(arms[v]) == rustfmt(handlers[v][0]) else changed).append(v)
    except ToolError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    missing = sorted(v for v in arms if v not in handlers)
    extra = sorted(v for v in handlers if v not in arms)
    print(f"arms at {base_rev}: {len(arms)}   handlers in WT: {len(handlers)}")
    print(f"identical: {len(exact) + len(reflowed)} ({len(exact)} byte-exact, {len(reflowed)} after rustfmt)")
    if reflowed:
        print("after rustfmt: " + ", ".join(reflowed))
    print("changed: " + (", ".join(changed) if changed else "none"))
    if missing and allow_missing:
        print(f"missing handler: {len(missing)} (allowed)")
    else:
        print("missing handler: " + (", ".join(missing) if missing else "none"))
    print("handler without arm: " + (", ".join(extra) if extra else "none"))
    if changed or extra or (missing and not allow_missing):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
