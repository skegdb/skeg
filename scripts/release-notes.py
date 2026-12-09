#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Write the GitHub Release body for one version, from the released commit.

    release-notes.py --tag v0.8.0 [--repo OWNER/NAME] [--out FILE]
    release-notes.py --validation SHA [--repo OWNER/NAME] [--out FILE]

The body is the Skeg logo, the release text, the people who contributed
since the previous release, and a link to the full changelog, every link
pinned to the tag. The release text is `releases/<version>.md` when that
editorial note exists, otherwise the `## [<version>]` section of
CHANGELOG.md. Refused, with nothing written, when the tag is not
`v<version>`, the section is missing or empty, or the body is over GitHub's
limit for a release.

`--validation` renders the body of a promotion test's draft: the same logo
and thanks over the history, with a fixed text instead of release notes, so
it never reads as a version of the product.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

MAX_BODY = 125000  # GitHub's limit for a release body, in characters
# The README's logo: the colour one on a dark theme, the black one elsewhere.
LOGO_DARK = "assets/skeg-logo-color.svg"
LOGO_LIGHT = "assets/skeg-logo-black.svg"


class Refused(Exception):
    pass


def version_of_tag(tag):
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?", tag):
        raise Refused(f"tag {tag!r} is not v<version>")
    return tag[1:]


def section(changelog, version):
    """The text under `## [version]`, up to the next `## ` heading."""
    head = re.compile(r"^## \[" + re.escape(version) + r"\](?:\s.*)?$", re.M)
    m = head.search(changelog)
    if not m:
        raise Refused(f"no section ## [{version}] in CHANGELOG.md")
    nxt = re.search(r"^## ", changelog[m.end():], re.M)
    body = changelog[m.end():m.end() + nxt.start() if nxt else None].strip()
    if not body:
        raise Refused(f"the CHANGELOG.md section for {version} is empty")
    return body


def body_for(root, version):
    # The changelog must carry the version even when an editorial note is used.
    from_changelog = section((Path(root) / "CHANGELOG.md").read_text(), version)
    note = Path(root) / "releases" / f"{version}.md"
    if not note.exists():
        return from_changelog
    text = note.read_text().strip()
    if not text:
        raise Refused(f"releases/{version}.md is empty")
    return text


def _git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode:
        raise Refused(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def previous_tag(repo, tag):
    """The newest v* tag reachable from `tag`, other than `tag` itself."""
    for t in _git(repo, "tag", "--merged", tag, "--sort=-creatordate").split():
        if t != tag and re.match(r"v\d", t) and _git(repo, "rev-parse", f"{t}^{{commit}}") != _git(repo, "rev-parse", f"{tag}^{{commit}}"):
            return t
    return None


def _is_bot(name, email):
    return name.endswith("[bot]") or name == "skegdb-bot" or email.startswith("bot@")


def contributors(repo, since, until):
    """Authors and Co-authored-by names in since..until, once each, sorted."""
    rng = f"{since}..{until}" if since else until
    out = _git(repo, "log", "--format=%aN%x1f%aE%x1f%(trailers:key=Co-authored-by,valueonly,separator=%x1e)%x1d", rng)
    people = {}
    for rec in out.split("\x1d"):
        if not rec.strip():
            continue
        name, email, co = rec.strip("\n").split("\x1f")
        pairs = [(name, email)]
        for c in filter(None, co.split("\x1e")):
            m = re.match(r"\s*(.*?)\s*<([^>]*)>", c)
            if m:
                pairs.append((m.group(1), m.group(2)))
        for n, e in pairs:
            if n and not _is_bot(n, e):
                people.setdefault(n.casefold(), n)
    return sorted(people.values(), key=str.casefold)


def render(body, repo, ref, contributors, changelog_ref):
    parts = [
        f'<p align="center"><picture>'
        f'<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/{repo}/{ref}/{LOGO_DARK}">'
        f'<img src="https://raw.githubusercontent.com/{repo}/{ref}/{LOGO_LIGHT}" alt="Skeg" width="320">'
        f'</picture></p>',
        body,
    ]
    if contributors:
        parts.append("## Thanks\n\nThis release was made by " + ", ".join(contributors) + ".")
    parts.append(f"Full changelog: https://github.com/{repo}/blob/{changelog_ref}/CHANGELOG.md")
    return "\n\n".join(parts) + "\n"


def check_size(text, version):
    if len(text) > MAX_BODY:
        raise Refused(f"release body of {len(text)} characters is over GitHub's {MAX_BODY}: "
                      f"write the editorial note releases/{version}.md")
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tag")
    which.add_argument("--validation", metavar="SHA")
    p.add_argument("--repo", default="skegdb/skeg")
    p.add_argument("--root", default=Path(__file__).resolve().parents[1], type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    try:
        if a.tag:
            version = version_of_tag(a.tag)
            body = body_for(a.root, version)
            people = contributors(a.root, previous_tag(a.root, a.tag), a.tag)
            text = check_size(render(body, a.repo, a.tag, people, a.tag), version)
        else:
            body = f"Validation draft for `{a.validation}`, deleted by the same run. Not a release."
            people = contributors(a.root, None, a.validation)
            text = check_size(render(body, a.repo, a.validation, people, a.validation), "validation")
    except Refused as e:
        print(f"release-notes: refused: {e}", file=sys.stderr)
        return 1
    if a.out:
        a.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
