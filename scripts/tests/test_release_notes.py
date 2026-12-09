# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_notes", SCRIPTS / "release-notes.py")
notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notes)

CHANGELOG = """# Changelog

Intro.

## [Unreleased]

### Added

- Something not shipped yet.

## [0.8.0] - 2026-11-20

### Fixed

- A shipped fix.

## [0.7.3] - 2026-08-22

- Older.

## [0.7.2] - 2026-08-19
"""


def git(repo, *args, **env):
    full = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "HOME": str(repo), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    full.update(env)
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=full).stdout


def commit(repo, name, email, message="change"):
    (repo / "f").write_text((repo / "f").read_text() + name if (repo / "f").exists() else name)
    git(repo, "add", "f")
    git(repo, "commit", "-qm", message, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email,
        GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email)


class SectionTests(unittest.TestCase):
    def test_the_version_section_is_cut_at_the_next_heading(self):
        body = notes.section(CHANGELOG, "0.8.0")
        self.assertEqual(body, "### Fixed\n\n- A shipped fix.")

    def test_unreleased_is_a_section_like_the_others(self):
        self.assertEqual(notes.section(CHANGELOG, "Unreleased"), "### Added\n\n- Something not shipped yet.")

    def test_a_missing_version_is_refused(self):
        with self.assertRaisesRegex(notes.Refused, r"no section .*0\.9\.0"):
            notes.section(CHANGELOG, "0.9.0")

    def test_an_empty_section_is_refused(self):
        with self.assertRaisesRegex(notes.Refused, "empty"):
            notes.section("## [0.8.0] - 2026-11-20\n\n   \n## [0.7.3]\n", "0.8.0")

    def test_a_version_is_not_matched_as_a_prefix(self):
        with self.assertRaises(notes.Refused):
            notes.section("## [0.8.0-rc1] - 2026-11-01\n\n- rc\n", "0.8.0")


class TagTests(unittest.TestCase):
    def test_the_tag_names_the_version(self):
        self.assertEqual(notes.version_of_tag("v0.8.0"), "0.8.0")

    def test_a_tag_without_v_is_refused(self):
        with self.assertRaises(notes.Refused):
            notes.version_of_tag("0.8.0")


class ContributorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        git(self.repo, "init", "-q")
        commit(self.repo, "Old Timer", "old@example.org")
        git(self.repo, "tag", "v0.7.3")
        commit(self.repo, "Ada", "ada@example.org")
        commit(self.repo, "Ada", "12+ada@users.noreply.github.com")
        commit(self.repo, "skegdb-bot", "bot@users.noreply.github.com")
        commit(self.repo, "dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com")
        commit(self.repo, "Grace", "grace@example.org",
               "fix\n\nCo-authored-by: Linus <linus@example.org>\nCo-authored-by: Ada <ada@example.org>")
        git(self.repo, "tag", "v0.8.0")

    def test_the_previous_tag_is_the_last_reachable_one_before_this(self):
        self.assertEqual(notes.previous_tag(self.repo, "v0.8.0"), "v0.7.3")

    def test_authors_and_co_authors_since_the_previous_tag_once_each_without_bots(self):
        self.assertEqual(notes.contributors(self.repo, "v0.7.3", "v0.8.0"), ["Ada", "Grace", "Linus"])

    def test_an_unknown_tag_is_refused(self):
        with self.assertRaisesRegex(notes.Refused, "v9.9.9"):
            notes.previous_tag(self.repo, "v9.9.9")

    def test_without_a_previous_tag_the_whole_history_counts(self):
        self.assertIn("Old Timer", notes.contributors(self.repo, None, "v0.8.0"))


class RenderTests(unittest.TestCase):
    def render(self, **kw):
        args = dict(body="- A shipped fix.", repo="skegdb/skeg", ref="v0.8.0",
                    contributors=["Ada", "Grace"], changelog_ref="v0.8.0")
        args.update(kw)
        return notes.render(**args)

    def test_the_logo_and_the_links_are_pinned_to_the_released_ref(self):
        text = self.render()
        prefix = "https://raw.githubusercontent.com/skegdb/skeg/v0.8.0/"
        logos = re.findall(r'(?:src|srcset)="([^"]+)"', text)
        self.assertTrue(logos)
        for url in logos:
            self.assertTrue(url.startswith(prefix), url)
        self.assertIn("https://github.com/skegdb/skeg/blob/v0.8.0/CHANGELOG.md", text)
        self.assertNotIn("/main/", text)

    def test_the_logo_is_the_readme_s(self):
        # Both themes' files, as the README shows them, and each in the repository.
        repo = SCRIPTS.parent
        readme = (repo / "README.md").read_text()
        shown = re.findall(r'(?:src|srcset)="(assets/[^"]+)"', readme)
        self.assertTrue(shown)
        text = self.render()
        released = [u.split("/v0.8.0/", 1)[1] for u in re.findall(r'(?:src|srcset)="([^"]+)"', text)]
        self.assertEqual(released, shown)
        for path in released:
            self.assertTrue((repo / path).is_file(), path)

    def test_the_body_comes_before_the_thanks(self):
        text = self.render()
        self.assertLess(text.index("- A shipped fix."), text.index("Ada, Grace"))

    def test_no_contributors_leaves_no_thanks_section(self):
        self.assertNotIn("Thanks", self.render(contributors=[]))

    def test_a_body_over_the_release_limit_is_refused(self):
        with self.assertRaisesRegex(notes.Refused, "releases/0.8.0.md"):
            notes.check_size(self.render(body="x" * notes.MAX_BODY), "0.8.0")


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "CHANGELOG.md").write_text(CHANGELOG)

    def test_without_an_editorial_note_the_changelog_section_is_the_body(self):
        self.assertEqual(notes.body_for(self.root, "0.8.0"), "### Fixed\n\n- A shipped fix.")

    def test_an_editorial_note_replaces_the_changelog_section(self):
        (self.root / "releases").mkdir()
        (self.root / "releases" / "0.8.0.md").write_text("In short: it ships.\n")
        self.assertEqual(notes.body_for(self.root, "0.8.0"), "In short: it ships.")

    def test_an_empty_editorial_note_is_refused(self):
        (self.root / "releases").mkdir()
        (self.root / "releases" / "0.8.0.md").write_text("\n \n")
        with self.assertRaisesRegex(notes.Refused, "empty"):
            notes.body_for(self.root, "0.8.0")

    def test_the_changelog_still_needs_the_version_section(self):
        (self.root / "releases").mkdir()
        (self.root / "releases" / "0.9.0.md").write_text("Note.\n")
        with self.assertRaises(notes.Refused):
            notes.body_for(self.root, "0.9.0")


if __name__ == "__main__":
    unittest.main()
