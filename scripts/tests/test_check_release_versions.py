# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_release_versions", SCRIPTS / "check-release-versions.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def changelog(released_rows, older_rows):
    def table(rows):
        return "| crate | from | to | why |\n|---|---|---|---|\n" + "".join(
            f"| {c} | {a} | {b} | why |\n" for c, a, b in rows)
    return (f"# Changelog\n\n## [Unreleased]\n\n## [0.9.1] - 2027-01-01\n\n### Crates\n\n{table(released_rows)}\n"
            f"## [0.9.0] - Name\n\n### Crates\n\n{table(older_rows)}")


class ChangelogTable(unittest.TestCase):
    versions = {"skeg-server": "0.9.1", "skeg-core": "0.4.1"}

    def test_the_released_version_s_table_agrees_with_the_manifests(self):
        text = changelog([("skeg-server", "0.9.0", "0.9.1"), ("skeg-core", "0.4.0", "0.4.1")],
                         [("skeg-server", "0.8.0", "**0.9.0**"), ("skeg-core", "0.3.0", "0.4.0")])
        self.assertEqual(check.changelog_table_mismatches(self.versions, text), [])

    def test_a_row_of_the_released_version_that_disagrees_is_named(self):
        text = changelog([("skeg-server", "0.9.0", "0.9.1"), ("skeg-core", "0.4.0", "0.4.0")], [])
        bad = check.changelog_table_mismatches(self.versions, text)
        self.assertEqual(len(bad), 1)
        self.assertIn("skeg-core", bad[0])

    def test_the_released_version_without_its_section_is_named(self):
        text = "# Changelog\n\n## [0.9.0] - Name\n"
        self.assertEqual(len(check.changelog_table_mismatches(self.versions, text)), 1)


if __name__ == "__main__":
    unittest.main()
