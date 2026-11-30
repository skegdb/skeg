# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / "docs-only.py"
spec = importlib.util.spec_from_file_location("docs_only", SCRIPT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class DocsOnly(unittest.TestCase):
    def test_documentation_alone_builds_nothing(self):
        self.assertTrue(gate.docs_only(["docs/reference.md", "README.md", "CHANGELOG.md", "releases/0.8.0.md"]))

    def test_configuration_no_build_reads_builds_nothing(self):
        self.assertTrue(gate.docs_only([".github/dependabot.yml", ".gitignore"]))

    def test_any_other_path_builds(self):
        for other in ["crates/skeg-core/src/vlog.rs", ".github/workflows/ci.yml", "Cargo.lock", "scripts/docs-only.py", "docs.rs", "docs", "README.md.bak"]:
            with self.subTest(other=other):
                self.assertFalse(gate.docs_only(["README.md", other]))

    def test_an_empty_or_unknown_change_builds(self):
        self.assertFalse(gate.docs_only([]))

    def test_the_command_reads_paths_and_prints_the_answer(self):
        run = lambda paths: subprocess.run([sys.executable, str(SCRIPT)], input=paths, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(run("docs/a.md\n.github/dependabot.yml\n"), "true")
        self.assertEqual(run("docs/a.md\ncrates/x.rs\n"), "false")
        self.assertEqual(run(""), "false")


if __name__ == "__main__":
    unittest.main()
