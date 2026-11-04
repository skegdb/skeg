# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("check_default_build", Path(__file__).resolve().parent.parent / "check-default-build.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class FailpointFeatures(unittest.TestCase):
    def test_a_failpoint_anywhere_in_the_graph_is_found(self):
        tree = 'skeg-server v0.7.0\n├── skeg-core feature "failpoints"\n└── skeg-vector feature "default"\n'
        self.assertEqual(gate.failpoint_features(tree), ['├── skeg-core feature "failpoints"'])

    def test_a_graph_without_one_is_clean(self):
        self.assertEqual(gate.failpoint_features('skeg-server v0.7.0\n└── skeg-core feature "default"\n'), [])


if __name__ == "__main__":
    unittest.main()
