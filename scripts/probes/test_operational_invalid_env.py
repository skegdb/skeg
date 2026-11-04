# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Unix process probe. Set SKEG_AUDIT_BIN to the candidate release executable."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.name == "posix", "Unix permits non-Unicode environment values")
class InvalidEnvironmentTests(unittest.TestCase):
    def rejected(self, variable, value):
        binary = os.environ["SKEG_AUDIT_BIN"]
        env = {k: v for k, v in os.environb.items() if not k.startswith(b"SKEG_")}
        env[variable.encode()] = value
        env[b"SKEG_SHARDS"] = b"1"
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            process = subprocess.Popen(
                [binary, "--addr", "127.0.0.1:0", "--data-dir", str(store)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                try:
                    stdout, stderr = process.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate(timeout=5)
                    self.fail(f"{variable} accepted; store_created={store.exists()}; "
                              f"stdout={stdout!r}; stderr={stderr!r}")
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(variable.encode(), stderr)
                self.assertFalse(store.exists(), "invalid config mutated the store")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)

    def test_invalid_unicode_mode_is_rejected(self):
        self.rejected("SKEG_MODE", b"bogus")

    def test_non_unicode_mode_is_not_silently_read_write(self):
        self.rejected("SKEG_MODE", b"serve\xff")

    def test_non_unicode_tier_is_not_silently_defaulted(self):
        self.rejected("SKEG_TIER", b"int8\xff")


if __name__ == "__main__":
    unittest.main()
