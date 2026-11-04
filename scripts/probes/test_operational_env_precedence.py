# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Process-level precedence probes. Set SKEG_AUDIT_BIN to the candidate binary."""
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(os.name == "posix", "Unix environment can contain non-Unicode bytes")
class EnvironmentPrecedenceTests(unittest.TestCase):
    def serves(self, bad_variable=None, *, address_from_env=False, extra_flags=()):
        env = {k: v for k, v in os.environb.items()
               if not k.startswith(b"SKEG_") and k != b"RUST_LOG"}
        env[b"SKEG_SHARDS"] = b"1"
        if bad_variable:
            env[bad_variable.encode()] = b"invalid\xff"
        with tempfile.TemporaryDirectory() as tmp:
            argv = [os.environ["SKEG_AUDIT_BIN"], "--data-dir", str(Path(tmp) / "store")]
            if address_from_env:
                env[b"SKEG_ADDR"] = b"127.0.0.1:0"
            else:
                argv += ["--addr", "127.0.0.1:0"]
            argv += extra_flags
            # A regular file avoids any reader thread or pipe-capacity dependency.
            with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(argv, env=env, stdout=output, stderr=errors)
                try:
                    deadline = time.monotonic() + 5
                    lines = b""
                    while time.monotonic() < deadline:
                        output.seek(0)
                        lines = output.read()
                        if b"next:" in lines or process.poll() is not None:
                            break
                        time.sleep(0.01)
                    errors.seek(0)
                    diagnostic = errors.read()
                    self.assertIsNone(process.poll(),
                                      f"overridden {bad_variable} rejected: {diagnostic!r}")
                    endpoint = re.search(rb"listening on 127\.0\.0\.1:(\d+)", lines)
                    self.assertIsNotNone(endpoint, f"no startup: {lines!r}; {diagnostic!r}")
                    with socket.create_connection(("127.0.0.1", int(endpoint[1])), timeout=2) as client:
                        client.sendall(b"*1\r\n$4\r\nPING\r\n")
                        self.assertEqual(client.recv(64), b"+PONG\r\n")
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)

    def test_explicit_configuration_serves(self):
        self.serves()

    def test_addr_flag_overrides_non_unicode_addr(self):
        self.serves("SKEG_ADDR")

    def test_data_dir_flag_overrides_non_unicode_data_dir(self):
        self.serves("SKEG_DATA_DIR")

    def test_addr_flag_overrides_non_unicode_resp3_fallback(self):
        self.serves("SKEG_RESP3_ADDR")

    def test_addr_env_overrides_non_unicode_resp3_fallback(self):
        self.serves("SKEG_RESP3_ADDR", address_from_env=True)

    def test_tier_flag_already_overrides_non_unicode_tier(self):
        self.serves("SKEG_TIER", extra_flags=["--tier", "int8"])


if __name__ == "__main__":
    unittest.main()
