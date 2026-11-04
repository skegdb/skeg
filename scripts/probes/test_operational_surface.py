# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Process probes: SKEG_AUDIT_BIN=/absolute/path/to/skeg python3 this_file.py.

Uses only temporary stores and bounded local sockets. No Docker daemon needed:
the exact Dockerfile TCP probe is run against the actual IPv6 server socket.
"""
import os
from pathlib import Path
import queue
import re
import shlex
import socket
import subprocess
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parents[2]


class StartupTests(unittest.TestCase):
    def start(self, address):
        binary = os.environ["SKEG_AUDIT_BIN"]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("SKEG_") and k != "RUST_LOG"}
        env["SKEG_SHARDS"] = "1"
        stderr = tempfile.TemporaryFile()
        self.addCleanup(stderr.close)
        process = subprocess.Popen(
            [binary, "--addr", address, "--data-dir", temp.name],
            env=env, stdout=subprocess.PIPE, stderr=stderr, text=True,
        )
        def stop():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            process.stdout.close()
            reader.join(timeout=2)
        self.addCleanup(stop)
        lines = queue.Queue()
        def read():
            for line in process.stdout:
                lines.put(line.rstrip())
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        summary = []
        for _ in range(20):
            try:
                line = lines.get(timeout=10)
            except queue.Empty:
                self.fail(f"startup did not complete: {summary!r}; exit={process.poll()}")
            summary.append(line)
            if line.startswith("next:"):
                break
        match = re.search(r"listening on (\[[^]]+\]|[^ :]+):(\d+)", summary[0])
        self.assertIsNotNone(match, summary)
        return match[1].strip("[]"), int(match[2]), summary[-1]

    def pong(self, host, port):
        with socket.create_connection((host, port), timeout=2) as stream:
            stream.sendall(b"*1\r\n$4\r\nPING\r\n")
            self.assertEqual(stream.recv(64), b"+PONG\r\n")

    def test_ipv4_listener_is_reachable(self):
        host, port, _ = self.start("127.0.0.1:0")
        self.pong(host, port)

    def test_next_command_targets_the_actual_ipv6_listener(self):
        host, port, next_line = self.start("[::1]:0")
        self.pong(host, port)
        command = shlex.split(next_line.removeprefix("next: "))
        target = command[command.index("-h") + 1] if "-h" in command else "127.0.0.1"
        target_port = int(command[command.index("-p") + 1])
        try:
            self.pong(target, target_port)
        except OSError as exc:
            self.fail(f"a live server advertised an unreachable next command: {next_line}: {exc}")

    def test_image_healthcheck_reaches_an_ipv6_listener(self):
        host, port, _ = self.start("[::1]:0")
        self.pong(host, port)
        dockerfile = (ROOT / "Dockerfile").read_text()
        health = dockerfile.split("HEALTHCHECK", 1)[1]
        command = re.search(r"^\s*CMD (.+)$", health, re.MULTILINE)
        self.assertIsNotNone(command, "the image has no executable healthcheck")
        result = subprocess.run(
            ["/bin/sh", "-c", command[1]],
            env={**os.environ, "SKEG_ADDR": f"[::1]:{port}"},
            capture_output=True, text=True, timeout=4,
        )
        self.assertEqual(result.returncode, 0,
                         f"the actual IPv6 server answered PONG but health failed: {result.stderr}")


if __name__ == "__main__":
    unittest.main()
