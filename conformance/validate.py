#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the conformance cases against a live skeg server (RESP3 wire).

This is the maintenance tool for the case files, not a client runner: it
speaks the wire directly so a case can never be "proved" by the same client
bug it is meant to catch. Each client repo ships its own runner that drives
its own SDK over these same cases.

    python3 validate.py --bin /path/to/skeg [--profile anon]

Exits 0 when every case of the profile matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def encode_arg(a: str) -> bytes:
    """Case args are text by default, with three escapes: `b64:` for arbitrary
    bytes, `f32:[..]` for a little-endian f32 vector, and `rep:<n>:<text>` for
    `text` repeated n times."""
    if a.startswith("rep:"):
        n, text = a[4:].split(":", 1)
        return text.encode() * int(n)
    if a.startswith("b64:"):
        return base64.b64decode(a[4:])
    if a.startswith("f32:"):
        vals = json.loads(a[4:])
        return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
    return a.encode()


def encode_command(args: list[str]) -> bytes:
    out = [b"*%d\r\n" % len(args)]
    for a in args:
        b = encode_arg(a)
        out.append(b"$%d\r\n%s\r\n" % (len(b), b))
    return b"".join(out)


class Reply:
    """A parsed RESP reply. `kind` is the wire marker, `value` the payload."""

    def __init__(self, kind: str, value):
        self.kind = kind
        self.value = value

    def __repr__(self) -> str:
        return f"{self.kind}:{self.value!r}"


class Conn:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.buf = b""

    def close(self) -> None:
        self.sock.close()

    def _fill(self) -> None:
        chunk = self.sock.recv(65536)
        if not chunk:
            raise EOFError("server closed the connection")
        self.buf += chunk

    def _line(self) -> bytes:
        while b"\r\n" not in self.buf:
            self._fill()
        line, self.buf = self.buf.split(b"\r\n", 1)
        return line

    def _exact(self, n: int) -> bytes:
        while len(self.buf) < n + 2:
            self._fill()
        data, self.buf = self.buf[:n], self.buf[n + 2 :]
        return data

    def read(self) -> Reply:
        line = self._line()
        marker, body = chr(line[0]), line[1:]
        if marker == "+":
            return Reply("simple", body.decode())
        if marker == "-":
            return Reply("error", body.decode())
        if marker == ":":
            return Reply("integer", int(body))
        if marker == ",":
            return Reply("double", float(body))
        if marker == "#":
            return Reply("boolean", body == b"t")
        if marker == "_":
            return Reply("null", None)
        if marker == "!":
            return Reply("error", self._exact(int(body)).decode())
        if marker in "$=":
            n = int(body)
            if n < 0:
                return Reply("null", None)
            return Reply("bulk", self._exact(n))
        if marker in "*~>":
            n = int(body)
            if n < 0:
                return Reply("null", None)
            return Reply("array", [self.read() for _ in range(n)])
        if marker == "%":
            n = int(body)
            return Reply("map", [(self.read(), self.read()) for _ in range(n)])
        if marker == "(":
            return Reply("bignum", body.decode())
        raise ValueError(f"unknown RESP marker {marker!r} in {line!r}")

    def call(self, args: list[str]) -> Reply:
        self.sock.sendall(encode_command(args))
        return self.read()


RETRYABLE_WORDS = {"BACKPRESSURE", "RATELIMITED"}
_CODE_TAG = re.compile(r"\[([A-Z][A-Z0-9_]{0,31})\] ")


def error_parts(text: str) -> tuple[str, str | None]:
    """An error line's first word, and the bracketed code after it if any:
    `ERR [NOT_FOUND] vindex 'x' not found` is ("ERR", "NOT_FOUND")."""
    word, _, rest = text.partition(" ")
    m = _CODE_TAG.match(rest)
    return word, (m.group(1) if m else None)


def retryability(reply: Reply) -> bool:
    """Does this reply tell the client the same command is worth resending?

    Decided by the first word alone: `BACKPRESSURE` (a refusal the server
    decides) and `RATELIMITED` (a tenant backend's) mean "no room right now".
    Every other word, known or not, means give up.
    """
    return reply.kind == "error" and error_parts(reply.value)[0] in RETRYABLE_WORDS


def check(reply: Reply, want: dict) -> str | None:
    """Return None when the reply satisfies `want`, else a failure reason."""
    # Checked first and alongside the rest: retryability is a property of the
    # SAME reply another matcher is about, not a matcher of its own. The
    # native cases carry the identical key against the error code byte, which
    # is what makes the two wires comparable case by case.
    if "retryable" in want and retryability(reply) != want["retryable"]:
        return (
            f"reply {reply} is {'retryable' if retryability(reply) else 'permanent'}, "
            f"want {'retryable' if want['retryable'] else 'permanent'}"
        )
    if "any" in want:
        return None if reply.kind != "error" else f"unexpected error {reply.value!r}"
    if "error_word" in want or "error_code_tag" in want:
        if reply.kind != "error":
            return f"expected an error, got {reply}"
        word, tag = error_parts(reply.value)
        if "error_word" in want and word != want["error_word"]:
            return f"error word {word!r} != {want['error_word']!r} in {reply.value!r}"
        if "error_code_tag" in want and tag != want["error_code_tag"]:
            return f"error code {tag!r} != {want['error_code_tag']!r} in {reply.value!r}"
        if "error_contains" not in want:
            return None
    if "error_contains" in want:
        if reply.kind != "error":
            return f"expected an error, got {reply}"
        if want["error_contains"] not in reply.value:
            return f"error {reply.value!r} lacks {want['error_contains']!r}"
        return None
    if reply.kind == "error":
        return f"unexpected error {reply.value!r}"
    if "simple" in want:
        got = reply.value.decode() if reply.kind == "bulk" else reply.value
        return None if got == want["simple"] else f"want simple {want['simple']!r}, got {reply}"
    if "bulk" in want:
        if reply.kind != "bulk":
            return f"want bulk, got {reply}"
        return None if reply.value == encode_arg(want["bulk"]) else f"bulk {reply.value!r} != {want['bulk']!r}"
    if "bulk_contains" in want:
        if reply.kind != "bulk":
            return f"want bulk, got {reply}"
        text = reply.value.decode(errors="replace")
        missing = [f for f in want["bulk_contains"] if f not in text]
        return None if not missing else f"bulk lacks {missing!r}"
    if "integer" in want:
        if reply.kind != "integer":
            return f"want integer, got {reply}"
        return None if reply.value == want["integer"] else f"want {want['integer']}, got {reply.value}"
    if "integer_min" in want:
        if reply.kind != "integer":
            return f"want integer, got {reply}"
        return None if reply.value >= want["integer_min"] else f"{reply.value} < {want['integer_min']}"
    if "double" in want:
        return None if reply.kind == "double" else f"want double, got {reply}"
    if "null" in want:
        return None if reply.kind == "null" else f"want null, got {reply}"
    if "array_len" in want or "items" in want:
        if reply.kind != "array":
            return f"want array, got {reply}"
        if "array_len" in want and len(reply.value) != want["array_len"]:
            return f"want {want['array_len']} items, got {len(reply.value)}"
        for i, item_want in enumerate(want.get("items", [])):
            reason = check(reply.value[i], item_want)
            if reason:
                return f"item[{i}]: {reason}"
        return None
    if "map_at" in want:
        if reply.kind != "map":
            return f"want map, got {reply}"
        fields = {
            (k.value.decode() if isinstance(k.value, bytes) else str(k.value)): v
            for k, v in reply.value
        }
        for k, inner in want["map_at"].items():
            if k not in fields:
                return f"map lacks {k!r}"
            reason = check(fields[k], inner)
            if reason:
                return f"map[{k}]: {reason}"
        return None
    if "map_has" in want or "map_field" in want or "map_field_matches" in want:
        if reply.kind != "map":
            return f"want map, got {reply}"
        fields = {
            (k.value.decode() if isinstance(k.value, bytes) else str(k.value)): v
            for k, v in reply.value
        }
        missing = [k for k in want.get("map_has", []) if k not in fields]
        if missing:
            return f"map lacks {missing!r}"
        for k, v in want.get("map_field", {}).items():
            if k not in fields:
                return f"map lacks {k!r}"
            got = fields[k].value
            got = int(got) if isinstance(got, (int, float)) else got
            # A bulk-string value (HELLO-style maps) compares as text.
            got = got.decode() if isinstance(got, bytes) else got
            if got != v:
                return f"map[{k}] = {got!r}, want {v!r}"
        # For a value whose content is per-store - an identity, a timestamp -
        # the shape is the contract and the value cannot be written down.
        for k, pattern in want.get("map_field_matches", {}).items():
            if k not in fields:
                return f"map lacks {k!r}"
            got = fields[k].value
            got = got.decode() if isinstance(got, bytes) else str(got)
            if not re.fullmatch(pattern, got):
                return f"map[{k}] = {got!r} does not match {pattern!r}"
        return None
    return f"case has no known matcher: {want!r}"


# The admin and tenant profiles' identities. The tenant's name is the one the
# quota cases name.
ADMIN_TENANT, ADMIN_USER = "cfops", "cfadmin"
TENANT, TENANT_USER = "cftenant", "cfuser"
CHEAP_KDF = ["--argon2-memory-kib", "8", "--argon2-iterations", "1", "--argon2-parallelism", "1"]


def write_auth_store(cli: str, root: Path, profile: str) -> tuple[Path, list[str]]:
    """An auth store with an admin of ADMIN_TENANT and a user of TENANT,
    written by skeg-cli; returns it and the profile's login."""
    root.mkdir(mode=0o700)
    store = root / "auth.kdb"
    pw = {}
    for user in (ADMIN_USER, TENANT_USER):
        f = root / f"{user}.pw"
        f.write_text(f"{user}-conformance-pw")
        f.chmod(0o600)
        pw[user] = f
    for cmd in (
        ["auth", "init", "--store", str(store), "--admin-user", ADMIN_USER, "--admin-tenant", ADMIN_TENANT, "--password-file", str(pw[ADMIN_USER])],
        ["auth", "user", "create", "--store", str(store), "--user", TENANT_USER, "--tenant", TENANT, "--password-file", str(pw[TENANT_USER])],
    ):
        subprocess.run([cli, *cmd, *CHEAP_KDF], check=True, capture_output=True)
    user = ADMIN_USER if profile == "admin" else TENANT_USER
    return store, [user, f"{user}-conformance-pw"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_tcp(port: int, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="path to the skeg binary")
    ap.add_argument("--cases", default=str(HERE / "resp3-cases.jsonl"))
    ap.add_argument("--profile", default="anon", choices=["anon", "admin", "tenant"],
                    help="run cases of this profile (plus unlabelled ones)")
    ap.add_argument("--cli", help="skeg-cli binary; required by the admin and tenant profiles, to write the auth store")
    ap.add_argument("--server-log", help="where the server's output goes; kept after the run, pass or fail "
                    "(default: a new directory under the system temp)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cases = [json.loads(l) for l in open(args.cases) if l.strip()]
    # A case's profile is one name or a list of them; unlabelled runs in all.
    cases = [c for c in cases if args.profile in ([p] if isinstance(p := c.get("profile", args.profile), str) else p)]

    port = free_port()
    data_dir = Path(tempfile.mkdtemp(prefix="skeg-conformance-"))
    # Pinned, not left to the machine. The default shard count is the host's
    # performance-core count, and a multi-key MSET is refused with CROSSSLOT
    # unless its keys route to one shard - so on a one-core runner the
    # cross-slot cases would silently assert nothing and on a 12-core one the
    # same-slot case would need different literals. Four shards, everywhere,
    # and `the_conformance_case_keys_route_the_way_the_cases_assume` in
    # skeg-server pins the key literals against that number.
    env = {
        **os.environ,
        "RUST_LOG": os.environ.get("RUST_LOG", "warn"),
        "SKEG_SHARDS": "4",
    }
    if args.profile == "anon":
        # The anonymous profile's connection is the local operator: the cases
        # read the store-wide figures. Who else may is command_scope.rs's.
        server_args, login = ["--admin-channel", "loopback"], None
    else:
        if not args.cli:
            print(f"--profile {args.profile} needs --cli to write the auth store", file=sys.stderr)
            return 2
        store, login = write_auth_store(args.cli, data_dir.parent / f"{data_dir.name}-auth", args.profile)
        # Lenient: an anonymous HELLO still opens a session, so the HELLO
        # cases run as written; the shared connection logs in.
        server_args = ["--tenant-auth", str(store), "--admin-tenant", ADMIN_TENANT]
    log_path = Path(args.server_log) if args.server_log else Path(tempfile.mkdtemp(prefix="skeg-conformance-log-")) / "server.log"
    log = open(log_path, "ab")
    print(f"server log: {log_path}", flush=True)
    proc = subprocess.Popen(
        [args.bin, "--mode", "rw", *server_args, "--addr", f"127.0.0.1:{port}", "--data-dir", str(data_dir)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        if not wait_tcp(port):
            print("server did not start", file=sys.stderr)
            return 1
        conn = Conn(port)
        hello = conn.call(["HELLO", "3", *(["AUTH", *login] if login else [])])  # RESP3 typing unless fresh_conn
        if hello.kind == "error":
            print(f"login refused: {hello.value!r}", file=sys.stderr)
            return 1

        failures, known_bugs = [], []
        for case in cases:
            # HELLO cases renegotiate, so they get their own connection rather
            # than leaving the shared one on an unexpected protocol version.
            fresh = case["cmd"][0].upper() == "HELLO"
            c = Conn(port) if fresh else conn
            try:
                # A case may need longer than the connection's default (a
                # store-wide reclaim walks every shard's segments).
                c.sock.settimeout(case.get("timeout_s", 10))
                reply = c.call(case["cmd"])
                reason = check(reply, case["want"])
            except Exception as e:  # noqa: BLE001 - a crash is a case failure
                reply, reason = None, f"{type(e).__name__}: {e}"
            finally:
                if fresh:
                    c.close()
            # A case carrying `bug` documents a server defect: it is expected
            # to fail. When it starts passing the defect is fixed and the
            # marker must go, so that is reported as loudly as a failure.
            if "bug" in case:
                if reason:
                    known_bugs.append(case["id"])
                    print(f"bug  {case['id']}: {case['bug']}")
                else:
                    failures.append((case["id"], "marked as a server bug but now passes; drop the marker"))
                    print(f"FIXED {case['id']}: drop the `bug` marker")
                continue
            if reason:
                failures.append((case["id"], reason))
                print(f"FAIL {case['id']}: {reason}")
            elif args.verbose:
                print(f"ok   {case['id']} -> {reply}")

        passed = len(cases) - len(failures) - len(known_bugs)
        print(f"\n{passed}/{len(cases)} cases passed (profile={args.profile}), "
              f"{len(known_bugs)} known server bug(s)")
        return 1 if failures else 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
        print(f"server exited {proc.returncode}; its log is kept: {log_path}", flush=True)
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(data_dir.parent / f"{data_dir.name}-auth", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
