#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Release gate for A6a.3b: payload fold, warm and rebuild under a real Linux
cgroup, in each of the three states a restart can find `payload.idx` in
(valid, absent, corrupted), with at least two snapshot/fold cycles during
ingest and a functional check after reopen.

Same shape as `check-maintenance-cgroup.py`, deliberately: three cases
(valid/absent/corrupted cache), each under both limits, each with retained
evidence naming the commit it belongs to. The gate rejects automatically on
any of - an OOM event, the declared budget exceeded, a cgroup memory.max
mismatch, a non-zero exit (which is what a leaked payload credit or a
functional mismatch after reopen surfaces as, since the Rust test asserts
both itself), or the source moving during the run.
"""
import json
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import uuid

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cgroup_evidence", root / "scripts/cgroup-evidence.py")
counters = importlib.util.module_from_spec(spec)
spec.loader.exec_module(counters)
suite_spec = importlib.util.spec_from_file_location("parallel_suite", root / "scripts/check-parallel-suite.py")
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)
if os.uname().sysname != "Linux":
    raise SystemExit("requires a Linux host; Docker Desktop is development evidence only")


def head():
    """The commit this run would certify."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def dirty(exempt=None):
    """Does the checkout differ from that commit?

    Untracked paths under `exempt` are not dirt: they are this runner's own
    evidence, and counting them would have the gate fail on its own output the
    second time it looks.
    """
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    own = None
    if exempt is not None:
        try:
            own = exempt.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            own = None
    for line in status.splitlines():
        path = line[3:].strip()
        if line.startswith("??") and own and (path == own or path.startswith(own + "/")
                                              or own.startswith(path.rstrip("/") + "/")):
            continue
        return True
    return False


output = Path(os.environ.get("SKEG_CGROUP_EVIDENCE", "evidence/payload-memory-cgroup")).resolve()
source_sha = head()
if dirty(output):
    raise SystemExit(
        f"the checkout at {source_sha[:12]} has uncommitted changes; evidence from it "
        "certifies no commit. Commit first."
    )
if output.exists() and any(output.iterdir()):
    raise SystemExit(
        f"{output} is not empty; a retry writes over retained evidence. Use a fresh "
        "SKEG_CGROUP_EVIDENCE, and keep the attempt that failed."
    )
output.mkdir(parents=True, exist_ok=True)

gate_target = root / "target" / "payload-memory-cgroup-gate"
build_env = dict(os.environ, CARGO_TARGET_DIR=str(gate_target))
built = subprocess.run(
    ["cargo", "test", "-p", "skeg-server", "--test", "payload_memory_cgroup",
     "--release", "--locked", "--no-run", "--message-format=json"],
    cwd=root, check=True, capture_output=True, text=True, env=build_env,
)
binary = None
for line in built.stdout.splitlines():
    event = json.loads(line)
    if event.get("executable") and event.get("target", {}).get("name") == "payload_memory_cgroup":
        binary = str(Path(event["executable"]).resolve())
assert binary, "Cargo did not produce the gate executable"
baked = suite.baked_foreign_path(Path(binary).read_bytes(), str(root.resolve()))
if baked:
    raise SystemExit(
        f"{binary} was built in another checkout (it carries {baked}); it cannot be "
        f"evidence for {source_sha[:12]}. Remove {gate_target} and build again."
    )

HOST_INFO = {
    "uname": " ".join(os.uname()),
    "platform": platform.platform(),
    "python": platform.python_version(),
}

# `(test name, evidence prefix, dim, rows)`. `dim`/`rows` are the fixture the
# test itself defaults to when the env vars are unset; named here so the
# receipt's fixture digest is over the exact shape each case actually ran,
# not just the binary that could run any shape.
CASES = (
    ("payload_cache_valid_survives_the_cgroup_budget", "valid-"),
    ("payload_cache_absent_rebuild_survives_the_cgroup_budget", "absent-"),
    ("payload_cache_corrupted_rebuild_survives_the_cgroup_budget", "corrupted-"),
)


def fixture_digest(test, limit, dim, rows, hex_chars):
    """Names the exact input shape a case ran with, separate from the
    executable hash: two runs of the same binary at different
    `dim`/`rows`/`hex_chars` are not the same evidence, and this is what
    tells them apart without re-deriving it from the log."""
    digest = hashlib.sha256()
    digest.update(f"{test}|{limit}|{dim}|{rows}|{hex_chars}".encode())
    return digest.hexdigest()


def run(test, prefix, limit):
    name = f"skeg-payload-cgroup-{uuid.uuid4().hex}"
    with open(binary, "rb") as executable:
        digest = hashlib.sha256()
        for chunk in iter(lambda: executable.read(1024 * 1024), b""):
            digest.update(chunk)
        executable_sha = digest.hexdigest()
    # Must match the Rust test's own defaults (`crates/skeg-server/tests/
    # payload_memory_cgroup.rs`) when the env vars below are unset, so the
    # fixture digest actually names what ran rather than a guess at it.
    dim = int(os.environ.get("SKEG_CGROUP_DIM", 16))
    # Measured on Linux against this gate's own cgroup, not derived from a
    # formula: see the calibration comment in the Rust test, which these
    # defaults must match exactly.
    rows = int(os.environ.get("SKEG_CGROUP_ROWS", 1_200 if limit == 256 else 2_800))
    hex_chars = int(os.environ.get("SKEG_CGROUP_PAYLOAD_HEX", 16_000))
    evidence = {
        "case": test, "limit_mib": limit, "status": "failed",
        "host_os": os.uname().sysname, "host": HOST_INFO,
        "executable_sha256": executable_sha,
        "source_sha": source_sha, "source_dirty": False,
        "dim": dim, "rows": rows, "payload_hex_chars": hex_chars,
        "fixture_digest": fixture_digest(test, limit, dim, rows, hex_chars),
    }
    with tempfile.TemporaryDirectory(prefix="skeg-payload-cgroup-data-") as data:
        command = ["docker", "run", "--name", name, f"--memory={limit}m",
                   f"--memory-swap={limit}m", "--pids-limit=512", "--network=none",
                   "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
                   "--mount", f"type=bind,src={binary},dst=/gate,readonly",
                   "--mount", f"type=bind,src={data},dst=/data",
                   "--env", "TMPDIR=/data", "--env", f"SKEG_CGROUP_LIMIT_MIB={limit}",
                   "--env", f"SKEG_CGROUP_DIM={dim}", "--env", f"SKEG_CGROUP_ROWS={rows}",
                   "--env", f"SKEG_CGROUP_PAYLOAD_HEX={hex_chars}",
                   "ubuntu:24.04", "sh", "-c",
                   f'/gate --ignored --exact {test} --nocapture; '
                   'code=$?; for f in memory.current memory.max memory.peak memory.events '
                   'memory.stat; do '
                   'echo "$f:"; cat "/sys/fs/cgroup/$f"; done; '
                   'echo "memory.pressure:"; cat /sys/fs/cgroup/memory.pressure 2>/dev/null '
                   '|| echo "(unavailable)"; '
                   'exit "$code"']
        try:
            # Two folds plus a bounded rebuild over thousands of rows, inside
            # a container this constrained. Sized (see the Rust test's own
            # comment) to land in minutes, not the half hour a release gate
            # cannot afford six times over.
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            (output / f"{prefix}{limit}.log").write_text(result.stdout + result.stderr)
            state = json.loads(subprocess.run(["docker", "inspect", name], check=True,
                                             capture_output=True, text=True).stdout)[0]
            evidence.update(exit=result.returncode, container_state=state["State"],
                            memory_bytes=state["HostConfig"]["Memory"],
                            memory_swap_bytes=state["HostConfig"]["MemorySwap"])
            assert state["HostConfig"]["Memory"] == limit * 1024 * 1024
            assert state["HostConfig"]["MemorySwap"] == limit * 1024 * 1024
            assert not state["State"]["OOMKilled"], "cgroup OOM killed the gate"
            assert result.returncode == 0, f"gate failed; see {output / f'{prefix}{limit}.log'}"
            assert "1 passed" in result.stdout, "gate ran zero tests"
            evidence.update(counters.validate(result.stdout, limit))
            psi = result.stdout.split("memory.pressure:\n", 1)
            evidence["memory_pressure"] = psi[1].splitlines()[0] if len(psi) > 1 else None
            after = head()
            evidence.update(source_sha_after=after,
                            source_changed_during_run=after != source_sha or dirty(output))
            assert not evidence["source_changed_during_run"], (
                f"source changed during the run: {source_sha[:12]} before, {after[:12]} after"
            )
            evidence["status"] = "passed"
            print(f"PASS {test} {limit} MiB", flush=True)
        except subprocess.TimeoutExpired as error:
            evidence["error"] = f"{test} deadline exceeded"
            (output / f"{prefix}{limit}.log").write_bytes((error.stdout or b"") + (error.stderr or b""))
            raise
        except Exception as error:
            evidence["error"] = str(error)
            raise
        finally:
            if "source_sha_after" not in evidence:
                try:
                    after = head()
                    evidence.update(source_sha_after=after,
                                    source_changed_during_run=after != source_sha or dirty(output))
                except Exception as diagnostic:
                    evidence["provenance_error"] = str(diagnostic)
            (output / f"{prefix}{limit}.json").write_text(json.dumps(evidence, indent=2) + "\n")
            subprocess.run(["docker", "rm", "--force", name], check=True, capture_output=True)


for case, evidence_prefix in CASES:
    for memory_limit in (256, 512):
        try:
            run(case, evidence_prefix, memory_limit)
        except Exception as failure:
            raise SystemExit(f"{case} at {memory_limit} MiB: {failure}") from failure

(output / "RECEIPT.json").write_text(json.dumps({
    "source_sha": source_sha,
    "source_dirty": False,
    "host": HOST_INFO,
    "command": "scripts/check-payload-memory-cgroup.sh",
    "cases": [f"{prefix}{limit}" for case, prefix in CASES for limit in (256, 512)],
}, indent=2) + "\n")
