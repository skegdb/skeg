#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Linux-host maintenance qualification with retained kernel-counter evidence.

Two cases, each under both limits and each with its own evidence: the
composition of ingest and graph maintenance, and the hot-key cache's queues
under invalidation that never evicts. They fail in different ways, so a single
pass over one of them would not answer for the other.

What makes the result evidence rather than a log: it names one commit and
proves the run belonged to it. The checkout must be clean before anything is
built; the gate binary must have been built here, in this runner's own target
directory and carrying no other checkout's paths; the commit is read again when
each case ends, and a case whose source moved is not evidence for either
commit. Every receipt carries that, the red ones included. An evidence
directory that already holds something is refused: a failed attempt says what
happened, so a repeat takes a new one."""
import json
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cgroup_evidence", root / "scripts/cgroup-evidence.py")
counters = importlib.util.module_from_spec(spec)
spec.loader.exec_module(counters)
# The suite runner already answers "was this binary built for this checkout?".
# Importing its answer rather than writing a second one: two scans for one
# question drift apart, and this is the question the evidence turns on.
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


output = Path(os.environ.get("SKEG_CGROUP_EVIDENCE", "evidence/cgroup")).resolve()
# Provenance before anything is built or written. Evidence names a commit, so a
# checkout that differs from one names nothing: refused here rather than
# recorded with a SHA it does not match.
source_sha = head()
if dirty(output):
    raise SystemExit(
        f"the checkout at {source_sha[:12]} has uncommitted changes; evidence from it "
        "certifies no commit. Commit first."
    )
# A failed attempt is evidence too, so a repeat gets its own directory instead
# of writing over what the last one recorded.
if output.exists() and any(output.iterdir()):
    raise SystemExit(
        f"{output} is not empty; a retry writes over retained evidence. Use a fresh "
        "SKEG_CGROUP_EVIDENCE, and keep the attempt that failed."
    )
output.mkdir(parents=True, exist_ok=True)
# A target of its own. A test binary bakes env!("CARGO_MANIFEST_DIR") at compile
# time, so one left in a shared target by another checkout would run here and be
# certified as this commit's. The dedicated directory is the defence; the scan
# below names what it can still see.
gate_target = root / "target" / "cgroup-gate"
build_env = dict(os.environ, CARGO_TARGET_DIR=str(gate_target))
built = subprocess.run(["cargo", "test", "-p", "skeg-server", "--test", "maintenance_cgroup",
                        "--release", "--locked", "--no-run", "--message-format=json"],
                       cwd=root, check=True, capture_output=True, text=True, env=build_env)
binary = None
for line in built.stdout.splitlines():
    event = json.loads(line)
    if event.get("executable") and event.get("target", {}).get("name") == "maintenance_cgroup":
        binary = str(Path(event["executable"]).resolve())
assert binary, "Cargo did not produce the gate executable"
baked = suite.baked_foreign_path(Path(binary).read_bytes(), str(root.resolve()))
if baked:
    raise SystemExit(
        f"{binary} was built in another checkout (it carries {baked}); it cannot be "
        f"evidence for {source_sha[:12]}. Remove {gate_target} and build again."
    )

# `(test name, evidence prefix)`. The first case keeps its historical file
# names, so evidence collected before this second case still reads.
CASES = (
    ("ingest_and_fold_stay_alive_under_the_cgroup_budget", ""),
    ("cache_remove_churn_stays_alive_under_the_cgroup_budget", "cache-churn-"),
    ("reclaim_ledger_stays_bounded_under_the_cgroup_budget", "reclaim-ledger-"),
    (
        "reclaim_ledger_with_short_keys_stays_bounded_under_the_cgroup_budget",
        "reclaim-ledger-short-",
    ),
    ("recovery_fallback_stays_within_the_cgroup_budget", "recovery-fallback-"),
)


def run(test, prefix, limit):
    name = f"skeg-maintenance-{uuid.uuid4().hex}"
    with open(binary, "rb") as executable:
        digest = hashlib.sha256()
        for chunk in iter(lambda: executable.read(1024 * 1024), b""):
            digest.update(chunk)
        executable_sha = digest.hexdigest()
    evidence = {"case": test, "limit_mib": limit, "status": "failed", "host_os": os.uname().sysname,
                "executable_sha256": executable_sha,
                "source_sha": source_sha, "source_dirty": False}
    with tempfile.TemporaryDirectory(prefix="skeg-cgroup-data-") as data:
        command = ["docker", "run", "--name", name, f"--memory={limit}m",
                   f"--memory-swap={limit}m", "--pids-limit=512", "--network=none",
                   "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=16m",
                   "--mount", f"type=bind,src={binary},dst=/gate,readonly",
                   "--mount", f"type=bind,src={data},dst=/data",
                   "--env", "TMPDIR=/data", "--env", f"SKEG_CGROUP_LIMIT_MIB={limit}",
                   "ubuntu:24.04", "sh", "-c",
                   f'/gate --ignored --exact {test} --nocapture; '
                   'code=$?; for f in memory.current memory.max memory.peak memory.events '
                   'memory.stat; do '
                   'echo "$f:"; cat "/sys/fs/cgroup/$f"; done; exit "$code"']
        try:
            # The ledger and recovery cases build fixtures of hundreds of
            # thousands of keys before the pass they measure even starts, and
            # the VM this runs in has four cores.
            result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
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
            # The source is read again now the case is over: a checkout that
            # moved or was edited while the gate ran leaves evidence describing
            # a tree that no longer exists, whatever the numbers say.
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
            # Every receipt says which commit it describes and whether that
            # commit stayed put - the red ones too, or a retained failure
            # cannot be attributed to anything.
            if "source_sha_after" not in evidence:
                try:
                    after = head()
                    evidence.update(source_sha_after=after,
                                    source_changed_during_run=after != source_sha or dirty(output))
                except Exception as diagnostic:  # a `finally` must not hide the real failure
                    evidence["provenance_error"] = str(diagnostic)
            (output / f"{prefix}{limit}.json").write_text(json.dumps(evidence, indent=2) + "\n")
            subprocess.run(["docker", "rm", "--force", name], check=True, capture_output=True)


for case, evidence_prefix in CASES:
    for memory_limit in (256, 512):
        try:
            run(case, evidence_prefix, memory_limit)
        except Exception as failure:
            # A gate says what went wrong and stops; the evidence for the case
            # is already on disk, written by `run`'s `finally`.
            raise SystemExit(f"{case} at {memory_limit} MiB: {failure}") from failure
