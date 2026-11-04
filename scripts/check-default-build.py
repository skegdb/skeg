#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""The shipped binary, built as `cargo build` builds it: default features, in a
target of its own, never one a test build shares.

A test build always has the failpoints (the crate's dev-dependency on itself
turns them on), so no suite proves the default build compiles or runs. This
gate does: the feature graph of the binary holds no failpoint, the release
build succeeds, and the RESP3 smoke runs on what it produced.

    python3 scripts/check-default-build.py --evidence reports/default-build.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "target" / "default-build"


def failpoint_features(tree: str) -> list[str]:
    """The lines of a `cargo tree -e features` listing that enable a failpoint."""
    return [line.strip() for line in tree.splitlines() if "failpoints" in line]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    run = lambda *cmd, **kw: subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, **kw)
    source = run("git", "rev-parse", "HEAD").stdout.strip()
    dirty = run("git", "status", "--porcelain").stdout.strip()
    tree = run("cargo", "tree", "--locked", "-p", "skeg-server", "-e", "normal,build,features").stdout
    found = failpoint_features(tree)
    evidence = {"source": source, "clean": not dirty, "target": str(TARGET), "failpoint_features": found}
    if not found:
        env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
        run("cargo", "build", "--locked", "--release", "-p", "skeg-server", "--bin", "skeg", env=env, timeout=7200)
        binary = TARGET / "release" / "skeg"
        evidence["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        smoke = args.evidence.with_name(args.evidence.stem + "-smoke.json")
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke-resp3-artifact.py"), "--binary", str(binary), "--evidence", str(smoke)], cwd=ROOT, capture_output=True, text=True, timeout=1800)
        evidence["smoke"] = {"returncode": result.returncode, "evidence": str(smoke), "tail": result.stdout[-2000:] + result.stderr[-2000:]}
    evidence["passed"] = not found and evidence.get("smoke", {}).get("returncode") == 0 and not dirty
    args.evidence.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({k: evidence[k] for k in ("source", "clean", "failpoint_features", "passed")}))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
