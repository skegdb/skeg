#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualify the workspace suite at a declared fixture budget.

The pre-push hook runs the suite serially because parallel fixture setup hit
the macOS 256-FD soft limit: every failure was a shard, VLog or tokio runtime
failing to open, never the logic under test. Raising the limit blindly would
hide the budget instead of stating it, so this gate does the opposite - it
measures what the suite needs, decides the thread count from what the host
actually allows, and refuses to run beyond it.

The ordinary-fixture component below was measured on macOS. Peak open files for the
skeg-server lib binary on this workspace:

    threads    1     2     5    10
    peak fd   86    87   149   228

which is a fixed cost of roughly 70 descriptors plus 16 per test thread. The
constants carry a safety factor because a test that opens more shards than
the typical one shifts the line up. The workspace also includes the deliberate
1,000-connection slowloris test: Linux measured 1,005 client and 1,036 server
FDs. Reserve another 1,024 descriptors for that workload, independent of
test thread count. A 256-FD shell cannot honestly qualify this whole suite.

The suite builds and runs in its own CARGO_TARGET_DIR, target/qualify, and
refuses to run a test binary that bakes a manifest path from another
checkout under a known root (CHECKOUT_ROOTS): env!() values are compile-time,
and a shared target directory can hand a run binaries built for a tree that
no longer exists. The provenance is read again after the run; a source that
changed meanwhile fails the run.

Evidence certifies a commit. Provenance - the SHA and whether the checkout
differs from it - is read before anything is written, and a dirty checkout is
refused unless --allow-dirty says the run is not meant as evidence. The
runner's own earlier output under --output is not counted as dirt. An output
directory that already holds something is refused: a failed attempt is evidence
too, so a repeat takes a fresh one.

The descriptor peak is sampled while the suite runs. A process that has exited,
or that does not answer in time - `lsof` on a loaded host takes seconds - is
counted as skipped and the sweep goes on. Anything else that goes wrong in the
sampler stops it and is recorded: a sampler that died without saying so would
leave a peak, an empty error list and a stopped thread, which reads exactly like
a complete measurement. No peak at all is not a measurement either. A transient
must not lose the run, and blindness must not pass for evidence.

Beyond the budget it collects what a hang or a leak would need: peak
descriptors per process, surviving process-group members, and leftover
fixture directories in a TMPDIR owned by this run alone. Processes that
leave the process group (even within the same session) are outside this
detector's coverage.
"""
import argparse
import json
import os
import re
import resource
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Measured on the skeg-server lib binary; see the module docstring.
FD_FIXED_COST = 96      # 70 measured, rounded up
FD_PER_THREAD = 24      # 16 measured, rounded up
FD_SAFETY_FACTOR = 2    # a fixture heavier than the typical one must still fit
FD_SOCKET_STRESS = 1024  # 1,000 sockets, rounded up; ingress_budget slowloris
# Tests whose child process raises its own descriptor limit, by the test
# binary's crate and the test's name, and that limit: the child is held to it,
# outside the suite's budget. The child is the binary run on that one test,
# `--exact`.
FD_OWN_LIMIT = {
    # `many-segments` holds a descriptor per segment, 4097 on one shard.
    ("skeg_server", "convert::writer::tests::opening_a_source_shard_and_reading_it_stays_inside_its_charge"): 8192,
}
TEST_BINARY = re.compile(r"(?P<crate>\w+)-[0-9a-f]{16}")

ROOT = Path(__file__).resolve().parent.parent


def fd_budget(threads):
    """Descriptors this many test threads need, safety factor included."""
    return FD_SOCKET_STRESS + (FD_FIXED_COST + FD_PER_THREAD * threads) * FD_SAFETY_FACTOR


def threads_within(limit):
    """The most test threads `limit` descriptors can carry (possibly zero)."""
    room = (limit - FD_SOCKET_STRESS) // FD_SAFETY_FACTOR - FD_FIXED_COST
    return max(0, room // FD_PER_THREAD)


def choose_threads(requested, serial, soft, cpus):
    if requested < 0 or (serial and requested not in (0, 1)):
        raise ValueError("invalid or conflicting thread count")
    capacity = cpus if soft == resource.RLIM_INFINITY else threads_within(soft)
    wanted = 1 if serial else (requested or min(cpus, capacity))
    if wanted < 1 or (soft != resource.RLIM_INFINITY and fd_budget(wanted) > soft):
        raise ValueError(f"FD soft limit {soft} cannot carry the requested fixture budget")
    return wanted


def open_fds(pid):
    """Open descriptors held by `pid`, or None if it cannot be inspected.

    "Cannot be inspected" covers a process that has exited and one that does not
    answer in time: on macOS `lsof` on a loaded host can take seconds, and a
    sweep that cannot read one process still reads the others.
    """
    proc_fd = Path(f"/proc/{pid}/fd")
    if sys.platform == "linux":
        try:
            return len(list(proc_fd.iterdir()))
        except OSError:
            return None
    try:
        listed = subprocess.run(["lsof", "-nP", "-p", str(pid), "-Ff"],
                                capture_output=True, text=True, timeout=3)
    except subprocess.TimeoutExpired:
        return None
    if listed.returncode != 0:
        return None
    # lsof also reports cwd, txt and mapped files, which are not descriptors.
    return len({line[1:] for line in listed.stdout.splitlines()
                if line.startswith("f") and line[1:].isdigit()})


def own_limit_fixture(command):
    """The `FD_OWN_LIMIT` test this process runs alone, or None."""
    argv = command.split()
    binary = TEST_BINARY.fullmatch(Path(argv[0]).name) if argv else None
    if not binary or "--exact" not in argv[1:]:
        return None
    return next((name for crate, name in FD_OWN_LIMIT
                 if crate == binary["crate"] and name in argv[1:]), None)


def own_limit_report(observed, log):
    """Per declared test: whether the suite ran it, and if so whether the
    sampler saw its child (`measured`, its pids with peak and samples) or not
    (`not observed`). A peak is the most the samples saw, not a bound."""
    report = {}
    for (_, name), limit in FD_OWN_LIMIT.items():
        ran = any(line.startswith(f"test {name} ... ") for line in log.splitlines())
        seen = observed.get(name, {})
        status = "measured" if seen else "not observed" if ran else "not run"
        report[name] = {"limit": limit, "ran": ran, "status": status,
                        "processes": {str(pid): o for pid, o in seen.items()}}
    return report


def own_limit_overruns(report):
    return [f"{name} pid {pid} peaked at {o['peak']} descriptors, past its own limit {r['limit']}"
            for name, r in report.items() for pid, o in r["processes"].items()
            if o["peak"] > r["limit"]]


def group_processes(pgid):
    listed = subprocess.run(["ps", "-Ao", "pid=,pgid=,stat=,args="],
                            capture_output=True, text=True, check=True, timeout=3)
    return {int(parts[0]): {"state": parts[2], "command": parts[3]}
            for line in listed.stdout.splitlines()
            if len(parts := line.split(None, 3)) == 4 and int(parts[1]) == pgid}


def stop_group(pgid):
    # Only our new session, never a process selected by its command/name.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            # Darwin may report EPERM for a group containing only zombies.
            if any(not p["state"].startswith("Z") for p in group_processes(pgid).values()):
                raise
            return
        if sig == signal.SIGTERM:
            time.sleep(0.2)


def run_bounded(command, environment, log, diagnostic, deadline):
    timed_out = False
    survivors = {}
    with log.open("w") as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        sampler = Sampler(child.pid)
        sampler.start()
        try:
            try:
                child.wait(timeout=deadline)
            except subprocess.TimeoutExpired:
                timed_out = True
                diagnostic.write_text(json.dumps({
                    "deadline_seconds": deadline, "pid": child.pid,
                    "processes": group_processes(child.pid),
                    "fd_peak_observed": sampler.peak_fd,
                }, indent=2) + "\n")
            survivors = group_processes(child.pid)
        finally:
            try:
                stop_group(child.pid)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
                sampler.stopped.set()
                sampler.join(timeout=5)
        remaining = group_processes(child.pid)
        return {"exit_code": child.returncode, "timed_out": timed_out,
                "surviving_processes": survivors, "remaining_processes": remaining,
                "fd_peak_observed": sampler.peak_fd, "fd_peak_pid": sampler.peak_pid,
                "fd_own_limit_observed": sampler.own_limit,
                "fd_samples": sampler.samples, "fd_skipped": sampler.skipped,
                "sampler_errors": sampler.errors,
                "sampler_stopped": not sampler.is_alive()}


class Sampler(threading.Thread):
    """Track peak descriptors and surviving children while the suite runs."""

    def __init__(self, parent_pid, interval=2.0):
        super().__init__(daemon=True)
        self.parent_pid = parent_pid
        self.interval = interval
        self.peak_fd = 0
        self.peak_pid = None
        self.own_limit = {}  # test name -> pid -> {"peak", "samples"}
        self.samples = 0
        self.skipped = 0
        self.errors = []
        self.stopped = threading.Event()

    def descendants(self):
        return {pid: p["command"] for pid, p in group_processes(self.parent_pid).items()}

    def run(self):
        while not self.stopped.wait(self.interval):
            try:
                for pid, command in self.descendants().items():
                    if self.stopped.is_set():
                        break
                    count = open_fds(pid)
                    if count is None:
                        # Exited, or would not answer in time. One process the
                        # sweep could not read is not a reason to stop taking
                        # the measurement the whole gate turns on - but it is
                        # counted, so a run that read nothing is visible.
                        self.skipped += 1
                        continue
                    own = own_limit_fixture(command)
                    if own:
                        o = self.own_limit.setdefault(own, {}).setdefault(pid, {"peak": 0, "samples": 0})
                        o["peak"], o["samples"] = max(o["peak"], count), o["samples"] + 1
                    elif count > self.peak_fd:
                        self.peak_fd, self.peak_pid = count, pid
                self.samples += 1
            except Exception as exc:
                # Anything at all, not only the failures this loop expects: a
                # sampler that dies without saying so leaves a peak, no errors
                # and a stopped thread - which reads exactly like a complete
                # measurement, and would pass a run that was measuring nothing.
                self.errors.append(str(exc))
                return


def provenance(output):
    """The commit under test and whether the checkout differs from it.

    Read before the run writes anything. Untracked (`??`) entries under
    `output` are not dirt: they are this runner's own earlier evidence, and
    counting them would make every second run report a dirty source. A
    tracked file modified under `output` is dirt like any other: an
    `--output crates` must not launder a source change."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, check=True, timeout=3).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True, check=True, timeout=3).stdout
    try:
        own = output.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        own = None
    dirty = False
    for line in status.splitlines():
        path = line[3:].strip()
        untracked = line.startswith("??")
        if untracked and own and (path == own or path.startswith(own + "/") or own.startswith(path.rstrip("/") + "/")):
            continue
        dirty = True
        break
    return sha, dirty


def foreign_test_binaries(command, environment):
    """Build the test binaries and return those baking a manifest path outside
    this checkout: (binary, baked path) pairs. Empty when every binary is ours."""
    built = subprocess.run([*command, "--no-run", "--message-format=json"], cwd=ROOT,
                           env=environment, capture_output=True, text=True, check=True)
    root = str(ROOT.resolve())
    foreign = []
    for line in built.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        executable = event.get("executable")
        if not executable:
            continue
        baked = baked_foreign_path(Path(executable).read_bytes(), root)
        if baked:
            foreign.append((Path(executable), baked))
    return foreign


# Where a checkout can live on macOS or Linux. Anchoring here keeps a
# relative path packed after some other literal - measured:
# "...vendor/skeg-rigging/crates/skeg-rigging" from file!() - out of the match.
# This is the scan's contract: a checkout under one of these roots is seen,
# one elsewhere is not. The dedicated target directory is the primary
# defense; the scan names the contamination it can see.
CHECKOUT_ROOTS = ("Users", "Volumes", "home", "private", "tmp", "var", "opt",
                  "mnt", "srv", "root", "workspace", "work", "build", "data")
BAKED_MANIFEST = re.compile(
    rb"(/(?:" + b"|".join(r.encode() for r in CHECKOUT_ROOTS) + rb")/[\x21-\x7e]*?/crates/[a-z0-9_-]+)"
)


def baked_foreign_path(data, root):
    """The first `.../crates/<name>` path in `data` under one of CHECKOUT_ROOTS
    that does not contain `root` as a path component, or None. Test binaries carry these from
    env!("CARGO_MANIFEST_DIR"); one from another checkout means the binary
    was not built for this tree."""
    # Rust packs string literals back to back, so a match may start inside
    # the literal before the path (measured: the cargo binary path, then
    # "-p<crate>", then our manifest dir, in one run of bytes). A path is
    # ours when this checkout's root appears anywhere in the run; a foreign
    # path never contains it.
    # The root must appear as a whole path component, slash included, so a
    # sibling checkout such as <root>-old/crates/x is foreign. Limit: the
    # literals are packed without separators, so the match may begin before
    # the path; a foreign path that contains this checkout's absolute path
    # as a component (a cache mirroring it, say) is not told apart from
    # that packing and passes as ours.
    for match in BAKED_MANIFEST.finditer(data):
        baked = match.group(1).decode(errors="replace")
        if root.rstrip("/") + "/" not in baked:
            return baked
    return None


def leftovers(tmpdir):
    """Fixture directories still in our private TMPDIR once the suite is done."""
    return sorted(p.name for p in Path(tmpdir).iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=0,
                        help="test threads; default: the most the FD limit allows, capped at CPUs")
    parser.add_argument("--serial", action="store_true", help="one test thread (the pre-push shape)")
    parser.add_argument("--output", default="evidence/parallel-suite",
                        help="where the evidence goes; must be under evidence/")
    parser.add_argument("--profile", default="release", choices=("debug", "release"))
    parser.add_argument("--deadline", type=float, default=1800,
                        help="suite deadline in seconds, including compilation")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty checkout; the evidence then certifies no commit")
    args = parser.parse_args()
    # Untracked files under --output are exempt from the dirtiness check, so
    # the output must not be able to point at the sources.
    try:
        Path(args.output).resolve().relative_to((ROOT / "evidence").resolve())
    except ValueError:
        parser.error(f"--output must be under {ROOT / 'evidence'}: {args.output}")

    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    cpus = os.cpu_count() or 1
    if not 0 < args.deadline < float("inf"):
        parser.error("deadline must be finite and positive")
    try:
        wanted = choose_threads(args.threads, args.serial, soft, cpus)
    except ValueError as exc:
        parser.error(str(exc))
    needed = fd_budget(wanted)

    # Provenance is taken BEFORE anything is written: the evidence directory
    # itself, if it sits inside the checkout and is not ignored, would show
    # up as untracked and mark the source dirty by the runner's own doing.
    # Then the rule: evidence certifies a commit, so a dirty source is
    # refused unless the caller says the run is not meant to certify one.
    source_sha, source_dirty = provenance(Path(args.output))
    if source_dirty and not args.allow_dirty:
        print(f"error: the checkout at {source_sha[:12]} has uncommitted changes; "
              "evidence from it certifies no commit. Commit first, or pass --allow-dirty "
              "for a run that is not meant as evidence", file=sys.stderr)
        return 2

    out = Path(args.output)
    # A run writes into an empty directory or none at all. A failed attempt is
    # evidence too - it says what happened - so a repeat gets its own suffix
    # rather than writing over what the last one recorded.
    if out.exists() and any(out.iterdir()):
        print(f"error: {out} is not empty; a retry writes over retained evidence. "
              "Use a fresh --output, and keep the attempt that failed", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="skeg-suite-")
    # A target directory of its own. Test binaries bake env!("CARGO_MANIFEST_DIR")
    # and env!("CARGO") in at compile time; a target shared with another
    # checkout - a review worktree pointing CARGO_TARGET_DIR here - hands this
    # run binaries whose paths belong to a tree that may no longer exist.
    # Measured: three NotFound failures in tests that read the repo or spawn
    # cargo, from four binaries compiled under /private/tmp/skeg-*-verify.
    target = ROOT / "target" / "qualify"
    environment = dict(os.environ, TMPDIR=tmpdir, TMP=tmpdir, TEMP=tmpdir,
                       CARGO_TARGET_DIR=str(target))
    command = ["cargo", "test", "--workspace", "--locked", "--no-fail-fast"]
    if args.profile == "release":
        command.append("--release")
    foreign = foreign_test_binaries(command, environment)
    if foreign:
        print("error: test binaries compiled in another checkout would run here:", file=sys.stderr)
        for path, baked in foreign:
            print(f"  {path.name}: bakes {baked}", file=sys.stderr)
        print(f"remove {target} or the binaries above; a shared target directory is not evidence",
              file=sys.stderr)
        return 2
    command += ["--", f"--test-threads={wanted}"]

    print(f"fixture budget: {wanted} threads need {needed} descriptors "
          f"(unchanged soft limit {soft})", flush=True)

    started = time.monotonic()
    log = out / f"suite-{wanted}-threads.log"
    result = run_bounded(command, environment, log,
                         out / f"suite-{wanted}-threads.timeout.json", args.deadline)
    output = log.read_text(errors="replace")
    elapsed = round(time.monotonic() - started, 1)

    survivors = result["surviving_processes"]
    residue = leftovers(tmpdir)
    passed = sum(int(line.split()[3]) for line in output.splitlines()
                 if line.startswith("test result:"))
    failed = sum(int(line.split()[5]) for line in output.splitlines()
                 if line.startswith("test result:"))

    # The source is read again after the run: a commit or an edit during the
    # minutes the suite takes would otherwise be certified by evidence that
    # names the commit from before it.
    sha_after, dirty_after = provenance(Path(args.output))
    source_changed = sha_after != source_sha or dirty_after != source_dirty

    own_limit = own_limit_report(result.pop("fd_own_limit_observed"), output)
    evidence = {
        **result,
        "fd_own_limit": own_limit,
        "threads": wanted, "profile": args.profile, "elapsed_seconds": elapsed,
        "mode": "serial" if wanted == 1 else "parallel",
        "fd_budget": needed, "fd_soft_limit_before": soft, "fd_soft_limit_raised_to": None,
        "cpus": cpus, "tmpdir": tmpdir, "cargo_target_dir": str(target),
        "tests_passed": passed, "tests_failed": failed,
        "surviving_processes": survivors, "leftover_fixtures": residue,
        "source_sha": source_sha,
        "source_dirty": source_dirty or dirty_after,
        "source_sha_after": sha_after,
        "source_changed_during_run": source_changed,
    }
    (out / f"suite-{wanted}-threads.json").write_text(json.dumps(evidence, indent=2) + "\n")

    print(f"{passed} passed, {failed} failed in {elapsed}s; "
          f"peak {result['fd_peak_observed']} of {needed} descriptors budgeted", flush=True)
    for name, r in own_limit.items():
        seen = ", ".join(f"pid {pid} peak {o['peak']} in {o['samples']} samples"
                         for pid, o in r["processes"].items())
        print(f"own limit {r['limit']}: {name}: {r['status']}" + (f" ({seen})" if seen else ""),
              flush=True)

    problems = []
    if result["exit_code"] != 0:
        problems.append(f"suite exited {result['exit_code']}")
    if result["timed_out"]:
        problems.append("suite exceeded its deadline; see timeout diagnostic")
    if (result["sampler_errors"] or not result["sampler_stopped"]
            or not result["fd_samples"] or not result["fd_peak_observed"]):
        problems.append("FD sampling incomplete")
    if result["remaining_processes"]:
        problems.append("processes remain after cleanup")
    if failed:
        problems.append(f"{failed} tests failed")
    if survivors:
        problems.append(f"{len(survivors)} processes outlived the suite: {survivors}")
    if residue:
        problems.append(f"{len(residue)} fixture directories left in TMPDIR: {residue}")
    if result["fd_peak_observed"] > needed:
        problems.append(f"peak {result['fd_peak_observed']} descriptors exceeded the {needed} budgeted")
    problems.extend(own_limit_overruns(own_limit))
    if source_changed:
        problems.append(f"source changed during the run: {source_sha[:12]} dirty={source_dirty} "
                        f"before, {sha_after[:12]} dirty={dirty_after} after")

    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        print(f"kept {tmpdir} for inspection", file=sys.stderr)
        return 1

    # Empty directory only: never silently discard unexpected fixture evidence.
    Path(tmpdir).rmdir()
    print(f"ok: {wanted} threads, no failures, no survivors, no leftovers", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
