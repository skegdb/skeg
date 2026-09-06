#!/usr/bin/env python3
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

Beyond the budget it collects what a hang or a leak would need: peak
descriptors per process, surviving process-group members, and leftover
fixture directories in a TMPDIR owned by this run alone. Processes that
leave the process group (even within the same session) are outside this
detector's coverage.
"""
import argparse
import json
import os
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

ROOT = Path(__file__).resolve().parent.parent


def fd_budget(threads):
    """Descriptors this many test threads need, safety factor included."""
    return FD_SOCKET_STRESS + (FD_FIXED_COST + FD_PER_THREAD * threads) * FD_SAFETY_FACTOR


def threads_within(limit):
    """The most test threads `limit` descriptors can carry (possibly zero)."""
    room = (limit - FD_SOCKET_STRESS) // FD_SAFETY_FACTOR - FD_FIXED_COST
    return max(0, room // FD_PER_THREAD)


def choose_threads(requested, serial, soft, cpus):
    import resource
    if requested < 0 or (serial and requested not in (0, 1)):
        raise ValueError("invalid or conflicting thread count")
    capacity = cpus if soft == resource.RLIM_INFINITY else threads_within(soft)
    wanted = 1 if serial else (requested or min(cpus, capacity))
    if wanted < 1 or (soft != resource.RLIM_INFINITY and fd_budget(wanted) > soft):
        raise ValueError(f"FD soft limit {soft} cannot carry the requested fixture budget")
    return wanted


def open_fds(pid):
    """Open descriptors held by `pid`, or None if it cannot be inspected."""
    proc_fd = Path(f"/proc/{pid}/fd")
    if sys.platform == "linux":
        try:
            return len(list(proc_fd.iterdir()))
        except OSError:
            return None
    listed = subprocess.run(["lsof", "-nP", "-p", str(pid), "-Ff"],
                            capture_output=True, text=True, timeout=3)
    if listed.returncode != 0:
        return None
    # lsof also reports cwd, txt and mapped files, which are not descriptors.
    return len({line[1:] for line in listed.stdout.splitlines()
                if line.startswith("f") and line[1:].isdigit()})


def group_processes(pgid):
    listed = subprocess.run(["ps", "-Ao", "pid=,pgid=,stat=,comm="],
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
                "fd_samples": sampler.samples, "sampler_errors": sampler.errors,
                "sampler_stopped": not sampler.is_alive()}


class Sampler(threading.Thread):
    """Track peak descriptors and surviving children while the suite runs."""

    def __init__(self, parent_pid, interval=2.0):
        super().__init__(daemon=True)
        self.parent_pid = parent_pid
        self.interval = interval
        self.peak_fd = 0
        self.peak_pid = None
        self.samples = 0
        self.errors = []
        self.stopped = threading.Event()

    def descendants(self):
        return list(group_processes(self.parent_pid))

    def run(self):
        while not self.stopped.wait(self.interval):
            try:
                for pid in self.descendants():
                    if self.stopped.is_set():
                        break
                    count = open_fds(pid)
                    if count is not None and count > self.peak_fd:
                        self.peak_fd, self.peak_pid = count, pid
                self.samples += 1
            except (OSError, subprocess.SubprocessError) as exc:
                self.errors.append(str(exc))
                return


def leftovers(tmpdir):
    """Fixture directories still in our private TMPDIR once the suite is done."""
    return sorted(p.name for p in Path(tmpdir).iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=0,
                        help="test threads; default: the most the FD limit allows, capped at CPUs")
    parser.add_argument("--serial", action="store_true", help="one test thread (the pre-push shape)")
    parser.add_argument("--output", default="evidence/parallel-suite", help="where the evidence goes")
    parser.add_argument("--profile", default="release", choices=("debug", "release"))
    parser.add_argument("--deadline", type=float, default=1800,
                        help="suite deadline in seconds, including compilation")
    args = parser.parse_args()

    import resource
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    cpus = os.cpu_count() or 1
    if not 0 < args.deadline < float("inf"):
        parser.error("deadline must be finite and positive")
    try:
        wanted = choose_threads(args.threads, args.serial, soft, cpus)
    except ValueError as exc:
        parser.error(str(exc))
    needed = fd_budget(wanted)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="skeg-suite-")
    environment = dict(os.environ, TMPDIR=tmpdir, TMP=tmpdir, TEMP=tmpdir)
    command = ["cargo", "test", "--workspace", "--locked", "--no-fail-fast"]
    if args.profile == "release":
        command.append("--release")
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

    evidence = {
        **result,
        "threads": wanted, "profile": args.profile, "elapsed_seconds": elapsed,
        "mode": "serial" if wanted == 1 else "parallel",
        "fd_budget": needed, "fd_soft_limit_before": soft, "fd_soft_limit_raised_to": None,
        "cpus": cpus, "tmpdir": tmpdir,
        "tests_passed": passed, "tests_failed": failed,
        "surviving_processes": survivors, "leftover_fixtures": residue,
        "source_sha": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                     capture_output=True, text=True, check=True, timeout=3).stdout.strip(),
        "source_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, check=True, timeout=3).stdout.strip()),
    }
    (out / f"suite-{wanted}-threads.json").write_text(json.dumps(evidence, indent=2) + "\n")

    print(f"{passed} passed, {failed} failed in {elapsed}s; "
          f"peak {result['fd_peak_observed']} of {needed} descriptors budgeted", flush=True)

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
