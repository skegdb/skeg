#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate the image's HEALTHCHECK through the contract operators actually use:
`depends_on: condition: service_healthy`.

Two cases, because one alone proves nothing:
  ready    - the server comes up on a port `SKEG_ADDR` does not name (`--addr`
             wins), the image reports healthy anyway because the check reads the
             endpoint the listener recorded, and a dependent service starts,
             runs its probe and EXITS successfully.
  unready  - the same image and the same check with no listener at all: the
             checks are observed failing, health never reaches healthy, and the
             dependent is never started.

The negative case is forced by removing the server, not by making the check
disagree with the server: a check pointed at the wrong endpoint used to be the
bug, and a fix for it would have turned that control green for the right
reason and left the gate with no control at all.

The negative case is evidence only if its container existed and its checks were
seen to fail: an absent container and an absent check answer nothing. A
dependent still running is not a successful probe either - Docker reports
`ExitCode` 0 for a container that has not exited. Both are refused here.

No image is built: a gate certifies the artifact it is given. What it insists
on is that the artifact it certifies is the one it ran - the tag is resolved to
an image ID, the cases run that ID, and every container is checked to be it -
and that the source did not move under the run. With `--require-source-binding`
the image must also carry `org.skegdb.source.sha` equal to this checkout: that
label is what the build DECLARED, not proof that this source produced the
executable, so the executable's digest is recorded beside it for a rebuild to
be compared against.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
SOURCE_LABEL = "org.skegdb.source.sha"


def run(*args, check=True, timeout=300):
    result = subprocess.run(
        args, check=False, capture_output=True, text=True, timeout=timeout
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(args)} exited {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def provenance():
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(ROOT), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()

    return {
        "source_sha": git("rev-parse", "HEAD"),
        "source_dirty": git("status", "--porcelain") != "",
    }


COMPOSE = """services:
  skeg:
    image: {image}
{command}    environment:
      SKEG_ADDR: 0.0.0.0:{probe_port}
      SKEG_ALLOW_UNAUTHENTICATED_NETWORK: "1"
      SKEG_DATA_DIR: /var/lib/skeg
      RUST_LOG: info
  dependent:
    image: {image}
    entrypoint: ["/usr/local/bin/skeg", "healthcheck"]
    environment:
      SKEG_ADDR: skeg:{knock_port}
    depends_on:
      skeg:
        condition: service_healthy
"""


def state_of(container, timeout=60):
    """One container's `.State`, or `{}` when it cannot be read."""
    result = run(
        "docker", "inspect", "--format", "{{json .State}}", container, timeout=timeout
    )
    try:
        return json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        return {}


def image_of(container, timeout=60):
    """The image ID a container actually runs."""
    return run(
        "docker", "inspect", "--format", "{{.Image}}", container, timeout=timeout
    ).stdout.strip()


def health_of(compose, project, service="skeg"):
    """The container's health as Docker reports it, or None when it has none.

    The compose file is named here as in every other command, so the answer
    does not depend on the working directory a caller happens to have.
    """
    ids = run(
        "docker",
        "compose",
        "-f",
        str(compose),
        "-p",
        project,
        "ps",
        "-q",
        service,
        timeout=60,
    ).stdout.split()
    if not ids:
        return None
    return state_of(ids[0]).get("Health", {}).get("Status")


def containers_of(compose, project, service, timeout=60):
    """The ids of a service's containers, the stopped ones included.

    A query that FAILED raises: a daemon that cannot be asked has not told us
    the container is absent, and reading its error as an empty list turns a
    broken observation into "the dependent never started" - which is exactly
    what the negative case is supposed to prove.
    """
    return run(
        "docker",
        "compose",
        "-f",
        str(compose),
        "-p",
        project,
        "ps",
        "-aq",
        service,
        timeout=timeout,
    ).stdout.split()


def executable_digest(image, timeout=120):
    """`(digest, why)` for the server executable inside `image`.

    The file is copied out and hashed here; a copy that failed is
    `None` with the reason, because an empty field would certify nothing while
    looking like evidence.
    """
    made = run("docker", "create", "--network", "none", image, check=False, timeout=timeout)
    if made.returncode != 0:
        return None, f"docker create exited {made.returncode}: {made.stderr.strip()[-200:]}"
    container = made.stdout.strip()
    try:
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "skeg"
            got = run("docker", "cp", f"{container}:/usr/local/bin/skeg", str(copy),
                      check=False, timeout=timeout)
            if got.returncode != 0:
                return None, f"docker cp exited {got.returncode}: {got.stderr.strip()[-200:]}"
            return hashlib.sha256(copy.read_bytes()).hexdigest(), None
    finally:
        run("docker", "rm", container, check=False, timeout=timeout)


def busybox_into(work, timeout=120):
    """A static busybox in `work`: the image itself has nothing that idles."""
    container = run("docker", "create", "busybox:stable-musl", timeout=timeout).stdout.strip()
    try:
        run("docker", "cp", f"{container}:/bin/busybox", str(work / "busybox"), timeout=timeout)
    finally:
        run("docker", "rm", container, check=False, timeout=timeout)
    return (work / "busybox").resolve()


def up_while_watching(argv, compose, project, budget, tail_seconds):
    """Run `compose up` while sampling the server's health once a second.

    Returns what `up` returned and every health status seen, the ones during
    compose's own wait included, plus `tail_seconds` of samples after it gives
    up. `up` is spawned rather than waited on so the sampling covers the window
    from the moment the containers exist.
    """
    seen = set()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + budget
    try:
        while proc.poll() is None and time.monotonic() < deadline:
            seen.add(health_of(compose, project))
            time.sleep(1)
        if proc.poll() is None:
            proc.kill()
        out, err = proc.communicate(timeout=60)
    except BaseException:
        proc.kill()
        proc.communicate(timeout=60)
        raise
    tail = time.monotonic() + tail_seconds
    while time.monotonic() < tail:
        seen.add(health_of(compose, project))
        time.sleep(1)
    return subprocess.CompletedProcess(argv, proc.returncode, out, err), seen


def case(
    image,
    project,
    work,
    probe_port,
    listen_flag,
    wait_seconds,
    *,
    idle=False,
    watch_seconds=20,
    into=None,
):
    """One compose project up to its observations, then torn down.

    `probe_port` is the port in `SKEG_ADDR`. `listen_flag`, when given, is where
    the server is told to listen instead - a flag beats the variable - and the
    dependent then knocks there: a check that still reports healthy is reading
    the endpoint the listener recorded rather than the one the environment
    names. `idle` replaces the server with a process that holds the container
    open and listens on nothing, which is the forced negative control.

    Teardown runs whether or not the observations succeeded, and a teardown that
    fails is recorded as a problem rather than dropped: a receipt from a run
    whose containers may survive is not a clean one. `into`, when given, is the
    dict this fills, so a caller still holds the partial observations - the
    teardown's outcome above all - if this raises.
    """
    compose = work / f"{project}.yml"
    if idle:
        # Same image, same health check, nothing listening: the container stays
        # up so the check runs and is seen to fail.
        command = (
            '    entrypoint: ["/busybox", "sleep", "600"]\n'
            f'    volumes: ["{busybox_into(work)}:/busybox:ro"]\n'
        )
    elif listen_flag:
        command = f'    command: ["--addr", "0.0.0.0:{listen_flag}"]\n'
    else:
        command = ""
    compose.write_text(
        COMPOSE.format(
            image=image,
            probe_port=probe_port,
            knock_port=listen_flag or probe_port,
            command=command,
        )
    )
    receipt = into if into is not None else {}
    receipt.update(
        {
            "project": project,
            "image_requested": image,
            "probe_port": probe_port,
            "listen_flag": listen_flag,
            "idle_server": idle,
            "problems": receipt.get("problems", []),
        }
    )
    started = time.monotonic()
    try:
        argv = [
            "docker",
            "compose",
            "-f",
            str(compose),
            "-p",
            project,
            "up",
            "--detach",
            "--wait",
            f"--wait-timeout={wait_seconds}",
        ]
        if idle:
            # "Never healthy" is a claim about the whole window, so the watch
            # starts with the containers rather than after compose gives up:
            # `up --wait` blocks for the whole timeout, and a sample taken only
            # afterwards could not see a status that came and went.
            up, seen = up_while_watching(
                argv, compose, project, wait_seconds + watch_seconds, watch_seconds
            )
            receipt["observed_health"] = sorted(x for x in seen if x is not None)
            receipt["observed_health_seconds"] = round(time.monotonic() - started, 1)
        else:
            up = run(*argv, check=False, timeout=wait_seconds + 120)
        # `compose up --wait` exits non-zero as soon as a service exits, and the
        # dependent here is one probe that finishes: the code is 1 in BOTH
        # cases, so it discriminates nothing and is recorded, not judged.
        receipt["compose_up_exit"] = up.returncode
        receipt["up_stderr_tail"] = up.stderr.strip().splitlines()[-4:]
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 1)
        receipt["health"] = health_of(compose, project)
        if idle:
            observed = set(receipt.get("observed_health") or [])
            observed.add(receipt["health"])
            receipt["observed_health"] = sorted(x for x in observed if x is not None)

        server = containers_of(compose, project, "skeg")
        if server:
            state = state_of(server[0])
            health = state.get("Health") or {}
            log = health.get("Log") or []
            receipt["server_status"] = state.get("Status")
            receipt["server_image"] = image_of(server[0])
            receipt["failing_checks"] = sum(
                1 for entry in log if entry.get("ExitCode") not in (0, None)
            )
            receipt["passing_checks"] = sum(
                1 for entry in log if entry.get("ExitCode") == 0
            )
            receipt["failing_streak"] = health.get("FailingStreak")
            # The history, not only the verdict: "never healthy" is a claim
            # about the checks that ran, and a final status cannot carry it.
            receipt["health_log"] = [
                {
                    "exit_code": entry.get("ExitCode"),
                    "output": (entry.get("Output") or "").strip()[:200],
                }
                for entry in log[-5:]
            ]
        else:
            receipt["server_status"] = "absent"
            receipt["failing_checks"] = 0
            receipt["passing_checks"] = 0

        dependent = containers_of(compose, project, "dependent")
        if dependent:
            state = state_of(dependent[0])
            receipt["dependent_status"] = state.get("Status")
            receipt["dependent_exit"] = state.get("ExitCode")
            receipt["dependent_image"] = image_of(dependent[0])
            receipt["dependent_started"] = str(state.get("StartedAt", "")).startswith(
                "2"
            )
            receipt["dependent_finished"] = str(state.get("FinishedAt", "")).startswith(
                "2"
            )
        else:
            receipt["dependent_status"] = "absent"
            receipt["dependent_started"] = False
            receipt["dependent_finished"] = False

        logs = run(
            "docker",
            "compose",
            "-f",
            str(compose),
            "-p",
            project,
            "logs",
            "--no-color",
            check=False,
            timeout=60,
        )
        (work / f"{project}.log").write_text(logs.stdout + logs.stderr)
    finally:
        # The teardown reports its own failure and never raises: an exception
        # from here would replace whatever ended the run, and that first error
        # is the one worth reading.
        try:
            down = run(
                "docker",
                "compose",
                "-f",
                str(compose),
                "-p",
                project,
                "down",
                "--volumes",
                "--timeout",
                "30",
                check=False,
                timeout=180,
            )
            receipt["cleanup_exit"] = down.returncode
            if down.returncode != 0:
                receipt["cleanup_error"] = down.stderr.strip()[-400:]
                receipt["problems"].append(
                    f"{project}: teardown failed ({down.returncode}); containers may "
                    "survive"
                )
        except Exception as why:  # noqa: BLE001 - reported, never raised
            receipt["cleanup_exit"] = None
            receipt["cleanup_error"] = f"{type(why).__name__}: {why}"
            receipt["problems"].append(
                f"{project}: teardown could not run ({type(why).__name__}); containers "
                "may survive"
            )
    return receipt


def judge(ready, unready):
    """Everything wrong with a pair of receipts."""
    problems = list(ready.get("problems", [])) + list(unready.get("problems", []))

    if ready.get("health") != "healthy":
        problems.append(
            f"ready case: health is {ready.get('health')!r}, want 'healthy'"
        )
    if not ready.get("dependent_started"):
        problems.append("ready case: the dependent service never started")
    # A container that has not exited carries ExitCode 0: a probe is evidence
    # only once it has completed.
    if ready.get("dependent_status") != "exited":
        problems.append(
            f"ready case: the dependent is {ready.get('dependent_status')!r}, not a "
            "completed probe"
        )
    if ready.get("dependent_exit") != 0:
        problems.append(
            f"ready case: the dependent could not reach the server "
            f"(exit {ready.get('dependent_exit')})"
        )

    # A negative control has to have existed, and its checks have to have been
    # seen failing: an absent container answers nothing at all.
    if unready.get("health") is None or unready.get("server_status") == "absent":
        problems.append(
            "unready case: no live container with a health check, so nothing was "
            "controlled against"
        )
    elif unready.get("health") == "healthy":
        problems.append("unready case: a server nothing can reach reported healthy")
    elif unready.get("health") != "unhealthy" and not (
        unready.get("failing_checks") or unready.get("failing_streak")
    ):
        problems.append(
            f"unready case: health is {unready.get('health')!r} and no failing check "
            "was observed, which does not show the probe failing"
        )
    # A check that succeeded even once contradicts the case: the history is
    # collected to be read, and Docker keeps only the last few entries, so
    # health is sampled through the window as well.
    passing = unready.get("passing_checks") or sum(
        1 for entry in unready.get("health_log") or [] if entry.get("exit_code") == 0
    )
    if passing:
        problems.append(
            f"unready case: {passing} health check(s) succeeded, so the server was "
            "reachable at least once"
        )
    if "healthy" in (unready.get("observed_health") or []):
        problems.append(
            "unready case: health was observed reaching 'healthy' during the window"
        )
    if unready.get("dependent_started"):
        problems.append("unready case: the dependent started before health")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="the image tag to certify")
    ap.add_argument("--output", help="directory for the evidence; must be empty")
    ap.add_argument(
        "--unready-wait",
        type=int,
        default=45,
        help="how long the unready case waits before its checks are read",
    )
    ap.add_argument(
        "--unready-watch",
        type=int,
        default=20,
        help="how long health is sampled in the negative case after compose gives up",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run over uncommitted changes; the receipt then certifies no commit",
    )
    ap.add_argument(
        "--require-source-binding",
        action="store_true",
        help=(
            f"refuse an image whose {SOURCE_LABEL} label does not name this "
            "checkout's commit"
        ),
    )
    args = ap.parse_args()

    if shutil.which("docker") is None:
        raise SystemExit("docker is not on PATH; this gate needs a Docker host")
    out = Path(args.output) if args.output else None
    if out is not None and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: evidence is never overwritten")

    before = provenance()
    evidence = {"image": args.image, "declaration_required": args.require_source_binding}
    evidence.update(before)

    def finish(problems, code=None):
        """The one exit: final provenance, then the receipt, then the verdict.

        Everything the run learned goes out through here - a refusal before any
        container, a collection that failed, a pair of cases, a Docker call that
        raised - because a gate that fails without a receipt is a directory that
        looks like it was never run.
        """
        after = provenance()
        evidence["source_sha_after"] = after["source_sha"]
        evidence["source_dirty_after"] = after["source_dirty"]
        evidence["source_changed_during_run"] = after != before
        if after != before:
            problems = [
                *problems,
                f"the source changed during the run ({before} -> {after}): this "
                "receipt names no commit",
            ]
        evidence["problems"] = problems
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "compose-healthcheck.json").write_text(
                json.dumps(evidence, indent=2) + "\n"
            )
        print(json.dumps(evidence, indent=2))
        for problem in problems:
            print(f"FAIL {problem}")
        if not problems:
            print("ok: healthy gates the dependent, unhealthy holds it back")
        if code is not None:
            return code
        return 1 if problems else 0

    # First, and before anything is started: a receipt from a tree that matches
    # no commit certifies nothing, whatever a container would then do.
    if before["source_dirty"] and not args.allow_dirty:
        return finish(
            ["the source tree is dirty: nothing here can certify a commit"], 2
        )

    # Unique per run and owned by it: two gates sharing project names tear down
    # each other's containers and volumes.
    tag = f"{os.getpid()}{secrets.token_hex(3)}"
    partial = {"ready": {}, "unready": {}}
    problems = []
    try:
        # Resolved once: a tag can be moved onto another image between this
        # inspection and the run, so what the cases run is the ID.
        resolved = run(
            "docker", "image", "inspect", "--format", "{{.Id}}", args.image, timeout=60
        ).stdout.strip()
        evidence["image_id"] = resolved
        # Read off the resolved ID, never the tag: between the two reads a tag
        # can be moved, which would attach one image's declaration to another's
        # run. And a label is what the build DECLARED, not proof that this
        # source produced that executable: the executable's digest is recorded
        # next to it so a rebuild can be compared against what ran.
        label = run(
            "docker",
            "image",
            "inspect",
            "--format",
            f'{{{{index .Config.Labels "{SOURCE_LABEL}"}}}}',
            resolved,
            check=False,
            timeout=60,
        ).stdout.strip()
        bound = (
            bool(re.fullmatch(r"[0-9a-f]{40}", label))
            and label == before["source_sha"]
        )
        evidence["image_source_declaration"] = label
        evidence["image_source_declaration_matches_checkout"] = bound
        if args.require_source_binding and not bound:
            return finish(
                [
                    f"the image does not declare {SOURCE_LABEL}="
                    f"{before['source_sha']}: its label reads {label!r}, so this "
                    "receipt cannot name a source at all"
                ],
                2,
            )
        digest, why = executable_digest(resolved)
        evidence["executable_sha256"] = digest
        if why:
            evidence["executable_sha256_error"] = why
        # The digest is the one number a later rebuild can be compared against,
        # so no digest is no receipt - whatever the run was asked to certify.
        if digest is None:
            problems.append(f"the image's executable could not be hashed: {why}")

        ready, unready = run_cases(resolved, tag, args, out, into=partial)
        evidence["ready"], evidence["unready"] = ready, unready
        problems += judge(ready, unready)
        for receipt, role in ((ready, "ready"), (unready, "unready")):
            for field in ("server_image", "dependent_image"):
                ran = receipt.get(field)
                if ran and ran != resolved:
                    problems.append(
                        f"{role} case: {field} is {ran}, not the resolved {resolved}"
                    )
    except Exception as why:  # noqa: BLE001 - any failure still owes a receipt
        # A Docker call that times out or a daemon that goes away ends the run.
        # What the cases had already observed - the teardown's outcome above all
        # - is kept: it says whether containers were left behind.
        evidence["error"] = f"{type(why).__name__}: {why}"
        evidence.setdefault("ready", partial["ready"])
        evidence.setdefault("unready", partial["unready"])
        problems.append(f"the run did not complete: {type(why).__name__}: {why}")
    return finish(problems)


def run_cases(resolved, tag, args, out, into=None):
    """The two compose cases, and the logs they leave in the evidence.

    `into`, when given, holds each case's receipt as it is filled, so a caller
    still has the partial observations if a case raises.

    With an output directory the cases write their compose file and their log
    straight into it: copying afterwards lost the first case's log whenever the
    second one raised, and the files are evidence in their own right.
    """
    into = into if into is not None else {}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        return in_cases(resolved, tag, args, out, into)
    with tempfile.TemporaryDirectory(prefix="skeg-compose-gate-") as tmp:
        return in_cases(resolved, tag, args, Path(tmp), into)


def in_cases(resolved, tag, args, work, into):
    """[`run_cases`] once the directory the cases write into is decided."""
    # The listener is moved off SKEG_ADDR's port on purpose: healthy here
    # means the check followed the endpoint the server recorded.
    ready = case(
        resolved,
        f"skegready{tag}",
        work,
        probe_port=6379,
        listen_flag=6399,
        wait_seconds=180,
        into=into.setdefault("ready", {}),
    )
    # Nothing listening, so the check has nothing to reach.
    unready = case(
        resolved,
        f"skegunready{tag}",
        work,
        probe_port=6379,
        listen_flag=None,
        wait_seconds=args.unready_wait,
        idle=True,
        watch_seconds=args.unready_watch,
        into=into.setdefault("unready", {}),
    )
    return ready, unready


if __name__ == "__main__":
    raise SystemExit(main())
