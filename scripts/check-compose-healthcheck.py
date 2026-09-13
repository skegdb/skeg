#!/usr/bin/env python3
"""Gate the image's HEALTHCHECK through the contract operators actually use:
`depends_on: condition: service_healthy`.

Two cases, because one alone proves nothing:
  ready    - the server comes up, the image reports healthy, and a dependent
             service starts, runs its probe and EXITS successfully.
  unready  - the same image and the same check against a server that moved its
             listener: the checks are observed failing, health never reaches
             healthy, and the dependent is never started.

The negative case is evidence only if its container existed and its checks were
seen to fail: an absent container and an absent check answer nothing. A
dependent still running is not a successful probe either - Docker reports
`ExitCode` 0 for a container that has not exited. Both are refused here.

No image is built: a gate certifies the artifact it is given. What it insists
on is that the artifact it certifies is the one it ran - the tag is resolved to
an image ID, the cases run that ID, and every container is checked to be it -
and that the source did not move under the run. With `--require-source-binding`
the image must also carry `org.skegdb.source.sha` equal to this checkout, which
is what binds a receipt to a source tree rather than to a name.
"""
import argparse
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
    entrypoint: ["/bin/bash", "-c", "exec 3<>/dev/tcp/skeg/{probe_port}"]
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


def health_of(project, service="skeg"):
    """The container's health as Docker reports it, or None when it has none."""
    ids = run(
        "docker", "compose", "-p", project, "ps", "-q", service, timeout=60
    ).stdout.split()
    if not ids:
        return None
    return state_of(ids[0]).get("Health", {}).get("Status")


def containers_of(compose, project, service, timeout=60):
    """The ids of a service's containers, the stopped ones included."""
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
        check=False,
        timeout=timeout,
    ).stdout.split()


def case(image, project, work, probe_port, listen_flag, wait_seconds):
    """One compose project up to its observations, then torn down.

    `probe_port` is the port in `SKEG_ADDR`, where the dependent knocks.
    `listen_flag` moves the server's own listener away from it - a flag beats
    the variable - which is how a server the check cannot reach is built out of
    a healthy image.

    Teardown runs whether or not the observations succeeded, and a teardown that
    fails is recorded as a problem rather than dropped: a receipt from a run
    whose containers may survive is not a clean one.
    """
    compose = work / f"{project}.yml"
    command = (
        f'    command: ["--addr", "0.0.0.0:{listen_flag}"]\n' if listen_flag else ""
    )
    compose.write_text(
        COMPOSE.format(image=image, probe_port=probe_port, command=command)
    )
    receipt = {
        "project": project,
        "image_requested": image,
        "probe_port": probe_port,
        "listen_flag": listen_flag,
        "problems": [],
    }
    started = time.monotonic()
    try:
        up = run(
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
            check=False,
            timeout=wait_seconds + 120,
        )
        # `compose up --wait` exits non-zero as soon as a service exits, and the
        # dependent here is one probe that finishes: the code is 1 in BOTH
        # cases, so it discriminates nothing and is recorded, not judged.
        receipt["compose_up_exit"] = up.returncode
        receipt["up_stderr_tail"] = up.stderr.strip().splitlines()[-4:]
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 1)
        receipt["health"] = health_of(project)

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
                f"{project}: teardown failed ({down.returncode}); containers may survive"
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
    # Resolved once: a tag can be moved onto another image between this
    # inspection and the run, so what the cases run is the ID.
    resolved = run(
        "docker", "image", "inspect", "--format", "{{.Id}}", args.image, timeout=60
    ).stdout.strip()
    label = run(
        "docker",
        "image",
        "inspect",
        "--format",
        f'{{{{index .Config.Labels "{SOURCE_LABEL}"}}}}',
        args.image,
        check=False,
        timeout=60,
    ).stdout.strip()
    bound = bool(re.fullmatch(r"[0-9a-f]{40}", label)) and label == before["source_sha"]
    evidence = {
        "image": args.image,
        "image_id": resolved,
        "image_source_label": label,
        "image_source_binding": "proven" if bound else "unproven",
        "source_binding_required": args.require_source_binding,
        **before,
    }

    def finish(problems, code):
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
        return code

    # Refused before a single container starts: a receipt from a tree that
    # matches no commit certifies nothing, whatever the containers then do.
    if before["source_dirty"] and not args.allow_dirty:
        return finish(
            ["the source tree is dirty: nothing here can certify a commit"], 2
        )
    if args.require_source_binding and not bound:
        return finish(
            [
                f"the image does not carry {SOURCE_LABEL}={before['source_sha']}: its "
                f"label reads {label!r}, so it is not provably built from this source"
            ],
            2,
        )

    # Unique per run and owned by it: two gates sharing project names tear down
    # each other's containers and volumes.
    tag = f"{os.getpid()}{secrets.token_hex(3)}"
    with tempfile.TemporaryDirectory(prefix="skeg-compose-gate-") as tmp:
        work = Path(tmp)
        ready = case(
            resolved,
            f"skegready{tag}",
            work,
            probe_port=6379,
            listen_flag=None,
            wait_seconds=180,
        )
        # Same image, same check: the server is told to listen on 6399 while the
        # check probes the 6379 in SKEG_ADDR, which nothing answers.
        unready = case(
            resolved,
            f"skegunready{tag}",
            work,
            probe_port=6379,
            listen_flag=6399,
            wait_seconds=args.unready_wait,
        )
        evidence["ready"] = ready
        evidence["unready"] = unready
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            for name in (f"skegready{tag}.log", f"skegunready{tag}.log"):
                if (work / name).exists():
                    shutil.copy(work / name, out / name)

    problems = judge(ready, unready)
    for receipt, role in ((ready, "ready"), (unready, "unready")):
        for field in ("server_image", "dependent_image"):
            ran = receipt.get(field)
            if ran and ran != resolved:
                problems.append(
                    f"{role} case: {field} is {ran}, not the resolved {resolved}"
                )

    # Read again at the end and kept either way: a source that moved under the
    # run leaves the pair unattributable.
    after = provenance()
    evidence["source_sha_after"] = after["source_sha"]
    evidence["source_dirty_after"] = after["source_dirty"]
    evidence["source_changed_during_run"] = after != before
    if after != before:
        problems.append(
            f"the source changed during the run ({before} -> {after}): this receipt "
            "names no commit"
        )
    return finish(problems, 1 if problems else 0)


if __name__ == "__main__":
    raise SystemExit(main())
