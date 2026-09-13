#!/usr/bin/env python3
"""Gate the image's HEALTHCHECK through the contract operators actually use:
`depends_on: condition: service_healthy`.

Two cases, because one alone proves nothing:
  ready    - the server comes up, the image reports healthy, and a dependent
             service starts and reaches it.
  unready  - the same image with a health check aimed at a port nothing
             listens on never becomes healthy, and the dependent never starts.

Without the second case a check that always answers "healthy" would pass the
first. No image is built here: a gate certifies the artifact it is given.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent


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


def health_of(project, service="skeg"):
    """The container's health as Docker reports it, or None when it has none."""
    ids = run(
        "docker", "compose", "-p", project, "ps", "-q", service, timeout=60
    ).stdout.split()
    if not ids:
        return None
    state = json.loads(
        run(
            "docker", "inspect", "--format", "{{json .State}}", ids[0], timeout=60
        ).stdout
    )
    return state.get("Health", {}).get("Status")


def case(image, project, work, probe_port, listen_flag, wait_seconds):
    """One compose project up to its verdict.

    `probe_port` is the port in `SKEG_ADDR`, which is what the image's health
    check probes and where the dependent knocks. `listen_flag` moves the
    server's own address away from it - a flag beats the variable - which is
    how a server nothing can reach is built out of a healthy image.
    """
    compose = work / f"{project}.yml"
    command = (
        f'    command: ["--addr", "0.0.0.0:{listen_flag}"]\n' if listen_flag else ""
    )
    compose.write_text(
        COMPOSE.format(image=image, probe_port=probe_port, command=command)
    )
    started = time.monotonic()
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
    receipt = {
        "project": project,
        "compose_up_exit": up.returncode,
        "health": health_of(project),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "up_stderr_tail": up.stderr.strip().splitlines()[-4:],
    }
    dependent = run(
        "docker", "compose", "-p", project, "ps", "-aq", "dependent", timeout=60
    ).stdout.split()
    if dependent:
        state = json.loads(
            run(
                "docker",
                "inspect",
                "--format",
                "{{json .State}}",
                dependent[0],
                timeout=60,
            ).stdout
        )
        receipt["dependent_status"] = state.get("Status")
        receipt["dependent_exit"] = state.get("ExitCode")
        receipt["dependent_started"] = state.get("StartedAt", "").startswith("2")
    else:
        receipt["dependent_status"] = "absent"
        receipt["dependent_started"] = False
    logs = run("docker", "compose", "-p", project, "logs", "--no-color", timeout=60)
    (work / f"{project}.log").write_text(logs.stdout + logs.stderr)
    run(
        "docker",
        "compose",
        "-p",
        project,
        "down",
        "--volumes",
        "--timeout",
        "30",
        check=False,
        timeout=180,
    )
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="the image tag to certify")
    ap.add_argument("--output", help="directory for the evidence; must be empty")
    ap.add_argument(
        "--unready-wait",
        type=int,
        default=45,
        help="how long the unready case waits before it is called unhealthy",
    )
    args = ap.parse_args()

    if shutil.which("docker") is None:
        raise SystemExit("docker is not on PATH; this gate needs a Docker host")
    out = Path(args.output) if args.output else None
    if out is not None and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: evidence is never overwritten")

    evidence = {
        "image": args.image,
        "image_id": run(
            "docker", "image", "inspect", "--format", "{{.Id}}", args.image, timeout=60
        ).stdout.strip(),
        **provenance(),
    }
    with tempfile.TemporaryDirectory(prefix="skeg-compose-gate-") as tmp:
        work = Path(tmp)
        ready = case(
            args.image,
            "skegready",
            work,
            probe_port=6379,
            listen_flag=None,
            wait_seconds=180,
        )
        # Same image, same check: the server is told to listen on 6399 while
        # the check probes the 6379 in SKEG_ADDR, which nothing answers.
        unready = case(
            args.image,
            "skegunready",
            work,
            probe_port=6379,
            listen_flag=6399,
            wait_seconds=args.unready_wait,
        )
        evidence["ready"] = ready
        evidence["unready"] = unready
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            for name in ("skegready.log", "skegunready.log"):
                if (work / name).exists():
                    shutil.copy(work / name, out / name)

    problems = []
    if ready["health"] != "healthy":
        problems.append(f"ready case: health is {ready['health']!r}, want 'healthy'")
    # `compose up --wait` exits non-zero as soon as a service exits, and the
    # dependent here is one probe that finishes: the code is 1 in BOTH cases,
    # so it discriminates nothing and is recorded rather than judged. What the
    # contract needs is below: healthy first, then the dependent runs and
    # reaches the server.
    if not ready["dependent_started"]:
        problems.append("ready case: the dependent service never started")
    if ready.get("dependent_exit") != 0:
        problems.append(
            f"ready case: the dependent could not reach the server "
            f"(exit {ready.get('dependent_exit')})"
        )
    if unready["health"] == "healthy":
        problems.append("unready case: a server nothing can reach reported healthy")
    if unready["dependent_started"]:
        problems.append("unready case: the dependent started before health")

    evidence["problems"] = problems
    if out is not None:
        (out / "compose-healthcheck.json").write_text(
            json.dumps(evidence, indent=2) + "\n"
        )
    print(json.dumps(evidence, indent=2))
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print("ok: healthy gates the dependent, unhealthy holds it back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
