"""Compare the reviewed commits for an allowlisted Extended CI diagnostic."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from ci.verify import PYTEST, ROOT, SERIAL, offline_environment

REPOSITORY = "https://github.com/shmercer/judgmentllm.git"
PROFILE = "issue-183-collector-timeout"
SOURCES = (
    ("base", "2f6b6c3460256d913f917d54220cb546ce0f3590"),
    ("head", "ab413b73e582a5717940f0fc45819db7e8ea158b"),
)
NODE = (
    "tests/test_batch_indexed_source.py::"
    "test_130_members_finish_repeated_same_default_fresh_collects"
)
LOG_BYTES = 8192


def validate_selection(inputs: Mapping[str, str]) -> None:
    if inputs.get("DIAGNOSTIC_MODE") != "diagnostic":
        raise ValueError("Select diagnostic mode to supply source commits.")
    if inputs.get("DIAGNOSTIC_PROFILE") != PROFILE:
        raise ValueError(f"Select the reviewed profile {PROFILE}.")
    if (inputs.get("DIAGNOSTIC_PLATFORM"), inputs.get("DIAGNOSTIC_PYTHON")) != (
        "windows-latest",
        "3.11",
    ):
        raise ValueError(f"{PROFILE} requires windows-latest and Python 3.11.")
    for role, expected in SOURCES:
        supplied = inputs.get(f"DIAGNOSTIC_{role.upper()}_SHA", "")
        if not re.fullmatch(r"[0-9a-f]{40}", supplied):
            raise ValueError(
                f"The {role} must be a full lowercase 40-digit commit SHA."
            )
        if supplied != expected:
            raise ValueError(f"The {role} commit approved for {PROFILE} is {expected}.")


def report(event: str, **fields: str | int | float | None) -> None:
    # Emit one JSON line and prevent legacy GitHub command markers in child output.
    print(
        json.dumps({"event": event, **fields}).replace("##[", r"\u0023#["), flush=True
    )


def run_command(
    command: Sequence[str],
    cwd: Path,
    environment: dict[str, str],
    scratch: Path,
    *,
    timeout: int,
    show_output: bool = False,
) -> None:
    def log_tail() -> None:
        size = output.seek(0, os.SEEK_END)
        output.seek(max(0, size - LOG_BYTES))
        detail = output.read(LOG_BYTES).decode("utf-8", errors="replace")
        for spelling in {str(scratch.parent.parent), scratch.parent.parent.as_posix()}:
            detail = re.sub(re.escape(spelling), "<scratch>", detail, flags=re.I)
        report("command_output", tool=Path(command[0]).name, tail=detail)

    with TemporaryFile(dir=scratch) as output:
        try:
            subprocess.run(
                command,
                cwd=cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=True,
            )
        except subprocess.SubprocessError:
            log_tail()
            raise
        if show_output:
            log_tail()


def run_leg(role: str, sha: str, directory: Path, git: str, uv: str) -> bool:
    started = time.monotonic()
    phase = "checkout"
    outcome = "failed"
    report("leg_started", role=role, commit=sha)
    try:
        source = directory / "s"
        scratch = directory / "t"
        source.mkdir(parents=True)
        scratch.mkdir()
        venv = directory / "v"
        python = venv / "Scripts" / "python.exe"
        environment = offline_environment(
            scratch, python=str(python), cache=str(directory / "c")
        )
        git_config = scratch / "gitconfig"
        git_config.touch()
        git_environment = environment | {
            "GIT_CONFIG_GLOBAL": str(git_config),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ALLOW_PROTOCOL": "https",
        }
        run_command(
            [git, "init", "--template="], source, git_environment, scratch, timeout=30
        )
        run_command(
            [
                git,
                "-c",
                "http.followRedirects=false",
                "fetch",
                "--no-tags",
                "--depth=1",
                REPOSITORY,
                sha,
            ],
            source,
            git_environment,
            scratch,
            timeout=180,
        )
        run_command(
            [git, "checkout", "--detach", sha],
            source,
            git_environment,
            scratch,
            timeout=60,
        )
        actual = subprocess.check_output(
            [git, "rev-parse", "--verify", "HEAD"],
            cwd=source,
            env=git_environment,
            text=True,
            timeout=30,
        ).strip()
        if actual != sha:
            raise ValueError("Checkout did not resolve to the reviewed commit.")
        report(
            "source",
            role=role,
            commit=actual,
            lock_sha256=hashlib.sha256((source / "uv.lock").read_bytes()).hexdigest(),
        )

        phase = "locked sync"
        run_command(
            [
                uv,
                "sync",
                "--locked",
                "--all-extras",
                "--group",
                "dev",
                "--python",
                sys.executable,
                "--no-config",
            ],
            source,
            environment | {"UV_PROJECT_ENVIRONMENT": str(venv), "UV_OFFLINE": "0"},
            scratch,
            timeout=600,
        )

        phase = "pytest"
        test_started = time.monotonic()
        junit = scratch / "result.xml"
        try:
            run_command(
                [
                    str(python),
                    *PYTEST,
                    "-n",
                    "0",
                    "-m",
                    SERIAL,
                    "-o",
                    f"cache_dir={scratch / 'cache'}",
                    "-o",
                    "junit_logging=no",
                    f"--basetemp={scratch / 'p'}",
                    f"--junitxml={junit}",
                    "--tb=short",
                    "--show-capture=no",
                    "--durations=1",
                    NODE,
                ],
                source,
                environment,
                scratch,
                timeout=300,
                show_output=True,
            )
        finally:
            report(
                "pytest_elapsed",
                role=role,
                seconds=round(time.monotonic() - test_started, 2),
            )
        cases = ET.parse(junit).findall(".//testcase")
        if (
            len(cases) != 1
            or cases[0].get("name") != NODE.split("::")[1]
            or any(child.tag in {"skipped", "error", "failure"} for child in cases[0])
        ):
            raise ValueError(
                "Pytest did not record one passing instance of the selected test."
            )
    except subprocess.CalledProcessError as error:
        report("leg_failure", role=role, phase=phase, exit_code=error.returncode)
    except subprocess.TimeoutExpired as error:
        report("leg_failure", role=role, phase=phase, timeout_seconds=error.timeout)
    except OSError as error:
        report(
            "leg_failure",
            role=role,
            phase=phase,
            error_type=type(error).__name__,
            errno=error.errno,
        )
    except ET.ParseError:
        report(
            "leg_failure",
            role=role,
            phase=phase,
            message="Invalid pytest JUnit report.",
        )
    except ValueError as error:
        report("leg_failure", role=role, phase=phase, message=str(error))
    else:
        outcome = "passed"
    report(
        "leg_finished",
        role=role,
        commit=sha,
        outcome=outcome,
        seconds=round(time.monotonic() - started, 2),
    )
    return outcome == "passed"


def main() -> int:
    try:
        validate_selection(os.environ)
    except ValueError as error:
        report("invalid_selection", message=str(error))
        return 2

    if os.name != "nt" or sys.version_info[:2] != (3, 11):
        report(
            "invalid_runner", message=f"{PROFILE} requires Windows with Python 3.11."
        )
        return 2
    git, uv = shutil.which("git"), shutil.which("uv")
    if not git or not uv:
        report("invalid_runner", message="The diagnostic requires Git and uv on PATH.")
        return 2

    control = subprocess.check_output(
        [git, "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True, timeout=30
    ).strip()
    if control != os.environ["GITHUB_WORKFLOW_SHA"]:
        report(
            "invalid_runner",
            message="The control checkout differs from the workflow commit.",
        )
        return 2
    report(
        "runner",
        profile=PROFILE,
        node=NODE,
        repository=REPOSITORY,
        control_commit=control,
        run_id=os.environ["GITHUB_RUN_ID"],
        run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        runner=os.environ.get("RUNNER_NAME"),
        image_os=os.environ.get("ImageOS"),
        image_version=os.environ.get("ImageVersion"),
        architecture=os.environ.get("RUNNER_ARCH"),
        os=platform.platform(),
        python=sys.version,
        executable=sys.executable,
        git=subprocess.check_output(
            [git, "--version"], cwd=ROOT, text=True, timeout=30
        ).strip(),
        uv=subprocess.check_output(
            [uv, "--version"], cwd=ROOT, text=True, timeout=30
        ).strip(),
    )
    drive = Path(os.environ["SystemDrive"] + "\\")
    with TemporaryDirectory(prefix="jllm-", dir=drive) as scratch:
        results = [
            run_leg(role, sha, Path(scratch) / role[0], git, uv)
            for role, sha in SOURCES
        ]
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
