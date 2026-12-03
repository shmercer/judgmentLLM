"""Run JudgmentLLM's offline verification lanes using the locked interpreter."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ORDINARY = "not serial and not resource and not r_interop"
SERIAL = "serial and not resource and not r_interop"
PYTEST = (
    "-m",
    "pytest",
    "-ra",
    "-Werror::ResourceWarning",
    "-Werror::pytest.PytestUnraisableExceptionWarning",
)


def offline_environment(scratch: Path) -> dict[str, str]:
    """Keep inherited credentials, test options and coverage data out of children."""
    cache = subprocess.check_output(["uv", "cache", "dir"], cwd=ROOT, text=True).strip()
    keys = (
        "PATH",
        "SystemRoot",
        "WINDIR",
        "LANG",
        "LC_ALL",
        "R_LIBS",
        "R_LIBS_USER",
        "GITHUB_ACTIONS",
    )
    environment = {key: os.environ[key] for key in keys if key in os.environ}
    home = scratch / "home"
    home.mkdir()
    return {
        **environment,
        "PATH": str(Path(sys.executable).parent)
        + os.pathsep
        + environment.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "APPDATA": str(home / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "TMPDIR": str(scratch),
        "TEMP": str(scratch),
        "TMP": str(scratch),
        "UV_CACHE_DIR": cache,
        "UV_OFFLINE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "JUDGMENTLLM_REQUIRE_NATIVE_SDK_PROBES": "1",
        "JUDGMENTLLM_R_STRICT": "1",
        "COVERAGE_FILE": str(scratch / ".coverage"),
    }


def verify(lane: str, workers: int) -> int:
    with TemporaryDirectory(prefix="jllm-") as directory:
        scratch = Path(directory).resolve()
        environment = offline_environment(scratch)

        def run(*command: str) -> None:
            print("+", subprocess.list2cmdline(command), flush=True)
            subprocess.run(command, cwd=ROOT, env=environment, check=True)

        def pytest(name: str, marker: str, *options: str) -> None:
            run(
                sys.executable,
                *PYTEST,
                "-m",
                marker,
                "-o",
                f"cache_dir={scratch / 'cache'}",
                f"--basetemp={scratch / name}",
                *options,
            )

        try:
            if lane in ("standard", "python"):
                coverage = ("--cov=judgmentllm", "--cov-branch", "--cov-report=")
                ordinary_options = ("-n", str(workers), "--dist", "worksteal")
                if lane == "standard":
                    pytest("ordinary", ORDINARY, *ordinary_options, *coverage)
                    pytest("serial", SERIAL, "-n", "0", *coverage, "--cov-append")
                    run(sys.executable, "-m", "coverage", "report", "--fail-under=85")
                else:
                    pytest("ordinary", ORDINARY, *ordinary_options)
                    pytest("serial", SERIAL, "-n", "0")
            elif lane == "r":
                run(
                    "Rscript",
                    "--vanilla",
                    "-e",
                    'stopifnot(requireNamespace("jsonlite", quietly=TRUE))',
                )
                pytest("r", "r_interop and not resource", "-n", "0")
                run(
                    sys.executable,
                    "scripts/cli_lifecycle_r_gate.py",
                    "--output",
                    str(scratch / "cli-r"),
                )
            else:
                pytest("resource", "resource", "-n", "0")
        except subprocess.CalledProcessError as error:
            return error.returncode if error.returncode > 0 else 128 - error.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("standard", "python", "r", "resources"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    return verify(args.lane, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
