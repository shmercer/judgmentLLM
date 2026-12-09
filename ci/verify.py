"""Run JudgmentLLM's offline verification lanes using the locked interpreter."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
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

COVERAGE = ("--cov=judgmentllm", "--cov-branch", "--cov-report=")
COVERAGE_REPORT = ("-m", "coverage", "report", "--fail-under=85")


def offline_environment(
    scratch: Path, *, python: str = sys.executable, cache: str | None = None
) -> dict[str, str]:
    """Keep inherited credentials, test options and coverage data out of children."""
    if cache is None:
        cache = subprocess.check_output(
            ["uv", "cache", "dir"], cwd=ROOT, text=True
        ).strip()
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
        "PATH": str(Path(python).parent) + os.pathsep + environment.get("PATH", ""),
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


def merge_coverage(output: Path, inputs: Sequence[Path]) -> None:
    from coverage import CoverageData
    from coverage.exceptions import DataError

    merged = CoverageData(basename=str(output))
    for path in inputs:
        if not path.is_file() or not path.stat().st_size:
            raise DataError(f"Missing or empty coverage input: {path}")
        data = CoverageData(basename=str(path))
        data.read()
        if not data.has_arcs() or not any(
            data.arcs(filename) for filename in data.measured_files()
        ):
            raise DataError(f"Coverage input has no measured branches: {path}")
        merged.update(data)
    merged.write()


def verify(
    lane: str,
    workers: int,
    coverage_files: Sequence[Path] = (),
    *,
    shard: int | None = None,
) -> int:
    from coverage.exceptions import DataError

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

        def ordinary(*options: str) -> None:
            if shard is not None:
                options = (
                    *options,
                    "-p",
                    "ci.pytest_shard",
                    "--ordinary-shard",
                    str(shard),
                )
            pytest(
                "ordinary",
                ORDINARY,
                "-n",
                str(workers),
                "--dist",
                "worksteal",
                *options,
            )

        def serial(*options: str) -> None:
            pytest("serial", SERIAL, "-n", "0", *options)

        try:
            if lane == "standard":
                ordinary(*COVERAGE)
                serial(*COVERAGE, "--cov-append")
                run(sys.executable, *COVERAGE_REPORT)
            elif lane == "python":
                ordinary()
                serial()
            elif lane == "python-ordinary":
                ordinary()
            elif lane == "python-serial":
                serial()
            elif lane in ("ordinary", "serial"):
                partition = ordinary if lane == "ordinary" else serial
                partition(*COVERAGE)
                shutil.copyfile(environment["COVERAGE_FILE"], coverage_files[0])
            elif lane == "report":
                merge_coverage(Path(environment["COVERAGE_FILE"]), coverage_files)
                run(sys.executable, *COVERAGE_REPORT)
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
        except DataError as error:
            print(error, file=sys.stderr)
            return 1
        except subprocess.CalledProcessError as error:
            return error.returncode if error.returncode > 0 else 128 - error.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lane",
        choices=(
            "standard",
            "python",
            "python-ordinary",
            "python-serial",
            "r",
            "resources",
            "ordinary",
            "serial",
            "report",
        ),
    )
    parser.add_argument(
        "--coverage-file",
        type=Path,
        action="append",
        default=[],
        help="Output for ordinary/serial or one of three inputs for report.",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--shard", type=int, choices=(1, 2), help="Hosted ordinary shard."
    )
    args = parser.parse_args()
    if args.shard is not None and args.lane not in ("ordinary", "python-ordinary"):
        parser.error("--shard requires the ordinary or python-ordinary lane")
    coverage_count = {"ordinary": 1, "serial": 1, "report": 3}.get(args.lane, 0)
    coverage_files = [path.resolve() for path in args.coverage_file]
    if (
        len(set(coverage_files)) != coverage_count
        or len(coverage_files) != coverage_count
    ):
        parser.error(
            f"{args.lane} requires {coverage_count} distinct --coverage-file paths"
        )
    return verify(args.lane, args.workers, coverage_files, shard=args.shard)


if __name__ == "__main__":
    raise SystemExit(main())
