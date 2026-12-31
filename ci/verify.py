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
    home.mkdir(mode=0o700)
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
    shard_count: int = 2,
    serial_group: str | None = None,
    case_timings: Path | None = None,
) -> int:
    from coverage.exceptions import DataError

    with TemporaryDirectory(prefix="jllm-") as directory:
        scratch = Path(directory).resolve()
        environment = offline_environment(scratch)

        def run(*command: str, child_env: dict[str, str] | None = None) -> None:
            print("+", subprocess.list2cmdline(command), flush=True)
            subprocess.run(
                command,
                cwd=ROOT,
                env=environment if child_env is None else child_env,
                check=True,
            )

        def pytest(name: str, marker: str, *options: str) -> None:
            if case_timings is not None:
                case_timings.mkdir(parents=True, exist_ok=True)
                report_name = f"{name}-{shard}" if shard is not None else name
                options = (
                    *options,
                    "--durations=25",
                    f"--junitxml={case_timings / (report_name + '.xml')}",
                )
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
                    "--ordinary-shard-count",
                    str(shard_count),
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
            if serial_group is not None:
                options = (
                    *options,
                    "-p",
                    "ci.pytest_shard",
                    "--serial-group",
                    serial_group,
                )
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
            elif lane in ("managed", "managed-coverage"):
                run(
                    sys.executable,
                    "-c",
                    "from judgmentllm.persistence.authority_runtime import require_authority_runtime; "
                    "print(require_authority_runtime().profile_id)",
                )
                pytest(
                    "managed",
                    "not resource and not r_interop",
                    "-n",
                    "0",
                    *COVERAGE,
                    "tests/test_gemini_cache_batch.py",
                    *(
                        str(path)
                        for path in sorted(ROOT.glob("tests/test_managed*.py"))
                    ),
                )
                measured = Path(environment["COVERAGE_FILE"])
                if lane == "managed-coverage":
                    combined = scratch / "combined-serial.data"
                    merge_coverage(combined, (coverage_files[0], measured))
                    measured = combined
                shutil.copyfile(measured, coverage_files[0])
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
                wheel_python = os.environ.get("JUDGMENTLLM_R_CONSOLE_PYTHON")
                if not wheel_python:
                    wheel_env = scratch / "r-wheel"
                    run(
                        "uv",
                        "sync",
                        "--offline",
                        "--locked",
                        "--no-editable",
                        "--all-extras",
                        "--group",
                        "dev",
                        "--python",
                        sys.executable,
                        child_env={
                            **environment,
                            "UV_PROJECT_ENVIRONMENT": str(wheel_env),
                        },
                    )
                    wheel_python = str(
                        wheel_env
                        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                    )
                wheel_python = str(Path(wheel_python).absolute())
                console = Path(wheel_python).with_name(
                    "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
                )
                run(str(console), "installed-identity", "--json")
                environment["JUDGMENTLLM_R_CONSOLE_PYTHON"] = wheel_python
                pytest("r", "r_interop and not resource", "-n", "0")
                run(
                    wheel_python,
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
            "managed",
            "managed-coverage",
            "report",
        ),
    )
    parser.add_argument(
        "--coverage-file",
        type=Path,
        action="append",
        default=[],
        help="Lane output, serial data to augment, or a report input.",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--shard", type=int, help="Hosted ordinary shard, starting at one."
    )
    parser.add_argument("--shard-count", type=int, choices=(2, 4, 6, 8), default=2)
    parser.add_argument("--serial-group", choices=("study-lifecycle", "other"))
    parser.add_argument(
        "--case-timings",
        type=Path,
        help="Optional directory for per-case JUnit timings and slow-test summaries.",
    )
    args = parser.parse_args()
    if args.shard is not None and args.lane not in ("ordinary", "python-ordinary"):
        parser.error("--shard requires the ordinary or python-ordinary lane")
    if args.shard is not None and not 1 <= args.shard <= args.shard_count:
        parser.error(f"--shard must be between 1 and {args.shard_count}")
    if args.serial_group is not None and args.lane not in ("serial", "python-serial"):
        parser.error("--serial-group requires the serial or python-serial lane")
    coverage_counts = {
        "ordinary": (1,),
        "serial": (1,),
        "managed": (1,),
        "managed-coverage": (1,),
        "report": (3, 6, 9),
    }.get(args.lane, (0,))
    coverage_files = [path.resolve() for path in args.coverage_file]
    if (
        len(set(coverage_files)) != len(coverage_files)
        or len(coverage_files) not in coverage_counts
    ):
        counts = " or ".join(map(str, coverage_counts))
        parser.error(f"{args.lane} requires {counts} distinct --coverage-file paths")
    return verify(
        args.lane,
        args.workers,
        coverage_files,
        shard=args.shard,
        shard_count=args.shard_count,
        serial_group=args.serial_group,
        case_timings=args.case_timings.resolve() if args.case_timings else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
