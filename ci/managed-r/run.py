"""Install an exact R archive, then run the synthetic managed R witnesses offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
import time
from pathlib import Path

from judgmentllm.providers.ledger import MockAcceptanceLedger

HERE = Path(__file__).resolve().parent


def launcher(stage: Path, source: Path, mode: str, root: Path) -> Path:
    path = root / mode / "judgmentllm"
    path.parent.mkdir()
    command = shlex.join(
        [
            sys.executable,
            "-IB",
            str(HERE / "fixture.py"),
            str(stage / "backend/bin/judgmentllm"),
            str(source),
            str(root),
            mode,
        ]
    )
    path.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    path.chmod(0o700)
    return path


def execute(
    *args: str | Path, cwd: Path, env: dict[str, str], timeout: int = 180
) -> None:
    start = time.monotonic()
    print("Starting", *args, flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True, timeout=timeout)
    print(f"Passed in {time.monotonic() - start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", choices=["rubricLLM", "pairwiseLLM"])
    for name in ("checkout", "stage", "scratch", "r_driver", "socket_filter"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    options = parser.parse_args()
    os.umask(0o077)
    package = options.package
    checkout, stage, scratch = options.checkout, options.stage, options.scratch
    source = stage / "source"
    build, library, home, temp, decisions, batch = (
        scratch / name
        for name in ("r-build", "library", "home", "tmp", "decisions", "batch")
    )
    for folder in (build, library, home, temp, decisions, batch):
        folder.mkdir(mode=0o700)
    driver = scratch / "managed-witness.R"
    driver.write_bytes(options.r_driver.read_bytes())
    console = stage / "backend/bin/judgmentllm"
    interrupt = launcher(stage, source, "interrupt", decisions)
    observe = launcher(stage, source, "observe", decisions)
    batch_console = launcher(stage, source, "batch", batch)

    env = {
        "PATH": os.pathsep.join([str(console.parent), os.environ["PATH"]]),
        "HOME": str(home),
        "R_USER": str(home),
        "TMPDIR": str(temp),
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "R_LIBS": os.pathsep.join(filter(None, (str(library), os.getenv("R_LIBS")))),
        "R_LIBS_USER": os.getenv("R_LIBS_USER", ""),
        "R_LIBS_SITE": os.getenv("R_LIBS_SITE", ""),
        "MANAGED_R_LIBRARY": str(library),
        "MANAGED_R_CONSOLE": str(console),
        "PACKAGE_E_MANAGED_TEST_CONSOLE": str(console),
    }
    block_sockets = runpy.run_path(str(options.socket_filter))["block_sockets"]
    block_sockets()

    r, rscript = (
        os.environ.get("MANAGED_R", "R"),
        os.environ.get("MANAGED_RSCRIPT", "Rscript"),
    )
    execute(r, "CMD", "build", "--no-build-vignettes", checkout, cwd=build, env=env)
    (archive,) = build.glob(f"{package}_*.tar.gz")
    with archive.open("rb") as stream:
        print(
            "R source archive",
            archive.name,
            hashlib.file_digest(stream, "sha256").hexdigest(),
            flush=True,
        )
    execute(
        r,
        "CMD",
        "INSTALL",
        "--clean",
        "--install-tests",
        f"--library={library}",
        archive,
        cwd=build,
        env=env,
        timeout=420,
    )

    def phase(name: str, work: Path, **changes: str) -> None:
        execute(
            rscript,
            "--vanilla",
            driver,
            name,
            cwd=work,
            env={**env, **changes},
        )

    phase("setup", decisions)
    phase("interrupt", decisions, MANAGED_R_CONSOLE=str(interrupt))
    log = decisions / "synthetic-submissions.txt"
    before = log.read_text(encoding="ascii").splitlines()
    ledger = MockAcceptanceLedger(decisions / "store" / "mock-service.sqlite3")
    assert (decisions / "interrupted").is_file() and len(set(before)) == len(
        before
    ) == 2
    assert ledger.acceptance_count() == 2
    phase("continue", decisions, MANAGED_R_CONSOLE=str(observe))
    forwards = log.read_text(encoding="ascii").splitlines()
    count = int((decisions / "physical-count.txt").read_text(encoding="ascii"))
    assert len(forwards) == len(set(forwards)) == count > len(before)
    assert forwards[:2] == before and ledger.acceptance_count() == count
    phase("reopen", decisions)
    assert log.read_text(encoding="ascii").splitlines() == forwards
    print(
        f"Decisions retained earlier work and reconciled {count} distinct forwards.",
        flush=True,
    )
    phase("publication", decisions)

    # Use the existing synthetic Messages service, with the installed wheel and
    # the R package's public client. Only synthetic submit/collect phases see a test key.
    fixture = runpy.run_path(str(source / "scripts" / "anthropic_batch_fixture.py"))
    service = fixture["Service"](batch / "service.sqlite")
    if package == "pairwiseLLM":
        service.set("pairwise", True)
    else:
        service.set(
            "message_override",
            json.dumps(
                {
                    "scores": [
                        {
                            "trait_id": trait,
                            "category_label": "middle",
                            "explanation": "A supporting phrase.",
                        }
                        for trait in ("01", "02")
                    ]
                }
            ),
        )
    traffic = dict(
        MANAGED_R_CONSOLE=str(batch_console),
        ANTHROPIC_API_KEY="synthetic-anthropic-original",
    )
    create = ("POST", "/v1/messages/batches")
    phase("batch-prepare", batch)
    assert not service.events()
    phase("batch-submit", batch, **traffic)
    before_collect = service.events()
    assert before_collect.count(create) == 1
    phase("batch-collect", batch, **traffic)
    assert service.events().count(create) == 1
    phase("batch-advance", batch, **traffic)
    before_reopen = service.events()
    assert before_reopen.count(create) == 2
    phase("batch-reopen", batch)
    assert service.events() == before_reopen
    print(
        "Messages Batch collected without submitting another job, then advanced and reopened.",
        flush=True,
    )


if __name__ == "__main__":
    main()
