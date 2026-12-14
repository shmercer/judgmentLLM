"""Exercise Gemini Decisions exports through the installed console and real R."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_decisions_contracts import pair_spec
from test_decisions_lifecycle import native_spec
from test_gemini_bound_comparative_cli import (
    comparative_spec,
    recover_independent_comparative,
)
from test_gemini_bound_rubric_cli import RUN, handoff_files, prepare_bound, rubric_spec
from test_gemini_decisions import gemini_spec
from test_gemini_decisions_processes import (
    HOOK,
    cli,
    config_path,
    control,
    fixture_environment,
)

from judgmentllm.persistence.repository import Repository


@pytest.mark.r_interop
@pytest.mark.serial
def test_r_uses_the_installed_prepare_binding(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required for strict local Decisions R acceptance"
    config = config_path(tmp_path, comparative_spec(tmp_path))
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    checked = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(HOOK / "prepare_binding.R"),
            str(console),
            config,
            str(tmp_path / "store"),
        ],
        env=fixture_environment(tmp_path, "clean", "")
        | {
            "JLLM_GEMINI_DECISIONS_DENY_CREDENTIAL_LOOKUP": "1",
            **{
                key: os.environ[key]
                for key in ("R_LIBS", "R_LIBS_USER")
                if key in os.environ
            },
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
    assert "Decisions prepare binding passed" in checked.stdout
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    assert not (tmp_path / "forwards").exists()


@pytest.mark.r_interop
@pytest.mark.serial
def test_strict_gemini_exports_in_real_r(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, (
        "Required for strict local Gemini Decisions R acceptance"
    )
    exports: dict[str, dict[str, Any]] = {}
    for name in (
        "rubric",
        "pairwise",
        "rejection",
        "refusal",
        "oversized-integer",
        "bound-grouped",
        "bound-independent",
        "bound-rejection",
        "bound-pairwise",
    ):
        root = tmp_path / name
        binding = {}
        if name.startswith("bound-"):
            grouped = name != "bound-independent"
            spec = (
                comparative_spec(root)
                if name == "bound-pairwise"
                else rubric_spec(root, grouped=grouped, mode="bulk_live", traits=3)
            )
            identity, proof = prepare_bound(root, spec, lose_reply=True)
            result = control(
                cli(
                    root,
                    "runs",
                    "start",
                    *RUN,
                    "--preparation-seal",
                    proof["data"]["source_manifest_sha256"],
                    credentials=True,
                    scenario={
                        "bound-rejection": "context",
                        "bound-pairwise": "bound-comparative",
                    }.get(name, "clean"),
                )
            )
            status = control(cli(root, "runs", "status", *RUN, credentials=False))
            binding = dict(identity=identity, proof=proof, start=result, status=status)
            if sys.platform == "linux" and name != "bound-pairwise":
                published = control(
                    cli(root, "results", "publish-decisions", *RUN, credentials=False)
                )
                reopened = control(
                    cli(
                        root,
                        "results",
                        "open-decisions",
                        *RUN,
                        "--handoff-sha256",
                        published["data"]["handoff_sha256"],
                        credentials=False,
                    )
                )
                assert reopened == {**published, "command": "results open-decisions"}
                receipt, files = handoff_files(reopened)
                binding.update(
                    handoff=reopened,
                    receipt=receipt,
                    cut={name: str(path) for name, path in files.items()},
                )
        else:
            spec = gemini_spec(
                pair_spec(root / "input", criteria=2)
                if name == "pairwise"
                else native_spec(
                    root / "input", traits=2 if name == "oversized-integer" else 3
                )
            )
            result = control(
                cli(
                    root,
                    "run",
                    "--config",
                    config_path(root, spec),
                    scenario={
                        "rubric": "filtered",
                        "rejection": "context",
                        "refusal": "200-refusal",
                        "oversized-integer": "oversized-integer",
                    }.get(name, "clean"),
                )
            )
        run_id = result["run_id"]
        selection = ("--run", run_id)
        if name in ("rubric", "refusal"):
            failed_status = "invalid" if name == "rubric" else "refused"
            with Repository(root / "store") as repository:
                failed = next(
                    row
                    for row in repository.iter_results(run_id)
                    if row.status == failed_status
                )
            retry = ("--retry-task", failed.task_id, "--retry-id", "retry-001")
            for _ in range(2):
                control(cli(root, "resume", *selection, *retry))
            assert (root / "forwards").read_text().splitlines() == [
                "decisions",
                "decisions",
            ]
        exports[name] = {
            **binding,
            "canonical": control(cli(root, "results", "export", *selection))["data"],
            "csv": control(
                cli(root, "results", "export", *selection, "--format", "csv")
            )["data"],
            "r": control(
                cli(
                    root,
                    "results",
                    "export",
                    *selection,
                    "--format",
                    "csv",
                    "--view",
                    "r",
                )
            )["data"],
            "provenance": control(
                cli(
                    root,
                    "results",
                    "provenance",
                    *selection,
                    *(["--include-occurrences"] if name == "bound-pairwise" else []),
                    credentials=False,
                )
            )["data"],
        }
    path = tmp_path / "exports.json"
    path.write_text(json.dumps(exports), encoding="utf-8")
    checked = subprocess.run(
        [rscript, "--vanilla", str(HOOK / "interop.R"), str(path)],
        env={
            **{
                key: os.environ[key]
                for key in ("PATH", "SystemRoot", "WINDIR", "R_LIBS_USER")
                if key in os.environ
            },
            "TMPDIR": str(tmp_path),
            "JUDGMENTLLM_R_STRICT": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
    assert "Gemini Decisions interoperability passed" in checked.stdout


@pytest.mark.r_interop
@pytest.mark.serial
@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
def test_r_opens_the_saved_independent_gemini_comparative_cut(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, (
        "Required for strict local Gemini Decisions R acceptance"
    )
    seal, _ = recover_independent_comparative(tmp_path, "bulk_live")
    published = control(
        cli(tmp_path, "results", "publish-decisions", *RUN, credentials=False)
    )
    checked = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(HOOK / "independent_choice_interop.R"),
            str(Path(sys.executable).with_name("judgmentllm")),
            str(tmp_path / "store"),
            seal,
            published["data"]["handoff_sha256"],
        ],
        env=fixture_environment(tmp_path, "clean", "")
        | {
            "JLLM_GEMINI_DECISIONS_DENY_CREDENTIAL_LOOKUP": "1",
            **{
                key: os.environ[key]
                for key in ("R_LIBS", "R_LIBS_USER")
                if key in os.environ
            },
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
    assert "Independent Gemini Choice interoperability passed" in checked.stdout
    assert not (tmp_path / "unexpected-credential-lookup").exists()
