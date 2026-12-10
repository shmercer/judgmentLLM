"""Actual R consumers are local; installed R-driven orchestration is gate seven."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from gemini_fixture import batch_preparation_case
from test_batch_exports_retry import file_path

from judgmentllm import (
    BatchMockOptions,
    cancel_batch,
    collect_batch,
    export_batch_provenance,
    poll_batch,
    prepare_batch,
    submit_batch,
)
from judgmentllm.execution.batch_exports import BatchAuditReportV1


def make_audit(tmp_path: Path, case: str) -> BatchAuditReportV1:
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "batch_cli_fixture", root / "scripts" / "batch_cli_fixture.py"
    )
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.create(tmp_path)
    directory = tmp_path / case
    fixture_path = directory / "batch-fixture.json"
    recipe = json.loads(fixture_path.read_text())
    recipe["ack_delay_seconds"] = 0
    recipe["status_failures"] = 0
    fixture_path.write_text(json.dumps(recipe))
    mock = BatchMockOptions(fixture_path=fixture_path)
    store = directory / "store"
    prepare_batch(directory / "config.json", store=store, run_id="001", mock=mock)
    submit_batch("001", store=store, mock=mock)
    if case != "batch-pairwise":
        cancel_batch("001", store=store, mock=mock)
    poll_batch("001", store=store, mock=mock)
    collect_batch("001", store=store, mock=mock)
    report = export_batch_provenance("001", store=store)
    return report


def consume(report: BatchAuditReportV1) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[1]
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required local Rscript is unavailable"
    return subprocess.run(
        [
            rscript,
            "--vanilla",
            str(root / "examples" / "batch_interoperability.R"),
            report.manifest_path,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.r_interop
@pytest.mark.parametrize(
    "case",
    [
        "batch-terminal-full",
        "batch-terminal-minimal",
        "batch-missing",
        "batch-pairwise",
    ],
)
def test_real_r_consumes_python_batch_exports(tmp_path: Path, case: str) -> None:
    completed = consume(make_audit(tmp_path, case))
    assert completed.returncode == 0, (completed.stdout, completed.stderr)


@pytest.mark.r_interop
@pytest.mark.parametrize("fault", ["lossless_identity", "r_score", "unknown_usage"])
def test_r_consumer_rejects_changed_csv_and_zero_unknown_usage(
    tmp_path: Path, fault: str
) -> None:
    report = make_audit(tmp_path, "batch-terminal-full")
    if fault == "unknown_usage":
        path = file_path(report, "members.jsonl")
        members = [json.loads(line) for line in path.read_text().splitlines()]
        sibling = next(
            m for m in members if m["evidence"]["kind"] == "confirmed_cancellation"
        )
        assert sibling["evidence"]["usage"]["output_tokens"] is None
        sibling["evidence"]["usage"]["output_tokens"] = 0
        path.write_text("".join(json.dumps(m) + "\n" for m in members))
    else:
        path = file_path(
            report, "results.csv" if fault == "lossless_identity" else "results_r.csv"
        )
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        assert fields is not None
        row = next(row for row in rows if row["status"] == "complete")
        row["request_uid" if fault == "lossless_identity" else "primary_score"] = (
            "wrong-request" if fault == "lossless_identity" else "2.9"
        )
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    rejected = consume(report)
    assert rejected.returncode != 0


@pytest.mark.r_interop
def test_r_consumes_installed_gemini_v15_prepare(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    console = Path(sys.executable).parent / (
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    assert rscript is not None, "required local Rscript is unavailable"
    assert console.is_file(), "required installed judgmentllm executable is unavailable"
    spec = batch_preparation_case(tmp_path / "inputs")
    config = tmp_path / "config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "SYSTEMROOT",
            "LANG",
            "LC_ALL",
            "R_LIBS",
            "R_LIBS_USER",
            "R_LIBS_SITE",
        )
        if key in os.environ
    }
    env.update(
        HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONDONTWRITEBYTECODE="1"
    )
    prepared = subprocess.run(
        [
            str(console),
            "batch",
            "prepare",
            "--config",
            str(config),
            "--run",
            "001",
            "--store",
            str(tmp_path / "store"),
            "--json",
            *(["--progress-jsonl"] if os.name == "posix" else []),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert prepared.returncode == 0, prepared.stderr.decode("utf-8", errors="replace")
    assert len(prepared.stdout.splitlines()) == 1
    output = tmp_path / "prepare.json"
    output.write_bytes(prepared.stdout)
    progress = tmp_path / "prepare-progress.jsonl"
    progress.write_bytes(prepared.stderr)
    r_env = env | {
        key: os.environ[key]
        for key in ("HOME", "USERPROFILE", "R_USER")
        if key in os.environ
    }
    consumed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite is required")
            args <- commandArgs(TRUE)
            envelope <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)
            stopifnot(identical(envelope$schema_version, 1L),
              identical(envelope$command, "batch prepare"), identical(envelope$run_id, "001"),
              identical(envelope$status, "ok"), identical(envelope$data$batch$jobs, 1L),
              identical(envelope$data$batch$accepted_jobs, 0L),
              identical(envelope$data$batch$recovery_required, FALSE),
              is.null(envelope$data$collection), is.null(envelope$error))
            seal <- jsonlite::fromJSON(envelope$artifacts$manifest, simplifyVector = FALSE)
            stopifnot(identical(seal$schema_version, 15L), identical(seal$run_id, "001"),
              identical(seal$generation$provider, "gemini"),
              identical(seal$execution$mode, "batch_native"),
              identical(seal$batch_context$protocol, "gemini-developer-batch-preparation-v1"),
              identical(seal$batch_shard_count, 1L), identical(seal$batch_member_count, 2L),
              is.null(seal$capabilities), grepl("^[0-9a-f]{64}$", seal$batch_index_sha256))
            if (identical(args[[3L]], "posix")) {
              lines <- readLines(args[[2L]])
              frames <- lapply(lines, jsonlite::fromJSON, simplifyVector = FALSE)
              is_progress <- vapply(frames, function(frame)
                identical(frame$event, "batch_progress"), TRUE)
              stopifnot(all(nchar(lines[is_progress], type = "bytes") < 512L))
              frames <- frames[is_progress]
              stopifnot(identical(vapply(frames, function(frame) frame$stage, ""),
                c("started", "indexing_inputs", "building_shards", "prepared")))
              for (frame in frames) {
                stopifnot(identical(frame$schema_version, 1L), identical(frame$mode, "prepare"),
                  is.integer(frame$elapsed_seconds), is.null(frame$wait_seconds))
              }
              stopifnot(all(vapply(frames[1:3], function(frame) is.null(frame$local), TRUE)),
                identical(frames[[4L]]$local$prepared_jobs, envelope$data$batch$jobs),
                identical(frames[[4L]]$local$accepted_jobs, 0L),
                identical(frames[[4L]]$local$missing_members, envelope$data$batch$missing_members))
            }
            """,
            str(output),
            str(progress),
            os.name,
        ],
        cwd=tmp_path,
        env=r_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert consumed.returncode == 0, (consumed.stdout, consumed.stderr)
