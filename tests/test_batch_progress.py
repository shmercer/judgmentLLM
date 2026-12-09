"""Versioned Batch progress through CLI controls and a streamed R subprocess."""

import json
import os
import select
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_native_batch import batch_spec, mock_fixture, service_counts
from typer.testing import CliRunner

from judgmentllm import BatchProgressEventV1, prepare_batch, submit_batch
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope, Diagnostic, batch_progress


def fill_pipe(writer: int) -> None:
    os.set_blocking(writer, False)
    for chunk in (b"x" * 512, b"x"):
        with pytest.raises(BlockingIOError):
            while True:
                os.write(writer, chunk)
    os.set_blocking(writer, True)


def test_progress_opt_in_preserves_cli_envelope_and_acceptance(tmp_path: Path) -> None:
    store = tmp_path / "private-store-marker"
    prepare_batch(batch_spec(tmp_path), store=store, run_id="001")
    runner = CliRunner()
    command = ["batch", "collect", "--run", "001", "--store", str(store), "--wait"]
    plain = runner.invoke(app, [*command, "--json"])
    opted = runner.invoke(app, [*command, "--json", "--progress-jsonl"])
    assert plain.exit_code == opted.exit_code == 3
    assert plain.stdout == opted.stdout
    lines = opted.stderr.splitlines(keepends=True)
    assert lines[-1] == plain.stderr
    assert all(len(line.encode("ascii")) <= 512 for line in lines[:-1])
    start, end = (BatchProgressEventV1.model_validate_json(line) for line in lines[:-1])
    assert start.stage == "started" and start.local is None
    assert end.stage == "partial" and end.local is not None
    assert end.local.prepared_jobs == 1 and end.local.accepted_jobs == 0
    assert all(
        "private-store-marker" not in line and "001" not in line for line in lines[:-1]
    )
    assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}

    # The flag is scoped to machine-mode collection and never authorizes access.
    human = runner.invoke(app, [*command, "--progress-jsonl"])
    status = runner.invoke(
        app, ["batch", "status", "--run", "001", "--json", "--progress-jsonl"]
    )
    assert human.exit_code == status.exit_code == 2
    assert "batch_progress" not in human.stderr + status.stderr

    failed = runner.invoke(
        app,
        [*command[:-2], str(tmp_path / "absent-marker"), "--json", "--progress-jsonl"],
    )
    assert failed.exit_code == 2
    rows = [json.loads(line) for line in failed.stderr.splitlines()]
    assert [row["stage"] for row in rows if row["event"] == "batch_progress"] == [
        "started",
        "failed",
    ]
    assert "absent-marker" not in failed.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
def test_progress_discards_frames_under_pipe_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = BatchProgressEventV1(
        mode="extended_wait",
        stage="heartbeat",
        elapsed_seconds=70,
        wait_seconds=90,
        local=None,
    )
    reader, writer = os.pipe()
    try:
        with os.fdopen(os.dup(writer), "w") as stream:
            monkeypatch.setattr(sys, "stderr", stream)
            fill_pipe(writer)
            batch_progress(frame)
            assert os.get_blocking(writer)
            assert os.read(reader, 512) == b"x" * 512
    finally:
        os.close(writer)
        os.close(reader)


@pytest.mark.parametrize(
    ("pipe_state", "exit_code", "opt_in"),
    [
        ("closed", 2, True),
        ("closed", 3, False),
        ("full", 2, False),
        ("full", 3, True),
    ],
)
def test_stderr_pipe_failure_preserves_installed_control(
    tmp_path: Path, pipe_state: str, exit_code: int, opt_in: bool
) -> None:
    if pipe_state == "full" and os.name != "posix":
        pytest.skip("Nonblocking pipe fixture requires POSIX")
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    assert console.is_file()
    store = tmp_path / "store"
    if exit_code == 3:
        prepare_batch(batch_spec(tmp_path), store=store, run_id="001")
    args = [
        str(console),
        "batch",
        "collect",
        "--run",
        "001",
        "--store",
        str(store),
        "--wait",
        "--json",
    ]
    if opt_in:
        args.append("--progress-jsonl")
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR"}
    }
    env.update(
        HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONDONTWRITEBYTECODE="1"
    )
    healthy = subprocess.run(
        args, cwd=tmp_path, env=env, capture_output=True, timeout=15, check=False
    )
    assert healthy.returncode == exit_code
    records = [json.loads(line) for line in healthy.stderr.splitlines()]
    assert any(record["event"] == "batch_progress" for record in records) == (
        os.name == "posix" and opt_in
    )
    diagnostic = records[-1]
    assert diagnostic["event"] == "diagnostic"
    assert diagnostic["category"] == (
        "not_found" if exit_code == 2 else "partial_completion"
    )
    assert len(healthy.stdout.splitlines()) == 1
    envelope = ControlEnvelope.model_validate_json(healthy.stdout)
    assert envelope.status == ("error" if exit_code == 2 else "partial")

    reader, writer = os.pipe()
    try:
        if pipe_state == "closed":
            os.close(reader)
            reader = None
        else:
            fill_pipe(writer)
        result = subprocess.run(
            args,
            cwd=tmp_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=writer,
            timeout=15,
            check=False,
        )
    finally:
        os.close(writer)
        if reader is not None:
            os.close(reader)
    assert result.returncode == exit_code
    assert result.stdout == healthy.stdout


@pytest.mark.skipif(os.name != "posix", reason="POSIX atomic pipe writes")
@pytest.mark.parametrize("long_identity", [False, True])
def test_installed_diagnostic_fits_one_atomic_pipe_write(
    tmp_path: Path, long_identity: bool
) -> None:
    console = Path(sys.executable).with_name("judgmentllm")
    store = tmp_path / "store"
    prepare_batch(batch_spec(tmp_path), store=store, run_id="001")
    # ASCII JSON escaping makes the long identity larger than the pipe bound.
    run_id = "é" * 16_384 if long_identity else "missing-001"
    completed = subprocess.run(
        [
            str(console),
            "batch",
            "collect",
            "--run",
            run_id,
            "--store",
            str(store),
            "--json",
        ],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PATH": os.defpath,
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 2
    envelope = ControlEnvelope.model_validate_json(completed.stdout)
    assert envelope.status == "error" and envelope.run_id == run_id
    (line,) = completed.stderr.splitlines(keepends=True)
    assert line.endswith(b"\n") and len(line) <= select.PIPE_BUF
    diagnostic = Diagnostic.model_validate_json(line)
    assert diagnostic.category == "not_found"
    assert diagnostic.run_id == (None if long_identity else run_id)


@pytest.mark.r_interop
@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
def test_r_consumes_installed_progress_before_control_exit(tmp_path: Path) -> None:
    console = Path(sys.executable).with_name("judgmentllm")
    rscript = shutil.which("Rscript")
    assert console.is_file() and rscript is not None
    store = tmp_path / "store"
    mock = mock_fixture(tmp_path, delay_seconds=0.6)
    prepare_batch(batch_spec(tmp_path), store=store, run_id="001", mock=mock)
    submit_batch("001", store=store, mock=mock)
    fixture = mock.fixture_path
    assert fixture is not None
    r = r"""
    args <- commandArgs(TRUE)
    command <- paste(shQuote(args), collapse=" ")
    # Use a POSIX pipe for stderr and an independent capture of stdout and exit.
    stream <- pipe(paste(command, "3>&1 1>control.json 2>&3; echo $? >status"), "rb")
    count <- function(x) is.integer(x) && length(x) == 1L && x >= 0L
    stage <- NULL
    repeat {
      # Bound pending bytes even if an unexpected line lacks a newline.
      bytes <- raw()
      repeat {
        byte <- readBin(stream, "raw", 1L)
        if (!length(byte) || byte == as.raw(10L)) break
        stopifnot(length(bytes) < 511L)
        bytes <- c(bytes, byte)
      }
      if (!length(byte)) {
        stopifnot(length(bytes) == 0L)
        break
      }
      frame <- jsonlite::fromJSON(rawToChar(bytes), simplifyVector=FALSE)
      stopifnot(identical(frame$schema_version, 1L))
      if (identical(frame$event, "diagnostic")) next
      stopifnot(identical(frame$event, "batch_progress"),
        setequal(names(frame), c("schema_version", "event", "mode", "stage",
          "elapsed_seconds", "wait_seconds", "local")),
        identical(frame$mode, "wait"), is.null(frame$wait_seconds),
        count(frame$elapsed_seconds))
      if (is.null(stage)) {
        stopifnot(identical(frame$stage, "started"), is.null(frame$local),
          file.size("control.json") == 0, !file.exists("status"))
      }
      stage <- frame$stage
      if (!is.null(frame$local)) {
        stopifnot(setequal(names(frame$local),
          c("prepared_jobs", "accepted_jobs", "missing_members")),
          all(vapply(frame$local, count, logical(1L))),
          identical(frame$local$accepted_jobs, 1L))
      }
    }
    close(stream)
    stopifnot(identical(stage, "partial"), identical(readLines("status"), "3"))
    lines <- readLines("control.json")
    stopifnot(length(lines) == 1L)
    result <- jsonlite::fromJSON(lines, simplifyVector=FALSE)
    stopifnot(identical(result$run_id, "001"), identical(result$status, "partial"),
      identical(result$data$batch$missing_members, 1L))
    """
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE")
        if key in os.environ
    }
    env.update(HOME=str(tmp_path), PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            r,
            str(console),
            "batch",
            "collect",
            "--run",
            "001",
            "--store",
            str(store),
            "--mock-fixture",
            str(fixture),
            "--wait",
            "--max-result-rows",
            "1",
            "--json",
            "--progress-jsonl",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert service_counts(store) == {"forwards": 2, "jobs": 1, "cancelled": 0}
