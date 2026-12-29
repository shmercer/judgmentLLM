"""Versioned Batch progress through CLI controls and streaming subprocesses."""

import json
import os
import select
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import pytest
from test_native_batch import batch_spec, mock_fixture, service_counts
from typer.testing import CliRunner

from judgmentllm import (
    BatchProgressEventV1,
    get_batch_status,
    prepare_batch,
    project_storage,
    submit_batch,
)
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope, Diagnostic, batch_progress


def fill_pipe(writer: int) -> None:
    os.set_blocking(writer, False)
    for chunk in (b"x" * 512, b"x"):
        with pytest.raises(BlockingIOError):
            while True:
                os.write(writer, chunk)
    os.set_blocking(writer, True)


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
def test_installed_prepare_streams_before_sealing(tmp_path: Path) -> None:
    console = Path(sys.executable).with_name("judgmentllm")
    assert console.is_file()
    spec = batch_spec(tmp_path, responses=257, traits=3, grouped=True)
    spec = spec.model_copy(update={"model": "private-model-marker"})
    spec.input.path.write_text(
        spec.input.path.read_text(encoding="utf-8").replace(
            "Synthetic response.", "private-assessment-marker"
        ),
        encoding="utf-8",
    )
    config = tmp_path / "private-config-marker.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "private-store-marker"
    run_id = "001-private-run-marker"
    # Gate once inside real shard construction so a buffered writer cannot pass
    # just because the parent happened to be scheduled before the CLI exited.
    child_code = """
import runpy
import sys
from pathlib import Path
from judgmentllm import preparation

def checkpoint(stage, source_id=None):
    if stage == "after_batch_member_preparation" and not Path("in-shards").exists():
        Path("in-shards").touch()
        if sys.stdin.buffer.read(1) != b"g":
            raise RuntimeError("missing parent release")

preparation._checkpoint = checkpoint
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    args = [
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        run_id,
        "--mock-max-members",
        "128",
        "--json",
    ]
    env = {"HOME": str(tmp_path), "PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"}
    with subprocess.Popen(
        [sys.executable, "-c", child_code, str(console), *args, "--progress-jsonl"],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as child:
        try:
            assert child.stdin is not None
            assert child.stdout is not None and child.stderr is not None
            early: list[bytes] = []
            phases = ["started", "indexing_inputs", "building_shards"]
            early_phases: list[str] = []
            heartbeat = False
            deadline = monotonic() + 45
            while early_phases != phases or not heartbeat:
                remaining = min(15, deadline - monotonic())
                assert (
                    remaining > 0
                    and select.select([child.stderr], [], [], remaining)[0]
                )
                frame = child.stderr.readline(513)
                early.append(frame)
                stage = BatchProgressEventV1.model_validate_json(frame).stage
                if stage == "heartbeat":
                    heartbeat = heartbeat or (tmp_path / "in-shards").is_file()
                else:
                    early_phases.append(stage)
                    assert early_phases == phases[: len(early_phases)]
            assert child.poll() is None
            assert not select.select([child.stdout], [], [], 0)[0]
            assert not list(store.rglob("manifest.json"))
            child.stdin.write(b"g")
            stdout, stderr = child.communicate(timeout=30)
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
    assert child.returncode == 0, stderr
    assert (tmp_path / "in-shards").is_file()
    frames = early + stderr.splitlines(keepends=True)
    assert all(
        line.isascii() and line.endswith(b"\n") and len(line) <= 512 for line in frames
    )
    assert b"private-" not in b"".join(frames)
    events = [BatchProgressEventV1.model_validate_json(line) for line in frames]
    transitions = [event for event in events if event.stage != "heartbeat"]
    assert [event.stage for event in transitions] == [
        "started",
        "indexing_inputs",
        "building_shards",
        "prepared",
    ]
    assert all(
        event.mode == "prepare" and event.wait_seconds is None for event in events
    )
    assert all(event.local is None for event in events if event.stage != "prepared")
    elapsed = [event.elapsed_seconds for event in events]
    assert elapsed == sorted(elapsed)

    assert len(stdout.splitlines()) == 1
    envelope = ControlEnvelope.model_validate_json(stdout)
    status = get_batch_status(run_id, store=store)
    assert envelope.command == "batch prepare"
    assert envelope.status == "ok" and envelope.error is None
    assert envelope.run_id == run_id and envelope.run_status == status.run_status
    # The existing local run state and provider acceptance have different meanings.
    assert status.run_status == "submitted"
    assert envelope.artifacts == status.artifacts
    assert envelope.data == status.model_dump(
        mode="json", exclude={"schema_version", "run_id", "run_status", "artifacts"}
    )
    manifest = status.artifacts["manifest"]
    assert manifest is not None
    assert (
        status.source_manifest_sha256 == sha256(Path(manifest).read_bytes()).hexdigest()
    )
    assert status.batch.jobs == 3 and status.batch.missing_members == 257
    assert transitions[-1].local is not None
    assert transitions[-1].local.model_dump() == {
        "prepared_jobs": 3,
        "accepted_jobs": 0,
        "missing_members": 257,
    }
    assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}


@pytest.mark.parametrize("unsupported", [False, True])
def test_prepare_progress_preserves_errors_and_option_scope(
    tmp_path: Path, unsupported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise standalone Batch progress without inheriting the worker's
    # account profile or its mounted project storage.
    monkeypatch.setattr(project_storage, "_anchor", lambda: tmp_path / "unused-profile")
    spec = batch_spec(tmp_path)
    if unsupported:
        spec = spec.model_copy(update={"provider": "private-unsupported-route"})
    else:
        spec.input.path.write_text(
            '{"text":"private-invalid-record"}\n', encoding="utf-8"
        )
    config = tmp_path / "private-config-marker.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "private-store-marker"
    command = ["batch", "prepare", "--config", str(config), "--store", str(store)]
    runner = CliRunner()
    human = runner.invoke(app, [*command, "--progress-jsonl"])
    assert human.exit_code == 2 and "batch_progress" not in human.stderr
    assert not store.exists()
    # Remove the incomplete store between calls to compare the same error path.
    plain = runner.invoke(app, [*command, "--json"])
    if store.exists():
        shutil.rmtree(store)
    opted = runner.invoke(app, [*command, "--json", "--progress-jsonl"])
    assert plain.exit_code == opted.exit_code == 2
    assert plain.stdout == opted.stdout
    if not unsupported:
        error = ControlEnvelope.model_validate_json(opted.stdout).error
        assert error is not None and error.category == "validation"
        assert (
            error.message
            == "An authored response or pair input is invalid or unreadable."
        )
    frames = opted.stderr.splitlines(keepends=True)
    assert frames[-1] == plain.stderr
    assert "private-" not in "".join(frames)
    expected = (
        ["started", "failed"]
        if unsupported
        else ["started", "indexing_inputs", "failed"]
    )
    assert [
        BatchProgressEventV1.model_validate_json(line).stage for line in frames[:-1]
    ] == expected
    if unsupported:
        assert not store.exists()
        console = Path(sys.executable).with_name(
            "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR"}
        }
        env.update(
            HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONDONTWRITEBYTECODE="1"
        )
        stderr = tmp_path / "stderr.jsonl"
        with stderr.open("wb") as redirected:
            suppressed = subprocess.run(
                [str(console), *command, "--json", "--progress-jsonl"],
                cwd=tmp_path,
                env=env,
                stdout=subprocess.PIPE,
                stderr=redirected,
                text=True,
                timeout=15,
                check=False,
            )
        assert suppressed.returncode == plain.exit_code
        assert suppressed.stdout == plain.stdout
        assert stderr.read_text(encoding="ascii") == plain.stderr
        assert not store.exists()
    else:
        assert not list(store.rglob("manifest.json"))
        assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}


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
    assert any(record["event"] == "batch_progress" for record in records) == opt_in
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


def test_managed_progress_seeds_once_and_updates_from_durable_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import asyncio
    import sqlite3
    from collections.abc import Callable, Generator, Sequence
    from contextlib import contextmanager

    from judgmentllm._batch_progress import (
        BatchProgressReporter,
        managed_collection_progress,
        observe_managed_collection,
        start_managed_collection,
    )
    from judgmentllm.batch_models import BatchControlOptionsV1
    from judgmentllm.execution.managed_batch_results import BatchResultScope
    from judgmentllm.execution.native_batch import InvocationBudget
    from judgmentllm.persistence.authority import (
        ManagedCatalog,
        ManagedSession,
        ReservedEvidence,
    )
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.persistence.models import IntegrityError, OwnerInfo, utc_now

    async def exercise() -> None:
        connection = sqlite3.connect(":memory:")
        connection.executescript("""
            CREATE TABLE attempts(run_id, attempt_id);
            CREATE TABLE results(run_id, attempt_id, status);
            CREATE TABLE batch_member_receipts(run_id, attempt_id, record_json);
            CREATE TABLE batch_preparations(run_id);
            CREATE TABLE submissions(run_id, submission_id, batch_uid, certainty);
            CREATE TABLE batch_facts(run_id, entity_id, kind, record_json);
            INSERT INTO attempts VALUES ('run', 1), ('run', 2), ('run', 3), ('run', 4);
            INSERT INTO batch_member_receipts VALUES ('run', 1, '{"kind":"provider_error"}');
            INSERT INTO results VALUES ('run', 1, 'errored'), ('run', 1, 'invalid');
            INSERT INTO batch_preparations VALUES ('run');
            INSERT INTO submissions VALUES ('run', 'job', 'shard', 'accepted');
            INSERT INTO batch_facts VALUES ('run', 'job', 'status', '{"state":"completed"}');
        """)
        frames: list[BatchProgressEventV1] = []
        loop = asyncio.get_running_loop()
        reporter = BatchProgressReporter(
            frames.append, entered=loop.time(), wait=True, wait_seconds=120
        )
        catalog = ManagedCatalog(tmp_path)
        # Keep the SQLite snapshot real while substituting the checked writer.
        # This in-memory fixture never opens a managed catalog or acquires a lease.
        session = ManagedSession(catalog, connection, b"fixture", -1, -1, -1, False)
        repository = AuthorityRepository(session)
        now = utc_now()
        owner = OwnerInfo(
            token="token",
            pid=os.getpid(),
            host="fixture",
            acquired_at=now,
            heartbeat_at=now,
        )
        executor = ManagedExecutor(
            catalog,
            "run",
            owner,
            tmp_path / "executor.lock",
            -1,
            (0, 0),
            b"fixture",
            False,
        )

        def require_live() -> None:
            assert executor.owner == owner

        @contextmanager
        def checked_repository(
            *, read_only: bool = False
        ) -> Generator[AuthorityRepository]:
            assert not read_only
            yield repository

        monkeypatch.setattr(executor, "require_live", require_live)
        monkeypatch.setattr(executor, "repository", checked_repository)
        try:
            with observe_managed_collection(reporter):
                start_managed_collection(repository, "run")
                progress = managed_collection_progress()
                assert progress is not None
                assert progress.details().model_dump(exclude_none=True) == {
                    "phase": "waiting",
                    "expected": 4,
                    "saved": 1,
                    "new": 0,
                    "failed": 1,
                    "jobs": 1,
                    "accepted": 1,
                    "ready": 1,
                }
                start_managed_collection(repository, "run")
                assert len(frames) == 2
                progress.begin_source("job", 3000)
                progress.receive(1500)
                initial = frames[-1].collection
                assert initial is not None and initial.source_bytes == 0

                # Use a checked writer seam that tests the order of the reporting
                # call even though a rejected suffix executed its local callback.
                def commit(
                    entries: Sequence[tuple[ReservedEvidence, Callable[[], None]]],
                    owner_token: str,
                    *,
                    deadline: float | None = None,
                ) -> tuple[int, IntegrityError]:
                    assert owner_token == owner.token and deadline is not None
                    for _, record in entries:
                        record()
                        assert progress.new == 0
                    return 1, IntegrityError("Rejected suffix")

                monkeypatch.setattr(repository, "record_reserved_batch_members", commit)
                scope = BatchResultScope(
                    executor, InvocationBudget(BatchControlOptionsV1())
                )
                scope.start_row(2)
                for member, failed in ((b"first", 0), (b"second", 1)):
                    evidence = ReservedEvidence(
                        "run", "job", sha256(member).hexdigest(), 1
                    )
                    scope.admit(
                        evidence, lambda _: None, 1, lambda failed=failed: (1, failed)
                    )
                assert progress.details().new == 0
                with pytest.raises(IntegrityError, match="Rejected suffix"):
                    scope.flush()
                assert scope.budget.result_rows == 1
                assert progress.details().new == 1
                assert progress.details().failed == 1
                last = frames[-1].collection
                assert last is not None and last.new == 0
                progress.updated -= 4
                progress.receive(500)
                update = frames[-1].collection
                assert update is not None
                assert update.new == 1 and update.source_bytes == 2000
                assert update.rate is not None and update.rate > 0
                assert update.eta_seconds is not None and update.eta_seconds > 0
                batch_progress(frames[-1])
                frame = capsys.readouterr().err
                assert frame.endswith("\n") and len(frame.encode("ascii")) <= 512
                assert BatchProgressEventV1.model_validate_json(frame) == frames[-1]
        finally:
            reporter.timer.cancel()
            connection.close()

    asyncio.run(exercise())
