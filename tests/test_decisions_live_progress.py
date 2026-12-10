"""Installed Decisions live progress with a socket-blocked SDK transport."""

import json
import os
import select
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from time import monotonic, sleep

import pytest
from pydantic import JsonValue
from test_batch_progress import fill_pipe
from test_openai_decisions_processes import HOOK, OFFLINE_LAUNCHER, cli, control
from test_openai_decisions_sdk import spec_for
from typer.testing import CliRunner

import judgmentllm
from judgmentllm import get_run
from judgmentllm._live_progress import LiveProgressReporter
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.config import RunSpecV4
from judgmentllm.lifecycle_models import LiveProgressEventV1
from judgmentllm.scoring_control import ScoringControlEnvelopeV1


def _bulk(spec: RunSpecV4, concurrency: int = 1) -> RunSpecV4:
    return spec.model_copy(
        update={
            "execution": spec.execution.model_copy(
                update={"mode": "bulk_live", "concurrency": concurrency}
            )
        }
    )


def _receive(fd: int, lines: int) -> list[bytes]:
    received = b""
    deadline = monotonic() + 15
    while received.count(b"\n") < lines or not received.endswith(b"\n"):
        remaining = deadline - monotonic()
        assert remaining > 0 and select.select([fd], [], [], remaining)[0]
        chunk = os.read(fd, 4096)
        assert chunk
        received += chunk
        assert len(received) <= lines * 512
    return received.splitlines(keepends=True)


def test_bulk_progress_counts_commits_when_frames_are_dropped_or_throttled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr("judgmentllm._live_progress.monotonic", lambda: now)
    frames: list[LiveProgressEventV1] = []

    def sink(event: LiveProgressEventV1) -> None:
        if event.local is not None and event.local.completed_tasks == 3:
            raise OSError("synthetic sink failure")
        frames.append(event)

    reporter = LiveProgressReporter(sink)
    reporter.emit("preparing")
    reporter.bulk_started(1_000_000, 250_000, prior_debits=False)
    reporter.after_bulk_result(3)
    now += 1
    reporter.after_bulk_result(2)
    assert len(frames) == 2

    now += 9
    reporter.after_bulk_result(1)
    assert len(frames) == 3
    assert frames[-1].local is not None
    assert frames[-1].local.completed_tasks == 6


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
@pytest.mark.parametrize("receipt", [False, True], ids=["standard", "receipt"])
@pytest.mark.parametrize(
    "bulk,stderr_mode",
    [
        (False, "streaming"),
        (False, "file"),
        (True, "streaming"),
        (True, "full"),
        (True, "closed"),
    ],
)
def test_installed_decisions_live_progress(
    tmp_path: Path, bulk: bool, stderr_mode: str, receipt: bool
) -> None:
    requests = 2 if bulk else 1
    spec = spec_for(tmp_path / "inputs", sources=requests, maximum=3)
    if bulk:
        spec = _bulk(spec, concurrency=2)
    config = tmp_path / "private-config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "private-store"
    console = Path(sys.executable).with_name("judgmentllm")
    assert console.is_file()
    args = [
        sys.executable,
        "-I",
        "-B",
        str(OFFLINE_LAUNCHER.resolve()),
        str((HOOK / "sitecustomize.py").resolve()),
        str(console),
        "run",
        "--config",
        str(config),
        "--store",
        str(store),
        "--json",
        "--progress-jsonl",
        *(["--scoring-receipt"] if receipt else []),
    ]
    env = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "DECISIONS_FIXTURE_ROOT": str(tmp_path),
        "DECISIONS_FIXTURE_OFFLINE_AUTH": "1",
    }
    early: list[bytes] = []
    if stderr_mode == "streaming":
        env[
            "DECISIONS_FIXTURE_GATE_CONCURRENT"
            if bulk
            else "DECISIONS_FIXTURE_GATE_RESPONSE"
        ] = "1"
        with subprocess.Popen(
            args,
            cwd=tmp_path,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as child:
            try:
                assert child.stdout is not None and child.stderr is not None
                # Standard output mode also emits two coarse stderr records.
                early = _receive(child.stderr.fileno(), 2 if receipt else 4)
                assert [event.stage for event in _frames(early)] == [
                    "preparing",
                    "executing",
                ]
                assert child.poll() is None
                assert not select.select([child.stdout], [], [], 0)[0]
                assert len(list(store.rglob("manifest.json"))) == 1
                if bulk:
                    forwards = tmp_path / "forwarding.jsonl"
                    deadline = monotonic() + 15
                    while (
                        not forwards.exists() or forwards.read_bytes().count(b"\n") < 2
                    ):
                        assert child.poll() is None and monotonic() < deadline
                        sleep(0.01)
                    # Both physical requests reached the SDK transport while neither
                    # could finish. One committed group must be visible before the other returns.
                    (tmp_path / "release-1").touch()
                    intermediate = _receive(child.stderr.fileno(), 1)
                    (snapshot,) = _frames(intermediate)
                    assert snapshot.stage == "executing"
                    assert (
                        snapshot.local is not None
                        and snapshot.local.completed_tasks == 3
                    )
                    assert not (tmp_path / "task-scan-after-result").exists()
                    assert child.poll() is None
                    assert not select.select([child.stdout], [], [], 0)[0]
                    early += intermediate
                    (tmp_path / "release-2").touch()
                stdout, stderr = child.communicate(
                    input=None if bulk else b"g", timeout=30
                )
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate()
        assert child.returncode == 0, stderr
    elif stderr_mode == "file":
        path = tmp_path / "stderr.jsonl"
        with path.open("wb") as redirected:
            result = subprocess.run(
                args,
                cwd=tmp_path,
                env=env,
                stdout=subprocess.PIPE,
                stderr=redirected,
                timeout=30,
                check=False,
            )
        stdout, stderr = result.stdout, path.read_bytes()
        assert result.returncode == 0, stderr
        assert [json.loads(line)["category"] for line in stderr.splitlines()] == (
            [] if receipt else ["started", "prepared", "finished"]
        )
    else:
        reader, writer = os.pipe()
        try:
            if stderr_mode == "closed":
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
                timeout=30,
                check=False,
            )
            stdout, stderr = result.stdout, b""
            assert result.returncode == 0, stdout
            if reader is not None:
                os.set_blocking(reader, False)
                assert set(os.read(reader, 4096)) == {ord("x")}
        finally:
            os.close(writer)
            if reader is not None:
                os.close(reader)

    envelope, counts = _run_control(stdout, store, bulk=bulk, receipt=receipt)
    assert envelope.command == "run" and envelope.status == "ok"
    assert envelope.error is None and envelope.run_status == "completed"
    assert counts["attempts"] == requests
    assert counts["successful_results"] == requests * 3
    if isinstance(envelope, ControlEnvelope):
        _assert_summary(envelope, store)
        assert counts["requests"] == requests
        assert counts["results"] == requests * 3
    assert len((tmp_path / "forwarding.jsonl").read_bytes().splitlines()) == requests
    origin = Path((tmp_path / "import-origin.txt").read_text())
    assert origin == Path(judgmentllm.__file__).resolve()
    direct_url = distribution("judgmentllm").read_text("direct_url.json")
    editable = (
        direct_url is not None
        and json.loads(direct_url).get("dir_info", {}).get("editable") is True
    )
    if editable:
        checkout = Path(__file__).resolve().parents[1]
        assert origin == checkout / "src/judgmentllm/__init__.py"
    else:
        assert origin.is_relative_to(Path(sys.prefix).resolve())

    events = _frames(early + stderr.splitlines(keepends=True), receipt=receipt)
    if stderr_mode == "streaming":
        assert not (tmp_path / "task-scan-after-result").exists()
        assert [event.stage for event in events] == [
            "preparing",
            "executing",
            *(["executing"] if bulk else []),
            "settled",
        ]
        assert events[0].local is None
        if bulk:
            for event, completed in zip(events[1:-1], [None, 3], strict=True):
                assert event.local is not None
                assert event.local.model_dump() == {
                    "planned_tasks": 6,
                    "planned_requests": 2,
                    "completed_tasks": completed,
                    "failed_tasks": None,
                    "unresolved_submissions": None,
                }
        else:
            assert events[1].local is None
        assert events[-1].local is not None
        assert events[-1].local.model_dump() == {
            "planned_tasks": requests * 3,
            "planned_requests": requests,
            "completed_tasks": requests * 3,
            "failed_tasks": 0,
            "unresolved_submissions": 0,
        }
        elapsed = [event.elapsed_seconds for event in events]
        assert elapsed == sorted(elapsed)
    else:
        assert events == []


def _assert_summary(envelope: ControlEnvelope, store: Path) -> None:
    assert envelope.run_id is not None
    status = get_run(envelope.run_id, store=store)
    assert status.executor_active is False
    assert envelope.run_status == status.run_status
    assert envelope.artifacts == status.artifacts.model_dump()
    assert envelope.data == {
        **status.model_dump(
            mode="json", exclude={"schema_version", "run_id", "run_status", "artifacts"}
        ),
        "retry_operation_id": None,
    }


def _run_control(
    stdout: str | bytes, store: Path, *, bulk: bool, receipt: bool
) -> tuple[ControlEnvelope | ScoringControlEnvelopeV1, dict[str, JsonValue]]:
    assert len(stdout.splitlines()) == 1
    if not receipt:
        envelope = ControlEnvelope.model_validate_json(stdout)
        return envelope, envelope.data

    scoring = ScoringControlEnvelopeV1.model_validate_json(stdout)
    assert scoring.data.mode == ("bulk_live" if bulk else "live")
    assert scoring.artifacts == {}
    if scoring.run_status is None:
        return scoring, {}
    assert scoring.data.task_kind == "rubric"
    assert scoring.run_id is not None and scoring.data.counts is not None
    status = get_run(scoring.run_id, store=store)
    assert status.executor_active is False
    assert scoring.run_status == status.run_status
    counts = scoring.data.counts.model_dump()
    assert counts == status.model_dump(include=set(counts))
    return scoring, counts


def _frames(lines: list[bytes], *, receipt: bool = False) -> list[LiveProgressEventV1]:
    frames: list[LiveProgressEventV1] = []
    for line in lines:
        event = json.loads(line)["event"]
        if receipt:
            assert event == "live_progress"
        if event == "live_progress":
            assert line.isascii() and line.endswith(b"\n") and len(line) <= 512
            assert b"private-" not in line and b"gpt-6-luna" not in line
            frame = LiveProgressEventV1.model_validate_json(line)
            assert frame.schema_version == 1 and frame.mode == "live"
            assert set(json.loads(line)) == {
                "schema_version",
                "event",
                "mode",
                "stage",
                "elapsed_seconds",
                "local",
            }
            frames.append(frame)
    return frames


def test_progress_option_preserves_quiet_and_other_modes(tmp_path: Path) -> None:
    spec = _bulk(spec_for(tmp_path / "inputs", sources=1, maximum=3))
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    command = ("run", "--config", str(config), "--store")
    human = CliRunner().invoke(
        app, [*command, str(tmp_path / "human"), "--progress-jsonl"]
    )
    assert human.exit_code == 2 and not (tmp_path / "human").exists()

    quiet = cli(
        tmp_path, *command, str(tmp_path / "quiet"), filtered=False, offline_auth=True
    )
    assert control(quiet)["data"]["results"] == 3
    assert [json.loads(line)["category"] for line in quiet.stderr.splitlines()] == [
        "started",
        "prepared",
        "finished",
    ]
    receipt = cli(
        tmp_path,
        *command,
        str(tmp_path / "receipt"),
        "--scoring-receipt",
        filtered=False,
        offline_auth=True,
    )
    assert control(receipt)["status"] == "ok" and receipt.stderr == ""

    single = _bulk(spec_for(tmp_path / "single-inputs", maximum=None))
    config.write_text(single.model_dump_json(), encoding="utf-8")
    unsupported = cli(
        tmp_path,
        *command,
        str(tmp_path / "single"),
        "--progress-jsonl",
        filtered=False,
        offline_auth=True,
    )
    data = control(unsupported)["data"]
    assert data["results"] == data["requests"] == 3
    assert unsupported.stderr and "live_progress" not in unsupported.stderr


@pytest.mark.parametrize("bulk", [False, True])
def test_receipt_progress_stays_quiet_for_single_requests(
    tmp_path: Path, bulk: bool
) -> None:
    spec = spec_for(tmp_path / "inputs", maximum=None)
    if bulk:
        spec = _bulk(spec)
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "store"
    result = cli(
        tmp_path,
        "run",
        "--config",
        str(config),
        "--store",
        str(store),
        "--progress-jsonl",
        "--scoring-receipt",
        filtered=False,
        offline_auth=True,
    )
    assert result.returncode == 0 and result.stderr == ""
    envelope, counts = _run_control(result.stdout, store, bulk=bulk, receipt=True)
    assert envelope.status == "ok" and counts["attempts"] == 3


def test_receipt_progress_capability() -> None:
    result = CliRunner().invoke(app, ["--capabilities"])
    expected = (
        ["openai-decisions-grouped-rubric-scoring-receipt-progress-v1"]
        if os.name == "posix"
        else []
    )
    assert result.exit_code == 0 and result.stderr == ""
    assert json.loads(result.stdout) == expected


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
@pytest.mark.parametrize("receipt", [False, True], ids=["standard", "receipt"])
@pytest.mark.parametrize(
    "bulk,stop_before", [(False, None), (False, 1), (True, 1), (True, 0)]
)
def test_installed_decisions_progress_preserves_non_success(
    tmp_path: Path, bulk: bool, stop_before: int | None, receipt: bool
) -> None:
    inputs = tmp_path / "inputs"
    spec = spec_for(inputs, sources=2, maximum=3)
    if bulk:
        spec = _bulk(spec)
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    if stop_before is None:
        (inputs / "responses.jsonl").write_text('{"text":"private-invalid"}\n')
    store = tmp_path / "store"
    result = cli(
        tmp_path,
        "run",
        "--config",
        str(config),
        "--store",
        str(store),
        "--progress-jsonl",
        *(["--scoring-receipt"] if receipt else []),
        filtered=bulk,
        offline_auth=True,
        stop_before_ordinal=stop_before,
    )
    envelope, counts = _run_control(result.stdout, store, bulk=bulk, receipt=receipt)
    events = _frames(result.stderr.encode().splitlines(keepends=True), receipt=receipt)
    forwarded = tmp_path / "forwarding.jsonl"
    if stop_before is None:
        assert result.returncode == 1 and envelope.status == "error"
        assert envelope.error is not None and envelope.error.category == "execution"
        assert [event.stage for event in events] == ["preparing", "failed"]
        assert events[-1].local is None and not forwarded.exists()
        return

    assert envelope.error is not None
    if stop_before == 0:
        assert result.returncode == 1 and envelope.status == "error"
        assert envelope.error.category == "execution"
        assert [event.stage for event in events] == ["preparing", "executing", "failed"]
        assert not forwarded.exists()
        completed = failed = 0
    else:
        assert result.returncode == 3 and envelope.status == "partial"
        assert envelope.error.category == "partial_completion"
        assert [event.stage for event in events] == [
            "preparing",
            "executing",
            *(["executing"] if bulk else []),
            "partial",
        ]
        completed, failed = (2, 1) if bulk else (3, 0)
        if bulk:
            snapshot = events[-2].local
            assert snapshot is not None
            assert (
                snapshot.completed_tasks == completed and snapshot.failed_tasks is None
            )
        assert len(forwarded.read_bytes().splitlines()) == 1

    assert counts["successful_results"] == completed
    assert counts["unsuccessful_results"] == failed
    assert counts["pending_tasks"] == 6 - completed - failed
    if isinstance(envelope, ControlEnvelope):
        _assert_summary(envelope, store)
        assert counts["results"] == stop_before * 3
    assert events[-1].local is not None
    expected = {
        "planned_tasks": 6,
        "planned_requests": 2,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "unresolved_submissions": 0,
    }
    assert events[-1].local.model_dump() == expected
    if receipt:
        del expected["planned_requests"]
    assert {field: counts[field] for field in expected} == expected
