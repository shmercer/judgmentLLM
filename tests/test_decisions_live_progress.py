"""Installed Decisions live progress with a socket-blocked SDK transport."""

import json
import os
import select
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from time import monotonic

import pytest
from test_batch_progress import fill_pipe
from test_openai_decisions_processes import HOOK, OFFLINE_LAUNCHER, cli, control
from test_openai_decisions_sdk import spec_for
from typer.testing import CliRunner

import judgmentllm
from judgmentllm import get_run
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.lifecycle_models import LiveProgressEventV1


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
@pytest.mark.parametrize("stderr_mode", ["streaming", "full", "closed", "file"])
def test_installed_decisions_live_progress(tmp_path: Path, stderr_mode: str) -> None:
    spec = spec_for(tmp_path / "inputs", sources=1, maximum=3)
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
    ]
    env = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "DECISIONS_FIXTURE_ROOT": str(tmp_path),
        "DECISIONS_FIXTURE_OFFLINE_AUTH": "1",
    }
    early: list[bytes] = []
    if stderr_mode == "streaming":
        env["DECISIONS_FIXTURE_GATE_RESPONSE"] = "1"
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
                received = b""
                deadline = monotonic() + 15
                # Two coarse lifecycle records and two advisory frames precede execution.
                while received.count(b"\n") < 4:
                    remaining = deadline - monotonic()
                    assert (
                        remaining > 0
                        and select.select([child.stderr], [], [], remaining)[0]
                    )
                    chunk = os.read(child.stderr.fileno(), 4096)
                    assert chunk
                    received += chunk
                    assert len(received) <= 4 * 512
                early = received.splitlines(keepends=True)
                assert [event.stage for event in _frames(early)] == [
                    "preparing",
                    "executing",
                ]
                assert child.poll() is None
                assert not select.select([child.stdout], [], [], 0)[0]
                assert len(list(store.rglob("manifest.json"))) == 1
                stdout, stderr = child.communicate(input=b"g", timeout=30)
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
        assert [json.loads(line)["category"] for line in stderr.splitlines()] == [
            "started",
            "prepared",
            "finished",
        ]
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

    assert len(stdout.splitlines()) == 1
    envelope = ControlEnvelope.model_validate_json(stdout)
    assert envelope.command == "run" and envelope.status == "ok"
    assert envelope.error is None and envelope.run_status == "completed"
    assert envelope.run_id is not None
    status = get_run(envelope.run_id, store=store)
    assert envelope.artifacts == status.artifacts.model_dump()
    assert envelope.data == {
        **status.model_dump(
            mode="json", exclude={"schema_version", "run_id", "run_status", "artifacts"}
        ),
        "retry_operation_id": None,
    }
    assert status.requests == status.attempts == 1 and status.results == 3
    assert len((tmp_path / "forwarding.jsonl").read_bytes().splitlines()) == 1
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

    events = _frames(early + stderr.splitlines(keepends=True))
    if stderr_mode == "streaming":
        assert [event.stage for event in events] == [
            "preparing",
            "executing",
            "settled",
        ]
        assert all(event.local is None for event in events[:-1])
        assert events[-1].local is not None
        assert events[-1].local.model_dump() == {
            "planned_tasks": 3,
            "planned_requests": 1,
            "completed_tasks": 3,
            "failed_tasks": 0,
            "unresolved_submissions": 0,
        }
        elapsed = [event.elapsed_seconds for event in events]
        assert elapsed == sorted(elapsed)
    else:
        assert events == []


def _frames(lines: list[bytes]) -> list[LiveProgressEventV1]:
    frames: list[LiveProgressEventV1] = []
    for line in lines:
        if json.loads(line)["event"] == "live_progress":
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
    spec = spec_for(tmp_path / "inputs", sources=1, maximum=3)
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
        "--progress-jsonl",
        "--scoring-receipt",
        filtered=False,
        offline_auth=True,
    )
    assert control(receipt)["status"] == "ok" and receipt.stderr == ""

    bulk = spec.model_dump(mode="json", exclude_unset=True)
    bulk["execution"].update(mode="bulk_live", concurrency=1)
    config.write_text(json.dumps(bulk), encoding="utf-8")
    unsupported = cli(
        tmp_path,
        *command,
        str(tmp_path / "bulk"),
        "--progress-jsonl",
        filtered=False,
        offline_auth=True,
    )
    assert control(unsupported)["data"]["results"] == 3
    assert unsupported.stderr and "live_progress" not in unsupported.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX progress pipe")
@pytest.mark.parametrize("preparation_fails", [True, False])
def test_installed_decisions_progress_preserves_non_success(
    tmp_path: Path, preparation_fails: bool
) -> None:
    inputs = tmp_path / "inputs"
    spec = spec_for(inputs, sources=2, maximum=3)
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    if preparation_fails:
        (inputs / "responses.jsonl").write_text('{"text":"private-invalid"}\n')
    result = cli(
        tmp_path,
        "run",
        "--config",
        str(config),
        "--store",
        str(tmp_path / "store"),
        "--progress-jsonl",
        filtered=False,
        offline_auth=True,
        stop_before_ordinal=1,
    )
    assert len(result.stdout.splitlines()) == 1
    envelope = ControlEnvelope.model_validate_json(result.stdout)
    events = _frames(result.stderr.encode().splitlines(keepends=True))
    forwarded = tmp_path / "forwarding.jsonl"
    if preparation_fails:
        assert result.returncode == 1 and envelope.status == "error"
        assert envelope.error is not None and envelope.error.category == "execution"
        assert [event.stage for event in events] == ["preparing", "failed"]
        assert events[-1].local is None and not forwarded.exists()
    else:
        assert result.returncode == 3 and envelope.status == "partial"
        assert [event.stage for event in events] == [
            "preparing",
            "executing",
            "partial",
        ]
        assert events[-1].local is not None
        assert events[-1].local.planned_tasks == 6
        assert events[-1].local.completed_tasks == envelope.data["completed_tasks"] == 3
        assert len(forwarded.read_bytes().splitlines()) == 1
