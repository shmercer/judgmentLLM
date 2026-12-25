"""Batch CLI controls and fresh source processes; installed acceptance stays separate."""

import errno
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from test_cli_lifecycle import control
from test_native_batch import batch_spec

from judgmentllm import cli_controls, native_batch
from judgmentllm.lifecycle_models import RunStatus


def configuration(directory: Path) -> Path:
    spec = batch_spec(directory, capture="minimal")
    path = directory / "run.json"
    path.write_text(spec.model_dump_json(), encoding="utf-8")
    return path


def test_batch_machine_controls_use_public_services(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    store = tmp_path / "store"
    selection = ["--run", "001", "--store", str(store)]
    prepared, _ = control(["batch", "prepare", "--config", str(config), *selection])
    assert prepared["command"] == "batch prepare" and prepared["run_id"] == "001"
    submitted, _ = control(["batch", "submit", *selection])
    assert submitted["data"]["batch"]["accepted_jobs"] == 1
    control(["batch", "status", *selection, "--refresh"])
    partial, _ = control(["batch", "collect", *selection, "--max-result-rows", "1"], 3)
    assert partial["data"]["batch"]["missing_members"] == 1
    finished, _ = control(["batch", "resume", *selection])
    assert finished["run_status"] == "completed"
    exported, _ = control(["results", "provenance", *selection])
    assert exported["data"]["manifest"]["kind"] == "native_batch_audit"
    control(["batch", "status", "--help"])


@pytest.mark.parametrize("fault", ["early-io", "late-sqlite", "late-disk-full"])
def test_prepare_error_does_not_publish_generic_run_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    config = configuration(tmp_path)
    store = tmp_path / "store"
    selection = ["--run", "001", "--store", str(store)]
    inspections: list[str | Path] = []
    original_status = cli_controls._get_run_status  # pyright: ignore[reportPrivateUsage]

    def record_inspection(
        run_id: str | Path, *, store: str | Path | None, control_preflight: bool
    ) -> RunStatus:
        inspections.append(run_id)
        return original_status(run_id, store=store, control_preflight=control_preflight)

    def inject(*args: object, **kwargs: object) -> None:
        if fault == "early-io":
            raise OSError(errno.EIO, "private diagnostic")
        if fault == "late-disk-full":
            raise OSError(errno.ENOSPC, "private diagnostic")
        raise sqlite3.OperationalError("private diagnostic")

    with monkeypatch.context() as patches:
        patches.setattr(cli_controls, "_get_run_status", record_inspection)
        target = "_checked_spec" if fault == "early-io" else "get_batch_status"
        patches.setattr(native_batch, target, inject)
        failed, diagnostics = control(
            ["batch", "prepare", "--config", str(config), *selection], 1
        )

    assert inspections == []
    assert failed["status"] == "error" and failed["run_id"] == "001"
    assert failed["run_status"] is None and failed["artifacts"] == {}
    assert failed["error"]["category"] == "execution"
    assert "private diagnostic" not in json.dumps(failed) + diagnostics
    if fault == "late-disk-full":
        failure = failed["data"]["storage_failure"]
        assert failure["phase"] == "writing local run storage"
        assert "original saved run" in failure["recovery"]
    else:
        assert failed["data"] == {}

    if fault == "early-io":
        assert not store.exists()
    else:
        assert (
            original_status("001", store=store, control_preflight=True).run_id == "001"
        )
        status, _ = control(["batch", "status", *selection])
        assert status["data"]["batch"]["accepted_jobs"] == 0
        assert status["data"]["batch"]["jobs"] > 0


def test_batch_wait_collects_only_after_acceptance(tmp_path: Path) -> None:
    from test_native_batch import service_counts

    config = configuration(tmp_path)
    store = tmp_path / "store"
    selection = ["--run", "001", "--store", str(store)]
    wait = ["batch", "collect", *selection, "--wait", "--poll-interval-seconds", "1"]
    control(["batch", "prepare", "--config", str(config), *selection])
    pending, _ = control(wait, 3)
    assert pending["data"]["batch"]["accepted_jobs"] == 0
    assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}
    control(["batch", "submit", *selection])
    partial, _ = control(wait, 3)
    assert partial["data"]["batch"]["missing_members"] == 0
    assert partial["data"]["batch"]["recovery_required"]
    finished, _ = control(wait)
    assert finished["run_status"] == "completed"
    assert not finished["data"]["batch"]["recovery_required"]
    assert service_counts(store) == {"forwards": 2, "jobs": 1, "cancelled": 0}


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["collect", "--wait", "--retry-task", "task"], id="retry-task"),
        pytest.param(["collect", "--wait", "--retry-id", "retry"], id="retry-id"),
        pytest.param(["collect", "--wait", "--allow-completed"], id="allow-completed"),
        pytest.param(["resume", "--wait"], id="resume"),
        pytest.param(["status", "--wait"], id="local-status"),
        pytest.param(["collect", "--poll-interval-seconds", "0"], id="interval-alone"),
        pytest.param(
            ["collect", "--wait", "--poll-interval-seconds", "0"], id="zero-interval"
        ),
        pytest.param(["collect", "--wait", "--max-polls", "31"], id="round-limit"),
        pytest.param(["collect", "--wait-seconds", "60"], id="overall-alone"),
        pytest.param(["resume", "--wait-seconds", "60"], id="overall-on-resume"),
        pytest.param(["collect", "--wait", "--wait-seconds", "0"], id="overall-zero"),
        pytest.param(
            ["collect", "--wait", "--wait-seconds", "nan"], id="overall-nonfinite"
        ),
        pytest.param(
            ["collect", "--wait", "--wait-seconds", "60", "--deadline-seconds", "31"],
            id="long-pass-limit",
        ),
        pytest.param(
            ["collect", "--wait", "--wait-seconds", "60", "--max-polls", "31"],
            id="long-poll-limit",
        ),
    ],
)
def test_batch_wait_cannot_enter_other_controls(
    tmp_path: Path, arguments: list[str]
) -> None:
    store = tmp_path / "absent"
    result, _ = control(["batch", *arguments, "--run", "001", "--store", str(store)], 2)
    assert result["error"]["category"] == "validation"
    assert not store.exists()


def test_separate_cli_processes_keep_original_identity(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    source = str(Path(__file__).resolve().parents[1] / "src")
    environment = {**os.environ, "PYTHONPATH": source, "PYTHONDONTWRITEBYTECODE": "1"}
    selection = ["--run", "001", "--store", str(tmp_path / "store")]
    for arguments, expected in (
        (["batch", "prepare", "--config", str(config), *selection], 0),
        (["batch", "submit", *selection], 0),
        (["batch", "collect", *selection, "--max-result-rows", "1"], 3),
        (["batch", "resume", *selection], 0),
        (["results", "export", *selection], 0),
    ):
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from judgmentllm.cli import app; app()",
                *arguments,
                "--json",
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == expected, (completed.stdout, completed.stderr)
        assert len(completed.stdout.splitlines()) == 1
        envelope = json.loads(completed.stdout)
        assert envelope["schema_version"] == 1 and envelope["run_id"] == "001"
        for line in completed.stderr.splitlines():
            assert json.loads(line)["event"] in ("diagnostic", "progress")


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_batch_namespace_cannot_change_execution_mode(
    tmp_path: Path, mode: str
) -> None:
    config = configuration(tmp_path)
    data = json.loads(config.read_text())
    data["execution"]["mode"] = mode
    config.write_text(json.dumps(data))
    result, _ = control(
        [
            "batch",
            "prepare",
            "--config",
            str(config),
            "--store",
            str(tmp_path / "absent"),
        ],
        2,
    )
    assert result["error"]["category"] == "unsupported_capability"
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        ("submit", ["--retry-task", "task", "--retry-id", "retry"]),
        ("resume", ["--retry-task", "task"]),
        ("status", ["--retry-id", "retry"]),
        ("status", ["--allow-completed"]),
    ],
)
def test_retry_controls_fail_before_opening_a_store(
    tmp_path: Path, command: str, arguments: list[str]
) -> None:
    root = tmp_path / "absent"
    envelope, _ = control(
        ["batch", command, "--run", "001", "--store", str(root), *arguments], 2
    )
    assert envelope["error"]["category"] == "validation"
    assert not root.exists()


def test_local_status_and_explicit_cli_retry_keep_original_task(tmp_path: Path) -> None:
    from judgmentllm.persistence.repository import ReadOnlyRepository

    config = configuration(tmp_path)
    root = tmp_path / "store"
    selection = ["--run", "001", "--store", str(root)]
    control(["batch", "prepare", "--config", str(config), *selection])
    status, _ = control(["batch", "status", *selection])
    assert status["data"]["batch"]["accepted_jobs"] == 0
    control(["batch", "resume", *selection])
    with ReadOnlyRepository(root) as repository:
        original = next(repository.iter_results("001"))
    control(
        [
            "batch",
            "resume",
            *selection,
            "--retry-task",
            original.task_id,
            "--retry-id",
            "retry-001",
            "--allow-completed",
        ]
    )
    with ReadOnlyRepository(root) as repository:
        results = tuple(repository.iter_results("001"))
    selected = [r for r in results if r.task_id == original.task_id]
    assert len(selected) == 2
    assert selected[0].attempt_id != selected[1].attempt_id


def test_local_status_does_not_fall_through_when_output_handler_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from typer.testing import CliRunner

    from judgmentllm import batch_cli, cli, cli_controls

    config = configuration(tmp_path)
    root = tmp_path / "store"
    control(
        [
            "batch",
            "prepare",
            "--config",
            str(config),
            "--store",
            str(root),
            "--run",
            "001",
        ]
    )
    local_status = Mock(wraps=batch_cli.get_batch_status)
    poll = Mock(side_effect=AssertionError("Offline status must not poll"))
    emit = Mock(return_value=None)
    monkeypatch.setattr(batch_cli, "get_batch_status", local_status)
    monkeypatch.setattr(batch_cli, "poll_batch", poll)
    monkeypatch.setattr(cli_controls, "_emit", emit)
    result = CliRunner().invoke(
        cli.app, ["batch", "status", "--run", "001", "--store", str(root)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    local_status.assert_called_once_with("001", store=root, original_job_offset=0)
    poll.assert_not_called()
    emit.assert_called_once()
    envelope, code = emit.call_args.args
    assert code == 0
    assert (envelope.command, envelope.status, envelope.run_id) == (
        "batch status",
        "ok",
        "001",
    )
