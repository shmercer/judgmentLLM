"""The opt-in receipt follows the original live/bulk invocation's outcome."""

from __future__ import annotations

import json
import socket
import warnings
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError
from test_bulk_live import bulk_spec
from test_cli_lifecycle import configuration, control
from typer.testing import CliRunner

from judgmentllm import cli, cli_controls
from judgmentllm.lifecycle import LifecycleError
from judgmentllm.preparation import prepare_run
from judgmentllm.scoring_control import ScoringControlEnvelopeV1, ScoringCounts

pytestmark = pytest.mark.usefixtures("deny_network")


@pytest.fixture
def deny_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*args: object, **kwargs: object) -> None:
        pytest.fail("network forbidden during synthetic scoring")

    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, denied)
    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, denied)


def receipt(arguments: list[str], expected: int) -> ScoringControlEnvelopeV1:
    result = CliRunner().invoke(cli.app, [*arguments, "--scoring-receipt", "--json"])
    assert result.exit_code == expected, (
        result.stdout,
        result.stderr,
        result.exception,
    )
    assert result.stdout.count("\n") == 1 and result.stdout.endswith("\n")
    assert not result.stderr
    return ScoringControlEnvelopeV1.model_validate_json(result.stdout)


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize("partial", [False, True])
def test_original_receipt_parity(tmp_path: Path, mode: str, partial: bool) -> None:
    config = configuration(tmp_path, grouped=True)
    if mode == "bulk_live":
        spec = bulk_spec(tmp_path / "bulk")
        config.write_text(spec.model_dump_json(), encoding="utf-8")
    fixture = tmp_path / "mock.json"
    fixture.write_text(
        json.dumps({"scenario": {"members": {"002": {"outcome": "invalid_category"}}}}),
        encoding="utf-8",
    )
    arguments = ["run", "--config", str(config)]
    if partial:
        arguments += ["--mock-fixture", str(fixture)]
    ordinary, stderr = control(
        [*arguments, "--store", str(tmp_path / "ordinary")], 3 if partial else 0
    )
    selected_store = tmp_path / "selected"
    observed = receipt(
        [*arguments, "--store", str(selected_store)], 3 if partial else 0
    )

    assert "prepared" in stderr
    assert ordinary["artifacts"]["store"] == str(tmp_path / "ordinary")
    assert ordinary["data"]["provider"] == "mock"
    assert observed.artifacts == {}
    assert observed.status == ordinary["status"] == ("partial" if partial else "ok")
    assert (
        observed.run_status
        == ordinary["run_status"]
        == ("partial" if partial else "completed")
    )
    assert observed.data.mode == mode
    assert observed.data.task_kind == "rubric"
    assert observed.data.counts is not None
    assert observed.data.counts.completed_tasks == (2 if partial else 3)
    assert observed.data.counts.unsuccessful_results == int(partial)
    assert observed.data.counts.model_dump() == {
        name: ordinary["data"][name] for name in ScoringCounts.model_fields
    }
    if partial:
        assert observed.error is not None
        assert observed.error.category == "partial_completion"
        assert not observed.error.retryable
    else:
        assert observed.error is None

    assert observed.run_id is not None
    status, _ = control(
        ["runs", "status", "--run", observed.run_id, "--store", str(selected_store)]
    )
    assert status["run_id"] == observed.run_id
    assert status["run_status"] == observed.run_status
    assert status["status"] == "ok"
    assert "counts" not in status["data"]


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize("scenario", ["retry", "uncertain"])
def test_receipt_preserves_grouped_retry_and_unresolved_counts(
    tmp_path: Path, mode: str, scenario: str
) -> None:
    config = configuration(tmp_path, grouped=True)
    if mode == "bulk_live":
        config.write_text(
            bulk_spec(tmp_path / "bulk").model_dump_json(), encoding="utf-8"
        )
    store = tmp_path / "receipt-store"
    fixture = tmp_path / "transport.json"
    retry = scenario == "retry"
    fixture.write_text(
        json.dumps(
            {
                "scenario": {"transient_failures": 1}
                if retry
                else {"transport": "timeout_after_acceptance"}
            }
        ),
        encoding="utf-8",
    )
    observed = receipt(
        [
            "run",
            "--config",
            str(config),
            "--store",
            str(store),
            "--mock-fixture",
            str(fixture),
        ],
        0 if retry else 3,
    )
    assert observed.run_id is not None
    counts = observed.data.counts
    assert counts is not None
    assert counts.planned_tasks == 3
    status, _ = control(
        ["runs", "status", "--run", observed.run_id, "--store", str(store)]
    )
    assert counts.model_dump() == {
        name: status["data"][name] for name in ScoringCounts.model_fields
    }
    if retry:
        assert counts.completed_tasks == counts.successful_results == 3
        assert counts.failed_tasks == 0 and counts.unsuccessful_results == 3
        assert counts.attempts == 2 and status["data"]["retry_operations"] == 1
    else:
        assert counts.blocked_tasks == counts.pending_tasks == 3
        assert counts.successful_results == counts.unsuccessful_results == 0
        assert counts.unresolved_submissions == counts.attempts == 1
        assert (
            observed.error is not None
            and observed.error.category == "partial_completion"
        )


def test_plan_can_include_unmaterialized_tasks(tmp_path: Path) -> None:
    config = configuration(tmp_path, grouped=True)
    store = tmp_path / "store"
    with prepare_run(config, store=store, run_id="synthetic"):
        pass
    status, _ = control(["runs", "status", "--run", "synthetic", "--store", str(store)])
    data = status["data"]
    counts = ScoringCounts.model_validate(
        {name: data[name] for name in ScoringCounts.model_fields}
    )
    assert data["materialized_tasks"] == 0
    assert counts.planned_tasks == counts.pending_tasks == 3
    assert counts.attempts == 0
    assert counts.blocked_tasks == 0


@pytest.mark.parametrize(
    "mutate", ["run_id", "count", "inconsistent_counts", "state", "excluded"]
)
def test_receipt_projection_validates_selected_fields_and_keeps_diagnostics_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate: str
) -> None:
    # This value even has the right structural shape for a run ID. Only the
    # original generated identity is eligible, so a shaped echo is insufficient.
    echo = "ffffffffffff4fffbfffffffffffffff"
    original = cli._run_config  # pyright: ignore[reportPrivateUsage]
    original_ids: list[str] = []

    def changed(*args: object, **kwargs: object):
        result = original(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        original_ids.append(result.run_id)
        cli_controls.diagnostic("execution", echo)
        warnings.warn(echo, stacklevel=1)
        return result.model_copy(
            update={
                "run_id": {"run_id": echo},
                "count": {"successful_results": True},
                "inconsistent_counts": {
                    "planned_tasks": 0,
                    "completed_tasks": 3,
                    "pending_tasks": 2,
                    "attempts": 0,
                    "successful_results": 3,
                },
                "state": {"run_status": "partial"},
                "excluded": {
                    "provider": echo,
                    "model": echo,
                    "extra": {"partial_completion": echo},
                },
            }[mutate]
        )

    monkeypatch.setattr(cli, "_run_config", changed)
    config = configuration(tmp_path, grouped=True)
    observed = receipt(
        ["run", "--config", str(config)], 0 if mutate == "excluded" else 1
    )
    assert observed.run_id == original_ids[0]
    assert echo not in observed.model_dump_json()
    if mutate != "excluded":
        assert observed.run_status is None
        assert observed.data.counts is None
        assert observed.error is not None and observed.error.category == "internal"
        assert not observed.error.retryable
    if mutate == "inconsistent_counts":
        status, _ = control(
            [
                "runs",
                "status",
                "--run",
                original_ids[0],
                "--store",
                str(tmp_path / "store"),
            ]
        )
        assert status["run_status"] == "completed"
        assert status["data"]["completed_tasks"] == 3
        assert status["data"]["attempts"] == 1


@pytest.mark.parametrize("failure", ["execution", "interrupt"])
def test_failure_is_original_and_never_polls_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: Literal["execution", "interrupt"],
) -> None:
    def fail_service(*args: object, **kwargs: object) -> None:
        if failure == "interrupt":
            raise KeyboardInterrupt
        raise LifecycleError(
            "execution", "SYNTHETIC-SECRET", retryable=True, run_id="SYNTHETIC-SECRET"
        )

    def no_status(*args: object, **kwargs: object) -> None:
        pytest.fail(
            "The receipt cannot reconstruct the original outcome by polling status."
        )

    monkeypatch.setattr(cli, "_run_config", fail_service)
    monkeypatch.setattr(cli_controls, "_get_run_status", no_status)
    config = configuration(tmp_path)
    observed = receipt(
        ["run", "--config", str(config), "--store", str(tmp_path / "store")],
        130 if failure == "interrupt" else 1,
    )
    assert observed.status == "error"
    assert observed.run_id is None and observed.run_status is None
    assert observed.data.counts is None
    assert observed.error is not None
    assert observed.error.category == (
        "interrupted" if failure == "interrupt" else "execution"
    )
    assert observed.error.retryable is (failure == "execution")


def test_receipt_requires_opt_in_and_rejects_unknown_fields(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    runner = CliRunner()
    human = runner.invoke(
        cli.app, ["run", "--config", str(config), "--scoring-receipt"]
    )
    assert human.exit_code == 2
    assert "requires --json" in human.stderr
    assert not (tmp_path / "store").exists()
    observed = receipt(["run", "--config", str(config)], 0)
    malformed = observed.model_dump(mode="json")
    malformed["data"]["counts"]["unknown"] = "partial_completion"
    with pytest.raises(ValidationError, match="Extra inputs"):
        ScoringControlEnvelopeV1.model_validate(malformed)
    malformed = observed.model_dump(mode="json")
    del malformed["data"]["schema_version"]
    with pytest.raises(ValidationError, match="Field required"):
        ScoringControlEnvelopeV1.model_validate(malformed)


def test_invalid_config_uses_the_same_exit_with_the_closed_error(
    tmp_path: Path,
) -> None:
    config = tmp_path / "invalid.json"
    config.write_text('{"invalid":"SYNTHETIC-SECRET"}', encoding="utf-8")
    arguments = ["run", "--config", str(config)]
    ordinary, _ = control(arguments, 2)
    observed = receipt(arguments, 2)
    assert observed.status == "error"
    assert observed.data.mode is None and observed.data.counts is None
    assert observed.run_id is None
    assert observed.error is not None
    assert observed.error.category == ordinary["error"]["category"] == "validation"
    assert not observed.error.retryable
