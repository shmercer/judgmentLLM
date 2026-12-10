"""Installed OpenAI Decisions preparation, bound start, and caller recovery."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import IO, Any

import pytest
from test_decisions_contracts import pair_spec, presentation
from test_openai_decisions_processes import cli, control
from test_openai_decisions_sdk import spec_for

from judgmentllm.config import RunSpecV4
from judgmentllm.lifecycle import (
    LifecycleError,
    export_run_provenance,
    get_run,
    prepare_grouped_decisions,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import freezing
from judgmentllm.results import RubricResult


def config_for(
    root: Path, *, capture: str = "full", single_presentation: bool = False
) -> Path:
    base = pair_spec(root)
    assert base.pair_presentations is not None
    if single_presentation:
        source = presentation().model_dump(mode="json")
        source["schedule"].update(repetitions=1, include_reversals=False)
        base.pair_presentations.path.write_bytes(canonical_bytes(source) + b"\n")
    spec = RunSpecV4.model_validate(
        base.model_dump()
        | {
            "provider": "openai",
            "endpoint": "decisions",
            "model": "gpt-6-luna",
            "capture": capture,
            "execution": base.execution.model_dump() | {"concurrency": 1},
        }
    )
    config = root / "run.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    return config


def offline(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return cli(root, *args, key=None, deny_credential_lookup=True)


def prepare(root: Path, config: Path, *identity: str) -> dict[str, Any]:
    reply = control(
        offline(root, "runs", "prepare", "--config", str(config), *identity)
    )
    assert reply["command"] == "runs prepare"
    assert reply["run_status"] == "submitted"
    assert reply["data"]["results"] == reply["data"]["retry_operations"] == 0
    assert reply["data"]["decisions"]["known_invocations"] == 0
    assert reply["data"]["decisions"]["invocation_unknown"] == 0
    assert reply["data"]["recovery_required"] is False
    seal = reply["data"]["preparation"]["source_manifest_sha256"]
    assert reply["data"]["preparation"]["preparation_version"] == 1
    assert seal == bytes_digest(Path(reply["artifacts"]["manifest"]).read_bytes())
    assert not (root / "unexpected-credential-lookup").exists()
    return reply


def occurrence_bundle(root: Path, *identity: str) -> dict[str, Any]:
    return control(
        offline(root, "results", "provenance", "--include-occurrences", *identity)
    )


def occurrences(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    entry = next(
        f
        for f in bundle["data"]["manifest"]["files"]
        if f["name"] == "occurrences.jsonl"
    )
    path = (
        Path(bundle["data"]["manifest_path"]).parent.parent
        / entry["artifact"]["relative_path"]
    )
    raw = path.read_bytes()
    assert bytes_digest(raw) == entry["artifact"]["sha256"]
    return [json.loads(line) for line in raw.splitlines()]


def refusal(process: subprocess.CompletedProcess[str], category: str) -> None:
    assert process.returncode == (1 if category == "execution" else 2), (
        process.stdout,
        process.stderr,
    )
    reply = json.loads(process.stdout)
    assert reply["schema_version"] == 1 and reply["status"] == "error"
    assert reply["error"]["category"] == category
    assert reply["error"]["retryable"] is False


@pytest.mark.parametrize("bulk", [False, True], ids=["live", "bulk_live"])
def test_grouped_rubric_start_uses_store_identity_and_normal_credentials(
    tmp_path: Path, bulk: bool
) -> None:
    spec = spec_for(tmp_path / "inputs")
    document = spec.model_dump(mode="json", exclude_unset=True)
    if bulk:
        document["execution"].update(
            mode="bulk_live", bulk_limits={"requests_per_minute": 1}
        )
    config = tmp_path / "run.json"
    config.write_bytes(canonical_bytes(document))
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    prepared = prepare(tmp_path, config, *identity)
    control(offline(tmp_path, "runs", "status", *identity))
    control(offline(tmp_path, "results", "provenance", *identity))
    control(
        offline(
            tmp_path,
            "templates",
            "preview",
            "--config",
            str(config),
            "--item-id",
            "000",
            "--trait",
            "00",
            "--prepared",
        )
    )
    assert not (tmp_path / "forwarding.jsonl").exists()
    start = ("runs", "start", *identity)
    refusal(offline(tmp_path, *start, "--preparation-seal", "0" * 64), "validation")
    copied = tmp_path / "copied"
    shutil.copytree(store, copied)
    refusal(
        offline(tmp_path, "runs", "start", "--run", "001", "--store", str(copied)),
        "execution",
    )
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    assert not (tmp_path / "forwarding.jsonl").exists()

    call = cli(tmp_path, *start, filtered=False)
    result = control(call)
    assert call.returncode == 0 and result["run_status"] == "completed"
    assert result["data"]["preparation"] == prepared["data"]["preparation"]
    assert result["data"]["results"] == 3
    assert result["data"]["decisions"]["known_invocations"] == 1
    assert result["data"]["decisions"]["input_tokens"] == 120
    assert [json.loads(line)["category"] for line in call.stderr.splitlines()] == [
        "started",
        "finished",
    ]
    forwarded = (tmp_path / "forwarding.jsonl").read_bytes()
    (wire,) = [json.loads(line) for line in forwarded.splitlines()]
    assert wire["path"] == "/v1/decisions" and len(wire["question_keys"]) == 3
    with ReadOnlyRepository(store) as repository:
        (row, *siblings) = repository.iter_results("001")
        assert len(siblings) == 2 and all(
            r.attempt_id == row.attempt_id for r in siblings
        )
        run_dir = repository.run_directory("001")
    report = export_run_provenance("001", store=store)
    physical = next(
        f.artifact for f in report.manifest.files if f.name == "physical.jsonl"
    )
    assert physical.relative_path is not None
    (attempt,) = (run_dir / physical.relative_path).read_bytes().splitlines()
    reservation = json.loads(attempt).get("reservation")
    if bulk:
        assert reservation["receipt"]["limits"] == {"requests_per_minute": 1}
        assert (
            reservation["receipt"]["manifest_sha256"]
            == prepared["data"]["preparation"]["source_manifest_sha256"]
        )
        assert reservation["receipt"]["attempt_id"] == row.attempt_id
    else:
        assert reservation is None

    refusal(
        offline(
            tmp_path,
            "resume",
            *identity,
            "--retry-task",
            row.task_id,
            "--retry-id",
            "retry-001",
            "--allow-completed",
        ),
        "retry_account_unverified",
    )
    resumed = control(offline(tmp_path, "resume", *identity))
    assert resumed["run_status"] == "completed"
    assert resumed["data"]["preparation"] == result["data"]["preparation"]
    assert resumed["data"]["results"] == 3 and resumed["data"]["retry_operations"] == 0
    assert resumed["data"]["decisions"]["input_tokens"] == 120
    assert (tmp_path / "forwarding.jsonl").read_bytes() == forwarded
    assert not (tmp_path / "unexpected-credential-lookup").exists()


def test_grouped_rubric_resume_preserves_lost_send_and_preparation_proof(
    tmp_path: Path,
) -> None:
    spec = spec_for(tmp_path / "inputs", sources=2, capture="minimal")
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    selected = control(offline(tmp_path, "runs", "prepare-identity", *identity))
    proof_identity = (
        "--preparation-identity",
        selected["data"]["preparation_identity"],
    )
    prepared = prepare(tmp_path, config, *identity, *proof_identity)
    seal = prepared["data"]["preparation"]["source_manifest_sha256"]
    with ReadOnlyRepository(store) as repository:
        original = list(repository.iter_attempts("001"))
    lost = cli(
        tmp_path,
        "runs",
        "start",
        *identity,
        "--preparation-seal",
        seal,
        crash="after_submit",
        filtered=False,
    )
    assert lost.returncode == 79 and lost.stdout == ""
    before = (tmp_path / "forwarding.jsonl").read_bytes()
    assert len(before.splitlines()) == 1
    proof = control(
        offline(tmp_path, "runs", "preparation-proof", *identity, *proof_identity)
    )
    assert proof["data"]["source_manifest_sha256"] == seal

    recovered = control(cli(tmp_path, "resume", *identity, filtered=False))
    assert recovered["run_status"] == "partial"
    assert recovered["data"]["preparation"] == prepared["data"]["preparation"]
    assert recovered["data"]["submission_certainty"]["unknown"] == 1
    assert recovered["data"]["decisions"]["known_invocations"] == 1
    assert recovered["data"]["results"] == 3
    after = (tmp_path / "forwarding.jsonl").read_bytes()
    assert after.startswith(before) and len(set(after.splitlines())) == 2
    with ReadOnlyRepository(store) as repository:
        assert [a.attempt_id for a in repository.iter_attempts("001")] == [
            a.attempt_id for a in original
        ]
        assert {r.attempt_id for r in repository.iter_results("001")} == {
            original[1].attempt_id
        }
    replay = control(offline(tmp_path, "runs", "start", *identity))
    assert replay["run_status"] == "partial"
    assert replay["data"]["preparation"] == recovered["data"]["preparation"]
    assert replay["data"]["attempts"] == 2 and replay["data"]["retry_operations"] == 0
    assert (
        replay["data"]["submission_certainty"]
        == recovered["data"]["submission_certainty"]
    )
    assert (tmp_path / "forwarding.jsonl").read_bytes() == after
    assert not (tmp_path / "unexpected-credential-lookup").exists()


def test_single_rubric_recovers_original_attempts_after_lost_send(
    tmp_path: Path,
) -> None:
    spec = spec_for(tmp_path / "inputs", maximum=None)
    document = spec.model_dump(mode="json", exclude_unset=True)
    document["execution"].update(mode="bulk_live")
    document["execution"].pop("request_grouping")
    config = tmp_path / "run.json"
    config.write_bytes(canonical_bytes(document))
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    prepare_args = ("runs", "prepare", "--config", str(config), *identity)
    refusal(offline(tmp_path, *prepare_args), "execution")
    assert not store.exists()

    document["execution"]["request_grouping"] = {"mode": "single"}
    config.write_bytes(canonical_bytes(document))
    selected = control(offline(tmp_path, "runs", "prepare-identity", *identity))
    saved = ("--preparation-identity", selected["data"]["preparation_identity"])
    lost_prepare = cli(
        tmp_path,
        *prepare_args,
        *saved,
        crash="after_preparation_seal",
        key=None,
        deny_credential_lookup=True,
    )
    assert lost_prepare.returncode == 79 and not lost_prepare.stdout
    proof = control(offline(tmp_path, "runs", "preparation-proof", *identity, *saved))
    seal = proof["data"]["source_manifest_sha256"]
    manifest = json.loads(Path(proof["artifacts"]["manifest"]).read_bytes())
    assert manifest["execution"]["request_grouping"]["mode"] == "single"
    assert manifest["initial_transport_count"] == manifest["logical_task_count"] == 3
    assert not (tmp_path / "forwarding.jsonl").exists()

    start = ("runs", "start", *identity, "--preparation-seal", seal)
    first_start = cli(
        tmp_path,
        *start,
        "--progress-jsonl",
        filtered=False,
        offline_auth=True,
        stop_before_ordinal=1,
    )
    assert control(first_start)["data"]["successful_results"] == 1
    assert "live_progress" not in first_start.stderr
    with ReadOnlyRepository(store) as repository:
        original_ids = [a.attempt_id for a in repository.iter_attempts("001")]
        (original_result,) = repository.iter_results("001")
    lost_send = cli(
        tmp_path,
        *start,
        crash="after_submit",
        filtered=False,
        offline_auth=True,
    )
    assert lost_send.returncode == 79 and not lost_send.stdout

    resumed = control(
        cli(tmp_path, "resume", *identity, filtered=False, offline_auth=True)
    )
    assert resumed["run_status"] == "partial" and resumed["run_id"] == "001"
    assert resumed["data"]["preparation"]["source_manifest_sha256"] == seal
    assert (
        resumed["data"]["successful_results"]
        == resumed["data"]["decisions"]["known_invocations"]
        == 2
    )
    assert resumed["data"]["decisions"]["input_tokens"] is None
    assert resumed["data"]["submission_certainty"]["unknown"] == 1
    assert resumed["data"]["retry_operations"] == 0
    with ReadOnlyRepository(store) as repository:
        attempts = list(repository.iter_attempts("001"))
        assert [a.attempt_id for a in attempts] == original_ids
        assert [a.state for a in attempts] == ["normalized", "uncertain", "normalized"]
        first, third = repository.iter_results("001")
        assert first == original_result and third.attempt_id == original_ids[2]
        assert isinstance(first, RubricResult) and isinstance(third, RubricResult)
        assert first.primary_score == third.primary_score == pytest.approx(5.15)

    replay = control(offline(tmp_path, *start))
    assert replay["data"]["unresolved_submissions"] == 1
    refusal(
        offline(tmp_path, "results", "publish-decisions", *identity),
        "validation" if sys.platform == "linux" else "unsupported_capability",
    )
    forwards = (tmp_path / "forwarding.jsonl").read_bytes().splitlines()
    assert len(forwards) == len(set(forwards)) == 3
    assert all(len(json.loads(line)["question_keys"]) == 1 for line in forwards)
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.parametrize("failure", ["unsealed", "token_limit"])
def test_grouped_rubric_start_requires_a_supported_sealed_preparation(
    tmp_path: Path, failure: str
) -> None:
    spec = spec_for(tmp_path / "inputs")
    document = spec.model_dump(mode="json", exclude_unset=True)
    if failure == "token_limit":
        document["execution"].update(
            mode="bulk_live", bulk_limits={"tokens_per_minute": 100}
        )
    config = tmp_path / "run.json"
    config.write_bytes(canonical_bytes(document))
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    command = ("runs", "prepare", "--config", str(config), *identity)
    if failure == "unsealed":
        lost = cli(
            tmp_path, *command, crash="manifest_published", deny_credential_lookup=True
        )
        assert lost.returncode == 79 and lost.stdout == ""
        refusal(offline(tmp_path, "runs", "start", *identity), "validation")
        refusal(offline(tmp_path, "resume", *identity), "validation")
        assert get_run("001", store=store).preparation is None
    else:
        refusal(offline(tmp_path, *command), "execution")
        assert not store.exists()
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    assert not (tmp_path / "forwarding.jsonl").exists()


@pytest.mark.parametrize("unavailable", [False, True], ids=["fallback", "unavailable"])
def test_windows_registry_identity_before_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unavailable: bool
) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    store = tmp_path / "store"
    registry = store.resolve() / "registry.sqlite3"
    path_stat = Path.stat
    path_open = Path.open

    def directory_entry_stat(
        path: Path, *, follow_symlinks: bool = True
    ) -> os.stat_result:
        result = path_stat(path, follow_symlinks=follow_symlinks)
        if path == registry and not follow_symlinks:
            fields = list(result)
            fields[stat.ST_DEV] = fields[stat.ST_INO] = 0
            return os.stat_result(fields)
        return result

    def missing_registry_handle(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        if path == registry:
            raise PermissionError("synthetic registry handle failure")
        return path_open(path, mode, buffering, encoding, errors, newline)

    def native_change_time(descriptor: int) -> int:
        return os.fstat(descriptor).st_ctime_ns

    monkeypatch.setattr(Path, "stat", directory_entry_stat)
    monkeypatch.setattr(freezing, "_WINDOWS", True)
    # Keep the existing source signature checks usable on the portable fixture.
    monkeypatch.setattr(
        freezing, "_windows_change_time_reader", lambda: native_change_time
    )
    if unavailable:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", missing_registry_handle)
            with pytest.raises(LifecycleError) as refused:
                prepare_grouped_decisions(config, run_id="001", store=store)
            assert refused.value.category == "execution"
        with ReadOnlyRepository(store) as repository:
            assert (
                repository.connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                == 0
            )
        assert not (store / "runs").exists()

    prepared = prepare_grouped_decisions(config, run_id="001", store=store)
    assert registry.stat(follow_symlinks=False).st_ino == 0
    assert prepared.preparation is not None
    reopened = get_run("001", store=store)
    assert reopened.preparation == prepared.preparation
    assert reopened.attempts == 1
    assert reopened.submission_certainty.unknown == 0


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_lost_forwarding_reply_stays_unknown_on_original_attempt(
    tmp_path: Path, capture: str
) -> None:
    config = config_for(tmp_path / "inputs", capture=capture, single_presentation=True)
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    prepared = prepare(tmp_path, config, *identity)
    before = occurrence_bundle(tmp_path, *identity)
    planned = occurrences(before)
    assert len(planned) == 3
    assert {row["identity"]["run_id"] for row in planned} == {"001"}
    start = (
        "runs",
        "start",
        *identity,
        "--preparation-seal",
        prepared["data"]["preparation"]["source_manifest_sha256"],
    )
    lost = cli(tmp_path, *start, crash="after_submit", offline_auth=True)
    assert lost.returncode == 79 and not lost.stdout
    forwarded = (tmp_path / "forwarding.jsonl").read_bytes()
    assert [json.loads(line) for line in forwarded.splitlines()] == [
        {
            "path": "/v1/decisions",
            "question_keys": [row["question_key"] for row in planned],
        }
    ]
    lost_status = control(offline(tmp_path, "runs", "status", *identity))
    assert lost_status["data"]["preparation"] == prepared["data"]["preparation"]
    assert lost_status["data"]["submission_certainty"]["unknown"] == 1
    assert lost_status["data"]["recovery_required"] is True
    for _ in range(2):
        replay = offline(tmp_path, *start, "--progress-jsonl")
        assert "live_progress" not in replay.stderr
        recovered = control(replay)
        assert recovered["status"] == recovered["run_status"] == "partial"
        assert recovered["data"]["preparation"] == prepared["data"]["preparation"]
        assert recovered["data"]["unresolved_submissions"] == 1
        assert recovered["data"]["decisions"]["invocation_unknown"] == 1
        assert recovered["data"]["decisions"]["input_tokens"] is None
        assert (
            recovered["data"]["results"] == recovered["data"]["retry_operations"] == 0
        )
    after = occurrence_bundle(tmp_path, *identity)
    assert occurrences(after) == planned
    assert after["data"]["manifest"]["result_high_water_mark"] == 0
    with ReadOnlyRepository(store) as repository:
        assert [
            tuple(row)
            for row in repository.connection.execute("SELECT run_id FROM runs")
        ] == [("001",)]
        assert [a.attempt_id for a in repository.iter_attempts("001")] == [
            planned[0]["identity"]["attempt_id"]
        ]
    assert (tmp_path / "forwarding.jsonl").read_bytes() == forwarded
    assert not (tmp_path / "unexpected-credential-lookup").exists()


def test_pre_start_copy_cannot_replace_original_store_after_lost_response(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    prepared = prepare(tmp_path, config, *identity)
    manifest = Path(prepared["artifacts"]["manifest"])
    pre_start = tmp_path / "pre-start"
    shutil.copytree(store, pre_start)
    start = (
        "runs",
        "start",
        *identity,
        "--preparation-seal",
        prepared["data"]["preparation"]["source_manifest_sha256"],
    )
    lost = cli(tmp_path, *start, crash="after_submit", offline_auth=True)
    assert lost.returncode == 79 and not lost.stdout
    forwarded = (tmp_path / "forwarding.jsonl").read_bytes()
    assert len(forwarded.splitlines()) == 1
    with ReadOnlyRepository(store) as repository:
        original = repository.get_run("001")
        assert [s.certainty for s in repository.iter_submissions("001")] == ["unknown"]
    store.rename(tmp_path / "original")
    pre_start.rename(store)
    assert bytes_digest(manifest.read_bytes()) == original.manifest_sha256
    with ReadOnlyRepository(store) as repository:
        assert repository.get_run("001").created_at == original.created_at
        assert not list(repository.iter_submissions("001"))

    refusal(offline(tmp_path, *start), "execution")
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    assert (tmp_path / "forwarding.jsonl").read_bytes() == forwarded


def test_schedule_changed_while_queued_blocks_credentials_and_dispatch(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    identity = ("--run", "001", "--store", str(tmp_path / "store"))
    prepared = prepare(tmp_path, config, *identity)
    schedule = config.parent / "presentations.jsonl"
    changed = cli(
        tmp_path,
        "runs",
        "start",
        *identity,
        "--preparation-seal",
        prepared["data"]["preparation"]["source_manifest_sha256"],
        deny_credential_lookup=True,
        queued_schedule=schedule,
    )
    refusal(changed, "execution")
    assert json.loads(schedule.read_bytes())["schedule"]["seed"] == 42
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    assert not (tmp_path / "forwarding.jsonl").exists()
    status = control(offline(tmp_path, "runs", "status", *identity))
    assert status["data"]["submission_certainty"]["unknown"] == 0


def test_start_rejects_other_store_run_schedule_and_unbound_resume(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path / "inputs")
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    first = prepare(tmp_path, config, *identity)
    seal = first["data"]["preparation"]["source_manifest_sha256"]
    options = ("--preparation-seal", seal)
    refusal(offline(tmp_path, "resume", *identity), "validation")

    # Even preparing identical sources with the identical ID in another store
    # produces a different authorization. Copying the registry cannot move it.
    other_store = tmp_path / "other"
    other = ("--run", "001", "--store", str(other_store))
    alternate_store = prepare(tmp_path, config, *other)
    assert alternate_store["data"]["preparation"]["source_manifest_sha256"] != seal
    refusal(offline(tmp_path, "runs", "start", *other, *options), "validation")
    other_store.rename(tmp_path / "retired")
    replaced = prepare(tmp_path, config, *other)
    retired_seal = alternate_store["data"]["preparation"]["source_manifest_sha256"]
    assert replaced["data"]["preparation"]["source_manifest_sha256"] != retired_seal
    refusal(
        offline(tmp_path, "runs", "start", *other, "--preparation-seal", retired_seal),
        "validation",
    )
    copied_store = tmp_path / "copied"
    shutil.copytree(store, copied_store)
    refusal(
        offline(
            tmp_path,
            "runs",
            "start",
            "--run",
            "001",
            "--store",
            str(copied_store),
            *options,
        ),
        "execution",
    )

    changed_config = config_for(tmp_path / "other-inputs", single_presentation=True)
    other_id = ("--run", "002", "--store", str(store))
    second = prepare(tmp_path, changed_config, *other_id)
    second_seal = second["data"]["preparation"]["source_manifest_sha256"]
    refusal(
        offline(
            tmp_path, "runs", "start", *identity, "--preparation-seal", second_seal
        ),
        "validation",
    )
    refusal(offline(tmp_path, "runs", "start", *other_id, *options), "validation")
    refusal(
        offline(
            tmp_path, "runs", "prepare", "--config", str(changed_config), *identity
        ),
        "execution",
    )

    pair_path = config.parent / "presentations.jsonl"
    pair_path.write_bytes(canonical_bytes(presentation(seed=42)) + b"\n")
    refusal(offline(tmp_path, "runs", "start", *identity, *options), "execution")
    assert not (tmp_path / "forwarding.jsonl").exists()
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    status = control(offline(tmp_path, "runs", "status", *identity))
    assert status["data"]["preparation"] == first["data"]["preparation"]
    assert status["data"]["submission_certainty"]["unknown"] == 0


def test_unsealed_preparation_cannot_be_started(tmp_path: Path) -> None:
    config = config_for(tmp_path / "inputs")
    store = tmp_path / "store"
    identity = ("--run", "001", "--store", str(store))
    lost = cli(
        tmp_path,
        "runs",
        "prepare",
        "--config",
        str(config),
        *identity,
        crash="manifest_published",
        deny_credential_lookup=True,
    )
    assert lost.returncode == 79 and not lost.stdout
    status = control(offline(tmp_path, "runs", "status", *identity))
    assert status["run_status"] == "created" and "preparation" not in status["data"]
    raw = next(store.glob("runs/*/manifest.json")).read_bytes()
    refusal(
        offline(
            tmp_path,
            "runs",
            "start",
            *identity,
            "--preparation-seal",
            bytes_digest(raw),
        ),
        "validation",
    )
    refusal(offline(tmp_path, "resume", *identity), "validation")
    assert not (tmp_path / "forwarding.jsonl").exists()
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.parametrize("change", ["configuration", "input", "single", "other_route"])
def test_exact_originals_and_grouped_openai_admission(
    tmp_path: Path, change: str
) -> None:
    config = config_for(tmp_path / "inputs")
    identity = ("--run", "001", "--store", str(tmp_path / "store"))
    if change in {"single", "other_route"}:
        document = json.loads(config.read_bytes())
        if change == "single":
            document["execution"].pop("request_grouping")
        else:
            document.update(provider="mock", endpoint="synthetic")
        config.write_bytes(canonical_bytes(document))
        refusal(
            offline(tmp_path, "runs", "prepare", "--config", str(config), *identity),
            "execution",
        )
        assert not (tmp_path / "store").exists()
    else:
        prepared = prepare(tmp_path, config, *identity)
        document = json.loads(config.read_bytes())
        if change == "configuration":
            config.write_bytes(config.read_bytes() + b"\n")
        else:
            source = Path(document["input"]["path"])
            source.write_bytes(source.read_bytes().replace(b"Synthetic", b"Different"))
        refusal(
            offline(
                tmp_path,
                "runs",
                "start",
                *identity,
                "--preparation-seal",
                prepared["data"]["preparation"]["source_manifest_sha256"],
            ),
            "execution",
        )
    assert not (tmp_path / "forwarding.jsonl").exists()
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.r_interop
@pytest.mark.serial
def test_lost_start_envelope_and_partial_results_in_actual_r(tmp_path: Path) -> None:
    config = config_for(tmp_path / "inputs")
    identity = ("--run", "001", "--store", str(tmp_path / "store"))
    prepared = prepare(tmp_path, config, *identity)
    before = occurrence_bundle(tmp_path, *identity)
    lost = cli(
        tmp_path,
        "runs",
        "start",
        *identity,
        "--preparation-seal",
        prepared["data"]["preparation"]["source_manifest_sha256"],
        crash="before_final_status",
        offline_auth=True,
    )
    assert lost.returncode == 79 and not lost.stdout
    forwarded = (tmp_path / "forwarding.jsonl").read_bytes()
    recovered = control(
        offline(
            tmp_path,
            "runs",
            "start",
            *identity,
            "--preparation-seal",
            prepared["data"]["preparation"]["source_manifest_sha256"],
        )
    )
    after = occurrence_bundle(tmp_path, *identity)
    assert occurrences(before) == occurrences(after)
    export = control(offline(tmp_path, "results", "export", *identity))
    csv = control(
        offline(
            tmp_path, "results", "export", "--format", "csv", "--view", "r", *identity
        )
    )
    assert (tmp_path / "forwarding.jsonl").read_bytes() == forwarded
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    for name, data in (
        ("prepared", prepared),
        ("before", before),
        ("recovered", recovered),
        ("after", after),
        ("result", export),
        ("csv", csv),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Decisions acceptance needs Rscript"
    r = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(Path(__file__).parent / "fixtures/openai_decisions/bound_start.R"),
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "Bound Decisions preparation interoperability passed" in r.stdout
