"""Exercise the sealed Gemini rubric lifecycle through the installed CLI."""

from __future__ import annotations

import json
import shutil
import sqlite3
import stat
import sys
from contextlib import AbstractContextManager
from io import BufferedReader
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_decisions_lifecycle import native_spec
from test_gemini_decisions import gemini_spec
from test_gemini_decisions_processes import cli, config_path, control

from judgmentllm import preparation
from judgmentllm.config import RunSpecV4
from judgmentllm.lifecycle import open_decisions_results, publish_decisions_results
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.receipts import read_acknowledgment, read_receipt
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.transport import physical_identity

RUN = ("--run", "001")


def handoff_files(
    reply: dict[str, Any],
    *,
    handoff_version: int = 3,
    physical_version: int = 4,
    provenance_version: int | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    path = Path(reply["artifacts"]["handoff"])
    raw = path.read_bytes()
    assert bytes_digest(raw) == reply["data"]["handoff_sha256"]
    receipt = json.loads(raw)
    assert (
        receipt["handoff_version"]
        == reply["data"]["handoff_version"]
        == handoff_version
    )
    assert receipt["run_id"] == reply["run_id"] == "001"

    def verified(descriptor: dict[str, Any]) -> Path:
        target = path.parents[2] / descriptor["relative_path"]
        content = target.read_bytes()
        assert len(content) == descriptor["byte_length"]
        assert bytes_digest(content) == descriptor["sha256"]
        return target

    manifest = json.loads(verified(receipt["provenance_manifest"]).read_bytes())
    assert manifest["provenance_manifest_version"] == (
        physical_version if provenance_version is None else provenance_version
    )
    assert manifest["physical_row_version"] == physical_version
    assert manifest["question_row_version"] == 1
    for field in (
        "run_id",
        "bundle_id",
        "source_manifest_sha256",
        "result_high_water_mark",
        "usage_high_water_mark",
        "event_high_water_mark",
    ):
        assert receipt[field] == manifest[field]
    return receipt, {
        "results": verified(receipt["results"]),
        **{file["name"]: verified(file["artifact"]) for file in manifest["files"]},
    }


def _refused_handoff(root: Path, *args: str, store: Path | None = None) -> None:
    failed = cli(root, "results", *args, credentials=False, store=store)
    body = json.loads(failed.stdout)
    assert failed.returncode in {1, 2} and body["status"] == "error"
    assert body["artifacts"] == {}


def _execution_rows(store: Path) -> str:
    with ReadOnlyRepository(store) as repo:
        return "\n".join(
            row
            for row in repo.connection.iterdump()
            if not row.startswith(('INSERT INTO "artifacts"', 'INSERT INTO "exports"'))
            and not (
                row.startswith('INSERT INTO "events"')
                and "'artifact_registered'" in row
            )
        )


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
def test_bound_gemini_definitive_rejection_handoff(
    tmp_path: Path, grouped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = rubric_spec(tmp_path, grouped=grouped, mode="bulk_live", traits=3)
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    done = control(
        cli(
            tmp_path,
            "runs",
            "start",
            *RUN,
            "--preparation-seal",
            seal,
            credentials=True,
            scenario="context",
        )
    )
    count = 1 if grouped else 3
    forwards = (tmp_path / "forwards").read_bytes()
    assert len(forwards.splitlines()) == count
    assert done["data"]["results"] == 3 and done["data"]["successful_results"] == 0
    assert done["data"]["unresolved_submissions"] == 0
    store = tmp_path / "store"
    execution = _execution_rows(store)
    publication = control(
        cli(tmp_path, "results", "publish-decisions", *RUN, credentials=False)
    )
    receipt, files = handoff_files(publication)
    assert receipt["source_manifest_sha256"] == seal
    assert receipt["result_rows"] == 3 and receipt["usage_high_water_mark"] == count
    physical = {
        row["identity"]["request_uid"]: row
        for row in map(json.loads, files["physical.jsonl"].read_bytes().splitlines())
    }
    assert len(physical) == count
    for row in physical.values():
        identity = row["identity"]
        rejection = row["rejection"]
        assert all(
            rejection[key] == identity[key]
            for key in (
                "run_id",
                "request_uid",
                "attempt_id",
                "submission_id",
                "correlation_id",
            )
        )
        assert rejection["payload_sha256"] == row["payload_sha256"]
        assert (
            rejection["http_status"] == 400
            and rejection["reason"] == "max_tokens_exceeded"
        )
        assert (
            row["state"] == "confirmed_not_submitted"
            and row["invocation_evidence"] == "known"
        )
        assert row["observation_id"] is row["complete_response_evidence"] is None
        usage = row["selected_usage"]
        assert (
            usage["observation_kind"] == "invocation" and usage["definitive_failure_id"]
        )
        assert (
            usage["observation_id"]
            is usage["input_tokens"]
            is usage["output_tokens"]
            is usage["reported_cost"]
            is None
        )
    linked = {
        row["question"]["task_id"]: row
        for row in map(json.loads, files["questions.jsonl"].read_bytes().splitlines())
    }
    assert len(linked) == 3
    rows = list(map(json.loads, files["results"].read_bytes().splitlines()))
    assert [row["trait_id"] for row in rows] == ["00", "01", "02"]
    for row in rows:
        question = linked[row["task_id"]]
        assert question["identity"] == physical[row["request_uid"]]["identity"]
        assert question["identity"]["attempt_id"] == row["attempt_id"]
        assert question["status"] == row["status"] == "errored"
        assert row["error_kind"] == "transport_not_submitted"
        assert question["answer"] is question["observation_id"] is None
        assert row["primary_score"] is row["probabilities"] is row["confidence"] is None

    manifest_path = Path(proof["artifacts"]["manifest"])
    manifest_size = manifest_path.stat().st_size
    manifest_bounds: list[int | None] = []
    read_bytes = Path.read_bytes

    def check_open(
        path: Path, *, byte_length: int | None = None, max_bytes: int | None = None
    ) -> AbstractContextManager[BufferedReader]:
        if path == manifest_path:
            assert byte_length == manifest_size and max_bytes == 1_048_576
            manifest_bounds.append(max_bytes)
        return open_regular_file(path, byte_length=byte_length, max_bytes=max_bytes)

    def check_read_bytes(path: Path) -> bytes:
        assert path != manifest_path, "publication must use the bounded manifest reader"
        return read_bytes(path)

    with monkeypatch.context() as checks:
        checks.setattr(preparation, "open_regular_file", check_open)
        checks.setattr(Path, "read_bytes", check_read_bytes)
        assert publish_decisions_results("001", store=store).handoff_version == 3
    # Initial verification, both exporter preflights and provenance's snapshot read.
    assert len(manifest_bounds) == 4
    assert _execution_rows(store) == execution
    before = snapshot(store)
    reopened = control(
        cli(
            tmp_path,
            "results",
            "open-decisions",
            *RUN,
            "--handoff-sha256",
            publication["data"]["handoff_sha256"],
            credentials=False,
        )
    )
    assert reopened == {**publication, "command": "results open-decisions"}
    assert (
        snapshot(store) == before and (tmp_path / "forwards").read_bytes() == forwards
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.parametrize(
    "mode,grouped,scenario",
    [
        ("live", True, "handoff-filtered"),
        ("live", False, "clean"),
        ("bulk_live", True, "clean"),
        ("bulk_live", False, "handoff-no-usage"),
    ],
)
def test_bound_gemini_result_handoff(
    tmp_path: Path,
    mode: str,
    grouped: bool,
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = rubric_spec(tmp_path, grouped=grouped, mode=mode, traits=3)
    if scenario == "handoff-no-usage":
        spec = spec.model_copy(update={"capture": "minimal"})
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    store = tmp_path / "store"
    publish = ("publish-decisions", *RUN)
    _refused_handoff(tmp_path, *publish)
    done = control(
        cli(
            tmp_path,
            "runs",
            "start",
            *RUN,
            "--preparation-seal",
            seal,
            credentials=True,
            scenario=scenario,
        )
    )
    forwards = (tmp_path / "forwards").read_bytes()
    count = 1 if grouped else 3
    assert len(forwards.splitlines()) == count and done["data"]["results"] == 3
    execution = _execution_rows(store)
    published = control(cli(tmp_path, "results", *publish, credentials=False))
    receipt, files = handoff_files(published)
    assert receipt["source_manifest_sha256"] == seal
    assert receipt["result_rows"] == 3
    pin = published["data"]["handoff_sha256"]
    options = ("open-decisions", *RUN, "--handoff-sha256")
    with ReadOnlyRepository(store) as repo:
        assert receipt["usage_high_water_mark"] == repo.usage_high_water_mark("001")
    rows = [json.loads(line) for line in files["results"].read_bytes().splitlines()]
    physical = [
        json.loads(line) for line in files["physical.jsonl"].read_bytes().splitlines()
    ]
    assert [row["trait_id"] for row in rows] == ["00", "01", "02"]
    assert len(physical) == count == len({row["request_uid"] for row in rows})
    invalid = scenario == "handoff-filtered"
    assert [row["status"] for row in rows] == [
        "complete",
        "invalid" if invalid else "complete",
        "complete",
    ]
    assert all(row["item_id"] == "000" and row["mode"] == mode for row in rows)
    for row in rows:
        assert (
            row["input_tokens"] is row["output_tokens"] is row["category_label"] is None
        )
        if row["status"] == "complete":
            assert row["provider_expected_index"] == (1.550001 if invalid else 1.55)
            assert row["primary_score"] == row["expected_value"] == pytest.approx(5.15)
            assert row["primary_score_kind"] == "expected"
            assert (
                row["modal_category_label"] == "02"
                and row["modal_numeric_category_value"] == 7
            )
            assert row["confidence"] == (0.6499997 if invalid else 0.65)
            assert [
                (p["level_label"], p["probability"]) for p in row["probabilities"]
            ] == [
                ("00", 0.1),
                ("01", 0.25),
                ("02", 0.65),
            ]
        else:
            assert (
                row["confidence"]
                is row["probabilities"]
                is row["primary_score"]
                is None
            )
    for row in physical:
        usage = row["selected_usage"]
        tokens = (None, None) if scenario == "handoff-no-usage" else (120, 0)
        assert (usage["input_tokens"], usage["output_tokens"]) == tokens
        assert usage["reported_cost"] is usage["cache_read_tokens"] is None
    if invalid:
        # A preexisting cut is reproved before issuing a new pin.
        republished = publish_decisions_results("001", store=store)
        assert republished.handoff_version == 3
        assert (
            json.loads(Path(republished.artifacts["handoff"]).read_bytes())["bundle_id"]
            == receipt["bundle_id"]
        )
        copied = tmp_path / "copied"
        shutil.copytree(store, copied)
        _refused_handoff(tmp_path, *publish, store=copied)
        _refused_handoff(tmp_path, *options, pin, store=copied)
        _refused_handoff(
            tmp_path, "open-decisions", "--run", "002", "--handoff-sha256", pin
        )
        _refused_handoff(tmp_path, *options, receipt["bundle_id"])
        artifacts = ArtifactStore(Path(published["artifacts"]["handoff"]).parents[2])
        mismatched = artifacts.put(
            canonical_bytes(
                receipt
                | {"usage_high_water_mark": receipt["usage_high_water_mark"] + 1}
            ),
            "application/json",
        )
        _refused_handoff(tmp_path, *options, mismatched.sha256)
        canonical = files["results"].read_bytes()
        ambiguous = artifacts.put(
            canonical.replace(b"{", b'{"task_kind":"pairwise",', 1),
            "application/x-ndjson",
        )
        routed = artifacts.put(
            canonical_bytes(receipt | {"results": ambiguous.model_dump(mode="json")}),
            "application/json",
        )
        _refused_handoff(tmp_path, *options, routed.sha256)
        files["results"].write_bytes(canonical + b"\n")
        _refused_handoff(tmp_path, *options, pin)
        _refused_handoff(tmp_path, *publish)
        files["results"].write_bytes(canonical)

    assert _execution_rows(store) == execution
    # CLI reopening retains the original store even with no access to registry bytes.
    registry = store / "registry.sqlite3"
    mode_bits = stat.S_IMODE(registry.stat().st_mode)
    before = snapshot(store)
    (tmp_path / "run.json").unlink()
    spec.input.path.unlink()
    registry.chmod(0)
    try:
        reopened = control(cli(tmp_path, "results", *options, pin, credentials=False))
    finally:
        registry.chmod(mode_bits)
    assert reopened == {**published, "command": "results open-decisions"}
    assert snapshot(store) == before

    def no_registry(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("reopening a handoff must not connect to SQLite")

    monkeypatch.setattr(sqlite3, "connect", no_registry)
    assert (
        open_decisions_results("001", store=store, handoff_sha256=pin).handoff_sha256
        == pin
    )
    assert snapshot(store) == before
    assert (tmp_path / "forwards").read_bytes() == forwards


def rubric_spec(root: Path, *, grouped: bool, mode: str, traits: int = 12) -> RunSpecV4:
    base = native_spec(root / "input", traits=traits)
    return gemini_spec(
        base,
        execution={
            **base.execution.model_dump(),
            "mode": mode,
            "request_grouping": (
                base.execution.request_grouping.model_dump()
                if grouped
                else {"mode": "single"}
            ),
        },
    )


def prepare_bound(
    root: Path, spec: RunSpecV4, *, lose_reply: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = control(cli(root, "runs", "prepare-identity", *RUN, credentials=False))
    saved = selected["data"]["preparation_identity"]
    identity = ("--preparation-identity", saved)
    prepared = cli(
        root,
        "runs",
        "prepare",
        *RUN,
        *identity,
        "--config",
        config_path(root, spec),
        credentials=False,
        fault="after_preparation_seal" if lose_reply else "",
    )
    if lose_reply:
        assert prepared.returncode == 79 and prepared.stdout == ""
    status = (
        control(cli(root, "runs", "status", *RUN, credentials=False))
        if lose_reply
        else control(prepared)
    )
    proof = control(
        cli(root, "runs", "preparation-proof", *RUN, *identity, credentials=False)
    )
    seal = proof["data"]["source_manifest_sha256"]
    assert proof["run_id"] == status["run_id"] == selected["run_id"] == "001"
    assert (
        proof["artifacts"]["store"]
        == selected["artifacts"]["store"]
        == str(root / "store")
    )
    assert proof["data"]["preparation_identity"] == saved
    assert proof["data"]["preparation_proof_version"] == 1
    assert seal == bytes_digest(Path(proof["artifacts"]["manifest"]).read_bytes())
    assert status["data"]["preparation"] == {
        "preparation_version": 1,
        "source_manifest_sha256": seal,
    }
    assert status["run_status"] == "submitted"
    assert (
        status["data"]["decisions"]["known_invocations"]
        == status["data"]["results"]
        == 0
    )
    assert not (root / "forwards").exists()
    return selected, proof


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_rubric_preserves_prepared_identities_and_physical_usage(
    tmp_path: Path,
    grouped: bool,
    mode: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=grouped, mode=mode)
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    count = 1 if grouped else 12
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        original = list(repo.iter_attempts("001"))
        assert len(original) == count and all(a.state == "prepared" for a in original)
        assert list(repo.iter_submissions("001")) == []

    done = control(cli(tmp_path, *start, credentials=True))
    assert done["run_status"] == "completed" and done["run_id"] == "001"
    data = done["data"]
    assert data["preparation"]["source_manifest_sha256"] == seal
    assert data["planned_requests"] == data["attempts"] == count
    assert data["successful_results"] == 12 and data["retry_operations"] == 0
    assert data["decisions"]["known_invocations"] == count
    assert data["decisions"]["input_tokens"] == count * 120
    assert data["decisions"]["output_tokens"] == 0
    wire = (tmp_path / "bound-forwards.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in wire] == [
        physical_identity("001", a.request_uid, a.attempt_id).model_dump(
            exclude={"identity_version", "schema_version"}
        )
        for a in original
    ]
    with ReadOnlyRepository(store) as repo:
        rows = list(repo.iter_results("001"))
        assert {r.attempt_id for r in rows} == {a.attempt_id for a in original}
        assert [r.task_id for r in rows] == [
            task
            for a in original
            for task in repo.attempt_task_ids("001", a.attempt_id)
        ]
        assert all(r.manifest_sha256 == seal and r.mode == mode for r in rows)
        assert repo.usage_high_water_mark("001") == count
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        for submission in repo.iter_submissions("001"):
            acknowledgment = read_acknowledgment(artifacts, submission.submission_id)
            receipt = read_receipt(artifacts, submission.submission_id)
            assert acknowledgment is not None and receipt is not None
            acknowledgment.verify_submission(submission)
            receipt.verify_submission(submission)
    reopened = control(cli(tmp_path, *start, credentials=False))
    assert reopened["data"]["decisions"] == data["decisions"]
    assert (tmp_path / "bound-forwards.jsonl").read_text().splitlines() == wire


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_rubric_recovers_never_sent_work_after_lost_ack(
    tmp_path: Path,
    mode: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=False, mode=mode, traits=3)
    selected, proof = prepare_bound(tmp_path, spec, lose_reply=True)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        original = list(repo.iter_attempts("001"))
    lost = cli(tmp_path, *start, fault="forward", credentials=True)
    assert lost.returncode == 79 and lost.stdout == ""
    before = control(cli(tmp_path, "runs", "status", *RUN, credentials=False))
    assert before["data"]["submission_certainty"]["unknown"] == 1
    assert before["data"]["recovery_required"] is True
    after = control(cli(tmp_path, *start, credentials=True))
    assert after["run_id"] == "001" and after["run_status"] == "partial"
    assert after["data"]["preparation"] == before["data"]["preparation"]
    assert after["data"]["submission_certainty"]["unknown"] == 1
    assert after["data"]["successful_results"] == 2
    decisions = after["data"]["decisions"]
    assert decisions["known_invocations"] == 2 and decisions["invocation_unknown"] == 1
    assert (
        decisions["usage_evidence"] == "partial" and decisions["input_tokens"] is None
    )
    saved = ("--preparation-identity", selected["data"]["preparation_identity"])
    confirmed = control(
        cli(tmp_path, "runs", "preparation-proof", *RUN, *saved, credentials=False)
    )
    assert confirmed == proof
    replay = control(cli(tmp_path, *start, credentials=False))
    assert (
        replay["data"]["submission_certainty"] == after["data"]["submission_certainty"]
    )
    assert replay["data"]["retry_operations"] == 0
    with ReadOnlyRepository(store) as repo:
        assert [(a.attempt_id, a.state) for a in repo.iter_attempts("001")] == [
            (a.attempt_id, state)
            for a, state in zip(
                original,
                ("uncertain", "normalized", "normalized"),
                strict=True,
            )
        ]
        assert repo.usage_high_water_mark("001") == 2
        assert [
            (record.usage.input_tokens, record.usage.output_tokens)
            for record in repo.iter_evidence("001")
            if record.identity.observation_id is not None
        ] == [(120, 0), (120, 0)]
    assert [
        json.loads(line)["attempt_id"]
        for line in (tmp_path / "bound-forwards.jsonl").read_text().splitlines()
    ] == [a.attempt_id for a in original]
    _refused_handoff(tmp_path, "publish-decisions", *RUN)


def test_bound_rubric_refuses_to_dispatch_without_matching_proof(
    tmp_path: Path,
) -> None:
    spec = rubric_spec(tmp_path, grouped=True, mode="live")
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN)
    for args in (
        start,
        (*start, "--preparation-seal", "0" * 64),
        ("runs", "resume", *RUN),
    ):
        process = cli(tmp_path, *args, credentials=False)
        assert json.loads(process.stdout)["error"]["category"] == "validation"
    copied = tmp_path / "copied"
    shutil.copytree(tmp_path / "store", copied)
    process = cli(
        tmp_path, *start, "--preparation-seal", seal, credentials=False, store=copied
    )
    assert json.loads(process.stdout)["status"] == "error"
    config = tmp_path / "run.json"
    document = json.loads(config.read_text())
    document["execution"]["request_grouping"] = {"mode": "single"}
    config.write_text(json.dumps(document), encoding="utf-8")
    changed = cli(tmp_path, *start, "--preparation-seal", seal, credentials=False)
    assert json.loads(changed.stdout)["status"] == "error"
    assert not (tmp_path / "forwards").exists()


def test_bound_grouped_rubric_recovers_a_saved_response_without_retry(
    tmp_path: Path,
) -> None:
    spec = rubric_spec(tmp_path, grouped=True, mode="bulk_live")
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    interrupted = cli(
        tmp_path,
        *start,
        credentials=True,
        scenario="filtered",
        fault="after_evidence_receipt",
    )
    assert interrupted.returncode == 79 and interrupted.stdout == ""

    recovered = control(cli(tmp_path, *start, credentials=False))
    assert recovered["run_status"] == "partial"
    assert recovered["data"]["successful_results"] == 11
    assert recovered["data"]["results"] == 12
    assert recovered["data"]["unresolved_submissions"] == 0
    assert recovered["data"]["decisions"]["known_invocations"] == 1
    assert recovered["data"]["decisions"]["input_tokens"] == 120
    with ReadOnlyRepository(tmp_path / "store") as repo:
        failed = next(
            row for row in repo.iter_results("001") if row.status == "invalid"
        )
    refused = cli(
        tmp_path,
        "resume",
        *RUN,
        "--retry-task",
        failed.task_id,
        "--retry-id",
        "retry-001",
        credentials=False,
    )
    assert json.loads(refused.stdout)["error"]["category"] == "retry_account_unverified"
    assert (
        control(cli(tmp_path, *start, credentials=False))["data"]["retry_operations"]
        == 0
    )
    assert (tmp_path / "forwards").read_text().splitlines() == ["decisions"]


@pytest.mark.parametrize(
    "unsupported", ["implicit-single", "no-identity", "wrong-model", "token-limit"]
)
def test_unsupported_bound_preparation_fails_before_reserving_run(
    tmp_path: Path,
    unsupported: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=False, mode="bulk_live")
    config = Path(config_path(tmp_path, spec))
    selected = control(
        cli(tmp_path, "runs", "prepare-identity", *RUN, credentials=False)
    )
    identity = ("--preparation-identity", selected["data"]["preparation_identity"])
    document = json.loads(config.read_text())
    if unsupported == "implicit-single":
        del document["execution"]["request_grouping"]
    elif unsupported == "no-identity":
        identity = ()
    elif unsupported == "wrong-model":
        document["model"] = "gemini-2.5-flash"
    else:
        document["execution"]["bulk_limits"] = {"tokens_per_minute": 100}
    config.write_text(json.dumps(document), encoding="utf-8")
    command = ("runs", "prepare", *RUN, *identity, "--config", str(config))
    refused = cli(tmp_path, *command, credentials=False)
    assert json.loads(refused.stdout)["status"] == "error"
    assert (
        control(cli(tmp_path, "runs", "list", credentials=False))["data"]["runs"] == []
    )
    assert not (tmp_path / "forwards").exists()
