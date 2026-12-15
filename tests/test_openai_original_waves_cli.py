"""Original public Responses waves through independent installed CLI processes."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import subprocess
from collections.abc import Generator
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from batch_clock import batch_clock
from openai_batch_fixture import Service, install, specification
from test_openai_comparative_batch_cli import MODELS, study_config
from test_openai_responses_batch_study import MECHANISM, cli, companion, records

from judgmentllm import acollect_batch, native_batch
from judgmentllm.batch_models import BatchControlOptionsV1
from judgmentllm.config import load_run_spec
from judgmentllm.execution import _openai_original_waves
from judgmentllm.lifecycle_models import BatchProgressEventV1
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.ownership import executor_is_active
from judgmentllm.persistence.repository import ReadOnlyRepository, run_directory_path

POSTS = [("POST", "/v1/files"), ("POST", "/v1/batches")]


def prepare(
    root: Path,
    *,
    comparative: bool = False,
    requests: int = 3,
    explanations: int = 0,
    job_options: tuple[str, ...] = (),
    expected_jobs: int | None = None,
):
    if comparative:
        config = study_config(MODELS[0])
        source = root / "items.jsonl"
        source.write_text(
            '{"item_id":"001","text":"First synthetic essay."}\n'
            '{"item_id":"002","text":"Second synthetic essay."}\n',
            encoding="utf-8",
        )
        pairs = root / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(
                    {
                        "pair_id": "01",
                        "pair_uid": f"{index:03d}",
                        "trait_id": "01",
                        "left_item_id": "001",
                        "right_item_id": "002",
                        "presented_order": ["002", "001"]
                        if index % 2
                        else ["001", "002"],
                    }
                )
                + "\n"
                for index in range(1, requests + 1)
            ),
            encoding="utf-8",
        )
        config["input"] = {"path": str(source), "format": "jsonl"}
        config["pairs"] = {"path": str(pairs), "format": "jsonl"}
        config["criteria"] = [
            {"trait_id": "01", "name": "Quality", "description": "Compare"}
        ]
    else:
        config = specification(
            root, responses=requests, traits=2, explanations=bool(explanations)
        ).model_dump(mode="json")
        config["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
        config["generation"] = {"max_output_tokens": 32_768 if explanations else 1024}
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    store = root / "store"
    selection = ("--run", "001", "--store", str(store))
    service = Service(root / "service.sqlite")
    service.set("original_wave_members", 2)
    prepared = cli(
        root,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(path),
        *job_options,
        study=True,
        key="",
    )
    assert service.events() == []
    assert prepared["batch"]["jobs"] == (expected_jobs or (requests + 1) // 2)
    service.configure(store, load_run_spec(path), padding=explanations)
    return selection, service, prepared


def posts(service: Any):
    return [event for event in service.events() if event[0] == "POST"]


def named_audit(root: Path, selection: tuple[str, ...]):
    audit = cli(root, "results", "provenance", *selection)
    bundle = audit["manifest"]["bundle_id"]
    assert audit == cli(
        root, "results", "provenance", *selection, "--bundle-id", bundle
    )
    return audit


def exercise_original_waves(
    tmp_path: Path, comparative: bool, *, automatic: bool = False
):
    selection, service, prepared = prepare(tmp_path, comparative=comparative)
    invoke = partial(cli, tmp_path, "batch", study=True)
    assert [j["state"] for j in prepared["original_jobs"]] == [
        "ready",
        "capacity_waiting",
    ]

    first = invoke("submit", *selection, exit_code=3)
    assert first["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert [j["state"] for j in first["original_jobs"]] == [
        "accepted",
        "capacity_waiting",
    ]
    assert posts(service) == POSTS

    partial_status = invoke("collect", *selection, "--wait", exit_code=3)
    assert partial_status["batch"]["missing_members"] == 1
    assert posts(service) == POSTS
    partial_audit = named_audit(tmp_path, selection)
    assert partial_audit["manifest"]["cut"]["member_receipt_count"] == 2
    invoke(
        "retry",
        *selection,
        "--bundle-id",
        partial_audit["manifest"]["bundle_id"],
        "--inspect",
        key="",
        exit_code=2,
        error_category="unsupported_capability",
    )
    traffic = list(service.events())
    invoke(
        "resume",
        *selection,
        key="synthetic-replacement-key",
        exit_code=2,
        error_message="OpenAI Batch waves require their original credential",
    )
    assert service.events() == [*traffic, ("LOOKUP", "openai")]

    if automatic:
        final = invoke(
            "collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "20"
        )
        second = final["original_jobs"][1]["acceptance"]
        assert second["create_receipt"]["remote_id"] == "batch_2"
    else:
        # Interrupt after Wave 2's create receipt is saved and before SQL projection.
        invoke("resume", *selection, cut="create-receipt", exit_code=77)
        assert posts(service) == POSTS * 2
        before = invoke("status", *selection, key="")
        second = before["original_jobs"][1]["acceptance"]
        assert second["create_receipt"]["remote_id"] == "batch_2"
        assert before["batch"]["accepted_jobs"] == 1

        recovered = invoke("collect", *selection, "--wait", exit_code=3)
        assert recovered["original_jobs"][1]["acceptance"] == second
        final = invoke("collect", *selection, "--wait")
    assert final["batch"]["accepted_jobs"] == 2
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][1]["acceptance"] == second
    assert posts(service) == POSTS * 2
    assert ("GET", "/v1/batches/batch_2") in service.events()
    assert ("GET", "/v1/files/file-output_2/content") in service.events()

    audit = named_audit(tmp_path, selection)
    jobs = records(companion(audit, "jobs.jsonl"))
    members = records(companion(audit, "members.jsonl"))
    assert [j["remote_id"] for j in jobs] == ["batch_1", "batch_2"]
    assert [len(m["result_ids"]) for m in members] == [1 if comparative else 2] * 3
    assert len({m["preparation"]["attempt_id"] for m in members}) == 3
    assert sum(m["evidence"]["usage"]["input_tokens"] for m in members) == 60
    assert sum(m["evidence"]["usage"]["output_tokens"] for m in members) == 30
    with service.connect() as db:
        uploads = db.execute(
            "SELECT body FROM files WHERE purpose='batch' ORDER BY id"
        ).fetchall()
    for job, (body,) in zip(jobs, uploads, strict=True):
        assert bytes_digest(body) == job["preparation"]["input"]["sha256"]
        assert [json.loads(row)["custom_id"] for row in body.splitlines()] == [
            m["preparation"]["member_key"]
            for m in members
            if m["preparation"]["shard_id"] == job["preparation"]["shard_id"]
        ]
    if comparative:
        links = invoke("crosswalk", *selection, "--file", key="", full_envelope=True)
        rows = records(Path(links["artifacts"]["crosswalk"]))
        assert [row["presented_order"] for row in rows] == [
            ["002", "001"],
            ["001", "002"],
            ["002", "001"],
        ]
        assert [row["original_order"] for row in rows] == [["001", "002"]] * 3
        assert [row["pair_uid"] for row in rows] == ["001", "002", "003"]
        assert [row["attempt_id"] for row in rows] == [
            member["preparation"]["attempt_id"] for member in members
        ]
    invoke("collect", *selection, "--wait")
    assert posts(service) == POSTS * 2
    assert (
        records(companion(named_audit(tmp_path, selection), "members.jsonl")) == members
    )
    bundle = partial_audit["manifest"]["bundle_id"]
    assert (
        cli(tmp_path, "results", "provenance", *selection, "--bundle-id", bundle)
        == partial_audit
    )
    return partial_audit, audit, final


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_original_waves(tmp_path: Path, comparative: bool) -> None:
    exercise_original_waves(tmp_path, comparative)


@pytest.mark.r_interop
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_r_reads_installed_original_wave_result_shape(
    tmp_path: Path, comparative: bool
) -> None:
    partial_audit, final_audit, final_status = exercise_original_waves(
        tmp_path, comparative, automatic=True
    )
    status_path = tmp_path / "final-status.json"
    status_path.write_text(json.dumps(final_status), encoding="utf-8")
    rscript = shutil.which("Rscript")
    assert rscript is not None
    script = Path(__file__).parent / "fixtures/openai_original_waves.R"
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(script),
            str(status_path),
            str(companion(partial_audit, "results.jsonl")),
            str(companion(final_audit, "results.jsonl")),
            str(companion(final_audit, "results_r.csv")),
            str(companion(final_audit, "members.jsonl")),
            "comparative" if comparative else "rubric",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lost_create_ack_keeps_capacity_held_without_replay(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, requests=5)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    invoke("collect", *selection, "--wait", exit_code=3)
    service.set("lose_create_ack", True)
    pending = invoke("resume", *selection, exit_code=3)
    assert [j["state"] for j in pending["original_jobs"]] == [
        "accepted",
        "acceptance_uncertain",
        "capacity_waiting",
    ]
    assert pending["batch"]["unresolved_operations"] == 1
    assert posts(service) == POSTS * 2
    service.set("lose_create_ack", False)
    for command in (("resume",), ("submit",), ("collect", "--wait", "--advance-waves")):
        reopened = invoke(*command, *selection, exit_code=3)
        assert reopened["original_jobs"] == pending["original_jobs"]
    assert posts(service) == POSTS * 2


def test_restart_after_upload_receipt_uses_same_file(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="after_batch_operation_receipt", exit_code=77)
    assert posts(service) == POSTS[:1]
    booked = invoke("status", *selection, key="")
    assert booked["original_jobs"][0]["state"] == "upload_accepted"
    invoke("submit", *selection, key="synthetic-replacement-key", exit_code=2)
    assert posts(service) == POSTS[:1]
    submitted = invoke("resume", *selection, exit_code=3)
    assert submitted["original_jobs"][0]["state"] == "accepted"
    assert posts(service) == POSTS


@pytest.mark.parametrize(
    ("boundary", "state", "resumed_posts"),
    [
        ("after_openai_original_wave", "ready", POSTS),
        ("after_batch_intent", "acceptance_uncertain", []),
    ],
)
def test_interruption_before_first_forward(
    tmp_path: Path, boundary: str, state: str, resumed_posts: list[tuple[str, str]]
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut=boundary, exit_code=77)
    assert posts(service) == []
    pending = invoke("status", *selection, key="")
    assert pending["original_jobs"][0]["state"] == state
    invoke("resume", *selection, exit_code=3)
    assert posts(service) == resumed_posts


@contextmanager
def corrupt_synthetic_registry(
    db_path: Path, *triggers: str
) -> Generator[sqlite3.Connection]:
    """Restore the immutable schema after injecting damage into a disposable fixture."""
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("BEGIN")
        definitions: list[str] = []
        for trigger in triggers:
            (definition,) = db.execute(
                "SELECT sql FROM sqlite_schema WHERE type='trigger' AND name=?",
                (trigger,),
            ).fetchone()
            assert isinstance(definition, str)
            definitions.append(definition)
            db.execute(f"DROP TRIGGER {trigger}")
        yield db
        for definition in definitions:
            db.execute(definition)


@pytest.mark.parametrize("residue", ["intent", "receipt", "submission-event"])
def test_incomplete_create_journal_holds_original_wave(
    tmp_path: Path, residue: str
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="after_batch_operation_receipt", exit_code=77)
    cut = "create_receipt" if residue == "receipt" else "after_batch_intent"
    invoke("resume", *selection, cut=cut, exit_code=77)
    before = posts(service)
    assert before == (POSTS if residue == "receipt" else POSTS[:1])

    store = tmp_path / "store"
    run = run_directory_path(store, "001")
    db_path = store / "registry.sqlite3"
    with corrupt_synthetic_registry(
        db_path,
        "batch_operations_immutable_delete",
        "submissions_no_delete",
        "events_no_delete",
        "artifacts_no_delete",
    ) as db:
        (instance, digest) = db.execute(
            "SELECT instance_id,intent_sha256 FROM batch_operations WHERE kind='create'"
        ).fetchone()
        db.execute("DELETE FROM batch_operations WHERE instance_id=?", (instance,))
        db.execute("DELETE FROM submissions WHERE submission_id=?", (instance,))
        if residue != "intent":
            db.execute(
                "DELETE FROM events WHERE entity_kind='artifact' AND entity_id=?",
                (digest,),
            )
            db.execute("DELETE FROM artifacts WHERE sha256=?", (digest,))
            (run / "objects" / digest[:2] / digest).unlink()
        if residue != "submission-event":
            db.execute(
                "DELETE FROM events WHERE entity_kind='submission' AND entity_id=?",
                (instance,),
            )

    try:
        invoke("resume", *selection, exit_code=1, error_category="execution")
    finally:
        assert posts(service) == before
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(
            "SELECT count(*) FROM batch_operations WHERE kind='create'"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM batches WHERE remote_id IS NOT NULL"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM batch_facts WHERE entity_id LIKE 'openai-original-wave:%'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("damage", ["missing-response", "different-result-observation"])
def test_unverified_retained_member_holds_followup_wave(
    tmp_path: Path, damage: str
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    # Exhaust the output and empty error sources without advancing the send wave.
    for _ in range(2):
        invoke("collect", *selection, "--wait", exit_code=3)
    audit = named_audit(tmp_path, selection)
    first, second, later = records(companion(audit, "members.jsonl"))
    assert first["evidence"] and second["evidence"] and later["evidence"] is None
    assert posts(service) == POSTS

    store = tmp_path / "store"
    db_path = store / "registry.sqlite3"
    if damage == "missing-response":
        retained = first["evidence"]["retained"]["relative_path"]
        (run_directory_path(store, "001") / retained).unlink()
    else:
        with corrupt_synthetic_registry(
            db_path, "results_no_update", "results_identity", "results_evidence"
        ) as db:
            assert (
                db.execute(
                    "UPDATE results SET observation_id=? WHERE result_seq=?",
                    (
                        second["evidence"]["identity"]["observation_id"],
                        first["result_ids"][0],
                    ),
                ).rowcount
                == 1
            )

    try:
        invoke("resume", *selection, exit_code=1, error_category="execution")
    finally:
        assert posts(service) == POSTS
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(
            "SELECT count(*) FROM batch_facts WHERE entity_id LIKE 'openai-original-wave:%'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_wait_advances_original_waves(
    tmp_path: Path, comparative: bool
) -> None:
    selection, service, prepared = prepare(
        tmp_path, comparative=comparative, requests=5
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    untouched = invoke(
        "collect", *selection, "--wait", "--wait-seconds", "1", exit_code=3
    )
    assert untouched["batch"]["accepted_jobs"] == 0
    assert service.events() == []

    final = invoke(
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "20",
        "--max-result-rows",
        "1",
    )
    assert final["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert final["batch"]["accepted_jobs"] == 3
    assert final["batch"]["missing_members"] == 0
    assert not final["batch"]["recovery_required"]
    assert posts(service) == POSTS * 3
    members = records(companion(named_audit(tmp_path, selection), "members.jsonl"))
    assert len({m["preparation"]["attempt_id"] for m in members}) == 5
    assert sum(m["evidence"]["usage"]["output_tokens"] for m in members) == 50


def test_wait_recovers_after_expiry_and_original_receipt_checkpoint(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(tmp_path)
    service.set("initial_status", "in_progress")
    invoke = partial(cli, tmp_path, "batch", study=True)
    wait = ("collect", *selection, "--wait", "--advance-waves")
    pending = invoke(*wait, "--wait-seconds", "2", exit_code=3)
    assert pending["batch"]["accepted_jobs"] == 1
    original = pending["original_jobs"][0]["acceptance"]
    assert original["create_receipt"]["remote_id"] == "batch_1"
    assert posts(service) == POSTS
    assert ("GET", "/v1/batches/batch_1") in service.events()

    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.status', 'completed') WHERE id='batch_1'"
        )
    service.set("initial_status", "completed")
    invoke(*wait, "--wait-seconds", "15", cut="create-receipt", exit_code=77)
    assert posts(service) == POSTS * 2
    final = invoke(*wait, "--wait-seconds", "15")
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][0]["acceptance"] == original
    assert (
        final["original_jobs"][1]["acceptance"]["create_receipt"]["remote_id"]
        == "batch_2"
    )
    assert posts(service) == POSTS * 2


def test_terminal_file_missing_member_holds_original_wait(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, explanations=4_096)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    file_id = "file-output_1"
    raw, _ = service.file(file_id)
    row = raw.splitlines(keepends=True)[0]
    service.file(file_id, body=row, declared=len(row))
    wait = ("collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "15")
    partial_status = invoke(*wait, exit_code=3)
    assert partial_status["batch"]["missing_members"] == 2
    assert partial_status["batch"]["accepted_jobs"] == 1
    assert posts(service) == POSTS
    audit = named_audit(tmp_path, selection)
    assert audit["manifest"]["cut"]["member_receipt_count"] == 1
    first = [m for m in records(companion(audit, "members.jsonl")) if m["evidence"]]
    assert len(first) == 1
    assert len(first[0]["result_ids"]) == 2
    assert (
        invoke(*wait, exit_code=3)["original_jobs"] == partial_status["original_jobs"]
    )
    assert posts(service) == POSTS


def test_preparation_splits_on_estimated_quota_and_collects_larger_frames(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        requests=3,
        explanations=40_000,
        expected_jobs=2,
        job_options=("--max-job-requests", "3", "--queue-input-tokens", "22000"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    body, size = service.file("file-output_1")
    assert len(body.splitlines()) == 2
    assert size == len(body) > 128 * 1024
    assert all(
        64 * 1024 < len(row) < 128 * 1024 for row in body.splitlines(keepends=True)
    )
    first = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3
    )
    assert first["batch"]["missing_members"] == 2
    final = invoke(
        "collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "20"
    )
    assert final["batch"]["missing_members"] == 0
    assert (
        final["original_jobs"][0]["acceptance"]
        == first["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True], ids=["deadline", "interrupt"])
async def test_original_wave_wait_reports_progress_and_preserves_accepted_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    _, service, _ = prepare(tmp_path)
    store = tmp_path / "store"
    service.set("initial_status", "in_progress")
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)
    events: list[BatchProgressEventV1] = []
    with batch_clock(monkeypatch) as clock:

        async def idle(seconds: float) -> None:
            with ReadOnlyRepository(store) as repo:
                assert not executor_is_active(repo, "001")
            if seconds and interrupt:
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
            # Advance past a progress tick between deliberately distant poll rounds.
            if seconds and not interrupt:
                clock.advance(10)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                clock.advance(seconds - 10)
            await asyncio.sleep(0)

        monkeypatch.setattr(native_batch, "sleep", idle)

        async def collect():
            return await acollect_batch(
                "001",
                store=store,
                wait=True,
                advance_waves=True,
                options=BatchControlOptionsV1(poll_interval_seconds=6 * 3600),
                progress=events.append,
            )

        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.create_task(collect())
            assert [event.stage for event in events] == ["started", "interrupted"]
            with ReadOnlyRepository(store) as repo:
                assert not executor_is_active(repo, "001")
            traffic = list(service.events())
            status = native_batch.get_batch_status("001", store=store)
            assert status.batch.accepted_jobs == 1
            assert (
                status.original_jobs and status.original_jobs[0].acceptance is not None
            )
            assert traffic == service.events()
        else:
            pending = await collect()
            assert pending.batch.accepted_jobs == 1 and pending.outcome == "partial"
            assert clock.time() == clock.start + 86_400
            assert (
                len(
                    [
                        event
                        for event in service.events()
                        if event == ("GET", "/v1/batches/batch_1")
                    ]
                )
                == 4
            )
            assert events[0].stage == "started"
            assert any(event.stage == "heartbeat" for event in events)
            assert any(
                event.stage == "pending"
                and event.local
                and event.local.accepted_jobs == 1
                for event in events
            )
            assert events[-1].stage == "deadline_expired"
            assert events[-1].elapsed_seconds == 86_400
    assert posts(service) == POSTS


def test_wave_wait_keeps_rejected_create_held_without_authoritative_recovery(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    wait = ("collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "10")
    service.set("reject_create_for_capacity", True)
    pending = invoke(*wait, exit_code=3)
    assert pending["batch"]["accepted_jobs"] == 0
    assert pending["batch"]["unresolved_operations"] == 1
    assert posts(service) == POSTS
    with service.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone() == (0,)
    service.set("reject_create_for_capacity", False)
    reopened = invoke(*wait, exit_code=3)
    assert reopened["original_jobs"] == pending["original_jobs"]
    assert posts(service) == POSTS


@pytest.mark.asyncio
async def test_original_wave_does_not_forward_after_final_guard_expires_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, service, _ = prepare(tmp_path)
    store = tmp_path / "store"
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)
    original_guard = _openai_original_waves.OpenAIBatchSession.check_forward
    guard_times: list[float] = []

    with batch_clock(monkeypatch) as clock, monkeypatch.context() as patch:

        def final_guard(session: _openai_original_waves.OpenAIBatchSession) -> None:
            original_guard(session)
            guard_times.append(clock.time())
            clock.advance(2)

        patch.setattr(
            _openai_original_waves.OpenAIBatchSession, "check_forward", final_guard
        )
        pending = await acollect_batch(
            "001", store=store, wait=True, advance_waves=True, wait_seconds=1
        )
        assert guard_times == [clock.start]
        assert clock.time() == clock.start + 2

    assert posts(service) == []
    assert pending.outcome == "partial"
    assert pending.batch.accepted_jobs == 0
    assert pending.batch.unresolved_operations == 1
    assert pending.original_jobs is not None
    assert [job.state for job in pending.original_jobs] == [
        "acceptance_uncertain",
        "capacity_waiting",
    ]
    reopened = await acollect_batch(
        "001", store=store, wait=True, advance_waves=True, wait_seconds=1
    )
    assert reopened.original_jobs == pending.original_jobs
    assert posts(service) == []


def test_installed_wave_wait_stops_on_unfit_collection_budget(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, explanations=4096)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    first = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3
    )
    assert first["batch"]["missing_members"] == 2

    def checkpoint() -> tuple[tuple[str, str], ...]:
        with ReadOnlyRepository(tmp_path / "store") as repo:
            return tuple(
                (row[0], row[1])
                for row in repo.connection.execute(
                    "SELECT entity_id, receipt_sha256 FROM batch_facts WHERE run_id='001' "
                    "AND kind='cursor' AND json_extract(record_json,'$.prefix_sha256') IS NOT NULL "
                    "ORDER BY fact_seq"
                )
            )

    before = checkpoint()
    assert len(before) == 1
    traffic_start = len(service.events())
    result = invoke(
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "2",
        "--max-io-steps",
        "40",
        exit_code=3,
    )
    assert result["collection"]["selection_pending"]
    assert "collection_budget_unfit" in result["collection"]["codes"]
    assert result["original_jobs"] == first["original_jobs"]
    assert result["batch"]["missing_members"] == 2
    assert checkpoint() == before
    assert [
        event for event in service.events()[traffic_start:] if event[0] == "GET"
    ] == [("GET", "/v1/files/file-output_1")]
    assert posts(service) == POSTS
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
