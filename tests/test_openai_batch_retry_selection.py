"""Synthetic original-job evidence for read-only OpenAI retry selection."""

from __future__ import annotations

import json
import socket
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from fixture_artifacts import snapshot
from openai_batch_fixture import Service, install, specification
from test_openai_batch_recovery import setup

from judgmentllm import (
    BatchControlOptionsV1,
    collect_batch,
    poll_batch,
    prepare_batch,
    resume_batch,
    submit_batch,
)
from judgmentllm.batch_models import (
    BatchMemberReceiptV1,
    BatchStopV1,
    OpenAIBatchAdmissionV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution import _openai_batch_failure, openai_batch_audit
from judgmentllm.execution.batch_exports import (
    BatchAuditManifestV2,
    BatchAuditReportV1,
    export_batch_audit,
)
from judgmentllm.execution.openai_batch import OpenAIBatchSession
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
    select_openai_batch_retry_candidates,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.native_batch import read_reference, record_stop, stopped
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers import openai_batch
from judgmentllm.providers.openai_batch_response import OpenAIBatchFailureCategory

if TYPE_CHECKING:
    from scripts.openai_batch_fixture import Service as SyntheticService


def error_row(member: str, code: str) -> bytes:
    return (
        json.dumps(
            {
                "custom_id": member,
                "response": None,
                "error": {"code": code, "message": "synthetic provider error"},
            }
        )
        .encode()
        .ljust(256)
        + b"\n"
    )


def test_select_original_grouped_requests_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = Service(tmp_path / "service.sqlite")
    service.set("initial_status", "expired")
    install(monkeypatch, service)
    spec = specification(tmp_path, capture="minimal", responses=6, traits=2)
    store, scratch = tmp_path / "store", tmp_path / "verification"
    scratch.mkdir()
    prepare_batch(spec, store=store, run_id="001")
    service.configure(store, spec)
    with ReadOnlyRepository(store) as repository, service.connect() as db:
        (last_key,) = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members ORDER BY position DESC LIMIT 1"
        ).fetchone()
        (payload,) = db.execute(
            "SELECT text FROM outputs WHERE member=?", (last_key,)
        ).fetchone()
        response = json.loads(payload)
        response["scores"].pop()
        db.execute(
            "UPDATE outputs SET text=? WHERE member=?", (json.dumps(response), last_key)
        )
    submit_batch("001", store=store, spec=spec)
    poll_batch("001", store=store)
    wire = service.file("file-output_1")[0].splitlines(keepends=True)
    success, *remaining = [json.loads(row)["custom_id"] for row in wire]
    expired, other_expired, invalid, historical, missing = remaining
    output = wire[0]
    errors = b"".join(
        error_row(key, code)
        for key, code in (
            (expired, "batch_expired"),
            (other_expired, "batch_expired"),
            (invalid, "invalid_json_line"),
            (historical, "batch_expired"),
        )
    )
    service.file("file-output_1", body=output, declared=len(output))
    service.file("file-error_1", body=errors, declared=len(errors))

    bind_initial = _openai_batch_failure.bind_initial

    def bind_except_historical(
        repository: Repository,
        receipt: BatchMemberReceiptV1,
        category: OpenAIBatchFailureCategory,
    ) -> None:
        # Simulate a receipt committed before the classification feature.
        if receipt.member_key != historical:
            bind_initial(repository, receipt, category)

    monkeypatch.setattr(_openai_batch_failure, "bind_initial", bind_except_historical)
    early = export_batch_audit("001", store)
    collect_batch("001", store=store, spec=spec)
    collect_batch(
        "001",
        store=store,
        spec=spec,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    partial = export_batch_audit("001", store)
    # The deliberately missing member leaves recovery required even after EOF.
    resume_batch("001", store=store, spec=spec)
    settled = export_batch_audit("001", store)

    calls = 0
    verify_named = openai_batch_audit.verify_named_openai

    def verify_once(
        repository: Repository,
        store: ArtifactStore,
        manifest: ExecutableRunManifestV13,
        bundle: BatchAuditManifestV2,
        paths: dict[str, Path],
        *,
        scratch_directory: Path | None = None,
    ) -> None:
        nonlocal calls
        calls += 1
        verify_named(
            repository,
            store,
            manifest,
            bundle,
            paths,
            scratch_directory=scratch_directory,
        )

    def forbidden(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail(
            "Selection attempted credentials, I/O to the provider, or registry writes"
        )

    monkeypatch.setattr(openai_batch_audit, "verify_named_openai", verify_once)

    def select(
        report: BatchAuditReportV1, request_uids: Sequence[str] | None = None
    ) -> OpenAIBatchRetrySelection:
        previous = calls
        before, network = snapshot(store), service.events()
        with monkeypatch.context() as patch:
            patch.setattr(Repository, "__init__", forbidden)
            patch.setattr(openai_batch, "_resolve_credentials", forbidden)
            patch.setattr(openai_batch.OpenAIBatchAdapter, "client", forbidden)
            patch.setattr(socket.socket, "connect", forbidden)
            result = select_openai_batch_retry_candidates(
                store,
                "001",
                bundle_id=report.manifest.bundle_id,
                scratch_directory=scratch,
                request_uids=request_uids,
            )
        assert calls == previous + 1
        assert (snapshot(store), service.events()) == (before, network)
        assert not list(scratch.iterdir())
        return result

    all_rows = select(settled)
    by_key = {row.member_key: row for row in all_rows.requests}
    assert len(all_rows.requests) == len(by_key) == 6
    assert {row.member_key for row in all_rows.candidates} == {expired, other_expired}
    assert {key: row.reason for key, row in by_key.items()} == {
        success: "successful",
        expired: "verified_expiration",
        other_expired: "verified_expiration",
        invalid: "invalid_json_line",
        historical: "failure_unverified_or_disputed",
        missing: "missing_member_evidence",
    }
    assert all(len(row.task_ids) == 2 for row in all_rows.requests)
    with ReadOnlyRepository(store) as repository:
        mixed = repository.get_results_for_attempt(
            "001", by_key[success].original_attempt_id
        )
        assert {row.status for row in mixed} == {"complete", "invalid"}
        assert tuple(row.task_id for row in mixed) == by_key[success].task_ids
    assert all(
        row.submission_id and row.original_attempt_id for row in all_rows.requests
    )
    assert not select(early).candidates
    partial_rows = {row.member_key: row for row in select(partial).requests}
    assert partial_rows[expired].failure_category == "batch_expired"
    assert partial_rows[expired].reason == "original_job_or_sources_unverified"
    chosen = select(settled, [by_key[success].request_uid, by_key[expired].request_uid])
    assert chosen.candidates == (by_key[expired],)
    # Pydantic supplies the hash for frozen evidence models at runtime.
    assert set(chosen.requests) == {
        cast(Hashable, by_key[success]),
        cast(Hashable, by_key[expired]),
    }
    assert chosen.audit_manifest_sha256 == all_rows.audit_manifest_sha256

    for ids in ([], [by_key[expired].request_uid] * 2, ["absent-request"]):
        with pytest.raises(ValueError, match="selection"):
            select_openai_batch_retry_candidates(
                store,
                "001",
                bundle_id=settled.manifest.bundle_id,
                scratch_directory=scratch,
                request_uids=ids,
            )

    # An already allocated successor vetoes selection from the same earlier cut.
    target = by_key[expired]
    with Repository(store) as repository:
        first = repository.get_attempt("001", target.original_attempt_id)
        attempt_id = stable_id("attempt", "001", target.request_uid, 2)
        repository.create_attempt(
            first.model_copy(
                update={
                    "attempt_id": attempt_id,
                    "attempt_number": 2,
                    "state": "prepared",
                }
            ),
            target.task_ids,
        )
    latest = select(settled, [target.request_uid])
    assert not latest.candidates and latest.requests[0].reason == "superseded"
    assert latest.requests[0].original_attempt_id == target.original_attempt_id
    with ReadOnlyRepository(store) as repository:
        assert repository.get_attempt("001", attempt_id).state == "prepared"


@pytest.mark.parametrize("different_code", ["invalid_json_line", "unknown_code"])
def test_attributed_replay_disagreement_vetoes_earlier_expiration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, different_code: str
) -> None:
    service = Service(tmp_path / "service.sqlite")
    service.set("initial_status", "expired")
    install(monkeypatch, service)
    spec = specification(tmp_path, responses=2)
    store, scratch = tmp_path / "store", tmp_path / "verification"
    scratch.mkdir()
    prepare_batch(spec, store=store, run_id="001")
    service.configure(store, spec)
    submit_batch("001", store=store, spec=spec)
    poll_batch("001", store=store)
    first, second = service.file("file-output_1")[0].splitlines(keepends=True)
    key = json.loads(first)["custom_id"]
    sibling = error_row(json.loads(second)["custom_id"], "invalid_json_line")
    errors = error_row(key, "batch_expired") + sibling
    service.file("file-output_1", body=b"", declared=0)
    service.file("file-error_1", body=errors, declared=len(errors))

    def inspect(report: BatchAuditReportV1) -> OpenAIBatchRetryRequest:
        selection = select_openai_batch_retry_candidates(
            store, "001", bundle_id=report.manifest.bundle_id, scratch_directory=scratch
        )
        return next(row for row in selection.requests if row.member_key == key)

    collect_batch("001", store=store, spec=spec)
    collect_batch(
        "001",
        store=store,
        spec=spec,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    early = export_batch_audit("001", store)
    assert inspect(early).failure_category == "batch_expired"
    changed = error_row(key, different_code) + sibling
    assert len(changed) == len(errors)
    service.file("file-error_1", body=changed)
    for _ in range(4):
        if not resume_batch("001", store=store, spec=spec).batch.recovery_required:
            break
    else:
        pytest.fail("Synthetic disagreement did not finish collection")
    for cut in (early, export_batch_audit("001", store)):
        row = inspect(cut)
        assert row.reason == "failure_unverified_or_disputed"
        assert row.failure_category is None


@pytest.mark.parametrize(
    ("provider_state", "source_case", "eligible"),
    [
        ("expired", "absent-output", True),
        ("expired", "wrong-role", False),
        ("expired", "duplicate-row", False),
        ("completed", "absent-output", False),
    ],
)
def test_expiration_requires_original_job_and_exhausted_error_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_state: str,
    source_case: str,
    eligible: bool,
) -> None:
    service = Service(tmp_path / "service.sqlite")
    service.set("initial_status", provider_state)
    install(monkeypatch, service)
    spec = specification(tmp_path, responses=1)
    store, scratch = tmp_path / "store", tmp_path / "verification"
    scratch.mkdir()
    prepare_batch(spec, store=store, run_id="001")
    service.configure(store, spec)
    submit_batch("001", store=store, spec=spec)
    key = json.loads(service.file("file-output_1")[0])["custom_id"]
    error = error_row(key, "batch_expired")
    if source_case == "wrong-role":
        service.file("file-output_1", body=error, declared=len(error))
    else:
        with service.connect() as db:
            status = json.loads(db.execute("SELECT body FROM jobs").fetchone()[0])
            status["output_file_id"] = None
            db.execute("UPDATE jobs SET body=?", (json.dumps(status),))
        if source_case == "duplicate-row":
            error += error
        service.file("file-error_1", body=error, declared=len(error))
    poll_batch("001", store=store)
    if source_case == "wrong-role":
        collect_batch("001", store=store, spec=spec)
    assert not collect_batch("001", store=store, spec=spec).batch.recovery_required
    audit = export_batch_audit("001", store)
    selection = select_openai_batch_retry_candidates(
        store, "001", bundle_id=audit.manifest.bundle_id, scratch_directory=scratch
    )
    (request,) = selection.requests
    assert request.failure_category == "batch_expired"
    assert request.reason == (
        "verified_expiration" if eligible else "original_job_or_sources_unverified"
    )
    assert selection.candidates == ((request,) if eligible else ())


def test_chat_batch_cannot_use_responses_retry_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = Service(tmp_path / "service.sqlite")
    install(monkeypatch, service)
    spec = specification(tmp_path, endpoint="chat.completions", responses=1)
    store, scratch = tmp_path / "store", tmp_path / "verification"
    scratch.mkdir()
    prepare_batch(spec, store=store, run_id="001")
    audit = export_batch_audit("001", store)
    with pytest.raises(
        LifecycleError, match="requires an OpenAI Responses Batch audit"
    ):
        select_openai_batch_retry_candidates(
            store, "001", bundle_id=audit.manifest.bundle_id, scratch_directory=scratch
        )
    assert service.events() == []


@pytest.fixture
def expired_error_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SyntheticService, RunSpecification, Path, Path]:
    prepared: tuple[SyntheticService, RunSpecification, Path] = setup(
        tmp_path, monkeypatch, responses=1, ready=False, initial_status="expired"
    )
    service, spec, store = prepared
    scratch = tmp_path / "verification"
    scratch.mkdir()
    key = json.loads(service.file("file-output_1")[0])["custom_id"]
    error = error_row(key, "batch_expired")
    service.file("file-error_1", body=error, declared=len(error))
    with service.connect() as db:
        status = json.loads(db.execute("SELECT body FROM jobs").fetchone()[0])
        status["output_file_id"] = None
        db.execute("UPDATE jobs SET body=?", (json.dumps(status),))
    poll_batch("001", store=store)
    return service, spec, store, scratch


def test_eof_without_exhausted_admission_at_cut_stays_ineligible(
    expired_error_file: tuple[SyntheticService, RunSpecification, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, spec, store, scratch = expired_error_file
    original = OpenAIBatchSession.fail_source
    cuts: list[BatchAuditReportV1] = []

    def publish_before_admission(
        session: OpenAIBatchSession, source: str, code: str, **options: int | None
    ) -> OpenAIBatchAdmissionV1:
        if code == "source_exhausted":
            cursor = session.cursor(source)
            assert cursor is not None and cursor.exhausted
            cuts.append(export_batch_audit("001", store))
        return original(session, source, code, **options)

    with monkeypatch.context() as patch:
        patch.setattr(OpenAIBatchSession, "fail_source", publish_before_admission)
        assert not collect_batch("001", store=store, spec=spec).batch.recovery_required
    (before_admission,) = cuts
    settled = export_batch_audit("001", store)
    assert (
        before_admission.manifest.cut.fact_high_water_mark
        < settled.manifest.cut.fact_high_water_mark
    )

    before = snapshot(store), service.events()
    earlier = select_openai_batch_retry_candidates(
        store,
        "001",
        bundle_id=before_admission.manifest.bundle_id,
        scratch_directory=scratch,
    )
    latest = select_openai_batch_retry_candidates(
        store,
        "001",
        bundle_id=settled.manifest.bundle_id,
        scratch_directory=scratch,
    )
    assert (snapshot(store), service.events()) == before
    assert not list(scratch.iterdir())
    assert latest.candidates == latest.requests and len(latest.candidates) == 1
    assert earlier.requests[0].failure_category == "batch_expired"
    assert earlier.requests[0].reason == "original_job_or_sources_unverified"
    assert earlier.candidates == ()


@pytest.mark.parametrize("remote", [False, True], ids=["stop", "cancel-all"])
def test_precommit_stop_reference_vetoes_retry_without_recovery(
    expired_error_file: tuple[SyntheticService, RunSpecification, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    remote: bool,
) -> None:
    service, spec, store, scratch = expired_error_file
    assert not collect_batch("001", store=store, spec=spec).batch.recovery_required
    audit = export_batch_audit("001", store)

    def select() -> OpenAIBatchRetrySelection:
        return select_openai_batch_retry_candidates(
            store,
            "001",
            bundle_id=audit.manifest.bundle_id,
            scratch_directory=scratch,
        )

    assert len(select().candidates) == 1

    class Interrupted(BaseException):
        pass

    def interrupt_before_projection(*_args: object) -> NoReturn:
        raise Interrupted

    with Repository(store) as repository, ExecutorOwnership(repository, "001") as owner:
        assert owner.owner is not None
        with monkeypatch.context() as patch:
            patch.setattr(
                repository, "execution_transaction", interrupt_before_projection
            )
            with pytest.raises(Interrupted):
                record_stop(repository, "001", owner.owner.token, remote=remote)

    kind = "cancel_all" if remote else "stop"
    with ReadOnlyRepository(store, preserve_files=True) as repository:
        assert read_reference(
            repository, "001", f"batch/{kind}.json", BatchStopV1, bounded_reads=True
        ) == BatchStopV1(run_id="001", kind=kind)
        assert not stopped(repository, "001") and not stopped(
            repository, "001", "cancel_all"
        )

    before = snapshot(store), service.events()
    selection = select()
    assert (snapshot(store), service.events()) == before
    assert not list(scratch.iterdir())
    assert selection.requests[0].reason == "stopped"
    assert not selection.candidates
