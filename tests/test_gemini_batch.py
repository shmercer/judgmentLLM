"""Offline Gemini Developer Batch through the guarded pinned SDK and public API."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from batch_clock import batch_clock
from httpx2 import MockTransport, Response
from test_cli_lifecycle import control

from judgmentllm import lifecycle, native_batch
from judgmentllm._gemini_batch_wire import BatchWireError
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationIntentV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.config import load_run_spec
from judgmentllm.execution import gemini_batch
from judgmentllm.execution.batch_exports import (
    BatchAuditFileV1,
    BatchAuditReportV4,
    export_batch_audit,
)
from judgmentllm.execution.native_batch import GeminiInvocationBudget
from judgmentllm.gemini_batch_transport import execution_context
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import IntegrityError, RunRecord
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers.gemini_batch import GeminiBatchAdapter
from judgmentllm.results import RubricResult
from scripts.gemini_batch_fixture import (
    INPUT,
    JOB,
    MODEL,
    ORIGIN,
    OUTPUT,
    PRIVATE,
    SESSION,
    Parts,
    Service,
    installed,
    write_case,
)


def facts(root: Path, prefix: str) -> list[dict[str, Any]]:
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        return [
            json.loads(row[0])
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_facts WHERE entity_id LIKE ? ORDER BY fact_seq",
                (prefix + "%",),
            )
        ]


@pytest.fixture
def batch(tmp_path: Path) -> Iterator[tuple[Path, Service]]:
    native_batch.prepare_batch(
        write_case(tmp_path), store=tmp_path / "store", run_id="001", enable_remote=True
    )
    service = Service(tmp_path)
    with installed(service):
        yield tmp_path / "store", service


def accept(root: Path) -> None:
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    assert native_batch.poll_batch("001", store=root).outcome == "ok"


def prepare_shards(directory: Path) -> tuple[Path, Service]:
    root = directory / "store"
    native_batch.prepare_batch(
        write_case(directory, count=18), store=root, run_id="001", enable_remote=True
    )
    return root, Service(directory)


def _file_without_size(raw: bytes) -> bytes:
    body = json.loads(raw)
    del body["sizeBytes"]
    return json.dumps(body).encode()


def _running_job(raw: bytes) -> bytes:
    body = json.loads(raw)
    del body["done"], body["response"], body["metadata"]["output"]
    body["metadata"]["state"] = "BATCH_STATE_RUNNING"
    return json.dumps(body).encode()


def test_gemini_v16_admission_and_local_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path)
    root = tmp_path / "store"
    native_batch.prepare_batch(config, store=root, run_id="001", enable_remote=True)

    def denied(*_args: object, **_kwargs: object) -> Any:
        pytest.fail("read-only rejection reached a writer or fixture")

    with monkeypatch.context() as guard:
        guard.setattr(Repository, "__init__", denied)
        for action in (
            native_batch.submit_batch,
            native_batch.poll_batch,
            native_batch.collect_batch,
            native_batch.resume_batch,
            lifecycle.resume_run,
        ):
            with pytest.raises(LifecycleError, match="remote controls are disabled"):
                action("001", store=root)
        guard.setattr(native_batch, "_admit_gemini_fixture", denied)
        with pytest.raises(LifecycleError, match="remote cancellation is disabled"):
            native_batch.cancel_batch("001", store=root)
        payload, _ = control(
            ["batch", "cancel", "--run", "001", "--store", str(root)], 2
        )
        assert payload["error"]["category"] == "unsupported_capability"
    status = lifecycle.cancel_run("001", store=root)
    assert (
        status.batch is not None
        and status.batch.local_stop
        and not status.batch.cancel_all
    )
    assert not Service(tmp_path).calls()


def test_gemini_v16_constructor_has_no_default_transport() -> None:
    context = GeminiBatchExecutionContextV1(model="synthetic-batch")
    with pytest.raises(TypeError):
        GeminiBatchAdapter(context)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="private synthetic transport"):
        GeminiBatchAdapter(context, transport=None)
    with pytest.raises(ValueError, match="private synthetic transport"):
        GeminiBatchAdapter(context, transport=object())


def test_gemini_v16_requires_dedicated_root_in_both_insertion_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path)
    v15, v16 = tmp_path / "v15", tmp_path / "v16"
    native_batch.prepare_batch(config, store=v15, run_id="001")
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(config, store=v15, run_id="002", enable_remote=True)
    native_batch.prepare_batch(config, store=v16, run_id="001", enable_remote=True)
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(config, store=v16, run_id="002")

    ordinary = RunRecord(
        run_id="002",
        provider="gemini",
        endpoint="models.generate_content",
        model="synthetic-batch",
        task_kind="rubric",
        capture="full",
    )
    # Bypass preparation preflight to represent a competing insert after it.
    checked: list[bool] = []
    require_root = Repository.require_preparation_root

    def observe(repository: Repository, *, gemini_execution: bool) -> None:
        assert repository.connection.in_transaction
        checked.append(gemini_execution)
        require_root(repository, gemini_execution=gemini_execution)

    monkeypatch.setattr(Repository, "require_preparation_root", observe)
    with (
        Repository(v16) as repository,
        pytest.raises(IntegrityError, match="dedicated store"),
    ):
        repository.create_run(ordinary)
    with (
        Repository(v15) as repository,
        pytest.raises(IntegrityError, match="dedicated store"),
    ):
        repository.create_run(
            ordinary,
            _gemini_batch_execution=GeminiBatchExecutionContextV1(
                model="synthetic-batch"
            ),
        )
    assert checked == [False, True]


def test_gemini_v16_rejects_settings_even_when_empty(tmp_path: Path) -> None:
    config = write_case(tmp_path)
    (tmp_path / "responses.jsonl").write_bytes(b"")
    document = json.loads(config.read_bytes())
    document["generation"] = {"temperature": 0}
    config.write_text(json.dumps(document), encoding="utf-8")
    spec = load_run_spec(config)
    with pytest.raises(
        ValueError, match=r"^Gemini Batch execution intent has unsupported settings$"
    ):
        execution_context(spec)

    root = tmp_path / "store"
    with pytest.raises(LifecycleError) as denied:
        native_batch.prepare_batch(spec, store=root, enable_remote=True)
    assert (denied.value.category, denied.value.message) == (
        "validation",
        "configuration, source, or recovery inputs are invalid or incompatible",
    )
    assert not root.exists()


def test_gemini_keyed_mixed_rows_and_named_audit(batch: tuple[Path, Service]) -> None:
    root, service = batch
    accept(root)
    partial = native_batch.collect_batch(
        "001", store=root, wait=True, options=BatchControlOptionsV1(max_result_rows=1)
    )
    assert (partial.outcome, partial.batch.missing_members) == ("partial", 1)
    before = native_batch.export_batch_provenance("001", store=root)
    final = native_batch.resume_batch("001", store=root)
    assert (final.outcome, final.batch.missing_members) == ("ok", 0)
    reopened = native_batch.export_batch_provenance(
        "001", store=root, bundle_id=before.manifest.bundle_id
    )
    assert reopened.manifest == before.manifest
    after = native_batch.export_batch_provenance("001", store=root)
    assert after.schema_version == 4
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        results = list(repository.iter_results("001"))
        assert [
            (r.item_id, r.status) for r in results if isinstance(r, RubricResult)
        ] == [
            ("002", "complete"),
            ("002", "complete"),
            ("001", "errored"),
            ("001", "errored"),
        ]
        receipts = [
            json.loads(row[0])
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            )
        ]
    assert [r["usage"]["input_tokens"] for r in receipts] == [7, None]
    assert [r["usage"]["output_tokens"] for r in receipts] == [3, None]
    assert (
        receipts[0]["usage"]["reported_model"] == "different-synthetic-serving-version"
    )
    assert service.calls().count("create") == 1
    for file in root.rglob("*"):
        if file.is_file():
            content = file.read_bytes()
            assert (
                PRIVATE.encode() not in content
                and b"private-session-marker" not in content
            )


def _audit_rows(
    root: Path, report: BatchAuditReportV4, name: str
) -> list[dict[str, Any]]:
    companion = next(file for file in report.manifest.files if file.name == name)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory(report.run_id), create=False)
        return [
            json.loads(line) for line in store.read(companion.artifact).splitlines()
        ]


def _forge_audit_companion(
    root: Path,
    report: BatchAuditReportV4,
    companion: str,
    records: list[dict[str, Any]],
) -> None:
    """Rebind the outer test-only artifacts while keeping the original cut."""
    with Repository(root) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        files: list[BatchAuditFileV1] = []
        for file in report.manifest.files:
            if file.name == companion + ".jsonl":
                raw = b"".join(canonical_bytes(record) + b"\n" for record in records)
            elif file.name == companion + ".csv":
                header = next(
                    csv.reader(
                        io.StringIO(store.read(file.artifact).decode(), newline="")
                    )
                )
                output = io.StringIO(newline="")
                writer = csv.writer(output)
                writer.writerow(header)
                for record in records:
                    writer.writerow(
                        canonical_bytes(record[column]).decode() for column in header
                    )
                raw = output.getvalue().encode()
            else:
                files.append(file)
                continue
            artifact = store.put(raw, file.artifact.media_type)
            repository.register_artifact("001", artifact)
            files.append(
                BatchAuditFileV1(name=file.name, artifact=artifact, rows=len(records))
            )
        manifest = report.manifest.model_copy(update={"files": tuple(files)})
        replacement = store.put(canonical_bytes(manifest), "application/json")
        repository.register_artifact("001", replacement)
        reference = f"batch/audits/{manifest.bundle_id}.json"
        store.publish_reference(replacement, "batch/forged-audit-fixture.json").replace(
            store.reference_path(reference)
        )


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_gemini_audit_rejects_rehashed_receipt_swap_across_event_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: str
) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path, capture=capture),
        store=root,
        run_id="001",
        enable_remote=True,
    )

    grouped_writes: list[str] = []

    async def cut_inside_group() -> None:
        with batch_clock(monkeypatch) as clock:

            def fault(stage: str, identity: str) -> None:
                if stage != "during_batch_results":
                    return
                grouped_writes.append(identity)
                if len(grouped_writes) == 1:
                    if capture == "full":
                        clock.advance(31)
                    else:
                        call.cancel()

            call = asyncio.create_task(
                native_batch.acollect_batch("001", store=root, wait=True, _fault=fault)
            )
            if capture == "full":
                assert (await call).outcome == "partial"
            else:
                with pytest.raises(asyncio.CancelledError):
                    await call

    with installed(Service(tmp_path)):
        accept(root)
        asyncio.run(cut_inside_group())
        earlier = native_batch.export_batch_provenance("001", store=root)
        assert isinstance(earlier, BatchAuditReportV4)
        assert set(earlier.artifacts) == {"store", "export"}
        assert earlier.manifest.cut.member_receipt_count == 1
        assert earlier.manifest.cut.result_high_water_mark == 0
        original = _audit_rows(root, earlier, "members.jsonl")
        assert len(original) == 2
        (prior,) = (
            link["evidence"] for link in original if link["evidence"] is not None
        )
        assert grouped_writes == [prior["member_key"]] * 2
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            assert not list(repository.iter_results("001"))
            attempt = repository.get_attempt("001", prior["identity"]["attempt_id"])
            assert attempt.state == "response_saved"
            assert not repository.connection.execute(
                "SELECT 1 FROM events WHERE run_id='001' AND kind='result_recorded'"
            ).fetchone()
        (proof,) = facts(root, "gemini-eof:")
        assert {row["key"] for row in proof["rows"]} == {
            link["preparation"]["member_key"] for link in original
        }
        assert not facts(root, "gemini-source:")
        assert native_batch.resume_batch("001", store=root).outcome == "ok"
        later = native_batch.export_batch_provenance("001", store=root)
        assert isinstance(later, BatchAuditReportV4)
        assert later.manifest.cut.member_receipt_count == 2
        reopened = native_batch.export_batch_provenance(
            "001", store=root, bundle_id=earlier.manifest.bundle_id
        )
        assert reopened.manifest == earlier.manifest
        later_by_key = {
            link["preparation"]["member_key"]: link["evidence"]
            for link in _audit_rows(root, later, "members.jsonl")
        }
        assert later_by_key[prior["member_key"]] == prior
        assert {
            (evidence["usage"]["input_tokens"], evidence["usage"]["output_tokens"])
            for evidence in later_by_key.values()
        } == {(7, 3), (None, None)}
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert len(list(repository.iter_results("001"))) == 4
        for link in original:
            key = link["preparation"]["member_key"]
            event = repository.connection.execute(
                "SELECT event_seq FROM events WHERE run_id='001' AND kind='observation_recorded' "
                "AND entity_kind='observation' AND entity_id=?",
                (later_by_key[key]["identity"]["observation_id"],),
            ).fetchall()
            assert len(event) == 1
            assert (event[0][0] <= earlier.manifest.cut.event_high_water_mark) == (
                link["evidence"] is not None
            )
    swapped = [
        link
        | {
            "evidence": later_by_key[link["preparation"]["member_key"]]
            if link["evidence"] is None
            else None
        }
        for link in original
    ]
    assert sum(link["evidence"] is not None for link in swapped) == 1
    assert all(link["result_ids"] == [] for link in swapped)
    _forge_audit_companion(root, earlier, "members", swapped)
    with pytest.raises(
        IntegrityError, match="member receipt does not belong to the cut"
    ):
        export_batch_audit("001", root, bundle_id=earlier.manifest.bundle_id)
    with pytest.raises(
        LifecycleError, match="durable run integrity or storage operation failed"
    ):
        native_batch.export_batch_provenance(
            "001", store=root, bundle_id=earlier.manifest.bundle_id
        )


@pytest.mark.parametrize(
    "damage", ["missing-object", "wrong-link", "duplicate-position", "disposition"]
)
def test_gemini_named_audit_validates_full_member_evidence(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, service = batch
    accept(root)
    first, second = service.results().splitlines()
    service.raw_result = b"\n".join((first, first, second, b""))
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    records = _audit_rows(root, report, "members.jsonl")
    evidence = next(
        link["evidence"] for link in records if link["evidence"]["source_position"] == 0
    )
    assert evidence["disposition"] == "exact"
    if damage == "missing-object":
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            path = (
                repository.run_directory("001") / evidence["retained"]["relative_path"]
            )
        path.unlink()
        expected = "retained member is unreadable"
    else:
        if damage == "wrong-link":
            evidence["source_id"] = "0" * 64
            expected = "observation bridge differs"
        else:
            if damage == "duplicate-position":
                evidence["source_position"] = 1
                expected = "differs from its screened position"
            else:
                evidence.update(disposition="redacted", original=None)
                expected = "member disposition differs"
            # Simulate consistent tampering with the copied receipt and its
            # immutable bridge so the source-position/disposition checks run.
            with Repository(root) as repository:
                store = ArtifactStore(repository.run_directory("001"), create=False)
                raw = canonical_bytes(evidence)
                artifact = store.put(raw, "application/json")
                repository.register_artifact("001", artifact)
                with repository.transaction():
                    (trigger,) = repository.connection.execute(
                        "SELECT sql FROM sqlite_master WHERE type='trigger' "
                        "AND name='batch_member_receipts_immutable_update'"
                    ).fetchone()
                    repository.connection.execute(
                        "DROP TRIGGER batch_member_receipts_immutable_update"
                    )
                    changed = repository.connection.execute(
                        "UPDATE batch_member_receipts SET record_json=?,receipt_sha256=? "
                        "WHERE run_id='001' AND attempt_id=?",
                        (
                            raw.decode(),
                            artifact.sha256,
                            evidence["identity"]["attempt_id"],
                        ),
                    )
                    assert changed.rowcount == 1
                    repository.connection.execute(trigger)
        _forge_audit_companion(root, report, "members", records)
    with pytest.raises(IntegrityError, match=expected):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)


@pytest.mark.parametrize("damage", ["post-cut", "duplicate"])
def test_gemini_named_audit_requires_exact_selection_facts(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, _ = batch
    accept(root)
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    early = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(early, BatchAuditReportV4)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    late = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(late, BatchAuditReportV4)
    early_records = _audit_rows(root, early, "controls.jsonl")
    first = next(
        i
        for i, row in enumerate(early_records)
        if row["entity_id"].startswith("gemini-selection:")
    )
    late_mark = next(
        row
        for row in _audit_rows(root, late, "controls.jsonl")
        if row["entity_id"].startswith("gemini-selection:")
        and row["fact_seq"] > early.manifest.cut.fact_high_water_mark
    )
    if damage == "post-cut":
        early_records[first] = late_mark
    else:
        early_records.insert(first + 1, early_records[first].copy())
    _forge_audit_companion(root, early, "controls", early_records)
    with pytest.raises(IntegrityError, match="named audit evidence differs"):
        export_batch_audit("001", root, bundle_id=early.manifest.bundle_id)


def test_gemini_missing_proof_is_pending_and_contradiction_fails(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    native_batch.submit_batch("001", store=root)

    def missing(stage: str, raw: bytes) -> Response | None:
        if stage == "job":
            job = json.loads(raw)
            del job["done"]
            return Response(200, stream=Parts(json.dumps(job).encode()))
        return None

    service.override = missing
    assert (
        native_batch.collect_batch(
            "001", store=root, wait=True, options=BatchControlOptionsV1(max_polls=1)
        ).outcome
        == "partial"
    )
    assert "media" not in service.calls()

    def contradict(stage: str, raw: bytes) -> Response | None:
        if stage == "job":
            return Response(
                200, stream=Parts(raw.replace(b'"done": true', b'"done": false'))
            )
        return None

    service.override = contradict
    assert native_batch.poll_batch("001", store=root).outcome == "error"
    assert "media" not in service.calls()


@pytest.mark.parametrize("change", ["missing", "changed"])
def test_gemini_reopen_requires_original_before_any_forward(
    batch: tuple[Path, Service], change: str
) -> None:
    root, service = batch
    accept(root)
    before = service.calls()
    source = root.parent / "responses.jsonl"
    if change == "missing":
        source.unlink()
    else:
        original = source.read_bytes()
        source.write_bytes(original.replace(b"Synthetic", b"Different"))
    for action in (
        native_batch.poll_batch,
        native_batch.collect_batch,
        lifecycle.resume_run,
    ):
        with pytest.raises(LifecycleError):
            action("001", store=root)
    assert service.calls() == before


@pytest.mark.parametrize("code", [None, "missing-code", 13, True])
def test_gemini_terminal_failure_requires_typed_error_and_never_settles_rows(
    batch: tuple[Path, Service], code: object
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1

    def job_failure(stage: str, raw: bytes) -> Response | None:
        if stage != "job":
            return None
        body = json.loads(raw)
        del body["response"]
        del body["metadata"]["output"]
        body["metadata"]["state"] = "BATCH_STATE_FAILED"
        if code == "missing-code":
            body["error"] = {"message": PRIVATE}
        elif code is not None:
            body["error"] = {"code": code, "message": PRIVATE}
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = job_failure
    result = native_batch.collect_batch(
        "001", store=root, wait=True, options=BatchControlOptionsV1(max_polls=1)
    )
    assert result.outcome == ("error" if code is True else "partial")
    assert result.batch.missing_members == 2
    assert "media" not in service.calls()
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))
        retained = repository.connection.execute(
            "SELECT record_json FROM batch_facts WHERE kind='status'"
        ).fetchall()
    assert [json.loads(row[0])["error_code"] for row in retained] == (
        [13] if type(code) is int else []
    )
    assert all(PRIVATE not in row[0] for row in retained)


@pytest.mark.parametrize("digest", ["missing", "invalid"])
def test_gemini_upload_requires_affirmative_digest_proof(
    batch: tuple[Path, Service], digest: str
) -> None:
    root, service = batch

    def file_response(stage: str, body: bytes) -> Response | None:
        if stage != "input":
            return None
        fields = json.loads(body)
        if digest == "missing":
            del fields["sha256Hash"]
        else:
            fields["sha256Hash"] = "synthetic-noncanonical-digest"
        return Response(200, stream=Parts(json.dumps(fields).encode()))

    service.override = file_response
    if digest == "missing":
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    else:
        with pytest.raises(LifecycleError, match="Invalid Gemini Batch wire metadata"):
            native_batch.submit_batch("001", store=root)
    assert service.calls() == ["start", "finalize", "input"]


@pytest.mark.serial
def test_gemini_input_ceiling_is_one_finalize(tmp_path: Path) -> None:
    service = Service(tmp_path)
    context = GeminiBatchExecutionContextV1(model="synthetic-batch")
    row = b'{"key":"' + b"a" * 64 + b'","request":{}}'
    payload = row.ljust(16_777_215) + b"\n"
    intent = BatchOperationIntentV1(
        run_id="001",
        shard_id="fixture",
        logical_id="1" * 64,
        instance_id="2" * 64,
        sequence=1,
        kind="upload",
        service_id=context.service_id,
        manifest_sha256="3" * 64,
        payload_sha256=sha256(payload).hexdigest(),
        owner_token="fixture",
    )
    accepted: list[bytes] = []

    async def drive() -> None:
        adapter = GeminiBatchAdapter(context, transport=MockTransport(service.request))
        budget = GeminiInvocationBudget(
            BatchControlOptionsV1(),
            waiting=False,
            entered=asyncio.get_running_loop().time(),
        )
        adapter.bind(budget, lambda _record: "4" * 64)
        try:
            await adapter.upload(
                intent,
                payload,
                guard=lambda: None,
                acknowledge=accepted.append,
            )
        finally:
            await adapter.aclose()

    with installed(service):
        asyncio.run(drive())
    assert service.calls() == ["start", "finalize"]
    assert len(accepted) == 1


def test_gemini_rejected_media_is_unread_and_partial_framing_fails(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, service = batch
    accept(root)

    async def failed_close() -> None:
        raise OSError("fixture rejection cleanup failure")

    async def failed_client_close(_transport: MockTransport) -> None:
        await failed_close()

    rejected = Parts(b"rejection payload", on_close=failed_close)
    service.override = lambda stage, _: (
        Response(503, headers={"content-encoding": "gzip"}, stream=rejected)
        if stage == "media"
        else None
    )
    with monkeypatch.context() as patch:
        patch.setattr(MockTransport, "aclose", failed_client_close)
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert rejected.reads == 0 and rejected.closed
    assert not facts(root, "gemini-eof:")
    assert facts(root, "gemini-http:")[-1]["outcome"] == "pending"

    charged: list[int] = []
    receive = GeminiInvocationBudget.receive_bytes
    buffered = b" " * 1009

    def observe(budget: GeminiInvocationBudget, size: int) -> None:
        charged.append(size)
        receive(budget, size)

    monkeypatch.setattr(GeminiInvocationBudget, "receive_bytes", observe)
    service.override = lambda stage, _: (
        Response(503, content=buffered) if stage == "media" else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert charged.count(len(buffered)) == 1
    assert not facts(root, "gemini-eof:")

    service.override = lambda stage, raw: (
        Response(206, headers={"content-range": "bytes 0-1/3"}, stream=Parts(raw))
        if stage == "media"
        else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert not facts(root, "gemini-source:")
    inspected = native_batch.get_batch_status("001", store=root)
    assert inspected.outcome == "ok"
    assert inspected.collection is not None and inspected.collection.failed_sources == 1
    assert native_batch.submit_batch("001", store=root).outcome == "ok"
    assert native_batch.export_batch_provenance("001", store=root).schema_version == 4


def test_gemini_success_media_still_checks_response_framing(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    media = Parts(service.results())
    service.override = lambda stage, _: (
        Response(200, headers={"content-encoding": "gzip"}, stream=media)
        if stage == "media"
        else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert media.reads == 0 and media.closed
    assert not facts(root, "gemini-eof:")


@pytest.mark.parametrize("limit", ["exact", "step-short", "byte-short"])
def test_gemini_media_reserve_and_last_step(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    service.scenario = "four"
    assert len(service.results()) == 400
    binding = {
        "model": MODEL,
        "inputConfig": {"fileName": INPUT},
        "batchStats": {"requestCount": "2"},
    }
    running = json.dumps(
        {"name": JOB, "metadata": binding | {"state": "BATCH_STATE_RUNNING"}}
    ).encode()
    terminal = json.dumps(
        {
            "name": JOB,
            "done": True,
            "metadata": binding
            | {"state": "BATCH_STATE_SUCCEEDED", "output": {"responsesFile": OUTPUT}},
            "response": {"responsesFile": OUTPUT},
        }
    ).encode()
    named_file = json.dumps(
        {"name": OUTPUT, "source": "GENERATED", "sizeBytes": "400"}
    ).encode()
    prelude_bytes = 2 * (len(running) + len(terminal)) + len(named_file)
    observed_steps: list[int] = []
    charged: list[int] = []
    physical_step = GeminiInvocationBudget.physical_step
    receive_bytes = GeminiInvocationBudget.receive_bytes

    def record_step(budget: GeminiInvocationBudget) -> None:
        physical_step(budget)
        observed_steps.append(budget.steps)

    def record_bytes(budget: GeminiInvocationBudget, size: int) -> None:
        receive_bytes(budget, size)
        charged.append(size)

    def fragmentation(stage: str, raw: bytes) -> Response:
        if "media" in service.calls():
            if stage != "media":
                raw = (terminal if stage == "job" else named_file).ljust(1_048_576)
            return Response(200, stream=Parts(raw, advances=128))
        if stage == "job":
            round_number = service.calls().count("job")
            if round_number == 1:
                return Response(
                    200, stream=Parts(running, advances=122 + (limit == "step-short"))
                )
            if round_number == 2:
                return Response(200, stream=Parts(running, advances=123))
            return Response(
                200, stream=Parts(terminal, advances=123 if round_number == 3 else 128)
            )
        assert stage == "file"
        return Response(200, stream=Parts(named_file, advances=128))

    monkeypatch.setattr(GeminiInvocationBudget, "physical_step", record_step)
    monkeypatch.setattr(GeminiInvocationBudget, "receive_bytes", record_bytes)
    monkeypatch.setattr(
        GeminiInvocationBudget,
        "byte_limit",
        property(lambda _budget: prelude_bytes + 2_097_552 - (limit == "byte-short")),
    )
    service.override = fragmentation
    payload, _ = control(
        [
            "batch",
            "collect",
            "--run",
            "001",
            "--store",
            str(root),
            "--wait",
            "--max-polls",
            "3",
            "--poll-interval-seconds",
            "0.001",
            "--max-io-steps",
            "1024",
            "--max-result-rows",
            "1",
        ],
        3,
    )
    collection = payload["data"]["collection"]
    if limit == "exact":
        assert observed_steps == list(range(1, 1025))
        assert sum(charged) - prelude_bytes == 2_097_552
        assert facts(root, "gemini-source:")[-1]["position"] == 1
        assert payload["data"]["batch"]["missing_members"] == 1
        assert service.calls()[-8:] == [
            "job",
            "job",
            "job",
            "job",
            "file",
            "media",
            "file",
            "job",
        ]
        assert "collection_budget_unfit" not in collection["codes"]
    else:
        assert observed_steps == list(range(1, 632 + (limit == "step-short")))
        assert sum(charged) == prelude_bytes
        assert service.calls()[-5:] == ["job", "job", "job", "job", "file"]
        assert not facts(root, "gemini-admission:")
        assert not facts(root, "gemini-failure:")
        assert collection["selection_pending"]
        assert collection["codes"] == ["collection_budget_unfit"]


@pytest.mark.parametrize(
    "cut",
    ["lost-start", "lost-finalize", "lost-create", "before-eof", "close", "cancel"],
)
def test_gemini_raw_acknowledgement_survives_only_complete_eof(
    batch: tuple[Path, Service],
    cut: str,
) -> None:
    root, service = batch
    entered = asyncio.Event()
    stage_cut = cut.removeprefix("lost-") if cut.startswith("lost-") else "create"

    async def bad_close() -> None:
        entered.set()
        if cut == "cancel":
            await asyncio.sleep(0.01)
        raise OSError("fixture close failure")

    def override(stage: str, raw: bytes) -> Response | None:
        if stage != stage_cut:
            return None
        if cut.startswith("lost"):
            return Response(503, stream=Parts(raw))
        if cut == "before-eof":
            # Valid JSON prefix that still misses promised bytes.
            return Response(
                200, headers={"content-length": str(len(raw) + 1)}, stream=Parts(raw)
            )
        return Response(200, stream=Parts(raw, on_close=bad_close))

    service.override = override
    if cut == "cancel":

        async def cancel_at_close() -> None:
            task = asyncio.create_task(native_batch.asubmit_batch("001", store=root))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancel_at_close())
    elif cut in ("close", "before-eof"):
        with pytest.raises(LifecycleError):
            native_batch.submit_batch("001", store=root)
    else:
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    service.override = None
    resumed = native_batch.resume_batch("001", store=root)
    assert resumed.batch.accepted_jobs == int(cut in ("cancel", "close"))
    assert service.calls().count(stage_cut) == 1
    assert service.calls().count("finalize") == int(cut != "lost-start")


@pytest.mark.parametrize("cut", ["short", "late", "close", "cancel-before-close"])
def test_gemini_finalize_receipt_and_owned_close(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    root, service = batch
    closed: list[bool] = []

    async def exercise() -> None:
        with batch_clock(monkeypatch) as clock:

            async def at_eof() -> None:
                if cut == "late":
                    clock.advance(31)

            async def at_close() -> None:
                closed.append(True)
                if cut in ("close", "cancel-before-close"):
                    raise OSError("synthetic finalize cleanup failure")

            def offer(stage: str, raw: bytes) -> Response | None:
                if stage != "finalize":
                    return None
                return Response(
                    200,
                    headers={
                        "x-goog-upload-status": "final",
                        "content-length": str(len(raw) + (cut == "short")),
                    },
                    stream=Parts(raw, on_eof=at_eof, on_close=at_close),
                )

            def fault(stage: str, _identity: str) -> None:
                if (
                    cut == "cancel-before-close"
                    and stage == "after_batch_operation_receipt"
                ):
                    assert not closed
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel()

            service.override = offer
            call = asyncio.create_task(
                native_batch.asubmit_batch("001", store=root, _fault=fault)
            )
            if cut == "cancel-before-close":
                with pytest.raises(asyncio.CancelledError):
                    await call
            elif cut in ("short", "close"):
                with pytest.raises(LifecycleError):
                    await call
            else:
                assert (await call).outcome == "partial"

    asyncio.run(exercise())
    assert closed == [True]
    assert service.calls() == ["start", "finalize"]
    receipts = list(root.glob("runs/*/batch/operations/*.json"))
    kept = cut in ("close", "cancel-before-close")
    assert len(receipts) == int(kept)
    if kept:
        assert json.loads(receipts[0].read_bytes())["remote_id"] == INPUT
    service.override = None
    assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 0
    assert service.calls() == ["start", "finalize"]
    if cut == "close":
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
        assert service.calls() == ["start", "finalize", "input", "create"]


@pytest.mark.parametrize("invalid", [False, True])
def test_gemini_late_row_screening_cannot_publish_failure(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, invalid: bool
) -> None:
    root, service = batch
    accept(root)
    service.override = lambda stage, _raw: (
        Response(503, stream=Parts(b"")) if stage == "media" else None
    )
    for _ in range(2):
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    service.override = None

    async def expire_during_screen() -> None:
        with batch_clock(monkeypatch) as clock:
            original = gemini_batch.screen_row

            def screen(raw: bytes, *args: Any, **kwargs: Any) -> Any:
                clock.advance(31)
                return original(b"invalid" if invalid else raw, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(gemini_batch, "screen_row", screen)
                result = await native_batch.acollect_batch("001", store=root)
            assert result.outcome == "partial"

    asyncio.run(expire_during_screen())
    assert service.calls().count("media") == 3
    assert len(facts(root, "gemini-admission:")) == 3
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")
    assert not facts(root, "gemini-failure:")
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert facts(root, "gemini-failure:")[0]["code"] == "collection_no_progress"
    assert service.calls().count("media") == 3


def test_gemini_rotation_preserves_exact_651_step_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = prepare_shards(tmp_path)
    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        assert len(service.get("keys", 0)) == 16 and len(service.get("keys", 1)) == 2
        success, error = service.results(1).splitlines()
        assert json.loads(success)["response"]["usageMetadata"]["promptTokenCount"] == 7
        service.shard_results[1] = b"\n".join((success, success, error, b""))
        steps: list[int] = []
        physical_step = GeminiInvocationBudget.physical_step

        def count(budget: GeminiInvocationBudget) -> None:
            physical_step(budget)
            steps.append(budget.steps)

        monkeypatch.setattr(GeminiInvocationBudget, "physical_step", count)
        a_pending = True

        def offer(slot: int, stage: str, raw: bytes) -> Response:
            if slot == 0 and stage == "file" and a_pending:
                raw = _file_without_size(raw)
            return Response(
                200,
                stream=Parts(
                    raw, advances=127 if slot == 1 and stage == "media" else 128
                ),
            )

        service.override_shard = offer
        args = [
            "batch",
            "collect",
            "--run",
            "001",
            "--store",
            str(root),
            "--max-io-steps",
        ]
        payload, _ = control([*args, "651"], 3)
        assert steps == list(range(1, 517))
        assert 651 - steps[-1] == 135
        assert payload["data"]["collection"]["codes"] == ["collection_budget_unfit"]
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [0]
        assert "media" not in service.calls()
        assert not facts(root, "gemini-admission:") and not facts(
            root, "gemini-failure:"
        )
        early = native_batch.export_batch_provenance("001", store=root)

        steps.clear()
        a_calls = service.calls(0)
        control([*args, "651"], 3)
        assert steps == list(range(1, 652))
        assert service.calls(0) == a_calls
        assert service.calls(1)[-5:] == ["job", "file", "media", "file", "job"]
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [0, 1]
        assert len(facts(root, "gemini-admission:")) == 1
        cursor = facts(root, "gemini-source:")[-1]
        assert (cursor["position"], cursor["exhausted"]) == (3, True)
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            b_outcomes = list(repository.iter_results("001"))
            b_receipts = repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
        assert len(b_outcomes) == 4 and len(b_receipts) == 2
        assert [json.loads(row[0])["usage"]["input_tokens"] for row in b_receipts] == [
            7,
            None,
        ]

        reopened = native_batch.export_batch_provenance(
            "001", store=root, bundle_id=early.manifest.bundle_id
        )
        assert reopened.manifest == early.manifest
        steps.clear()
        a_pending = False
        control([*args, "679"], 0)
        assert steps == list(range(1, 679))
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [
            0,
            1,
            0,
        ]
        assert service.calls(0).count("media") == service.calls(1).count("media") == 1
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            results = list(repository.iter_results("001"))
            receipts = repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
        assert len(results) == 36 and results[:4] == b_outcomes
        assert len(receipts) == 18 and receipts[:2] == b_receipts


@pytest.mark.parametrize("claim", ["prelude", "media", "repair"])
def test_gemini_resume_passes_share_selection_and_claim(
    tmp_path: Path, claim: str
) -> None:
    root, service = prepare_shards(tmp_path)

    def hold_b(slot: int, stage: str, raw: bytes) -> Response | None:
        if slot == 1 and stage == "job":
            return Response(200, stream=Parts(_running_job(raw)))
        return None

    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        service.override_shard = hold_b
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        if claim == "repair":

            def after_receipt(stage: str, _identity: str) -> None:
                if stage == "after_batch_member_receipt":
                    raise OSError("synthetic repair boundary")

            assert (
                native_batch.collect_batch(
                    "001", store=root, _fault=after_receipt
                ).outcome
                == "partial"
            )
            assert not facts(root, "gemini-source:")
        a_start, b_start = len(service.calls(0)), len(service.calls(1))

        def offer(slot: int, stage: str, raw: bytes) -> Response | None:
            if slot == 0 and stage == "file" and claim != "media":
                return Response(200, stream=Parts(_file_without_size(raw)))
            if slot == 0 and stage == "media" and claim == "media":
                return Response(503, stream=Parts(b""))
            return None

        service.override_shard = offer
        assert native_batch.resume_batch("001", store=root).outcome == "partial"
    assert service.calls(0)[a_start:] == ["job", "file"] + (
        ["media"] if claim == "media" else []
    )
    assert service.calls(1)[b_start:] == (
        ["job", "job", "file", "media", "file", "job"] if claim == "prelude" else []
    )
    marks = facts(root, "gemini-selection:")
    assert [mark["ordinal"] for mark in marks] == ([0, 0] if claim == "repair" else [0])
    assert len(facts(root, "gemini-admission:")) == 1
    cursors = facts(root, "gemini-source:")
    if claim == "repair":
        assert cursors[-1]["position"] == 1
    elif claim == "prelude":
        assert cursors[-1]["exhausted"]
    else:
        assert not cursors


@pytest.mark.parametrize("boundary", ["before", "after"])
def test_gemini_selection_cancellation_preserves_only_the_committed_mark(
    tmp_path: Path, boundary: str
) -> None:
    root, service = prepare_shards(tmp_path)
    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        calls = service.calls()

        def stop(stage: str, _identity: str) -> None:
            if stage == f"{boundary}_gemini_batch_selection":
                task = asyncio.current_task()
                assert task is not None
                task.cancel()

        async def collect_cancelled() -> None:
            call = asyncio.create_task(
                native_batch.acollect_batch("001", store=root, wait=True, _fault=stop)
            )
            with pytest.raises(asyncio.CancelledError):
                await call

        asyncio.run(collect_cancelled())
        assert service.calls() == calls
        assert not native_batch.get_batch_status("001", store=root).batch.local_stop
        assert not facts(root, "gemini-admission:")
        assert len(facts(root, "gemini-selection:")) == int(boundary == "after")
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert service.calls(int(boundary == "after")).count("media") == 1


@pytest.mark.parametrize("sticky", [False, True])
def test_gemini_failed_prelude_does_not_suppress_ready_sibling(
    tmp_path: Path, sticky: bool
) -> None:
    root, service = prepare_shards(tmp_path)
    hold_b = sticky

    def offer(slot: int, stage: str, raw: bytes) -> Response | None:
        if slot == 0 and stage == "file":
            fields = json.loads(raw)
            fields["sizeBytes"] = "not-size"
            return Response(200, stream=Parts(json.dumps(fields).encode()))
        if slot == 1 and stage == "job" and hold_b:
            return Response(200, stream=Parts(_running_job(raw)))
        return None

    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        service.override_shard = offer
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        if sticky:
            assert native_batch.collect_batch("001", store=root).outcome == "error"
            hold_b = False
            assert native_batch.poll_batch("001", store=root).outcome == "error"
        result = native_batch.collect_batch("001", store=root, wait=True)
    assert result.outcome == "error"
    assert result.collection is not None and result.collection.failed_sources == 1
    assert service.calls(0).count("media") == 0 and service.calls(1).count("media") == 1
    assert facts(root, "gemini-source:")[-1]["exhausted"]


def test_gemini_changed_screened_suffix_preserves_committed_prefix(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    service.raw_result = service.results().replace(b'"code": 13', b'"code": 14')
    assert native_batch.resume_batch("001", store=root).outcome == "error"
    assert facts(root, "gemini-source:")[-1]["position"] == 1


def _session_echoes(form: str) -> dict[str, str]:
    session = SESSION if form == "full" else SESSION.removeprefix(ORIGIN)
    uri = session.replace(":", "%3A").replace("/", "%2f").replace("upload", "%75pload")
    # Four URI layers enclose two JSON escapes. Hiding the percent signs and
    # serializing the row adds two more layers, exposing the path on pass eight.
    escaped_path = session.replace("/", r"\u005cu002f")
    mixed = quote(escaped_path, safe="").replace("%", "%252525")
    return {
        "plain": session.replace("/", r"\u002f") if form == "escaped" else session,
        "uri": uri.replace("%", r"\u0025") if form == "escaped" else uri,
        "mixed": mixed.replace("%", r"\u0025"),
        "over-bound": uri.replace("%", "%" + "25" * 8),
    }


def _session_echo(line: bytes, echo: str) -> bytes:
    row = json.loads(line)
    part = row["response"]["candidates"][0]["content"]["parts"][0]
    part["text"] = part["text"][:-1] + ', "echo": "' + echo + '"}'
    return canonical_bytes(row)


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_gemini_result_session_echo_cannot_acquire_evidence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, form: str, capture: str
) -> None:
    for name, echo in _session_echoes(form).items():
        case = tmp_path / name
        root = case / "store"
        native_batch.prepare_batch(
            write_case(case, capture=capture),
            store=root,
            run_id="001",
            enable_remote=True,
        )
        service = Service(case)
        with installed(service):
            accept(root)
            service.scenario = "success"
            first, second = service.results().splitlines()
            unsafe = _session_echo(second, echo)
            service.raw_result = b"\n".join((first, unsafe, b""))
            payload, stderr = control(
                ["batch", "collect", "--run", "001", "--store", str(root)], 1
            )
            report = native_batch.export_batch_provenance("001", store=root)
        assert report.manifest.cut.member_receipt_count == 0
        assert not facts(root, "gemini-eof:")
        assert not facts(root, "gemini-source:")
        assert facts(root, "gemini-failure:")[0]["code"] == "source_integrity"
        forbidden = (b"private-session-marker", sha256(unsafe).hexdigest().encode())
        for path in root.rglob("*"):
            if path.is_file():
                contents = path.read_bytes()
                assert all(
                    value not in contents and value.decode() not in path.name
                    for value in forbidden
                )
        assert all(
            value
            not in canonical_bytes(payload) + stderr.encode() + caplog.text.encode()
            for value in forbidden
        )


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
def test_gemini_full_replay_screens_before_verifying_digest(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    root, service = batch
    accept(root)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
    line = service.results().splitlines()[0]
    key = json.loads(line)["key"]
    eighth_pass = "%" + "25" * 7
    benign = _session_echo(
        line, rf"100% complete, /docs/a%20b, C:\\notes, %ZZ, {eighth_pass}61"
    )
    retained = store.put(benign, "application/json")
    raw, screened = gemini_batch.read_retained_member(store, retained, key)
    assert raw == benign
    derivative = json.loads(screened[1].raw)

    def reject_hash(_value: bytes) -> str:
        pytest.fail("private replay bytes reached digest verification")

    monkeypatch.setattr(gemini_batch, "bytes_digest", reject_hash)
    # These last two values need a ninth pass and have harmless final text.
    # One leaves a URI octet at the limit and the other leaves a JSON escape.
    for echo in (
        *_session_echoes(form).values(),
        eighth_pass + "2561",
        eighth_pass + "5cu0061",
    ):
        unsafe = _session_echo(line, echo)
        candidate = json.loads(unsafe)["response"]["candidates"][0]
        assessment = candidate["content"]["parts"][0]["text"]
        for body in (unsafe, canonical_bytes(derivative | {"assessment": assessment})):
            # Model a hash-consistent row retained before the screen was fixed.
            identity = store.put(body, "application/json")
            with pytest.raises(BatchWireError, match="invalid or unsafe"):
                gemini_batch.read_retained_member(store, identity, key)
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
def test_gemini_minimal_replay_rejects_same_size_session_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    digest = gemini_batch.bytes_digest

    def screened_only(raw: bytes) -> str:
        assert b"private-session-marker" not in raw
        return digest(raw)

    for name, echo in _session_echoes(form).items():
        case = tmp_path / name
        root = case / "store"
        native_batch.prepare_batch(
            write_case(case, capture="minimal"),
            store=root,
            run_id="001",
            enable_remote=True,
        )
        service = Service(case)
        with installed(service):
            accept(root)
            service.scenario = "success"
            first, second = service.results().splitlines()
            unsafe = _session_echo(second, echo)
            service.raw_result = b"\n".join((first, second.ljust(len(unsafe)), b""))
            result = native_batch.collect_batch(
                "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
            )
            assert result.outcome == "partial"
            before = facts(root, "gemini-eof:"), facts(root, "gemini-source:")
            replacement = b"\n".join((first, unsafe, b""))
            assert len(replacement) == len(service.raw_result)
            service.raw_result = replacement
            with monkeypatch.context() as patch:
                patch.setattr(gemini_batch, "bytes_digest", screened_only)
                assert native_batch.resume_batch("001", store=root).outcome == "error"
            assert (facts(root, "gemini-eof:"), facts(root, "gemini-source:")) == before
            assert (
                native_batch.export_batch_provenance(
                    "001", store=root
                ).manifest.cut.member_receipt_count
                == 1
            )


def test_gemini_control_session_echo_cannot_bind_create(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch

    def offer(stage: str, raw: bytes) -> Response | None:
        if stage != "input":
            return None
        body = json.loads(raw)
        body["description"] = SESSION.removeprefix(ORIGIN)
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = offer
    with pytest.raises(LifecycleError, match="control evidence is unsafe"):
        native_batch.submit_batch("001", store=root)
    assert service.calls() == ["start", "finalize", "input"]
    assert all(
        b"private-session-marker" not in path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    )


@pytest.mark.parametrize("binding", ["job", "model", "input", "count", "file"])
def test_gemini_confirmation_must_match_previously_admitted_binding(
    batch: tuple[Path, Service], binding: str
) -> None:
    root, service = batch
    accept(root)

    def changed(stage: str, raw: bytes) -> Response | None:
        if (
            stage != ("file" if binding == "file" else "job")
            or "media" not in service.calls()
        ):
            return None
        body = json.loads(raw)
        if binding == "job":
            body["name"] = "batches/other"
        elif binding == "model":
            body["metadata"]["model"] = "models/other"
        elif binding == "input":
            body["metadata"]["inputConfig"]["fileName"] = "files/other"
        elif binding == "count":
            body["metadata"]["batchStats"]["requestCount"] = "02"
        else:
            body["sizeBytes"] = str(int(body["sizeBytes"]) + 1)
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = changed
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert service.calls().count("media") == 1
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize("phase", ["eof", "confirmation"])
@pytest.mark.parametrize("wait", [False, True])
def test_gemini_late_proof_is_never_published(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    wait: bool,
) -> None:
    root, service = batch
    accept(root)

    async def exercise() -> None:
        with batch_clock(monkeypatch) as clock:

            async def expire() -> None:
                clock.advance(31)

            def stalled(stage: str, raw: bytes) -> Response | None:
                if (phase == "eof" and stage == "media") or (
                    phase == "confirmation"
                    and stage == "job"
                    and "media" in service.calls()
                ):
                    return Response(200, stream=Parts(raw, on_eof=expire))
                return None

            service.override = stalled
            result = await native_batch.acollect_batch("001", store=root, wait=wait)
            assert result.outcome == "partial" and not result.batch.local_stop

    asyncio.run(exercise())
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


def test_gemini_progress_resets_admission_after_reopen(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)

    def unavailable(stage: str, _raw: bytes) -> Response | None:
        return Response(503, stream=Parts(b"")) if stage == "media" else None

    service.override = unavailable
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    service.override = None
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    service.override = unavailable
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    observed = facts(root, "gemini-admission:")
    assert [
        (entry["sequence"], entry["frontier"], entry["stalls"]) for entry in observed
    ] == [
        (1, 0, 1),
        (2, 0, 2),
        (3, 1, 1),
    ]


@pytest.mark.parametrize("kind", ["foreign-key", "prefix", "truncated", "conflict"])
def test_gemini_rejects_unproved_member_sequences(
    batch: tuple[Path, Service], kind: str
) -> None:
    root, service = batch
    accept(root)
    success, error = service.results().splitlines()
    row = json.loads(error)
    key = row["key"]
    if kind == "foreign-key":
        row["key"] = key[:-1] + ("0" if key.endswith("1") else "1")
    if kind == "prefix":
        row["key"] = key[:-1]
    if kind == "conflict":
        row["key"] = json.loads(success)["key"]
    suffix = json.dumps(row).encode()
    service.raw_result = (
        success + b"\n" + (suffix[:-1] if kind == "truncated" else suffix)
    )
    result = native_batch.collect_batch("001", store=root)
    assert (result.outcome, result.batch.missing_members) == ("error", 2)
    assert not facts(root, "gemini-source:")
