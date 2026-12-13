"""Two waves through the existing OpenAI SDK fixture and owned Batch registry.

The driver is fixture-only. The public direct sender and create-proof reader
still require one shard. No new local record here confers provider authority.
"""

# The fixture exercises the private lifecycle seams directly.
# pyright: reportPrivateUsage=false
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx2
import pytest
from openai_batch_fixture import Service, child, specification
from test_batch_exports_retry import file_path

from judgmentllm import native_batch, plan_batch_jobs
from judgmentllm._batch_wave_policy import (
    _job_key,
    _PoolScope,
    _VerifiedPoolSnapshot,
    select_capacity_wave,
)
from judgmentllm._batch_wave_reservation import (
    read_initial_wave_reservation,
    reserve_initial_wave,
)
from judgmentllm.batch_job_plan import BatchJobPlanV2, BatchJobSizeV1
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchCursorV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchShardV1,
)
from judgmentllm.config import RunSpecification, load_run_spec
from judgmentllm.execution import _openai_batch_wave
from judgmentllm.execution._openai_batch_admission import (
    _original_create_receipt,
    _sender_intents,
)
from judgmentllm.execution._openai_batch_wave import (
    read_openai_followup_wave,
    reserve_openai_followup_wave,
)
from judgmentllm.execution.batch_exports import BatchAuditReportV1
from judgmentllm.execution.native_batch import (
    CollectWaitPass,
    CollectWaitScope,
    Fault,
    InvocationBudget,
)
from judgmentllm.execution.openai_batch import OpenAIBatchSession, source_id
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    fact,
    latest,
    read_reference,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import _load_manifest
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.results import RubricResult

# These are deliberately reduced local fixture targets. The provider and
# collector ceilings continue to come from the original context.
_TARGETS = BatchJobSizeV1(max_requests=2, max_input_bytes=32_768)
_RUN = "001"


async def fixture_pass(
    root: Path,
    spec: RunSpecification,
    service: Any,
    options: BatchControlOptionsV1,
    fault: Fault,
    *,
    release_bundle_id: str | None = None,
    release_only: bool = False,
) -> dict[str, object]:
    """Advance one bounded pass over two original, executable fixture shards."""
    plan = BatchJobPlanV2.model_validate_json((root.parent / "plan.json").read_bytes())
    assert plan == plan_batch_jobs(_RUN, store=root, targets=_TARGETS, schema_version=2)
    first, second = plan.jobs
    assert plan.queue is not None and plan.queue.unit == "model_input_tokens"
    first_demand, second_demand = (
        first.estimated_input_tokens,
        second.estimated_input_tokens,
    )
    assert first_demand is not None and second_demand is not None
    assert first_demand > 0 and second_demand > 0
    demand = max(first_demand, second_demand)
    scope = _PoolScope(
        "openai", plan.queue.unit, plan.queue.model, UUID(int=1), UUID(int=2)
    )
    # A declared synthetic pool with room for one job at the 80% target.
    pool = _VerifiedPoolSnapshot(scope, (demand * 100 + 79) // 80, 0, 0)
    with ReadOnlyRepository(root) as inspection:
        manifest = _load_manifest(inspection, _RUN, unsealed=False)
        assert isinstance(manifest, ExecutableRunManifestV13)
    budget = InvocationBudget(options)
    adapter = OpenAIBatchAdapter(
        manifest.batch_context,
        budget=budget,
        http_transport=httpx2.MockTransport(service.request),
    )
    adapter.bind_key("synthetic-batch-key")
    try:
        session = OpenAIBatchSession(_RUN, root, adapter, budget, fault)
        with session:
            session.open_sources(spec, False)
            repository = session.repository
            assert session.manifest_sha256 == plan.source_manifest_sha256
            shards: list[OpenAIBatchShardV1] = []
            for job, (shard, members) in zip(
                plan.jobs,
                iter_verified_batch_shards(repository, session.manifest),
                strict=True,
            ):
                assert isinstance(shard, OpenAIBatchShardV1)
                assert (job.ordinal, job.input_bytes) == (
                    shard.ordinal,
                    shard.input.byte_length,
                )
                assert [
                    (
                        member.source_shard_id,
                        member.member_key,
                        member.request_uid,
                        member.attempt_id,
                    )
                    for member in job.members
                ] == [
                    (
                        shard.shard_id,
                        member.member_key,
                        member.request_uid,
                        member.attempt_id,
                    )
                    for member in members
                ]
                shards.append(shard)
            first_shard, _ = shards
            if release_only:
                assert release_bundle_id is not None
                claim = reserve_openai_followup_wave(
                    session,
                    plan,
                    bundle_id=release_bundle_id,
                    scope=scope,
                    verified_pool=pool,
                )
                return {"claim": None if claim is None else claim.ordinal}

            async def submit(shard: OpenAIBatchShardV1) -> dict[str, object]:
                # Authority comes only from this injected fixture call. The
                # existing session writes upload/create intents and receipts.
                session.ordinary_can_send = True
                receipt = await session.submit_shard(
                    shard, session.shard_payload(shard)
                )
                return {"submitted": shard.ordinal, "accepted": receipt is not None}

            initial = read_initial_wave_reservation(repository, _RUN)
            if initial is None:
                wave = select_capacity_wave(
                    plan,
                    {_job_key(plan, job): "eligible_unsent" for job in plan.jobs},
                    scope=scope,
                    verified_pool=pool,
                )
                assert (
                    wave.job_ordinals == (first.ordinal,)
                    and wave.planning_budget == demand
                )
                claim = reserve_initial_wave(session.ownership, plan)
                assert claim is not None and claim.job == first
                return await submit(first_shard)
            assert initial.job == first
            followup = read_openai_followup_wave(repository, _RUN)
            for job, shard in zip(plan.jobs, shards, strict=True):
                if job == second and followup is None:
                    break
                operations = repository.connection.execute(
                    "SELECT record_json,intent_sha256 FROM batch_operations "
                    "WHERE run_id=? AND shard_id=? ORDER BY rowid",
                    (_RUN, shard.shard_id),
                ).fetchall()
                owner = (
                    BatchOperationIntentV1.model_validate_json(
                        operations[0][0]
                    ).owner_token
                    if operations
                    else None
                )
                intents = _sender_intents(
                    repository, session.manifest_sha256, shard, owner, operations
                )
                receipt = _original_create_receipt(
                    session, shard, intents, allow_missing=True
                )
                if receipt is None:
                    if job == second:
                        target = reserve_openai_followup_wave(
                            session,
                            plan,
                            bundle_id=release_bundle_id,
                            scope=scope,
                            verified_pool=pool,
                        )
                        if target is not None:
                            return await submit(target)
                    return {"held": job.ordinal}

                # Scope the ordinary reference guard to this original create.
                # Only this active job may need a read in the current pass.
                receipt_sha256 = bytes_digest(canonical_bytes(receipt))
                budget.schedule_pass(
                    CollectWaitPass(
                        budget.deadline,
                        scope=CollectWaitScope(
                            session.manifest_sha256,
                            {receipt.instance_id: receipt_sha256},
                        ),
                    )
                )
                session.recover_verified_create(intents[-1], receipt)
                submission = session.accepted_submission(shard.shard_id)
                assert submission is not None
                status = session.wait_status(submission)
                if status is None or status.state == "running":
                    await session.poll_job(shard, submission)
                    status = session.wait_status(submission)
                if status is not None and status.state == "completed":
                    if session.wait_sources(shard, submission, status) == "ready":
                        await session.collect_ready(spec, False)
                    if session.wait_sources(shard, submission, status) == "settled":
                        session.verified_direct_create = None
                        continue
                return {"held": job.ordinal}

            if followup is not None:
                return {"complete": True}
            if release_bundle_id is None:
                cut = native_batch.export_batch_provenance(_RUN, store=root)
                release_bundle_id = cut.manifest.bundle_id
            target = reserve_openai_followup_wave(
                session,
                plan,
                bundle_id=release_bundle_id,
                scope=scope,
                verified_pool=pool,
            )
            if target is None:
                return {"held": second.ordinal}
            return await submit(target)
    finally:
        await adapter.aclose()


def _case(root: Path) -> tuple[Path, Any]:
    spec = specification(root, responses=4, traits=2)
    data = spec.model_dump(mode="json")
    data.pop("account_scope")
    data["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    data["generation"] = {"max_output_tokens": 256}
    path = root / "spec.json"
    path.write_bytes(canonical_bytes(data))
    checked = load_run_spec(path)
    service = Service(root / "service.sqlite")
    store = root / "store"
    child(root, "prepare", small_shards=2, timeout=30)
    service.configure(store, checked)
    plan = plan_batch_jobs(_RUN, store=store, targets=_TARGETS, schema_version=2)
    (root / "plan.json").write_bytes(canonical_bytes(plan))
    return store, service


def _audit_rows(report: BatchAuditReportV1, name: str) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in file_path(report, name).read_bytes().splitlines()
    ]


def _advance(
    root: Path,
    rows: int = 128,
    *,
    fault: str | None = None,
    bundle_id: str | None = None,
    release_only: bool = False,
    replace_file_binding: bool = False,
    hash_only_release_fact: str | None = None,
) -> Any:
    return child(
        root,
        "capacity-wave",
        options={
            "max_result_rows": rows,
            "release_bundle_id": bundle_id,
            "release_only": release_only,
            "replace_file_binding": replace_file_binding,
            "hash_only_release_fact": hash_only_release_fact,
        },
        small_shards=2,
        fault=fault,
        timeout=30,
    )


def replace_verified_file_binding(patch: pytest.MonkeyPatch) -> None:
    original_verify = _openai_batch_wave._verify_release
    original_claim = reserve_openai_followup_wave
    original_open = Path.open

    def swap_after_proof(session: OpenAIBatchSession, *args: Any, **kwargs: Any) -> Any:
        proof = original_verify(session, *args, **kwargs)
        repository = session.repository
        (digest,) = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id=?",
            (_RUN, "openai-binding:" + proof[1][0].source_id),
        ).fetchone()
        identity = repository.get_registered_artifact(_RUN, digest)
        assert identity.relative_path is not None
        path = repository.run_directory(_RUN) / identity.relative_path
        path.unlink()
        path.mkdir()
        return proof

    def check_retained_opens(
        session: OpenAIBatchSession, *args: Any, **kwargs: Any
    ) -> Any:
        def reject_unguarded_read(
            path: Path, mode: str = "r", *args: Any, **kwargs: Any
        ) -> Any:
            if "r" in mode and path.is_relative_to(session.root):
                raise AssertionError(
                    "release opened retained proof without the descriptor guard"
                )
            return original_open(path, mode, *args, **kwargs)

        with patch.context() as inside:
            inside.setattr(Path, "open", reject_unguarded_read)
            inside.setattr(_openai_batch_wave, "_verify_release", swap_after_proof)
            return original_claim(session, *args, **kwargs)

    patch.setitem(globals(), "reserve_openai_followup_wave", check_retained_opens)


def _first_wave(root: Path) -> None:
    assert _advance(root) == {"submitted": 0, "accepted": True}
    assert _advance(root, 1) == {"held": 0}
    assert _advance(root) == {"held": 0}


@pytest.mark.serial
def test_openai_fixture_automatically_advances_the_second_wave(tmp_path: Path) -> None:
    store, service = _case(tmp_path)
    plan = plan_batch_jobs(_RUN, store=store, targets=_TARGETS, schema_version=2)
    with pytest.raises(
        LifecycleError, match="requires ordinary OpenAI direct rubric Batch"
    ):
        native_batch.get_batch_create_proof(
            _RUN, store=store, manifest_sha256=plan.source_manifest_sha256
        )

    advance = functools.partial(_advance, tmp_path)

    assert advance() == {"submitted": 0, "accepted": True}
    assert advance(1) == {"held": 0}
    partial = native_batch.export_batch_provenance(_RUN, store=store)
    assert partial.manifest.cut.member_receipt_count == 1
    traffic = [(m, p) for m, p in service.events() if m == "POST"]
    assert traffic == [("POST", "/v1/files"), ("POST", "/v1/batches")]
    # The error source reaches EOF while the output still has one member left.
    assert advance() == {"held": 0}
    assert [(m, p) for m, p in service.events() if m == "POST"] == traffic

    # Having all member outcomes does not prove that the stream reached EOF.
    advance(fault="after_openai_batch_cursor")
    before_eof = native_batch.export_batch_provenance(_RUN, store=store)
    assert before_eof.manifest.cut.member_receipt_count == 2
    assert advance(bundle_id=before_eof.manifest.bundle_id) == {
        "rejected": "OpenAI Batch release audit is stale or has conflicting evidence"
    }
    with ReadOnlyRepository(store) as repo:
        assert read_openai_followup_wave(repo, _RUN) is None
        assert repo.summary(_RUN).results == 4

    advance(fault="after_openai_followup_claim")
    assert [(m, p) for m, p in service.events() if m == "POST"] == traffic
    with ReadOnlyRepository(store) as repo:
        claimed = read_openai_followup_wave(repo, _RUN)
        assert claimed is not None and claimed.job == plan.jobs[1]
        assert (
            repo.connection.execute(
                "SELECT count(*) FROM batch_operations WHERE shard_id=?",
                (claimed.shard_id,),
            ).fetchone()[0]
            == 0
        )
    assert advance(bundle_id=partial.manifest.bundle_id) == {
        "rejected": "OpenAI Batch follow-up disagrees with its registered claim"
    }

    # Fresh ownership reuses the exact committed claim. This child exits
    # only after the original create receipt for the recovered send is saved.
    advance(fault="after_batch_operation_receipt")
    with ReadOnlyRepository(store) as repo:
        first_create, second_create = repo.connection.execute(
            "SELECT submission_id,remote_id FROM submissions ORDER BY rowid"
        ).fetchall()
        assert first_create[1] == "batch_1" and second_create[1] is None
        receipt = read_reference(
            repo,
            _RUN,
            OpenAIBatchSession.receipt_reference(second_create[0]),
            BatchOperationReceiptV1,
            bounded_reads=True,
        )
        assert receipt is not None and receipt.remote_id == "batch_2"
        followup = read_openai_followup_wave(repo, _RUN)
        assert followup == claimed
    assert advance() == {"held": 1}
    assert advance() == {"complete": True}
    final = native_batch.export_batch_provenance(_RUN, store=store)
    assert (
        native_batch.export_batch_provenance(
            _RUN, store=store, bundle_id=partial.manifest.bundle_id
        ).manifest
        == partial.manifest
    )
    assert (
        native_batch.export_batch_provenance(
            _RUN, store=store, bundle_id=final.manifest.bundle_id
        ).manifest
        == final.manifest
    )
    assert (
        final.manifest.cut.source_manifest_sha256
        == partial.manifest.cut.source_manifest_sha256
        == plan.source_manifest_sha256
    )
    members = _audit_rows(final, "members.jsonl")
    partial_members = _audit_rows(partial, "members.jsonl")
    assert [row for row in partial_members if row["evidence"] is not None] == [
        members[1]
    ]
    planned = [m for job in plan.jobs for m in job.members]
    assert [
        (
            m["preparation"]["member_key"],
            m["evidence"]["identity"]["request_uid"],
            m["evidence"]["identity"]["attempt_id"],
        )
        for m in members
    ] == [(m.member_key, m.request_uid, m.attempt_id) for m in planned]
    assert all(len(m["result_ids"]) == 2 for m in members)
    assert len({m["evidence"]["identity"]["observation_id"] for m in members}) == 4
    for member in members:
        usage = member["evidence"]["usage"]
        assert (
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        ) == (20, 10, 30)
    jobs = _audit_rows(final, "jobs.jsonl")
    assert [job["remote_id"] for job in jobs] == ["batch_1", "batch_2"]
    assert [(m, p) for m, p in service.events() if m == "POST"] == traffic * 2
    for ordinal, job in enumerate(plan.jobs, start=1):
        payload, declared = service.file(f"file-input_{ordinal}")
        assert len(payload) == declared == job.input_bytes
        assert (
            bytes_digest(payload) == jobs[ordinal - 1]["preparation"]["input"]["sha256"]
        )
        assert [json.loads(row)["custom_id"] for row in payload.splitlines()] == [
            member.member_key for member in job.members
        ]
    with ReadOnlyRepository(store) as repo:
        results = [
            result
            for result in repo.iter_results(_RUN)
            if isinstance(result, RubricResult)
        ]
        assert repo.get_submission(_RUN, receipt.instance_id).remote_id == "batch_2"
        assert (
            read_reference(
                repo,
                _RUN,
                OpenAIBatchSession.receipt_reference(receipt.instance_id),
                BatchOperationReceiptV1,
                bounded_reads=True,
            )
            == receipt
        )
        assert [
            (result.item_id, result.trait_id)
            for result in sorted(results, key=lambda r: (r.item_id, r.trait_id))
        ] == [(f"{item:03}", f"{trait:03}") for item in range(4) for trait in range(2)]
        assert all(
            result.status == "complete"
            and result.category_label == "low"
            and result.probabilities is None
            for result in results
        )


@pytest.mark.serial
@pytest.mark.parametrize("lost_wave", [0, 1], ids=["first", "followup"])
def test_openai_fixture_keeps_wave_demand_after_lost_create_ack(
    tmp_path: Path, lost_wave: int
) -> None:
    store, service = _case(tmp_path)

    def advance(rows: int = 128) -> Any:
        return child(
            tmp_path,
            "capacity-wave",
            small_shards=2,
            timeout=30,
            options={"max_result_rows": rows},
        )

    if lost_wave == 1:
        assert advance() == {"submitted": 0, "accepted": True}
        assert advance(1) == {"held": 0}
        assert advance() == {"held": 0}
    service.set("lose_create_ack", True)
    assert advance() == {
        "submitted": lost_wave,
        "accepted": False,
    }
    with ReadOnlyRepository(store) as repo:
        claim = read_openai_followup_wave(repo, _RUN)
        assert (claim is not None) == (lost_wave == 1)
    before = service.events()
    assert advance() == {"held": lost_wave}
    assert service.events() == before
    with ReadOnlyRepository(store) as repo:
        held = read_initial_wave_reservation(repo, _RUN)
        assert held is not None and held.planned_demand
        assert repo.summary(_RUN).results == 4 * lost_wave
        assert repo.connection.execute(
            "SELECT count(*) FROM batch_operations"
        ).fetchone()[0] == 2 * (lost_wave + 1)
        assert read_openai_followup_wave(repo, _RUN) == claim
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs ORDER BY id").fetchall() == [
            (f"batch_{i + 1}",) for i in range(lost_wave + 1)
        ]


@pytest.mark.serial
@pytest.mark.parametrize(
    "wrong_prefix", [False, True], ids=["copied-prefix", "wrong-prefix"]
)
def test_openai_wave_rejects_unsupported_eof_in_a_current_audit(
    tmp_path: Path, wrong_prefix: bool
) -> None:
    store, service = _case(tmp_path)
    _first_wave(tmp_path)
    _advance(tmp_path, fault="after_openai_batch_cursor")

    # The author is even the current owner, and all member outcomes exist.
    # Only the normal collector's post-read path can mark the registration.
    with (
        Repository(store) as repository,
        ExecutorOwnership(repository, _RUN) as ownership,
    ):
        assert ownership.owner is not None
        seal = repository.get_manifest(_RUN).artifact.sha256
        shard, submission = repository.connection.execute(
            "SELECT batch_uid,submission_id FROM submissions WHERE run_id=?", (_RUN,)
        ).fetchone()
        source = source_id(seal, shard, submission, "output")
        cursor = latest(
            repository, _RUN, "cursor", source, BatchCursorV1, require_retained=True
        )
        assert cursor is not None and not cursor.exhausted and cursor.position == 2
        updates: dict[str, object] = {"exhausted": True}
        if wrong_prefix:
            updates["prefix_sha256"] = "0" * 64
        fact(
            repository,
            _RUN,
            ownership.owner.token,
            "cursor",
            source,
            cursor.model_copy(update=updates),
        )
    report = native_batch.export_batch_provenance(_RUN, store=store)
    bundle = report.manifest.bundle_id
    assert report.manifest.cut.member_receipt_count == 2
    assert (
        native_batch.export_batch_provenance(
            _RUN, store=store, bundle_id=bundle
        ).manifest
        == report.manifest
    )
    traffic = service.events()
    assert _advance(tmp_path, bundle_id=bundle, release_only=True) == {
        "rejected": (
            "OpenAI Batch EOF prefix differs from its original member receipts"
            if wrong_prefix
            else "OpenAI Batch release lacks collector-owned EOF and final File verification"
        )
    }
    assert service.events() == traffic
    with ReadOnlyRepository(store) as repository:
        assert read_openai_followup_wave(repository, _RUN) is None


@pytest.mark.serial
def test_openai_wave_holds_lost_upload_with_missing_operation_row(
    tmp_path: Path,
) -> None:
    store, service = _case(tmp_path)
    _first_wave(tmp_path)
    service.set("lose_upload_ack", True)
    _advance(tmp_path, fault="lost_followup_upload_ack")

    # Deliberate corruption of a synthetic disposable registry. Restore the
    # immutable trigger in the same transaction and keep both durable traces.
    with Repository(store) as repository, repository.transaction():
        claim = read_openai_followup_wave(repository, _RUN)
        assert claim is not None
        intent_id, intent_sha = repository.connection.execute(
            "SELECT instance_id,intent_sha256 FROM batch_operations WHERE run_id=? AND shard_id=? AND kind='upload'",
            (_RUN, claim.shard_id),
        ).fetchone()
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_schema WHERE name='batch_operations_immutable_delete'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER batch_operations_immutable_delete")
        repository.connection.execute(
            "DELETE FROM batch_operations WHERE run_id=? AND instance_id=?",
            (_RUN, intent_id),
        )
        repository.connection.execute(trigger)
        assert repository.get_registered_artifact(_RUN, intent_sha)
        assert (
            repository.connection.execute(
                "SELECT owner_token FROM events WHERE run_id=? AND kind='artifact_registered' AND entity_id=?",
                (_RUN, intent_sha),
            ).fetchone()[0]
            is not None
        )
        assert not repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND json_extract(record_json, '$.binding_id')=?",
            (_RUN, intent_id),
        ).fetchone()
    traffic = service.events()
    assert traffic.count(("POST", "/v1/files")) == 2
    assert traffic.count(("POST", "/v1/batches")) == 1
    assert _advance(tmp_path) == {"held": 1}
    assert service.events() == traffic
    with ReadOnlyRepository(store) as repository:
        assert read_openai_followup_wave(repository, _RUN) == claim


@pytest.mark.serial
@pytest.mark.parametrize(
    "receipt,reason",
    [
        ("create", "retained input must be a regular file"),
        ("member", "retained input exceeds its byte limit"),
    ],
)
def test_openai_wave_guards_damaged_named_receipts(
    tmp_path: Path, receipt: str, reason: str
) -> None:
    store, service = _case(tmp_path)
    _first_wave(tmp_path)
    _advance(tmp_path, fault="after_openai_batch_eof")
    report = native_batch.export_batch_provenance(_RUN, store=store)
    bundle = report.manifest.bundle_id

    with ReadOnlyRepository(store) as repository:
        run = repository.run_directory(_RUN)
        if receipt == "create":
            (instance,) = repository.connection.execute(
                "SELECT submission_id FROM submissions WHERE run_id=?", (_RUN,)
            ).fetchone()
            path = run / OpenAIBatchSession.receipt_reference(instance)
        else:
            (member,) = repository.connection.execute(
                "SELECT member_key FROM batch_member_receipts WHERE run_id=? LIMIT 1",
                (_RUN,),
            ).fetchone()
            path = run / "batch" / "members" / f"{member}.json"
    path.unlink()
    if receipt == "create":
        path.mkdir()
    else:
        with path.open("xb") as stream:
            stream.truncate(BATCH_METADATA_MAX_BYTES + 1)
    traffic = service.events()
    assert _advance(tmp_path, bundle_id=bundle, release_only=True) == {
        "rejected": reason
    }
    assert service.events() == traffic
    with ReadOnlyRepository(store) as repository:
        assert read_openai_followup_wave(repository, _RUN) is None


@pytest.mark.serial
def test_openai_wave_guards_binding_replaced_after_proof(tmp_path: Path) -> None:
    store, service = _case(tmp_path)
    _first_wave(tmp_path)
    _advance(tmp_path, fault="after_openai_batch_eof")
    report = native_batch.export_batch_provenance(_RUN, store=store)
    traffic = service.events()
    assert _advance(
        tmp_path,
        bundle_id=report.manifest.bundle_id,
        release_only=True,
        replace_file_binding=True,
    ) == {"rejected": "retained input must be a regular file"}
    assert service.events() == traffic
    with ReadOnlyRepository(store) as repository:
        assert read_openai_followup_wave(repository, _RUN) is None
        assert read_initial_wave_reservation(repository, _RUN) is not None
        assert repository.get_owner(_RUN) is None


def replace_release_fact_with_hash_only(patch: pytest.MonkeyPatch, proof: str) -> None:
    assert proof in ("status", "ready")
    original_verify = _openai_batch_wave._verify_release

    def replace_after_audit(
        session: OpenAIBatchSession, *args: Any, **kwargs: Any
    ) -> Any:
        assert not session.budget.waiting
        repository = session.repository
        (digest,) = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind=? "
            "AND (?='status' OR entity_id LIKE 'openai-ready:%') "
            "ORDER BY fact_seq DESC LIMIT 1",
            (_RUN, "status" if proof == "status" else "cursor", proof),
        ).fetchone()
        identity = repository.get_registered_artifact(_RUN, digest)
        assert identity.relative_path is not None
        # Only the disposable fixture registry changes, after its audit has
        # been verified. Preserve the digest, size and all sequence frontiers.
        with repository.transaction():
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_schema WHERE name='artifacts_no_update'"
            ).fetchone()
            repository.connection.execute("DROP TRIGGER artifacts_no_update")
            repository.connection.execute(
                "UPDATE artifacts SET relative_path=NULL WHERE run_id=? AND sha256=?",
                (_RUN, digest),
            )
            repository.connection.execute(trigger)
        (repository.run_directory(_RUN) / identity.relative_path).unlink()
        return original_verify(session, *args, **kwargs)

    patch.setattr(_openai_batch_wave, "_verify_release", replace_after_audit)


@pytest.mark.serial
@pytest.mark.parametrize("proof", ["status", "ready"])
def test_openai_wave_requires_retained_facts_after_audit(
    tmp_path: Path, proof: str
) -> None:
    store, service = _case(tmp_path)
    _first_wave(tmp_path)
    _advance(tmp_path, fault="after_openai_batch_eof")
    report = native_batch.export_batch_provenance(_RUN, store=store)
    traffic = service.events()
    assert _advance(
        tmp_path, bundle_id=report.manifest.bundle_id, hash_only_release_fact=proof
    ) == {"rejected": "batch fact requires a retained artifact"}
    assert service.events() == traffic
    with ReadOnlyRepository(store) as repository:
        assert read_initial_wave_reservation(repository, _RUN) is not None
        assert read_openai_followup_wave(repository, _RUN) is None
        assert repository.get_owner(_RUN) is None
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM batch_operations WHERE run_id=?", (_RUN,)
            ).fetchone()[0]
            == 2
        )
