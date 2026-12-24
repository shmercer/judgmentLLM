"""Evidence and qualification boundary for explicitly selected Gemini retries."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from judgmentllm.batch_models import BatchLimitsV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.models import SHA256

GeminiBackend = Literal["developer", "vertex"]
GeminiRetryCandidateCode = Literal[13, 14]


if TYPE_CHECKING:
    from judgmentllm.persistence.repository import Repository


class GeminiBatchSettledSourceV1(EvidenceModel):
    """Only a verifier of the accepted original job and exhausted source may emit this."""

    backend: GeminiBackend
    original_manifest_sha256: SHA256
    original_acceptance_sha256: SHA256
    original_terminal_status_sha256: SHA256
    original_source_sha256: SHA256
    authority_sha256: SHA256
    expected_members: int = Field(gt=0)
    successful_members: int = Field(ge=0)
    failed_members: int = Field(ge=0)
    withheld_members: int = Field(ge=0)
    missing_members: int = Field(ge=0)
    disputed_members: int = Field(ge=0)

    @model_validator(mode="after")
    def reconciled(self) -> Self:
        if self.expected_members != (
            self.successful_members
            + self.failed_members
            + self.withheld_members
            + self.missing_members
            + self.disputed_members
        ):
            raise ValueError("Gemini Batch terminal member counts do not reconcile")
        return self

    @property
    def complete(self) -> bool:
        return not (
            self.withheld_members or self.missing_members or self.disputed_members
        )


class GeminiBatchRetryCandidateV1(EvidenceModel):
    backend: GeminiBackend
    request_uid: ID
    original_attempt_id: ID
    original_member_key: SHA256
    original_input_sha256: SHA256
    original_source_sha256: SHA256
    original_member_receipt_sha256: SHA256
    code: GeminiRetryCandidateCode


class GeminiBatchRetryInspectionV1(EvidenceModel):
    run_id: ID
    bundle_id: SHA256
    backend: GeminiBackend
    candidates: tuple[GeminiBatchRetryCandidateV1, ...]
    dispatch_qualified: bool = False


def partition_retry_inputs(
    selected: Iterable[tuple[GeminiBatchRetryCandidateV1, int]],
    limits: BatchLimitsV1,
) -> Iterator[tuple[GeminiBatchRetryCandidateV1, ...]]:
    """Pack replacements with the same physical row lengths as the original keys."""
    from judgmentllm.preparation.batch import starts_shard

    partition: list[GeminiBatchRetryCandidateV1] = []
    bytes_used = 0
    for candidate, row_size in selected:
        if not 0 < row_size <= limits.max_input_bytes:
            raise ValueError("Gemini retry member exceeds the sealed input size")
        if starts_shard(limits, len(partition), bytes_used, row_size):
            yield tuple(partition)
            partition, bytes_used = [], 0
        partition.append(candidate)
        bytes_used += row_size
    if partition:
        yield tuple(partition)


def terminal_retry_candidate(
    source: GeminiBatchSettledSourceV1,
    *,
    request_uid: str,
    original_attempt_id: str,
    original_member_key: str,
    original_input_sha256: str,
    member_receipt_sha256: str,
    member_source_sha256: str,
    attempt_number: int,
    structured_status_code: int | None,
    has_generation: bool,
    disputed: bool,
    previously_authorized: bool,
) -> GeminiBatchRetryCandidateV1 | None:
    """Find a qualification candidate, without granting retry authority."""
    if (
        not source.complete
        or not source.failed_members
        or member_source_sha256 != source.original_source_sha256
        or attempt_number != 1
        or has_generation
        or disputed
        or previously_authorized
        or type(structured_status_code) is not int
        or structured_status_code not in (13, 14)
    ):
        return None
    return GeminiBatchRetryCandidateV1(
        backend=source.backend,
        request_uid=request_uid,
        original_attempt_id=original_attempt_id,
        original_member_key=original_member_key,
        original_input_sha256=original_input_sha256,
        original_source_sha256=member_source_sha256,
        original_member_receipt_sha256=member_receipt_sha256,
        code=13 if structured_status_code == 13 else 14,
    )


def require_gemini_retry_qualification(backend: GeminiBackend) -> None:
    """Provider-dispatch gate. Synthetic candidate evidence grants no authority."""
    label = "Gemini Developer" if backend == "developer" else "Vertex Gemini"
    raise LifecycleError(
        "unsupported_capability",
        f"{label} requires independent terminal Batch member retry qualification",
    )


def inspect_terminal_candidates(
    run_id: str,
    root: Path,
    bundle_id: str | None,
    request_uids: Sequence[str] | None,
    *,
    existing_retry: str | None = None,
    visit: Callable[[Repository, GeminiBatchRetryCandidateV1], None] | None = None,
    essay_scope: bool = False,
    require_original_settlement: bool = False,
) -> GeminiBatchRetryInspectionV1:
    from judgmentllm._lifecycle_store import status_repository
    from judgmentllm.batch_models import (
        BatchCursorV1,
        BatchMemberReceiptV1,
        operation_receipt_model,
    )
    from judgmentllm.execution._gemini_study_file import (
        MEDIA,
        GeminiStudyCursorV1,
        GeminiStudyMediaV1,
    )
    from judgmentllm.execution._gemini_study_release import managed_original_settlements
    from judgmentllm.execution._vertex_batch_results import SOURCE as VERTEX_SOURCE
    from judgmentllm.execution.batch_exports import (
        BatchAuditReportV5,
        _gemini_fact_at,  # pyright: ignore[reportPrivateUsage]
        _study_member_source,  # pyright: ignore[reportPrivateUsage]
        export_batch_audit,
    )
    from judgmentllm.execution.batch_retry_selection import verified_essay_subset
    from judgmentllm.execution.gemini_batch import SOURCE
    from judgmentllm.execution.managed_batch_exports import (
        _current_cut,  # pyright: ignore[reportPrivateUsage]
        inspect_managed_batch_audit,
    )
    from judgmentllm.execution.native_batch import members_for_manifest
    from judgmentllm.execution.native_retry_disposition import original_source_disputed
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.authority import directory_uses_authority
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.persistence.hashing import (
        bytes_digest,
        canonical_bytes,
        semantic_digest,
    )
    from judgmentllm.persistence.models import IntegrityError
    from judgmentllm.persistence.native_batch import read_registered_metadata
    from judgmentllm.persistence.repository import ReadOnlyRepository
    from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
    from judgmentllm.preparation.batch import (
        iter_verified_gemini_study_shards,
        shard_membership_digest,
    )
    from judgmentllm.preparation.manifest import (
        ExecutableRunManifestV20,
        ExecutableRunManifestV21,
    )
    from judgmentllm.vertex_batch_models import VertexBatchStatusV1

    managed = directory_uses_authority(root)
    historical_audit = (
        None if managed else export_batch_audit(run_id, root, bundle_id=bundle_id)
    )
    selected = set(request_uids or ())
    if request_uids is not None and (
        not selected or len(selected) != len(request_uids)
    ):
        raise LifecycleError(
            "validation",
            "Gemini retry selection must contain unique original request UIDs",
        )
    candidates: list[GeminiBatchRetryCandidateV1] = []
    dispositions: dict[str, bool] = {}
    selected_candidates: set[str] = set()
    settled_sources = 0
    require_all_sources = require_original_settlement and request_uids is None
    reader = (
        status_repository(root)
        if managed
        else ReadOnlyRepository(root, preserve_files=True)
    )
    with reader as repository:
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if not isinstance(
            manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
        ):
            raise IntegrityError(
                "Gemini study retry inspection has a different original seal"
            )
        backend = manifest.batch_context.study_capacity.backend
        dispatch_qualified = (
            managed
            and isinstance(manifest, ExecutableRunManifestV20)
            and manifest.native_batch_retry_version == 1
        )
        vertex = backend == "vertex"
        store = ArtifactStore(
            repository.run_directory(run_id), create=False, bounded_reads=managed
        )
        if bundle_id is None and isinstance(repository, AuthorityRepository):
            cut = _current_cut(
                repository, run_id, repository.get_manifest(run_id).artifact.sha256
            )
            bundle_id = semantic_digest("native-batch-audit-v1", [run_id, cut])
        else:
            report = (
                inspect_managed_batch_audit(repository, store, manifest, bundle_id)
                if isinstance(repository, AuthorityRepository) and bundle_id is not None
                else historical_audit
            )
            if not isinstance(report, BatchAuditReportV5):
                raise LifecycleError(
                    "validation", "Gemini retry inspection requires a study Batch audit"
                )
            cut = report.manifest.cut
            bundle_id = report.manifest.bundle_id

        # Previously registered selectors retain their original named evidence.
        check_settlement = dispatch_qualified and (
            require_original_settlement or existing_retry is None
        )
        original_settlements = {}
        if check_settlement and isinstance(manifest, ExecutableRunManifestV20):
            original_settlements = managed_original_settlements(
                repository, manifest, cut
            )
            if (
                require_original_settlement
                and len(original_settlements) != manifest.batch_shard_count
            ):
                raise LifecycleError(
                    "validation",
                    "Collect and verify the original Gemini Batch sources.",
                )
        for shard in iter_verified_gemini_study_shards(repository, manifest):
            submission = repository.connection.execute(
                "SELECT s.submission_id FROM submissions s JOIN events e "
                "ON e.run_id=s.run_id AND e.entity_kind='submission' AND e.entity_id=s.submission_id "
                "AND e.kind='transition' AND e.new_state='acknowledged' AND e.event_seq<=? "
                "WHERE s.run_id=? AND s.batch_uid=? AND s.certainty='accepted'",
                (cut.event_high_water_mark, run_id, shard.shard_id),
            ).fetchall()
            if not submission:
                continue
            if len(submission) != 1:
                raise IntegrityError("Gemini retry lacks a unique original submission")
            (identifier,) = submission[0]
            prefix = VERTEX_SOURCE if vertex else SOURCE
            ready = repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? "
                "AND fact_seq<=? AND json_extract(record_json,'$.exhausted')=1 LIMIT 1",
                (run_id, prefix + identifier, cut.fact_high_water_mark),
            ).fetchone()

            def fact_at(kind: str, entity: str) -> bytes:
                return _gemini_fact_at(
                    repository, store, run_id, cut.fact_high_water_mark, kind, entity
                )

            if check_settlement and shard.shard_id not in original_settlements:
                continue
            if original_settlements.get(shard.shard_id) == "no_output":
                if not original_source_disputed(
                    repository, run_id, shard.shard_id, identifier
                ):
                    settled_sources += 1
                    if essay_scope:
                        members = tuple(
                            members_for_manifest(repository, run_id, shard.shard_id)
                        )
                        if (
                            len(members) != shard.member_count
                            or shard_membership_digest(manifest, members)
                            != shard.membership_sha256
                        ):
                            raise IntegrityError(
                                "Gemini terminal absence differs from its original membership"
                            )
                        dispositions.update(
                            (member.request_uid, False)
                            for member in members
                            if member.request_uid in selected
                        )
                continue
            if ready is None:
                continue

            terminal = fact_at("status", identifier)
            if (
                vertex
                and VertexBatchStatusV1.model_validate_json(terminal).job.state
                != "JOB_STATE_SUCCEEDED"
            ):
                continue
            cursor_model = BatchCursorV1 if vertex else GeminiStudyCursorV1
            cursor = cursor_model.model_validate_json(
                fact_at("cursor", prefix + identifier)
            )
            if not cursor.exhausted or cursor.position != shard.member_count:
                continue
            if (
                not vertex
                and GeminiStudyMediaV1.model_validate_json(
                    fact_at("cursor", MEDIA + identifier)
                ).incomplete
            ):
                continue
            source_id, positions = _study_member_source(
                repository,
                store,
                run_id,
                cut.fact_high_water_mark,
                identifier,
                vertex=vertex,
                verify_developer_terminal=managed,
            )
            if cursor.submission_id != identifier or cursor.source_id != source_id:
                raise IntegrityError(
                    "Gemini retry cursor differs from its original result source"
                )
            if not (essay_scope or require_all_sources) and not any(
                item[2] in (13, 14) for item in positions.values()
            ):
                continue
            members = tuple(members_for_manifest(repository, run_id, shard.shard_id))
            if (
                len(members) != shard.member_count
                or shard_membership_digest(manifest, members) != shard.membership_sha256
                or {member.member_key for member in members} != positions.keys()
            ):
                raise IntegrityError(
                    "Gemini retry evidence differs from its original scientific membership"
                )
            records = repository.connection.execute(
                "SELECT r.member_key,r.record_json,r.receipt_sha256 "
                "FROM batch_member_receipts r JOIN events e ON e.run_id=r.run_id "
                "AND e.entity_kind='observation' AND e.entity_id=r.observation_id "
                "AND e.kind='observation_recorded' AND e.event_seq<=? "
                "WHERE r.run_id=? AND r.submission_id=?",
                (cut.event_high_water_mark, run_id, identifier),
            ).fetchall()
            if len(records) != shard.member_count:
                continue
            disputed = repository.connection.execute(
                "SELECT 1 FROM batch_facts f JOIN batch_prepared_members m "
                "ON m.run_id=f.run_id AND m.member_key=f.entity_id "
                "WHERE f.run_id=? AND f.kind='conflict' AND m.shard_id=? LIMIT 1",
                (run_id, shard.shard_id),
            ).fetchone()
            if (
                original_source_disputed(repository, run_id, shard.shard_id, identifier)
                if managed
                else disputed is not None
            ):
                continue
            receipts: dict[str, tuple[BatchMemberReceiptV1, str]] = {}
            for key, raw, digest in records:
                receipt = BatchMemberReceiptV1.model_validate_json(raw)
                if (
                    receipt.source_id != source_id
                    or receipt.member_key != key
                    or receipt.identity.submission_id != identifier
                    or positions[key][:2]
                    != (receipt.source_position, receipt.retained.sha256)
                    or bytes_digest(canonical_bytes(receipt)) != digest
                    or (
                        read_registered_metadata(repository, run_id, digest)
                        if managed
                        else store.read(
                            repository.get_registered_artifact(run_id, digest)
                        )
                    )
                    != raw.encode()
                ):
                    raise IntegrityError(
                        "Gemini retry member evidence differs from its result source"
                    )
                receipts[key] = (receipt, digest)
            if any(
                receipt.disposition == "withheld" for receipt, _ in receipts.values()
            ):
                continue
            success = sum(
                receipt.kind == "response" for receipt, _ in receipts.values()
            )
            raw_create = fact_at("operation", identifier)
            create = operation_receipt_model(
                manifest.batch_context, "create"
            ).model_validate_json(raw_create)
            if create.outcome != "accepted" or create.instance_id != identifier:
                raise IntegrityError(
                    "Gemini retry lacks the original create acceptance"
                )
            settled_sources += 1
            authority = getattr(
                create, "authority_sha256" if vertex else "carrier_sha256"
            )
            source = GeminiBatchSettledSourceV1(
                backend=backend,
                original_manifest_sha256=cut.source_manifest_sha256,
                original_acceptance_sha256=bytes_digest(raw_create),
                original_terminal_status_sha256=bytes_digest(terminal),
                original_source_sha256=source_id,
                authority_sha256=authority,
                expected_members=shard.member_count,
                successful_members=success,
                failed_members=shard.member_count - success,
                withheld_members=0,
                missing_members=0,
                disputed_members=0,
            )
            for member in members:
                if selected and member.request_uid not in selected:
                    continue
                code = positions[member.member_key][2]
                receipt, receipt_sha = receipts[member.member_key]
                retry_code = code in (13, 14) and receipt.kind == "provider_error"
                if not essay_scope and not retry_code:
                    continue
                attempt = repository.get_attempt(run_id, member.attempt_id)
                if (
                    (receipt.identity.request_uid, receipt.identity.attempt_id)
                    != (member.request_uid, member.attempt_id)
                    or attempt.request_uid != member.request_uid
                    or attempt.payload_sha256 != member.payload.sha256
                ):
                    raise IntegrityError(
                        "Gemini retry member differs from its original attempt"
                    )
                prior_retry = repository.get_attempt_for_request(
                    run_id, member.request_uid, attempt_number=2
                )
                if (
                    essay_scope
                    and prior_retry is None
                    and not retry_code
                    and (
                        receipt.kind in ("response", "refusal")
                        or receipt.kind == "provider_error"
                        and type(code) is int
                        and code not in (13, 14)
                    )
                ):
                    dispositions[member.request_uid] = False
                if not retry_code:
                    continue
                candidate = terminal_retry_candidate(
                    source,
                    request_uid=member.request_uid,
                    original_attempt_id=member.attempt_id,
                    original_member_key=member.member_key,
                    original_input_sha256=member.payload.sha256,
                    member_receipt_sha256=receipt_sha,
                    member_source_sha256=receipt.source_id,
                    attempt_number=attempt.attempt_number,
                    structured_status_code=code,
                    has_generation=False,
                    disputed=False,
                    previously_authorized=prior_retry is not None
                    and (
                        existing_retry is None
                        or prior_retry.authorization_id != existing_retry
                    ),
                )
                if candidate is not None:
                    if essay_scope:
                        dispositions[member.request_uid] = True
                    if selected:
                        selected_candidates.add(candidate.request_uid)
                    if visit is None:
                        candidates.append(candidate)
                    else:
                        visit(repository, candidate)
    if require_all_sources and settled_sources != manifest.batch_shard_count:
        raise LifecycleError(
            "validation", "Collect and verify the original Gemini Batch sources."
        )
    if essay_scope:
        verified_essay_subset(tuple(selected), dispositions)
    elif selected and selected != selected_candidates:
        raise LifecycleError(
            "validation",
            "At least one selected request has no verified terminal retry candidate",
        )
    return GeminiBatchRetryInspectionV1(
        run_id=run_id,
        bundle_id=bundle_id,
        backend=backend,
        candidates=tuple(candidates),
        dispatch_qualified=dispatch_qualified,
    )
