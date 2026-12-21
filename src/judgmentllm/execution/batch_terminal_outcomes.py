"""Read screened terminal diagnostics from an explicitly pinned original Batch cut."""

from collections.abc import Iterator
from contextlib import ExitStack, closing
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    OpenAIBatchAdmissionV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution import _anthropic_batch_failure, _openai_batch_failure
from judgmentllm.execution._gemini_study_file import MEDIA as GEMINI_STUDY_MEDIA
from judgmentllm.execution.anthropic_batch import (
    AcceptedJob,
    _verify_ready_identity,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.execution.batch_exports import (
    AnthropicBatchMemberProvenanceV1,
    BatchAuditCutV1,
    BatchAuditFileV1,
    BatchAuditReportV2,
    BatchAuditReportV3,
    BatchAuditReportV5,
    BatchMemberProvenanceV1,
    StudyGeminiBatchControlProvenanceV1,
    _study_member_source,  # pyright: ignore[reportPrivateUsage]
    audit_records,
    export_batch_audit,
)
from judgmentllm.execution.managed_batch_exports import inspect_managed_batch_audit
from judgmentllm.gemini_batch_models import RPCCode
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import ID, SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.persistence.native_batch import latest, read_registered_metadata
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.providers.openai_batch_response import OpenAIBatchFailureCategory

MAX_OUTCOME_RECORDS = 1_000_000
MAX_OUTCOME_BYTES = 512 * 1024 * 1024
MAX_OUTCOME_RECORD_BYTES = 4096

_Provider = Literal["openai", "anthropic", "gemini"]
_Outcome = Literal["provider_error", "expired", "cancelled"]
_Reason = Literal["errored", "expired", "canceled"]
_Code = (
    OpenAIBatchFailureCategory | Literal["api_error", "invalid_request_error"] | RPCCode
)


class BatchTerminalOutcomeV1(EvidenceModel):
    request_uid: ID
    attempt_id: ID
    member_key: SHA256
    outcome: _Outcome
    provider_code: _Code | None
    provider_reason: _Reason | None
    provider_message: None = None
    judgmentllm_diagnostic: Literal["INTERNAL (13)", "UNAVAILABLE (14)"] | None = None


class BatchTerminalOutcomesV1(EvidenceModel):
    terminal_outcomes_version: Literal[1] = 1
    run_id: ID
    provider: _Provider
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    cut: BatchAuditCutV1
    row_schema: Literal["batch-terminal-outcome-v1"] = "batch-terminal-outcome-v1"
    row_count: int = Field(ge=0, le=MAX_OUTCOME_RECORDS)
    file: ArtifactIdentity
    artifacts: dict[Literal["terminal_outcomes"], str]


def _verify_original_receipt(
    repository: Repository,
    cut: BatchAuditCutV1,
    member: BatchMemberV1,
    receipt: BatchMemberReceiptV1,
) -> None:
    identity = receipt.identity
    raw = canonical_bytes(receipt)
    digest = bytes_digest(raw)
    row = repository.connection.execute(
        "SELECT 1 FROM batch_member_receipts b "
        "JOIN batch_prepared_members m USING(run_id,member_key,shard_id,attempt_id) "
        "JOIN attempts a USING(run_id,attempt_id) "
        "JOIN observations o USING(run_id,observation_id,attempt_id,submission_id,observation_key) "
        "JOIN submissions s ON s.run_id=b.run_id AND s.submission_id=b.submission_id "
        "AND s.batch_uid=m.shard_id AND s.certainty='accepted' "
        "WHERE b.run_id=? AND b.member_key=? AND b.receipt_sha256=? AND b.record_json=? "
        "AND m.record_json=? AND a.attempt_number=1 AND a.request_uid=? "
        "AND b.submission_id=? AND b.observation_id=? AND b.observation_key=? "
        "AND o.kind=? AND o.raw_sha256=? "
        "AND EXISTS (SELECT 1 FROM events e WHERE e.run_id=b.run_id "
        "AND e.entity_kind='observation' AND e.entity_id=b.observation_id "
        "AND e.kind='observation_recorded' AND e.event_seq<=?) "
        "AND EXISTS (SELECT 1 FROM events e WHERE e.run_id=b.run_id "
        "AND e.entity_kind='submission' AND e.entity_id=b.submission_id "
        "AND e.kind='transition' AND e.new_state='acknowledged' AND e.event_seq<=?)",
        (
            member.run_id,
            member.member_key,
            digest,
            raw.decode(),
            canonical_bytes(member).decode(),
            member.request_uid,
            identity.submission_id,
            identity.observation_id,
            receipt.observation_key,
            receipt.kind,
            receipt.retained.sha256,
            cut.event_high_water_mark,
            cut.event_high_water_mark,
        ),
    ).fetchone()
    if (
        (identity.run_id, identity.request_uid, identity.attempt_id, receipt.member_key)
        != (member.run_id, member.request_uid, member.attempt_id, member.member_key)
        or row is None
        or read_registered_metadata(repository, member.run_id, digest) != raw
        or member.member_key
        != semantic_digest(
            "batch-member-key-v1",
            [member.run_id, member.request_uid, member.attempt_id],
        )
    ):
        raise IntegrityError(
            "Batch terminal receipt differs from its original attempt at the cut"
        )


def _anthropic_diagnostic(
    repository: Repository,
    cut: BatchAuditCutV1,
    member: BatchMemberV1,
    receipt: AnthropicBatchMemberReceiptV1,
) -> tuple[_Outcome, _Code | None, _Reason] | None:
    reason = receipt.provider_result
    if reason == "succeeded" or _anthropic_batch_failure.source_disputed(
        repository, receipt
    ):
        return None
    run_id, submission = member.run_id, receipt.identity.submission_id
    create = latest(
        repository,
        run_id,
        "operation",
        submission,
        AnthropicBatchCreateReceiptV1,
        require_retained=True,
        bounded_reads=True,
        through_fact=cut.fact_high_water_mark,
    )
    ready = latest(
        repository,
        run_id,
        "cursor",
        "anthropic-ready:" + submission,
        AnthropicBatchReadyV1,
        require_retained=True,
        bounded_reads=True,
        through_fact=cut.fact_high_water_mark,
    )
    prepared = repository.connection.execute(
        "SELECT json_extract(record_json,'$.member_count') FROM batch_preparations "
        "WHERE run_id=? AND shard_id=?",
        (run_id, member.shard_id),
    ).fetchone()
    if (
        create is None
        or prepared is None
        or create.instance_id != submission
        or ready is None
        or ready.source_id != receipt.source_id
    ):
        raise IntegrityError(
            "Anthropic Batch terminal member lacks its original ready source"
        )
    _verify_ready_identity(
        ready,
        cut.source_manifest_sha256,
        member.shard_id,
        AcceptedJob(
            submission,
            create.remote_id,
            prepared[0],
            (create.created_at, create.expires_at),
        ),
        bytes_digest(canonical_bytes(create)),
    )
    if reason == "expired":
        return "expired", None, reason
    if reason == "canceled":
        return "cancelled", None, reason
    binding = _anthropic_batch_failure.read_binding(
        repository, receipt, through_event=cut.event_high_water_mark
    )
    code: _Code | None = None
    if binding is not None:
        code = (
            "api_error"
            if binding.category == "server_error"
            else "invalid_request_error"
        )
    return "provider_error", code, reason


def _verify_pinned_gemini_controls(
    repository: Repository,
    directory: Path,
    run_id: str,
    cut: BatchAuditCutV1,
    companion: BatchAuditFileV1,
) -> None:
    facts = repository.connection.execute(
        "SELECT fact_seq,kind,entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND fact_seq<=? AND (kind IN ('status','operation') OR "
        "(kind='cursor' AND entity_id>=? AND entity_id<?)) ORDER BY fact_seq",
        (
            run_id,
            cut.fact_high_water_mark,
            GEMINI_STUDY_MEDIA,
            GEMINI_STUDY_MEDIA[:-1] + ";",
        ),
    )
    with closing(
        audit_records(directory, companion, StudyGeminiBatchControlProvenanceV1)
    ) as records:
        controls = (
            row
            for row in records
            if row.kind in ("status", "operation")
            or (row.kind == "cursor" and row.entity_id.startswith(GEMINI_STUDY_MEDIA))
        )
        for control, fact in zip_longest(controls, facts):
            if (
                control is None
                or fact is None
                or (
                    control.fact_seq,
                    control.kind,
                    control.entity_id,
                    control.receipt_sha256,
                    canonical_bytes(control.record).decode(),
                )
                != tuple(fact)
            ):
                raise IntegrityError(
                    "Gemini Developer terminal controls differ from the pinned audit"
                )


def write_batch_terminal_outcomes(
    run_id: str,
    root: Path,
    *,
    bundle_id: str,
    audit_manifest_sha256: str,
    source_manifest_sha256: str,
    destination: Path,
    scratch_directory: Path,
) -> BatchTerminalOutcomesV1:
    managed = directory_uses_authority(root)
    reader = (
        status_repository(root)
        if managed
        else ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch_directory
        )
    )
    output = ArtifactStore(destination, create=False, bounded_reads=True)
    if output.root != destination:
        raise IntegrityError(
            "Batch terminal outcomes destination changed before export"
        )
    with ExitStack() as staging:
        with reader as repository:
            if not managed:
                repository.connection.execute("BEGIN")
            run = repository.get_run(run_id)
            if run.manifest_sha256 != source_manifest_sha256:
                raise IntegrityError("Batch preparation differs from its pin")
            provider: _Provider
            if (run.provider, run.endpoint) == ("openai", "responses"):
                provider = "openai"
            elif (run.provider, run.endpoint) == ("anthropic", "messages"):
                provider = "anthropic"
            elif (run.provider, run.endpoint) == ("gemini", "models.generate_content"):
                provider = "gemini"
            else:
                raise LifecycleError(
                    "unsupported_capability",
                    "Unsupported Batch terminal diagnostics route",
                )
            directory = repository.run_directory(run_id)
            if directory.resolve(
                strict=True
            ) != directory or not directory.is_relative_to(root):
                raise IntegrityError(
                    "Batch terminal outcomes require the original run directory"
                )
            store = ArtifactStore(directory, create=False, bounded_reads=True)
            if isinstance(repository, AuthorityRepository):
                manifest = _load_manifest(repository, run_id, unsealed=False)
                audit = inspect_managed_batch_audit(
                    repository, store, manifest, bundle_id
                )
                if (
                    bytes_digest(canonical_bytes(audit.manifest))
                    != audit_manifest_sha256
                ):
                    raise IntegrityError(
                        "Batch terminal outcomes differ from the pinned audit"
                    )
            elif isinstance(repository, ReadOnlyRepository):
                audit = export_batch_audit(
                    run_id,
                    root,
                    bundle_id=bundle_id,
                    scratch_directory=scratch_directory,
                    _expected_manifest_sha256=audit_manifest_sha256,
                    _inspection=repository,
                )
            else:
                raise IntegrityError("Batch terminal outcomes lack a checked reader")
            if not (
                (provider == "openai" and isinstance(audit, BatchAuditReportV2))
                or (provider == "anthropic" and isinstance(audit, BatchAuditReportV3))
                or (provider == "gemini" and isinstance(audit, BatchAuditReportV5))
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Unsupported Batch terminal diagnostics audit",
                )
            cut = audit.manifest.cut
            files = {file.name: file for file in audit.manifest.files}
            companion = files["members.jsonl"]
            if provider == "gemini":
                _verify_pinned_gemini_controls(
                    repository, directory, run_id, cut, files["controls.jsonl"]
                )

            @lru_cache(maxsize=1)
            def gemini_source(
                submission: str,
            ) -> tuple[str, dict[str, tuple[int, str, int | None]]]:
                return _study_member_source(
                    repository,
                    store,
                    run_id,
                    cut.fact_high_water_mark,
                    submission,
                    vertex=False,
                    verify_developer_terminal=True,
                )

            model = (
                AnthropicBatchMemberProvenanceV1
                if provider == "anthropic"
                else BatchMemberProvenanceV1
            )
            row_count = 0

            def chunks() -> Iterator[bytes]:
                nonlocal row_count
                count = total_bytes = 0
                with closing(audit_records(directory, companion, model)) as members:
                    for link in members:
                        count += 1
                        member, receipt = link.preparation, link.evidence
                        if (
                            receipt is None
                            or receipt.disposition == "withheld"
                            or receipt.kind
                            not in ("provider_error", "confirmed_cancellation")
                            or member.parent_receipt_sha256 is not None
                            or member.attempt_id
                            != stable_id("attempt", run_id, member.request_uid, 1)
                        ):
                            continue
                        _verify_original_receipt(repository, cut, member, receipt)
                        if repository.connection.execute(
                            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' "
                            "AND entity_id IN (?,?,?) LIMIT 1",
                            (
                                run_id,
                                member.member_key,
                                receipt.identity.submission_id,
                                receipt.source_id,
                            ),
                        ).fetchone():
                            continue
                        reason: _Reason | None = None
                        code: _Code | None = None
                        outcome: _Outcome = (
                            "cancelled"
                            if receipt.kind == "confirmed_cancellation"
                            else "provider_error"
                        )
                        if isinstance(receipt, AnthropicBatchMemberReceiptV1):
                            diagnostic = _anthropic_diagnostic(
                                repository, cut, member, receipt
                            )
                            if diagnostic is None:
                                continue
                            outcome, code, reason = diagnostic
                        elif (
                            receipt.usage.provider_outcome != "provider_failure"
                            and outcome != "cancelled"
                        ):
                            continue
                        elif provider == "openai":
                            admission = latest(
                                repository,
                                run_id,
                                "cursor",
                                "openai-admission:" + receipt.source_id,
                                OpenAIBatchAdmissionV1,
                                require_retained=True,
                                bounded_reads=True,
                            )
                            if (
                                admission is not None
                                and admission.code == "source_conflict"
                            ):
                                continue
                            code = (
                                _openai_batch_failure.verified_member_failure_category(
                                    repository,
                                    receipt,
                                    cut.source_manifest_sha256,
                                    through_event=cut.event_high_water_mark,
                                )
                            )
                            if code == "batch_expired":
                                outcome = "expired"
                        else:
                            source_id, positions = gemini_source(
                                receipt.identity.submission_id
                            )
                            position = positions.get(member.member_key)
                            if (
                                source_id != receipt.source_id
                                or position is None
                                or position[:2]
                                != (receipt.source_position, receipt.retained.sha256)
                            ):
                                raise IntegrityError(
                                    "Gemini Batch terminal member differs from its screened index"
                                )
                            code = position[2]
                        diagnostic_label: (
                            Literal["INTERNAL (13)", "UNAVAILABLE (14)"] | None
                        ) = None
                        if code == 13:
                            diagnostic_label = "INTERNAL (13)"
                        elif code == 14:
                            diagnostic_label = "UNAVAILABLE (14)"
                        row = BatchTerminalOutcomeV1(
                            request_uid=member.request_uid,
                            attempt_id=member.attempt_id,
                            member_key=member.member_key,
                            outcome=outcome,
                            provider_code=code,
                            provider_reason=reason,
                            judgmentllm_diagnostic=diagnostic_label,
                        )
                        chunk = canonical_bytes(row) + b"\n"
                        row_count += 1
                        total_bytes += len(chunk)
                        if (
                            row_count > MAX_OUTCOME_RECORDS
                            or total_bytes > MAX_OUTCOME_BYTES
                            or len(chunk) > MAX_OUTCOME_RECORD_BYTES
                        ):
                            raise LifecycleError(
                                "validation",
                                "Batch terminal outcomes export exceeds its limits",
                            )
                        yield chunk
                if count != companion.rows:
                    raise IntegrityError(
                        "Batch terminal outcomes member count differs from the cut"
                    )

            staged = staging.enter_context(
                output.staged_stream(chunks(), "application/x-ndjson")
            )
            identity = staged.identity
            assert identity.relative_path is not None
            report = BatchTerminalOutcomesV1(
                run_id=run_id,
                provider=provider,
                bundle_id=bundle_id,
                audit_manifest_sha256=audit_manifest_sha256,
                cut=cut,
                row_count=row_count,
                file=identity,
                artifacts={
                    "terminal_outcomes": str(output.root / identity.relative_path)
                },
            )
        staged.publish()
        return report
