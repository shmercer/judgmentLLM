"""Read-only inspection of an original Anthropic Batch member."""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from judgmentllm.batch_models import AnthropicBatchMemberReceiptV1, BatchDiagnosticV1
from judgmentllm.execution import _anthropic_batch_failure as failure
from judgmentllm.execution.anthropic_batch import verify_ordinary_ready_source
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError, PersistenceError
from judgmentllm.persistence.native_batch import latest, read_reference
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch_response import AnthropicFailureCategory


@dataclass(frozen=True)
class MemberRetryEvidence:
    state: Literal["attributed_failure", "ineligible", "unresolved", "disputed"]
    reason: Literal[
        "unsupported_route",
        "unverified_original",
        "no_committed_observation",
        "no_attributed_category",
        "member_conflict",
        "source_conflict",
        "succeeded",
        "invalid_request",
        "no_verified_unchanged_request_rule",
    ]
    category: AnthropicFailureCategory | None = None
    eligible: Literal[False] = field(default=False, init=False)


def inspect_member_retry_evidence(
    store: Path, run_id: str, *, attempt_id: str, member_key: str
) -> MemberRetryEvidence:
    """Open a fresh preserved registry snapshot and inspect only local evidence."""
    try:
        repository = ReadOnlyRepository(store, preserve_files=True)
        with repository:
            manifest = _load_manifest(
                repository, run_id, unsealed=False, registered_manifest=True
            )
            if not isinstance(manifest, ExecutableRunManifestV14):
                return MemberRetryEvidence("unresolved", "unsupported_route")
            receipt = _original_receipt(
                repository, manifest, attempt_id=attempt_id, member_key=member_key
            )
            if receipt is None:
                return MemberRetryEvidence("unresolved", "no_committed_observation")
            return _classify(repository, receipt)
    except (LifecycleError, PersistenceError, OSError, ValueError, sqlite3.Error):
        return MemberRetryEvidence("unresolved", "unverified_original")


def _original_receipt(
    repository: ReadOnlyRepository,
    manifest: ExecutableRunManifestV14,
    *,
    attempt_id: str,
    member_key: str,
) -> AnthropicBatchMemberReceiptV1 | None:
    receipt = committed_member_receipt(
        repository, manifest.run_id, attempt_id=attempt_id, member_key=member_key
    )
    if receipt is not None:
        run = repository.get_run(manifest.run_id)
        assert run.manifest_sha256 is not None
        submission = repository.get_submission(
            manifest.run_id, receipt.identity.submission_id
        )
        verify_ordinary_ready_source(
            repository, manifest, run.manifest_sha256, submission, receipt.source_id
        )
    return receipt


def committed_member_receipt(
    repository: Repository,
    run_id: str,
    *,
    attempt_id: str,
    member_key: str,
    attempt_number: Literal[1, 2] = 1,
) -> AnthropicBatchMemberReceiptV1 | None:
    """Verify the immutable member receipt and its committed observation."""
    attempt = repository.get_attempt(run_id, attempt_id)
    if attempt.attempt_number != attempt_number or member_key != semantic_digest(
        "batch-member-key-v1", [run_id, attempt.request_uid, attempt_id]
    ):
        raise IntegrityError("Anthropic Batch member key or attempt number differs")
    member = repository.connection.execute(
        "SELECT shard_id FROM batch_prepared_members WHERE run_id=? AND attempt_id=? AND member_key=?",
        (run_id, attempt_id, member_key),
    ).fetchone()
    if member is None:
        raise IntegrityError("Anthropic Batch attempt lacks its prepared member")
    bridge = repository.connection.execute(
        "SELECT * FROM batch_member_receipts WHERE run_id=? AND attempt_id=?",
        (run_id, attempt_id),
    ).fetchone()
    if bridge is None:
        return None
    receipt = read_reference(
        repository,
        run_id,
        f"batch/members/{member_key}.json",
        AnthropicBatchMemberReceiptV1,
        registered=True,
    )
    if receipt is None:
        raise IntegrityError("Anthropic Batch member lacks its original receipt")
    raw = canonical_bytes(receipt)
    identity = receipt.identity
    if identity.observation_id is None:
        raise IntegrityError("Anthropic Batch member lacks its original observation")
    shard_id = member["shard_id"]
    submission = repository.get_submission(run_id, identity.submission_id)
    observation = repository.get_observation(run_id, identity.observation_id)
    manifest_sha256 = repository.get_run(run_id).manifest_sha256
    if (
        manifest_sha256 is None
        or (
            identity.run_id,
            identity.request_uid,
            identity.attempt_id,
            receipt.member_key,
        )
        != (run_id, attempt.request_uid, attempt_id, member_key)
        or (submission.batch_uid, submission.certainty) != (shard_id, "accepted")
        or (
            bridge["shard_id"],
            bridge["member_key"],
            bridge["submission_id"],
            bridge["observation_id"],
            bridge["observation_key"],
            bridge["receipt_sha256"],
            bridge["record_json"],
        )
        != (
            shard_id,
            member_key,
            identity.submission_id,
            identity.observation_id,
            receipt.observation_key,
            bytes_digest(raw),
            raw.decode(),
        )
        or (
            observation.attempt_id,
            observation.submission_id,
            observation.observation_key,
            observation.kind,
            observation.raw_sha256,
        )
        != (
            attempt_id,
            identity.submission_id,
            receipt.observation_key,
            receipt.kind,
            receipt.retained.sha256,
        )
    ):
        raise IntegrityError(
            "Anthropic Batch receipt differs from its committed observation"
        )
    return receipt


def _classify(
    repository: Repository, receipt: AnthropicBatchMemberReceiptV1
) -> MemberRetryEvidence:
    conflict = latest(
        repository,
        receipt.identity.run_id,
        "conflict",
        receipt.member_key,
        BatchDiagnosticV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        conflict is not None and conflict.code == "conflicting_member"
    ) or failure.member_disputed(repository, receipt):
        return MemberRetryEvidence("disputed", "member_conflict")
    if failure.source_disputed(repository, receipt):
        return MemberRetryEvidence("disputed", "source_conflict")
    if receipt.provider_result == "succeeded":
        return MemberRetryEvidence("ineligible", "succeeded")
    binding = failure.read_binding(repository, receipt)
    if binding is None:
        return MemberRetryEvidence("unresolved", "no_attributed_category")
    if binding.category == "invalid_request":
        return MemberRetryEvidence("ineligible", "invalid_request", binding.category)
    return MemberRetryEvidence(
        "attributed_failure", "no_verified_unchanged_request_rule", binding.category
    )
