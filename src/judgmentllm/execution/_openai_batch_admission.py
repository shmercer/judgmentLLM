"""Single-sender binding and private approval for OpenAI Responses Batch."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from judgmentllm._auth import _resolve_credentials
from judgmentllm.batch_models import BatchCredentialSenderV1 as ComparativeSender
from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchSubmitLimitsV1,
    OpenAIBatchShardV1,
    SecretServiceItemV1,
)
from judgmentllm.cache_policy import OPENAI_RESPONSES_BATCH_NATIVE_MODELS
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.openai_batch_transport import BATCH_FILES_EXPIRY_SECONDS
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    rows,
    stopped,
)
from judgmentllm.preparation import _restore_context
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.freezing import PreparationError, regular_file_stat
from judgmentllm.preparation.manifest import ExecutableRunManifestV13

if TYPE_CHECKING:
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.persistence.repository import Repository

# pyright: reportPrivateUsage=false

APPROVAL = "openai-study-approval"
SENDER = "openai-study-sender"
COMPARATIVE_SENDER = "openai-comparative-sender"
DIRECT_SENDER = "openai-direct-sender"
REFERENCE = "batch/openai-study-approval.json"
SELECTOR = "OPENAI_API_KEY"
KEYRING_SELECTOR = "provider=openai"


class StudyLimits(EvidenceModel):
    expires_at: AwareDatetime
    max_members: int = Field(gt=0, le=1000)
    max_input_bytes: int = Field(gt=0, le=16_777_216)
    max_output_tokens: int = Field(gt=0)
    comparative_consent: Literal["charges-and-30-day-files-v1"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    max_spend_microusd: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )


class ComparativeBudgetV1(EvidenceModel):
    """Independent review of the maximum billable cost of one exact job."""

    provider: Literal["openai"]
    endpoint: Literal["responses"]
    model: Literal["gpt-6-luna", "gpt-6.1-terra"]
    store_identity_sha256: SHA256
    manifest_sha256: SHA256
    shard_id: ID
    input_sha256: SHA256
    member_count: int = Field(gt=0)
    billable_input_token_bound: int = Field(gt=0)
    input_bound_evidence_sha256: SHA256
    max_output_tokens_per_member: int = Field(gt=0)
    pricing_basis: Literal["responses_batch_uncached_upper_bound"]
    input_microusd_per_million_tokens: int = Field(gt=0)
    output_microusd_per_million_tokens: int = Field(gt=0)
    price_evidence_sha256: SHA256
    approved_spend_microusd: int = Field(gt=0)
    files_retention_anchor: Literal["created_at"]
    files_retention_seconds: int = Field(gt=0)
    retention_evidence_sha256: SHA256
    expires_at: AwareDatetime


class StudyApproval(EvidenceModel):
    selector: Literal["OPENAI_API_KEY", "provider=openai"] = SELECTOR
    limits: StudyLimits
    scope_sha256: SHA256
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)
    comparative_budget_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    item: SecretServiceItemV1 | None = Field(
        default=None, exclude_if=lambda value: value is None, repr=False
    )

    @model_validator(mode="after")
    def selected_item(self) -> StudyApproval:
        if (self.selector == KEYRING_SELECTOR) != (self.item is not None):
            raise ValueError(
                "OpenAI study Batch approval has an incompatible credential source"
            )
        if (self.comparative_budget_sha256 is None) != (
            self.limits.max_spend_microusd is None
        ):
            raise ValueError(
                "OpenAI study Batch approval has incomplete budget binding"
            )
        return self


class StudyAnchor(EvidenceModel):
    approval_sha256: SHA256


class StudySender(StudyAnchor):
    owner_token: ID


class DirectSender(ComparativeSender):
    store_sha256: SHA256


def has_study_approval(repository: Repository, run_id: str) -> bool:
    return (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id IN (?,?) LIMIT 1",
            (run_id, APPROVAL, SENDER),
        ).fetchone()
        is not None
        or read_reference(repository, run_id, REFERENCE, StudyApproval) is not None
    )


def _has_direct_sender(repository: Repository, run_id: str) -> bool:
    return (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? LIMIT 1",
            (run_id, DIRECT_SENDER),
        ).fetchone()
        is not None
    )


def require_legacy_openai_scope(repository: Repository, run_id: str) -> None:
    """Check original dispatch authority under executor ownership."""
    if has_study_approval(repository, run_id):
        raise LifecycleError(
            "validation", "OpenAI study Batch requires its original seal"
        )
    if _has_direct_sender(repository, run_id):
        raise LifecycleError(
            "validation",
            "OpenAI direct rubric Batch requires its verified original settings",
        )


def requires_study_approval(
    manifest: ExecutableRunManifestV13, spec: RunSpecification
) -> bool:
    return (
        manifest.batch_context.endpoint == "responses"
        and manifest.batch_context.model in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
        and (manifest.task_kind == "rubric" or manifest.native_comparative)
        and isinstance(spec, RunSpecV3)
        and spec.prompt.structured_output == "native"
    )


def ordinary_direct_scope(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    spec: RunSpecification | None,
    *,
    polling: bool,
) -> bool:
    if (
        manifest.task_kind != "rubric"
        or manifest.batch_context.endpoint != "responses"
        or manifest.batch_context.model not in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
        or manifest.execution.cache_policy != "off"
    ):
        return False
    # Minimal Python-origin runs have no stored RunSpec. For store-only
    # refresh, the owned legacy gate checks the sender before dispatch.
    if (
        polling
        and spec is None
        and manifest.capture == "minimal"
        and manifest.configuration_origin == "python"
    ):
        return False
    # The V13 manifest predates a run-level native rubric marker. Classify
    # using the verified RunSpec rather than admitting by model alone.
    try:
        frozen, _ = _restore_context(
            repository, manifest, spec if manifest.capture == "minimal" else None
        )
    except OSError:
        # Use the same durable-storage diagnostic as reopening a prepared run.
        raise PreparationError(
            "prepared source or manifest validation failed"
        ) from None
    return requires_study_approval(manifest, frozen)


def _direct_store_identity(repository: Repository) -> str:
    root = repository.root
    directory = root.stat(follow_symlinks=False)
    registry = regular_file_stat(root / "registry.sqlite3")
    if not stat.S_ISDIR(directory.st_mode) or not directory.st_ino:
        raise IntegrityError("OpenAI direct Batch store identity is unavailable")
    return semantic_digest(
        "openai-direct-batch-store-v1",
        [
            str(root),
            directory.st_dev,
            directory.st_ino,
            registry.st_dev,
            registry.st_ino,
        ],
    )


def _store_identity(repository: Repository) -> str:
    root = repository.root
    directory, registry = root.lstat(), (root / "registry.sqlite3").lstat()
    if (
        sys.platform != "linux"
        or not stat.S_ISDIR(directory.st_mode)
        or not stat.S_ISREG(registry.st_mode)
        or directory.st_uid != os.geteuid()
        or registry.st_uid != os.geteuid()
        or directory.st_mode & 0o077
        or registry.st_mode & 0o022
        or registry.st_nlink != 1
    ):
        raise LifecycleError(
            "validation", "OpenAI study Batch requires a private Linux store"
        )
    return semantic_digest(
        "openai-study-batch-store-v1",
        [
            str(root),
            directory.st_dev,
            directory.st_ino,
            registry.st_dev,
            registry.st_ino,
        ],
    )


def require_current(expires_at: datetime) -> None:
    study_seconds_remaining(expires_at)


def study_seconds_remaining(expires_at: datetime) -> float:
    remaining = (expires_at - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise LifecycleError(
            "validation",
            "OpenAI study Batch approval has expired",
            reason="batch_approval_expired",
        )
    return remaining


def _reviewed_comparative_budget(seal: str) -> tuple[bytes, str]:
    """Return the exact packet and its independently held digest from the issuer."""
    raise LifecycleError(
        "unsupported_capability",
        "OpenAI comparative Batch requires a trusted budget issuer for its exact job",
    )


def _require_comparative_budget(
    seal: str,
    identity: str,
    shard: OpenAIBatchShardV1,
    output_tokens: int,
    limits: StudyLimits,
    *,
    approved_digest: str | None,
) -> str:
    owner_limit = limits.max_spend_microusd
    if owner_limit is None:
        raise LifecycleError(
            "validation",
            "OpenAI comparative Batch requires an explicit owner spend limit",
        )
    raw, reviewed_digest = _reviewed_comparative_budget(seal)
    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > 16_384
        or bytes_digest(raw) != reviewed_digest
        or (approved_digest is not None and approved_digest != reviewed_digest)
    ):
        raise LifecycleError(
            "validation",
            "OpenAI comparative Batch budget differs from its reviewed commitment",
        )
    try:
        packet = ComparativeBudgetV1.model_validate_json(raw)
    except ValidationError:
        raise LifecycleError(
            "validation", "OpenAI comparative Batch budget is invalid or unsupported"
        ) from None
    if canonical_bytes(packet) != raw or (
        packet.model,
        packet.endpoint,
        packet.store_identity_sha256,
        packet.manifest_sha256,
        packet.shard_id,
        packet.input_sha256,
        packet.member_count,
        packet.max_output_tokens_per_member,
        packet.files_retention_seconds,
        packet.expires_at,
    ) != (
        shard.context.model,
        shard.context.endpoint,
        identity,
        seal,
        shard.shard_id,
        shard.input.sha256,
        shard.member_count,
        output_tokens,
        BATCH_FILES_EXPIRY_SECONDS,
        limits.expires_at,
    ):
        raise LifecycleError(
            "validation",
            "OpenAI comparative Batch budget differs from its exact sealed job",
        )
    # Compare in millionths of a microdollar without rounding down. Input covers
    # the whole shard and output reserves the full cap for every member.
    spend = (
        packet.billable_input_token_bound * packet.input_microusd_per_million_tokens
        + shard.member_count * output_tokens * packet.output_microusd_per_million_tokens
    )
    if spend > owner_limit * 1_000_000 or owner_limit > packet.approved_spend_microusd:
        raise LifecycleError(
            "validation",
            "OpenAI comparative Batch exceeds its approved monetary ceiling",
        )
    return reviewed_digest


def _original_create_receipt(
    session: OpenAIBatchSession,
    shard: OpenAIBatchShardV1,
    intents: list[BatchOperationIntentV1],
    *,
    allow_missing: bool = False,
    direct: bool = False,
) -> BatchOperationReceiptV1 | None:
    repository, run_id = session.repository, session.run_id

    def retained(
        intent: BatchOperationIntentV1, *, projected_required: bool
    ) -> BatchOperationReceiptV1 | None:
        receipt = read_reference(
            repository,
            run_id,
            session.receipt_reference(intent.instance_id),
            BatchOperationReceiptV1,
        )
        if receipt is None:
            if direct and projected_required:
                raise IntegrityError("OpenAI direct Batch lacks its original receipt")
            if allow_missing:
                return None
            raise LifecycleError(
                "validation", "OpenAI keyring Batch acceptance is unresolved"
            )
        session.adapter.decode_receipt(canonical_bytes(receipt), intent)
        projected = latest(
            repository,
            run_id,
            "operation",
            intent.instance_id,
            BatchOperationReceiptV1,
            require_retained=True,
        )
        if (projected_required or projected is not None) and projected != receipt:
            raise IntegrityError(
                "OpenAI keyring Batch receipt differs from its projection"
            )
        return receipt

    if len(intents) != 2:
        if allow_missing:
            return None
        raise LifecycleError(
            "validation", "OpenAI keyring Batch requires its original create receipt"
        )
    upload, create = intents
    submission = repository.get_submission(run_id, create.instance_id)
    if direct and (
        session.create_intent(submission) != create
        or repository.connection.execute(
            "SELECT count(*) FROM submissions WHERE run_id=?", (run_id,)
        ).fetchone()[0]
        != 1
    ):
        raise IntegrityError("OpenAI direct Batch differs from its original submission")
    uploaded = retained(upload, projected_required=True)
    created = retained(create, projected_required=submission.certainty == "accepted")
    if uploaded is None or created is None:
        return None
    if (
        upload.payload_sha256 != shard.input.sha256
        or create.remote_id != uploaded.remote_id
        or create.payload_sha256
        != bytes_digest(
            session.adapter.create_payload(session.manifest_sha256, shard, uploaded)
        )
        or (submission.batch_uid, submission.correlation_id, submission.payload_sha256)
        != (shard.shard_id, create.instance_id, create.payload_sha256)
        or (
            submission.remote_id is not None
            and submission.remote_id != created.remote_id
        )
        or (submission.certainty == "accepted" and submission.remote_id is None)
    ):
        raise IntegrityError(
            "OpenAI keyring Batch job differs from its original receipts"
        )
    session.assert_create_projection_consistent(create, created)
    projection = repository.connection.execute(
        "SELECT remote_id FROM batches WHERE run_id=? AND batch_uid=?",
        (run_id, shard.shard_id),
    ).fetchone()
    if projection is None or (
        submission.certainty == "accepted" and projection[0] is None
    ):
        raise IntegrityError("OpenAI keyring Batch job lacks its batch projection")
    return created


def _require_single_fact(session: OpenAIBatchSession, entity: str) -> None:
    count = session.repository.connection.execute(
        "SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=?",
        (session.run_id, entity),
    ).fetchone()[0]
    if count > 1:
        raise IntegrityError("OpenAI Batch has conflicting sender or approval facts")


def _operation_rows(session: OpenAIBatchSession) -> list[tuple[str, str]]:
    return session.repository.connection.execute(
        "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? ORDER BY rowid LIMIT 3",
        (session.run_id,),
    ).fetchall()


def _sender_intents(
    session: OpenAIBatchSession,
    shard: OpenAIBatchShardV1,
    owner_token: str | None,
    operations: list[tuple[str, str]],
) -> list[BatchOperationIntentV1]:
    intents = [BatchOperationIntentV1.model_validate_json(row[0]) for row in operations]
    if [intent.kind for intent in intents] != ["upload", "create"][: len(intents)]:
        raise IntegrityError("OpenAI Batch operations differ from the original sender")
    for intent, operation in zip(intents, operations, strict=True):
        digest = bytes_digest(canonical_bytes(intent))
        if (
            intent.run_id,
            intent.manifest_sha256,
            intent.shard_id,
            intent.owner_token,
            intent.service_id,
            intent.sequence,
            digest,
        ) != (
            session.run_id,
            session.manifest_sha256,
            shard.shard_id,
            owner_token,
            shard.context.service_id,
            1,
            operation[1],
        ):
            raise IntegrityError(
                "OpenAI Batch operation differs from its durable intent"
            )
        session.store.verify(session.repository.get_artifact(session.run_id, digest))
    return intents


async def control_ordinary_responses(
    session: OpenAIBatchSession,
    *,
    submitting: bool,
    spec: RunSpecification | None,
    use_frozen_snapshot: bool,
    limits: BatchSubmitLimitsV1 | None,
    direct: bool,
) -> BatchOperationReceiptV1 | None:
    """Admit an initial explicit send, or verify the original job for recovery."""
    repository, run_id = session.repository, session.run_id
    manifest = session.manifest
    label = "OpenAI direct rubric Batch" if direct else "OpenAI comparative Batch"
    if manifest.batch_shard_count != 1 or (
        not direct and not manifest.native_comparative
    ):
        raise LifecycleError("validation", f"{label} requires one prepared shard")
    if has_study_approval(repository, run_id):
        if direct or not submitting:
            raise LifecycleError(
                "validation", "OpenAI study Batch requires its original seal"
            )
        if spec is not None or use_frozen_snapshot:
            session.open_sources(spec, use_frozen_snapshot)
        return admit_study(
            session, session.manifest_sha256, keyring=True, recover_only=True
        )

    if direct and use_frozen_snapshot:
        raise LifecycleError("validation", f"{label} requires its original settings")
    if spec is not None or use_frozen_snapshot:
        session.open_sources(spec, use_frozen_snapshot)
    generation = manifest.generation.settings
    identity = None
    if direct:
        if (
            generation is None
            or generation.max_output_tokens is None
            or generation.temperature is not None
            or generation.top_p is not None
        ):
            raise LifecycleError(
                "validation",
                f"{label} requires an explicit output cap and omitted sampling",
            )
        options = session.budget.options
        if (
            options.deadline_seconds > 30
            or options.max_polls > 30
            or options.max_io_steps > 1024
            or options.max_result_rows > 128
        ):
            raise LifecycleError("validation", f"{label} control exceeds its bounds")
        verified = iter_verified_batch_shards(repository, manifest)
        first = next(verified, None)
        if first is None or next(verified, None) is not None:
            raise IntegrityError(f"{label} shard differs from its seal")
        shard = first[0]
        assert isinstance(shard, OpenAIBatchShardV1)
        identity = _direct_store_identity(repository)
    else:
        shards = tuple(
            rows(repository, "batch_preparations", run_id, OpenAIBatchShardV1)
        )
        if len(shards) != 1 or shards[0].context != manifest.batch_context:
            raise IntegrityError(f"{label} shard differs from its seal")
        shard = shards[0]
    if (
        session.budget.waiting
        and session.budget.scheduled is None
        and session.accepted_submission(shard.shard_id) is None
    ):
        return None
    sender_entity = DIRECT_SENDER if direct else COMPARATIVE_SENDER
    _require_single_fact(session, sender_entity)
    sender = latest(
        repository,
        run_id,
        "cursor",
        sender_entity,
        DirectSender if direct else ComparativeSender,
        require_retained=True,
    )
    if isinstance(sender, DirectSender) and sender.store_sha256 != identity:
        raise IntegrityError(f"{label} requires its original store")
    operations = _operation_rows(session)

    def key_mac(key: str, nonce: str) -> str:
        return hmac.digest(
            key.encode("utf-8"),
            canonical_bytes(
                [
                    sender_entity,
                    run_id,
                    session.manifest_sha256,
                    shard.shard_id,
                    nonce,
                    *([identity] if identity is not None else []),
                ]
            ),
            "sha256",
        ).hex()

    if sender is None and not operations:
        if not submitting or stopped(repository, run_id):
            return None
        if (
            repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? "
                "UNION ALL SELECT 1 FROM batches WHERE run_id=? AND remote_id IS NOT NULL LIMIT 1",
                (run_id, run_id),
            ).fetchone()
            is not None
        ):
            raise IntegrityError(f"{label} job lacks its original sender")
        if limits is not None:
            cap = generation.max_output_tokens if generation is not None else None
            if (
                (
                    limits.max_members is not None
                    and shard.member_count > limits.max_members
                )
                or (
                    limits.max_input_bytes is not None
                    and shard.input.byte_length > limits.max_input_bytes
                )
                or (
                    limits.max_output_tokens is not None
                    and (cap is None or cap > limits.max_output_tokens)
                )
            ):
                raise LifecycleError(
                    "validation",
                    f"{label} exceeds its submission limits",
                )
        if session.prepared is None:
            session.open_sources(spec, use_frozen_snapshot)
        if direct and (
            session.prepared is None
            or not requires_study_approval(manifest, session.prepared.spec)
        ):
            raise IntegrityError(f"{label} differs from its original RunSpec")
        payload = session.shard_payload(shard)
        budget = session.budget
        budget.remaining()
        # Each mutation needs one outer call, one streamed acknowledgment
        # read and EOF. The bounded create JSON needs one payload step, and
        # the final receipt guard requires a step still available.
        minimum_steps = budget.payload_steps(len(payload)) + 8
        if budget.options.max_io_steps - budget.steps < minimum_steps:
            raise LifecycleError(
                "validation",
                f"{label} submit needs at least {minimum_steps} I/O steps",
            )
        key = _resolve_credentials("openai")._api_key()
        nonce = secrets.token_hex(32)
        verifier = key_mac(key, nonce)
        sender = (
            DirectSender(
                owner_token=session.token,
                nonce=nonce,
                key_mac=verifier,
                store_sha256=identity,
            )
            if identity is not None
            else ComparativeSender(
                owner_token=session.token, nonce=nonce, key_mac=verifier
            )
        )
        session.adapter.bind_key(key)
        session.write_fact("cursor", sender_entity, sender)
        session.ordinary_can_send = True
        await session.submit_shard(shard, payload)
        operations = _operation_rows(session)

    if direct and sender is None:
        raise IntegrityError(f"{label} lacks its original sender")
    intents = _sender_intents(
        session, shard, sender.owner_token if sender else None, operations
    )
    receipt = _original_create_receipt(
        session, shard, intents, allow_missing=True, direct=direct
    )
    if receipt is not None and direct:
        session.recover_verified_create(intents[-1], receipt)
    if receipt is not None and not submitting:
        assert sender is not None
        session.budget.remaining()
        key = _resolve_credentials("openai")._api_key()
        if not hmac.compare_digest(sender.key_mac, key_mac(key, sender.nonce)):
            raise LifecycleError(
                "validation",
                f"{label} requires its original credential",
            )
        session.adapter.bind_key(key)
    return receipt


def admit_study(
    session: OpenAIBatchSession,
    seal: str,
    *,
    submitting: bool = False,
    approving: StudyLimits | None = None,
    keyring: bool = False,
    recover_only: bool = False,
) -> BatchOperationReceiptV1 | None:
    repository, run_id = session.repository, session.run_id
    manifest = session.manifest
    if (
        session.manifest_sha256 != seal
        or (
            not manifest.native_comparative
            if recover_only
            else session.prepared is None
            or not requires_study_approval(manifest, session.prepared.spec)
        )
        or (manifest.native_comparative and not keyring)
        or manifest.cache_policy_version == 3
        or manifest.batch_shard_count != 1
    ):
        raise LifecycleError(
            "validation",
            "OpenAI study Batch requires its exact one-shard Responses seal",
        )
    identity = _store_identity(repository)
    selector = KEYRING_SELECTOR if keyring else SELECTOR

    # Read the durable approval and original sender before touching credentials.
    _require_single_fact(session, APPROVAL)
    _require_single_fact(session, SENDER)
    prior = read_reference(repository, run_id, REFERENCE, StudyApproval)
    committed = latest(repository, run_id, "cursor", APPROVAL, StudyAnchor)
    sender = latest(repository, run_id, "cursor", SENDER, StudySender)
    operations = _operation_rows(session)
    if approving is not None:
        if any(
            (
                prior,
                committed,
                sender,
                operations,
                _has_direct_sender(repository, run_id),
            )
        ) or stopped(repository, run_id):
            raise LifecycleError(
                "validation",
                "OpenAI study Batch approval requires an unused active run",
            )
        limits = approving
    else:
        if (
            prior is None
            or committed is None
            or committed.approval_sha256 != bytes_digest(canonical_bytes(prior))
        ):
            raise LifecycleError(
                "validation",
                "OpenAI study Batch requires its original committed approval",
            )
        if prior.selector != selector:
            raise LifecycleError(
                "validation",
                "OpenAI study Batch requires its original credential source",
            )
        if sender is None:
            if operations or (
                not recover_only and (not submitting or stopped(repository, run_id))
            ):
                raise LifecycleError(
                    "validation",
                    "OpenAI study Batch requires an active submit or its original sender",
                )
        elif sender.approval_sha256 != committed.approval_sha256:
            raise IntegrityError("OpenAI study Batch sender differs from its approval")
        elif keyring and submitting:
            raise LifecycleError(
                "validation", "OpenAI keyring Batch submit has already been consumed"
            )
        elif not operations and not recover_only:
            raise LifecycleError(
                "validation", "OpenAI study Batch sender has no recoverable operation"
            )
        limits = prior.limits
    if not recover_only:
        require_current(limits.expires_at)
    if manifest.native_comparative:
        if (approving is not None or submitting) and limits.comparative_consent is None:
            raise LifecycleError(
                "validation",
                "OpenAI comparative Batch requires owner consent to charges and provider retention",
            )
    elif (
        limits.comparative_consent is not None or limits.max_spend_microusd is not None
    ):
        raise LifecycleError(
            "validation", "OpenAI comparative Batch consent requires a comparative seal"
        )

    shards = tuple(rows(repository, "batch_preparations", run_id, OpenAIBatchShardV1))
    generation = manifest.generation.settings
    if (
        len(shards) != 1
        or shards[0].member_count > limits.max_members
        or shards[0].input.byte_length > limits.max_input_bytes
        or generation is None
        or generation.max_output_tokens is None
        or generation.max_output_tokens > limits.max_output_tokens
    ):
        raise LifecycleError(
            "validation",
            "OpenAI study Batch exceeds its approved request or output bounds",
        )
    allowed_controls = {"max_output_tokens"}
    # Earlier comparative approvals can read their original cap-only jobs.
    if not manifest.native_comparative or limits.comparative_consent is not None:
        allowed_controls.add("reasoning")
    if generation.model_dump().keys() - allowed_controls:
        raise LifecycleError(
            "validation", "OpenAI study Batch has unapproved generation controls"
        )
    shard = shards[0]
    if sender is None and not recover_only:
        session.shard_payload(shard)
    intents = _sender_intents(
        session, shard, sender.owner_token if sender else None, operations
    )

    budget_sha = prior.comparative_budget_sha256 if prior is not None else None

    def scope_for(item: SecretServiceItemV1 | None) -> str:
        return semantic_digest(
            "openai-study-batch-approval-v1",
            [
                identity,
                run_id,
                seal,
                manifest.batch_context,
                shard,
                limits,
                "submit",
                selector,
                "credential_scoped",
                *([item] if item is not None else []),
                *([budget_sha] if budget_sha is not None else []),
            ],
        )

    item = prior.item if prior is not None else None
    if prior is not None and prior.scope_sha256 != scope_for(item):
        raise LifecycleError(
            "validation", "OpenAI study Batch approval differs from its sealed scope"
        )
    if recover_only:
        return _original_create_receipt(session, shard, intents, allow_missing=True)
    if manifest.native_comparative and (approving is not None or submitting):
        if submitting and budget_sha is None:
            raise LifecycleError(
                "validation",
                "OpenAI comparative Batch requires its original approved budget",
            )
        budget_sha = _require_comparative_budget(
            seal,
            identity,
            shard,
            generation.max_output_tokens,
            limits,
            approved_digest=budget_sha,
        )
    options = session.budget.options
    if (
        options.deadline_seconds > 30
        or options.max_polls > 30
        or options.max_io_steps > 1024
        or options.max_result_rows > 128
    ):
        raise LifecycleError(
            "validation", "OpenAI study Batch control exceeds its collection bounds"
        )
    session.budget.remaining()
    repository.require_owner(run_id, session.token)
    if keyring:
        if SELECTOR in os.environ:
            raise LifecycleError(
                "validation", "OpenAI keyring Batch requires no ambient OpenAI API key"
            )
        if sender is not None:
            _original_create_receipt(session, shard, intents)
        from judgmentllm._gemini_batch_keyring import (
            GeminiBatchKeyringError,
            openai_batch_key,
        )

        try:
            item, key = openai_batch_key(
                item,
                timeout_seconds=min(
                    session.budget.remaining(),
                    study_seconds_remaining(limits.expires_at),
                ),
            )
        except GeminiBatchKeyringError as error:
            require_current(limits.expires_at)
            raise LifecycleError("validation", str(error)) from None
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise LifecycleError(
                "validation", "OpenAI keyring Batch credential is malformed"
            )
    else:
        key = _resolve_credentials("openai")._api_key()
    require_current(limits.expires_at)
    session.budget.remaining()
    repository.require_owner(run_id, session.token)
    if _store_identity(repository) != identity:
        raise IntegrityError("OpenAI study Batch approval store changed")
    scope = scope_for(item)
    nonce = prior.nonce if prior else secrets.token_hex(32)
    verifier = hmac.digest(
        key.encode("utf-8"), canonical_bytes([scope, nonce]), "sha256"
    ).hex()
    if prior is not None and not hmac.compare_digest(prior.key_mac, verifier):
        raise LifecycleError(
            "validation", "OpenAI study Batch credential differs from its approval"
        )
    if approving is not None:
        grant = StudyApproval(
            selector=selector,
            limits=limits,
            scope_sha256=scope,
            nonce=nonce,
            key_mac=verifier,
            comparative_budget_sha256=budget_sha,
            item=item,
        )
        artifact = put(repository, run_id, grant, reference=REFERENCE)
        fact(
            repository,
            run_id,
            session.token,
            "cursor",
            APPROVAL,
            StudyAnchor(approval_sha256=artifact.sha256),
        )
        return None
    assert committed is not None
    session.adapter.bind_key(key)
    if sender is None:
        fact(
            repository,
            run_id,
            session.token,
            "cursor",
            SENDER,
            StudySender(
                approval_sha256=committed.approval_sha256, owner_token=session.token
            ),
        )
        session.study_can_send = True
    session.study_expires_at = limits.expires_at
    return None
