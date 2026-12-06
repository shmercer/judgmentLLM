"""Owner approval and single-sender binding for a sealed Responses study job."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, Field

from judgmentllm._auth import _resolve_credentials
from judgmentllm.batch_models import BatchOperationIntentV1, OpenAIBatchShardV1
from judgmentllm.cache_policy import OPENAI_RESPONSES_BATCH_NATIVE_MODELS
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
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
from judgmentllm.preparation.manifest import ExecutableRunManifestV13

if TYPE_CHECKING:
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.persistence.repository import Repository

# pyright: reportPrivateUsage=false

APPROVAL = "openai-study-approval"
SENDER = "openai-study-sender"
REFERENCE = "batch/openai-study-approval.json"
SELECTOR = "OPENAI_API_KEY"


class StudyLimits(EvidenceModel):
    expires_at: AwareDatetime
    max_members: int = Field(gt=0, le=1000)
    max_input_bytes: int = Field(gt=0, le=16_777_216)
    max_output_tokens: int = Field(gt=0)


class StudyApproval(EvidenceModel):
    selector: Literal["OPENAI_API_KEY"] = SELECTOR
    limits: StudyLimits
    scope_sha256: SHA256
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)


class StudyAnchor(EvidenceModel):
    approval_sha256: SHA256


class StudySender(StudyAnchor):
    owner_token: ID


def has_study_approval(repository: Repository, run_id: str) -> bool:
    return (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id IN (?,?) LIMIT 1",
            (run_id, APPROVAL, SENDER),
        ).fetchone()
        is not None
        or read_reference(repository, run_id, REFERENCE, StudyApproval) is not None
    )


def requires_study_approval(
    manifest: ExecutableRunManifestV13, spec: RunSpecification
) -> bool:
    return (
        manifest.batch_context.endpoint == "responses"
        and manifest.batch_context.model in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
        and manifest.task_kind == "rubric"
        and isinstance(spec, RunSpecV3)
        and spec.prompt.structured_output == "native"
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
        raise LifecycleError("validation", "OpenAI study Batch approval has expired")
    return remaining


def admit_study(
    session: OpenAIBatchSession,
    seal: str,
    *,
    submitting: bool = False,
    approving: StudyLimits | None = None,
) -> None:
    repository, run_id = session.repository, session.run_id
    manifest = session.manifest
    assert (
        isinstance(manifest, ExecutableRunManifestV13) and session.prepared is not None
    )
    if (
        session.manifest_sha256 != seal
        or not requires_study_approval(manifest, session.prepared.spec)
        or manifest.cache_policy_version == 3
        or manifest.batch_shard_count != 1
    ):
        raise LifecycleError(
            "validation",
            "OpenAI study Batch requires its exact one-shard Responses seal",
        )
    identity = _store_identity(repository)

    # Read the durable approval and original sender before touching credentials.
    def anchor(entity: str) -> None:
        count = repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=?",
            (run_id, entity),
        ).fetchone()[0]
        if count > 1:
            raise IntegrityError("OpenAI study Batch has conflicting approval facts")

    anchor(APPROVAL)
    anchor(SENDER)
    prior = read_reference(repository, run_id, REFERENCE, StudyApproval)
    committed = latest(repository, run_id, "cursor", APPROVAL, StudyAnchor)
    sender = latest(repository, run_id, "cursor", SENDER, StudySender)
    operations = repository.connection.execute(
        "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? ORDER BY rowid LIMIT 3",
        (run_id,),
    ).fetchall()
    if approving is not None:
        if any((prior, committed, sender, operations)) or stopped(repository, run_id):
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
        if sender is None:
            if operations or not submitting or stopped(repository, run_id):
                raise LifecycleError(
                    "validation",
                    "OpenAI study Batch requires an active submit or its original sender",
                )
        elif sender.approval_sha256 != committed.approval_sha256:
            raise IntegrityError("OpenAI study Batch sender differs from its approval")
        elif not operations:
            raise LifecycleError(
                "validation", "OpenAI study Batch sender has no recoverable operation"
            )
        limits = prior.limits
    require_current(limits.expires_at)

    shards = tuple(rows(repository, "batch_preparations", run_id, OpenAIBatchShardV1))
    generation = manifest.generation.settings
    if (
        len(shards) != 1
        or shards[0].member_count > limits.max_members
        or shards[0].input.byte_length > limits.max_input_bytes
        or generation is None
        or generation.max_output_tokens is None
        or generation.max_output_tokens > limits.max_output_tokens
        or generation.model_dump().keys() != {"max_output_tokens"}
    ):
        raise LifecycleError(
            "validation",
            "OpenAI study Batch exceeds its approved request or output bounds",
        )
    shard = shards[0]
    if sender is None:
        session.shard_payload(shard)
    intents = [BatchOperationIntentV1.model_validate_json(row[0]) for row in operations]
    if intents and (
        sender is None
        or [intent.kind for intent in intents] != ["upload", "create"][: len(intents)]
        or any(
            (
                intent.run_id,
                intent.manifest_sha256,
                intent.shard_id,
                intent.owner_token,
                intent.service_id,
                intent.sequence,
            )
            != (
                run_id,
                seal,
                shard.shard_id,
                sender.owner_token,
                manifest.batch_context.service_id,
                1,
            )
            for intent in intents
        )
    ):
        raise IntegrityError(
            "OpenAI study Batch operations differ from the original sender"
        )
    for intent, operation in zip(intents, operations, strict=True):
        digest = bytes_digest(canonical_bytes(intent))
        if digest != operation[1]:
            raise IntegrityError(
                "OpenAI study Batch operation differs from its durable intent"
            )
        session.store.verify(repository.get_artifact(run_id, digest))
    scope = semantic_digest(
        "openai-study-batch-approval-v1",
        [
            identity,
            run_id,
            seal,
            manifest.batch_context,
            shard,
            limits,
            "submit",
            SELECTOR,
            "credential_scoped",
        ],
    )
    if prior is not None and prior.scope_sha256 != scope:
        raise LifecycleError(
            "validation", "OpenAI study Batch approval differs from its sealed scope"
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
    key = _resolve_credentials("openai")._api_key()
    require_current(limits.expires_at)
    session.budget.remaining()
    repository.require_owner(run_id, session.token)
    if _store_identity(repository) != identity:
        raise IntegrityError("OpenAI study Batch approval store changed")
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
            limits=limits, scope_sha256=scope, nonce=nonce, key_mac=verifier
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
        return
    assert committed is not None
    session.adapter.bind_study_key(key)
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
