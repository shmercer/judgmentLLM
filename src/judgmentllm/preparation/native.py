"""Bounded native preparation layered on existing requests, attempts and artifacts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from hashlib import sha256
from io import BytesIO
from typing import TYPE_CHECKING, Literal

from judgmentllm import gemini_types, vertex_types
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    AttemptRecord,
    IntegrityError,
    RequestRecord,
    TaskRecord,
)
from judgmentllm.persistence.transport_receipts import (
    iter_transport_commitments,
    publish_transport_commitment,
)
from judgmentllm.planning import plan_record, stable_id
from judgmentllm.preparation.freezing import PreparationError

if TYPE_CHECKING:
    from judgmentllm.anthropic_transport import (
        AnthropicProductionContext,
        PreparedRequestV5,
    )
    from judgmentllm.config import RunSpecV3
    from judgmentllm.persistence.repository import Repository
    from judgmentllm.preparation.capture import SourceBuilder
    from judgmentllm.preparation.manifest import (
        ExecutableRunManifestV3,
        ExecutableRunManifestV4,
        ExecutableRunManifestV5,
    )
    from judgmentllm.preparation.session import PreparedRun
    from judgmentllm.production_transport import PreparedRequestV4, ProductionContext
    from judgmentllm.transport import PreparedRequestV3, TransportContext


class InitialTransportDigest:
    """Ordered streaming digest; no request contents or growing collection."""

    def __init__(self) -> None:
        self.count = 0
        self._digest = sha256(b"judgmentllm.initial-transports.v1\n")

    def add(
        self,
        ordinal: int,
        request: RequestRecord,
        attempt: AttemptRecord,
        receipt_sha256: str,
    ) -> None:
        if ordinal != self.count or request.scheduling_ordinal != ordinal:
            raise IntegrityError("initial transport order is inconsistent")
        self._digest.update(
            canonical_bytes(
                [
                    ordinal,
                    request.request_uid,
                    request.dependency_sha256,
                    attempt.attempt_id,
                    attempt.membership_sha256,
                    attempt.prompt_sha256,
                    attempt.payload_sha256,
                    receipt_sha256,
                ]
            )
            + b"\n"
        )
        self.count += 1

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def retain_transport_content(
    repository: Repository,
    store: ArtifactStore | None,
    wire: PreparedRequestV3
    | PreparedRequestV4
    | PreparedRequestV5
    | vertex_types.PreparedRequestV7
    | gemini_types.PreparedRequestV6,
    capture: Literal["full", "minimal"],
    *,
    retry_owner: str | None = None,
) -> tuple[ArtifactIdentity, ...]:
    """Retain exact provider bytes, or their approved minimal commitments."""
    identities: list[ArtifactIdentity] = []
    run_id = wire.transport_commitment.identity.run_id
    for name, content in wire.content_artifacts().items():
        media = "text/plain" if name == "prompt" else "application/json"
        if capture == "minimal":
            identity = ArtifactStore.hash_only(
                bytes_digest(content), len(content), media
            )
        elif retry_owner is not None:
            if not isinstance(repository, AuthorityRepository):
                raise IntegrityError("Live retry content requires managed authority.")
            identity = repository.stage_batch_retry_content(
                run_id, (content,), media, len(content), owner_token=retry_owner
            )
            if identity.sha256 != bytes_digest(content):
                raise IntegrityError("Retry content changed during staging.")
        elif repository.managed_authority:
            digest = bytes_digest(content)
            identity = repository.retain_prepared_content(
                run_id,
                ArtifactIdentity(
                    sha256=digest,
                    byte_length=len(content),
                    media_type=media,
                    relative_path=f"objects/{digest[:2]}/{digest}",
                ),
                BytesIO(content),
            )
        else:
            if store is None:
                raise IntegrityError(
                    "Historical transport requires its original artifact store."
                )
            identity = store.put(content, media)
        identities.append(identity)
    return tuple(identities)


def publish_prepared_transport(
    repository: Repository,
    store: ArtifactStore | None,
    wire: PreparedRequestV3
    | PreparedRequestV4
    | PreparedRequestV5
    | vertex_types.PreparedRequestV7
    | gemini_types.PreparedRequestV6,
    capture: Literal["full", "minimal"],
) -> tuple[ArtifactIdentity, ...]:
    """Publish a prepared transport and return identities for registration."""
    run_id = wire.transport_commitment.identity.run_id
    identities = list(retain_transport_content(repository, store, wire, capture))
    if repository.managed_authority:
        with repository.transaction():
            identities.append(
                publish_transport_commitment(
                    repository.receipt_store(run_id), wire.transport_commitment
                )
            )
    else:
        if store is None:
            raise IntegrityError(
                "Historical transport requires its original artifact store."
            )
        identities.append(
            publish_transport_commitment(store, wire.transport_commitment)
        )
    return tuple(identities)


def _input_ids(
    repository: Repository,
    run_id: str,
    source_id: str,
    kind: Literal["response", "pair"],
) -> Iterator[str]:
    after = -1
    while True:
        rows = repository.connection.execute(
            "SELECT record_id,ordinal FROM input_records WHERE run_id=? "
            "AND source_id=? AND record_kind=? AND ordinal>? ORDER BY ordinal LIMIT 128",
            (run_id, source_id, kind, after),
        ).fetchall()
        if not rows:
            return
        for row in rows:
            yield str(row["record_id"])
        after = int(rows[-1]["ordinal"])


def preseal_transports(
    builder: SourceBuilder,
    spec: RunSpecV3,
    template: str | None,
    manifest: ExecutableRunManifestV3
    | ExecutableRunManifestV4
    | ExecutableRunManifestV5
    | vertex_types.ExecutableRunManifestV7
    | gemini_types.ExecutableRunManifestV6,
    context: TransportContext
    | ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext,
    checkpoint: Callable[[str, str | None], None],
) -> tuple[int, str]:
    """Prepare first attempts while created; submission remains impossible."""
    from judgmentllm.preparation.session import _request_dependency  # pyright: ignore[reportPrivateUsage]
    from judgmentllm.production_transport import (
        ExplicitCacheLayoutV1,
        PreparedRequestV4,
    )
    from judgmentllm.transport import physical_identity
    from judgmentllm.transport_dispatch import prepare_request

    repository = builder.repository
    digest = InitialTransportDigest()
    cache_cohorts: dict[tuple[str, ...], tuple[ExplicitCacheLayoutV1, str | None]] = {}
    task_ordinal = 0
    kind = "response" if spec.task_kind == "rubric" else "pair"
    source_id = next(
        source.source_id for source in manifest.sources if source.role == kind
    )
    for record_id in _input_ids(repository, manifest.run_id, source_id, kind):
        record = builder.lookup(kind, record_id)
        for planned in plan_record(
            spec, record, template_text=template, capabilities=manifest.capabilities
        ):
            pair = planned.pair
            left = builder.lookup("response", pair.left_item_id) if pair else None
            right = builder.lookup("response", pair.right_item_id) if pair else None
            from judgmentllm.models import ResponseItem

            if left is not None and not isinstance(left, ResponseItem):
                raise PreparationError("invalid pair dependency")
            if right is not None and not isinstance(right, ResponseItem):
                raise PreparationError("invalid pair dependency")
            dependency = _request_dependency(
                manifest.configuration_sha256, planned, record, left, right
            )
            attempt_id = stable_id("attempt", manifest.run_id, planned.request_uid, 1)
            identity = physical_identity(
                manifest.run_id, planned.request_uid, attempt_id
            )
            checkpoint("before_transport_preparation", planned.request_uid)
            wire = prepare_request(
                spec,
                dependency,
                identity,
                context,
                template=template,
                lookup=builder.lookup,
            )
            if isinstance(wire, PreparedRequestV4):
                receipt = wire.transport_commitment
                if receipt.explicit_cache is not None:
                    signature = (receipt.explicit_cache, receipt.format_sha256)
                    if (
                        cache_cohorts.setdefault(planned.trait_ids, signature)
                        != signature
                    ):
                        raise PreparationError(
                            "cache prefix differs within a request cohort"
                        )
            artifacts = publish_prepared_transport(
                repository, builder.store, wire, spec.capture
            )
            checkpoint("after_transport_artifacts", planned.request_uid)
            request = RequestRecord(
                run_id=manifest.run_id,
                request_uid=planned.request_uid,
                scheduling_ordinal=digest.count,
                dependency_sha256=dependency.dependency_sha256,
            )
            attempt = AttemptRecord(
                run_id=manifest.run_id,
                attempt_id=attempt_id,
                request_uid=planned.request_uid,
                attempt_number=1,
                prompt_sha256=wire.prompt_sha256,
                payload_sha256=wire.payload_sha256,
                membership_sha256=semantic_digest(
                    "attempt-membership", list(wire.task_ids)
                ),
            )
            with repository.execution_transaction(manifest.run_id, builder.owner_token):
                for artifact in artifacts:
                    repository._register_artifact(manifest.run_id, artifact)  # pyright: ignore[reportPrivateUsage]
                for task in planned.tasks:
                    repository.create_task(
                        TaskRecord(
                            run_id=manifest.run_id,
                            scheduling_ordinal=task_ordinal,
                            **task.model_dump(exclude={"schema_version"}),
                        )
                    )
                    task_ordinal += 1
                repository.create_request(request, wire.task_ids)
                repository.create_attempt(attempt, wire.task_ids)
                repository.transition(
                    "request", manifest.run_id, planned.request_uid, "prepared"
                )
                repository.advance_execution_checkpoint(
                    manifest.run_id, digest.count + 1, owner_token=builder.owner_token
                )
            digest.add(
                digest.count,
                request,
                attempt,
                bytes_digest(canonical_bytes(wire.transport_commitment)),
            )
            checkpoint("after_transport_preparation", planned.request_uid)
    return digest.count, digest.hexdigest()


def verify_initial_transports(prepared: PreparedRun) -> None:
    """Prove plan/request/first-attempt/receipt bijection before any execution."""
    from judgmentllm.preparation.manifest import (
        ExecutableRunManifestV3,
        ExecutableRunManifestV4,
        ExecutableRunManifestV5,
    )
    from judgmentllm.transport import physical_identity

    manifest = prepared.manifest
    if not isinstance(
        manifest,
        (
            ExecutableRunManifestV3,
            ExecutableRunManifestV4,
            ExecutableRunManifestV5,
            vertex_types.ExecutableRunManifestV7,
            gemini_types.ExecutableRunManifestV6,
        ),
    ):
        return
    repository = prepared.repository
    run_id = manifest.run_id
    digest = InitialTransportDigest()
    task_ordinal = 0
    for dependency in prepared.iter_request_dependencies():
        request_uid = dependency.request.request_uid
        request = repository.get_request(run_id, request_uid)
        attempt_id = stable_id("attempt", run_id, request_uid, 1)
        attempt = repository.get_attempt(run_id, attempt_id)
        members = tuple(task.task_id for task in dependency.request.tasks)
        if (
            request.dependency_sha256 != dependency.dependency_sha256
            or repository.request_task_ids(run_id, request_uid) != members
            or repository.attempt_task_ids(run_id, attempt_id) != members
            or attempt.request_uid != request_uid
            or attempt.attempt_number != 1
            or attempt.authorization_id is not None
            or attempt.membership_sha256
            != semantic_digest("attempt-membership", list(members))
        ):
            raise IntegrityError("initial transport membership is inconsistent")
        for task in dependency.request.tasks:
            persisted = repository.get_task(run_id, task.task_id)
            if persisted.scheduling_ordinal != task_ordinal or persisted.model_dump(
                exclude={"schema_version", "run_id", "scheduling_ordinal", "state"}
            ) != task.model_dump(exclude={"schema_version"}):
                raise IntegrityError("initial task identity is inconsistent")
            task_ordinal += 1
        receipt = prepared.transport_for_attempt(attempt_id)
        if receipt.parent_commitment_sha256 is not None:
            raise IntegrityError("initial transport cannot inherit another attempt")
        wire = prepared.prepare_transport_attempt(
            dependency,
            physical_identity(run_id, request_uid, attempt_id),
            frozen=receipt,
        )
        if (
            wire.prompt_sha256 != attempt.prompt_sha256
            or wire.payload_sha256 != attempt.payload_sha256
        ):
            raise IntegrityError("reconstructed transport differs from initial attempt")
        # Frozen preparation already verified every content artifact and its
        # capture identity; do not reopen the same objects a second time here.
        digest.add(
            digest.count, request, attempt, bytes_digest(canonical_bytes(receipt))
        )
    if repository.managed_authority:
        # Every original reference is verified above. Detect extra or missing
        # references in the owned catalog without opening an external store.
        refs, attempts = repository.connection.execute(
            "SELECT (SELECT COUNT(*) FROM authority_references "
            "WHERE run_id=? AND relative_name GLOB 'transports/*.json'), "
            "(SELECT COUNT(*) FROM attempts WHERE run_id=?)",
            (run_id, run_id),
        ).fetchone()
        if refs != attempts:
            raise IntegrityError("managed transport references differ from attempts")
        receipt_count = digest.count
    else:
        receipt_count = 0
        for receipt in iter_transport_commitments(prepared.store):
            if receipt.parent_commitment_sha256 is None:
                first = repository.get_attempt(run_id, receipt.identity.attempt_id)
                if (
                    first.attempt_number != 1
                    or first.request_uid != receipt.identity.request_uid
                ):
                    raise IntegrityError(
                        "initial receipt has no matching original attempt"
                    )
                receipt_count += 1
    counts = repository.connection.execute(
        "SELECT (SELECT COUNT(*) FROM requests WHERE run_id=?),"
        "(SELECT COUNT(*) FROM attempts WHERE run_id=? AND attempt_number=1),"
        "(SELECT COUNT(*) FROM tasks WHERE run_id=?)",
        (run_id, run_id, run_id),
    ).fetchone()
    if (
        receipt_count != digest.count
        or counts is None
        or tuple(counts) != (digest.count, digest.count, task_ordinal)
        or digest.count != manifest.initial_transport_count
        or digest.hexdigest() != manifest.initial_transport_sha256
        or repository.get_execution_checkpoint(run_id) != digest.count
    ):
        raise IntegrityError(
            "initial transport index differs from the immutable manifest"
        )
