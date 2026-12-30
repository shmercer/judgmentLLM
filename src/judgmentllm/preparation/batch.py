"""Deterministic native batch preparation over the existing source freezer."""

from __future__ import annotations

import base64
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
from itertools import islice
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TypeGuard, cast

from judgmentllm.anthropic_prompts import RenderedAnthropicPromptV1
from judgmentllm.batch_models import (
    OPENAI_ORDINARY_MAX_JOBS,
    AnthropicBatchContextV1,
    AnthropicBatchShardV1,
    AnthropicOrdinaryPartitionV1,
    BatchContext,
    BatchLimitsV1,
    BatchMemberV1,
    BatchShardV1,
    GeminiBatchContextV1,
    OpenAIBatchShardV1,
    OpenAIOrdinaryPartitionV1,
    member_receipt_model,
    padded_input_tokens,
    shard_model,
)
from judgmentllm.cache_policy import OPENAI_RESPONSES_BATCH_NATIVE_MODELS
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.exemplar_rendering import (
    capture_exemplar_spans,
    request_exemplars,
    retained_exemplar_blocks,
    use_retained_exemplar_blocks,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ResponseItem
from judgmentllm.output_commitments import SchemaSelectionV2
from judgmentllm.persistence.artifacts import open_regular_file
from judgmentllm.persistence.authority_content import ManagedReceiptStore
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
    utc_now,
)
from judgmentllm.persistence.native_batch import put, read_reference, register, rows
from judgmentllm.planning import PlannedRequest, plan_record, stable_id
from judgmentllm.preparation.freezing import hash_stream
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV16,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
    NativeBatchManifest,
    ordinary_gemini_batch,
)
from judgmentllm.preparation.native import _input_ids  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.session import _render_request, _request_dependency  # pyright: ignore[reportPrivateUsage]
from judgmentllm.production_prompts import RenderedProductionPromptV1
from judgmentllm.prompts import (
    RenderedAssessmentPrompt,
    _exemplar_text,  # pyright: ignore[reportPrivateUsage]
    _ProtectedSpan,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.providers.batch_protocol import BatchPreparedRequest, BatchUpload
from judgmentllm.providers.protocol import PreparedRequestV2

if TYPE_CHECKING:
    from io import BufferedReader

    from judgmentllm.batch_job_plan import BatchJobSizeV1
    from judgmentllm.gemini_batch_transport import GeminiCompiledMember
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.repository import Repository
    from judgmentllm.preparation.capture import SourceBuilder
    from judgmentllm.preparation.session import PreparedRun, RequestDependency
    from judgmentllm.providers.batch_protocol import BatchAdapter


def encode_row(member_key: str, wire: BatchPreparedRequest) -> bytes:
    from judgmentllm.anthropic_batch_transport import PreparedAnthropicBatchRequest
    from judgmentllm.anthropic_batch_transport import encode_row as anthropic_row
    from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest
    from judgmentllm.openai_batch_transport import encode_row as openai_row

    if isinstance(wire, PreparedOpenAIBatchRequest):
        return openai_row(member_key, wire)
    if isinstance(wire, PreparedAnthropicBatchRequest):
        return anthropic_row(member_key, wire)
    return (
        canonical_bytes(
            {
                "member_key": member_key,
                "payload": base64.b64encode(wire.payload).decode("ascii"),
            }
        )
        + b"\n"
    )


def shard_framing(
    context: BatchContext | GeminiBatchContextV1,
) -> tuple[bytes, bytes, bytes, str]:
    if isinstance(context, AnthropicBatchContextV1):
        return b'{"requests":[', b",", b"]}", "application/json"
    return b"", b"", b"", "application/x-ndjson"


def frame_shard(context: BatchContext, members: Iterable[bytes]) -> tuple[bytes, str]:
    prefix, separator, suffix, media = shard_framing(context)
    return prefix + separator.join(members) + suffix, media


def _row_fingerprint(
    stream: BufferedReader,
    remaining: int,
    hash_input: Callable[[bytes], None],
    *,
    jsonl: bool,
) -> tuple[int, str]:
    digest = sha256()
    size = depth = 0
    quoted = escaped = False
    while size < remaining:
        limit = min(remaining - size, 64 * 1024)
        if jsonl:
            chunk = stream.readline(limit)
            finished = chunk.endswith(b"\n")
        else:
            # Messages rows are compact JSON objects. Find their closing brace
            # while ignoring braces inside strings, including escaped quotes.
            upcoming = stream.peek(1)[:limit]
            if not upcoming or (size == 0 and not upcoming.startswith(b"{")):
                break
            take = len(upcoming)
            for end, byte in enumerate(upcoming, 1):
                if quoted:
                    if escaped:
                        escaped = False
                    elif byte == ord("\\"):
                        escaped = True
                    elif byte == ord('"'):
                        quoted = False
                elif byte == ord('"'):
                    quoted = True
                elif byte == ord("{"):
                    depth += 1
                elif byte == ord("}"):
                    depth -= 1
                    if depth == 0:
                        take = end
                        break
            chunk = stream.read(take)
            finished = depth == 0
        if not chunk:
            break
        size += len(chunk)
        digest.update(chunk)
        hash_input(chunk)
        if finished:
            return size, digest.hexdigest()
    raise IntegrityError("Batch shard has an incomplete physical row")


def verified_shard_rows(
    store: ArtifactStore | ManagedReceiptStore,
    shard: BatchShardV1,
    members: Iterable[BatchMemberV1],
    *,
    copy_chunk: Callable[[bytes], None] | None = None,
) -> tuple[tuple[int, str], ...]:
    """Read physical row sizes and digests from the retained, sealed input."""
    prefix, separator, suffix, media = shard_framing(shard.context)
    if shard.input.media_type != media:
        raise IntegrityError("Batch input media type differs from its framing")

    fingerprints: list[tuple[int, str]] = []
    digest = sha256()
    remaining = shard.input.byte_length

    def observe(chunk: bytes) -> None:
        digest.update(chunk)
        if copy_chunk is not None:
            copy_chunk(chunk)

    if isinstance(store, ManagedReceiptStore):
        source = store.open_verified(shard.input, max_bytes=remaining)
    else:
        path = store.verify(shard.input)
        if path is None:
            raise IntegrityError("Batch shard input was not retained")
        source = open_regular_file(path, byte_length=remaining)
    with source as stream:
        for position, member in enumerate(members):
            frame = separator if position else prefix
            if stream.read(len(frame)) != frame:
                raise IntegrityError("Batch input framing differs from its seal")
            observe(frame)
            remaining -= len(frame)
            size, row_sha256 = _row_fingerprint(
                cast("BufferedReader", stream),
                remaining,
                observe,
                jsonl=media == "application/x-ndjson",
            )
            if (size, row_sha256) != (member.row_bytes, member.row_sha256):
                raise IntegrityError(
                    "Batch physical row differs from its member receipt"
                )
            fingerprints.append((size, row_sha256))
            remaining -= size
        if remaining != len(suffix) or stream.read(len(suffix) + 1) != suffix:
            raise IntegrityError("Batch input framing differs from its seal")
        observe(suffix)
    # Bind the same stream used for row measurement to the sealed input.
    if digest.hexdigest() != shard.input.sha256:
        raise IntegrityError("Batch input differs from its seal")
    return tuple(fingerprints)


def content(builder: SourceBuilder, raw: bytes, media: str) -> ArtifactIdentity:
    identity = (
        builder.retain_bytes(raw, media)
        if builder.capture == "full"
        else builder.store.hash_only(bytes_digest(raw), len(raw), media)
    )
    register(builder.repository, builder.run_id, identity)
    return identity


def starts_shard(limits: BatchLimitsV1, members: int, size: int, row_size: int) -> bool:
    return members > 0 and (
        members >= limits.max_members or size + row_size > limits.max_input_bytes
    )


def initial_batch_member_ids(run_id: str, request_uid: str) -> tuple[str, str]:
    attempt_id = stable_id("attempt", run_id, request_uid, 1)
    return attempt_id, semantic_digest(
        "batch-member-key-v1", [run_id, request_uid, attempt_id]
    )


def binds_gemini_member_outputs(
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> bool:
    settings = manifest.generation.settings
    return isinstance(manifest, ExecutableRunManifestV21) or (
        isinstance(manifest, ExecutableRunManifestV15)
        and settings is not None
        and settings.reasoning is not None
    )


def shard_membership_digest(
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    members: Sequence[BatchMemberV1],
) -> str:
    if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        digest = sha256(b"judgmentllm.gemini-study-batch-members.v1\n")
        for member in members:
            digest.update(canonical_bytes(member) + b"\n")
        return digest.hexdigest()
    if binds_gemini_member_outputs(manifest):
        if any(member.output_commitment_sha256 is None for member in members):
            raise IntegrityError("Gemini Batch member lacks its output commitment")
        return semantic_digest(
            "gemini-batch-shard-member-outputs-v1",
            [
                [member.member_key, member.output_commitment_sha256]
                for member in members
            ],
        )
    if any(member.output_commitment_sha256 is not None for member in members):
        raise IntegrityError("Batch member has an unexpected output commitment")
    return semantic_digest(
        "batch-shard-members-v1", [member.member_key for member in members]
    )


def preseal_batches(
    builder: SourceBuilder,
    spec: RunSpecification,
    template: str | None,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    adapter: BatchAdapter | None,
    checkpoint: Callable[[str, str | None], None],
    *,
    targets: BatchJobSizeV1 | None = None,
    ordinary_partition: OpenAIOrdinaryPartitionV1
    | AnthropicOrdinaryPartitionV1
    | None = None,
) -> tuple[int, int, str]:
    spill = (
        builder.repository.managed_authority
        or (
            isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1)
            and ordinary_partition.envelope_version == 3
        )
        or (
            isinstance(ordinary_partition, AnthropicOrdinaryPartitionV1)
            and ordinary_partition.envelope_version == 2
        )
        or isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21))
    )
    with (
        TemporaryFile(dir=builder.store.root) if spill else BytesIO() as spool,
        ExitStack() as transactions,
    ):
        return _preseal_batches(
            builder,
            spec,
            template,
            manifest,
            adapter,
            checkpoint,
            spool,
            transactions,
            spill=spill,
            targets=targets,
            ordinary_partition=ordinary_partition,
        )


def _preseal_batches(
    builder: SourceBuilder,
    spec: RunSpecification,
    template: str | None,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    adapter: BatchAdapter | None,
    checkpoint: Callable[[str, str | None], None],
    spool: BinaryIO,
    transactions: ExitStack,
    *,
    spill: bool,
    targets: BatchJobSizeV1 | None,
    ordinary_partition: OpenAIOrdinaryPartitionV1 | AnthropicOrdinaryPartitionV1 | None,
) -> tuple[int, int, str]:
    repository, run_id = builder.repository, builder.run_id
    index = sha256(b"judgmentllm.batch-index.v1\n")
    ordinal = task_ordinal = shard_ordinal = 0
    prefix, separator, suffix, media = shard_framing(manifest.batch_context)
    spool.write(prefix)
    queued_tokens = 0
    pending_members = 0
    from judgmentllm.anthropic_batch_transport import ORDINARY_MAX_JOBS

    queue_budget = (
        ordinary_partition.queue_budget
        if isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1)
        else None
    )
    estimate_queue = isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1) and (
        ordinary_partition.envelope_version == 3 or queue_budget is not None
    )
    estimate_queue |= (
        isinstance(manifest, ExecutableRunManifestV20)
        and manifest.original_admission is not None
    )
    processing_capacity = (
        spec.execution.batch_capacity if isinstance(spec, RunSpecV3) else None
    )
    if processing_capacity is not None and spec.provider in ("openai", "gemini"):
        queue_budget = processing_capacity.amount
        estimate_queue = True
    job_limit = (
        ORDINARY_MAX_JOBS
        if isinstance(ordinary_partition, AnthropicOrdinaryPartitionV1)
        and ordinary_partition.envelope_version == 1
        else OPENAI_ORDINARY_MAX_JOBS
        if isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1)
        and ordinary_partition.envelope_version < 3
        else None
    )
    route = {
        "anthropic": "Anthropic Messages",
        "gemini": "Gemini Developer",
        "openai": "OpenAI Responses",
    }.get(spec.provider, spec.provider)
    shard_members: list[BatchMemberV1] = []
    limits = manifest.batch_context.limits
    target = ordinary_partition or targets
    if isinstance(ordinary_partition, AnthropicOrdinaryPartitionV1):
        # The wave seal supplies the create byte limit. Keep the original
        # compiler context on every shard for reconstruction and recovery.
        limits = limits.model_copy(
            update={
                "max_members": (
                    ordinary_partition.max_requests
                    if ordinary_partition.envelope_version == 2
                    else min(limits.max_members, ordinary_partition.max_requests)
                ),
                "max_input_bytes": ordinary_partition.max_input_bytes,
            }
        )
    elif (
        isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1)
        and ordinary_partition.envelope_version >= 2
    ):
        limits = limits.model_copy(
            update={
                "max_members": ordinary_partition.max_requests,
                "max_input_bytes": ordinary_partition.max_input_bytes,
            }
        )
    elif target is not None:
        # The target changes the partition while the shard retains the
        # original compiler and transport context.
        limits = limits.model_copy(
            update={
                "max_members": min(limits.max_members, target.max_requests),
                "max_input_bytes": min(limits.max_input_bytes, target.max_input_bytes),
            }
        )
    if processing_capacity is not None and spec.provider == "anthropic":
        limits = limits.model_copy(
            update={"max_members": min(limits.max_members, processing_capacity.amount)}
        )

    def flush(
        reason: Literal["request_count", "input_bytes", "queue_tokens", "end_of_run"],
    ) -> None:
        nonlocal shard_ordinal, shard_members, queued_tokens, pending_members
        if not shard_members:
            return
        transactions.close()
        pending_members = 0
        if job_limit is not None and shard_ordinal >= job_limit:
            raise ValueError(
                f"{route} Batch exceeds the {job_limit}-job original run limit"
            )
        shard_id = stable_id("native-batch-shard", run_id, shard_ordinal)
        membership = shard_membership_digest(manifest, shard_members)
        spool.write(suffix)
        size = spool.tell()
        spool.seek(0)
        if spill:
            chunks = iter(lambda: spool.read(65_536), b"")
            if builder.capture == "full":
                if repository.managed_authority:
                    digest, length = hash_stream(spool)
                    if length != size:
                        raise IntegrityError("Managed Batch spool changed length.")
                    spool.seek(0)
                    source = repository.retain_prepared_content(
                        run_id,
                        ArtifactIdentity(
                            sha256=digest,
                            byte_length=length,
                            media_type=media,
                            relative_path=f"objects/{digest[:2]}/{digest}",
                        ),
                        spool,
                    )
                else:
                    source = builder.store.put_stream(
                        chunks, media, expected_length=size
                    )
            else:
                digest = sha256()
                for chunk in chunks:
                    digest.update(chunk)
                source = builder.store.hash_only(digest.hexdigest(), size, media)
            register(repository, run_id, source)
        else:
            source = content(builder, spool.read(), media)
        size_evidence = (
            {"estimated_input_tokens": queued_tokens, "split_reason": reason}
            if isinstance(ordinary_partition, OpenAIOrdinaryPartitionV1)
            and ordinary_partition.envelope_version == 3
            else {"estimated_input_tokens": queued_tokens}
            if isinstance(manifest, ExecutableRunManifestV20) and estimate_queue
            else {}
        )
        shard = shard_model(manifest.batch_context).model_validate(
            dict(
                run_id=run_id,
                shard_id=shard_id,
                ordinal=shard_ordinal,
                member_count=len(shard_members),
                membership_sha256=membership,
                input=source,
                context=manifest.batch_context,
                **size_evidence,
            )
        )
        artifact = put(repository, run_id, shard)
        with repository.execution_transaction(run_id, builder.owner_token):
            register(repository, run_id, artifact)
            repository.connection.execute(
                "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) VALUES (?,?,'prepared',?,'batch_native',?,?)",
                (run_id, shard_id, spec.provider, membership, utc_now()),
            )
            repository.connection.execute(
                "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
                (
                    run_id,
                    shard_id,
                    shard_ordinal,
                    artifact.sha256,
                    canonical_bytes(shard).decode(),
                ),
            )
            for offset, member in enumerate(shard_members):
                receipt = put(repository, run_id, member)
                register(repository, run_id, receipt)
                repository.connection.execute(
                    "INSERT INTO batch_members VALUES (?,?,?,?)",
                    (run_id, shard_id, member.attempt_id, offset),
                )
                repository.connection.execute(
                    "INSERT INTO batch_prepared_members VALUES (?,?,?,?,?,?,?)",
                    (
                        run_id,
                        shard_id,
                        member.member_key,
                        member.attempt_id,
                        member.position,
                        receipt.sha256,
                        canonical_bytes(member).decode(),
                    ),
                )
        index.update(canonical_bytes(shard) + b"\n")
        shard_ordinal += 1
        shard_members, queued_tokens = [], 0
        spool.seek(0)
        spool.truncate()
        spool.write(prefix)

    gemini = isinstance(manifest, ExecutableRunManifestV15)
    if not gemini:
        with repository.execution_transaction(run_id, builder.owner_token):
            repository.connection.execute(
                "INSERT INTO batch_runs VALUES (?,?)",
                (run_id, canonical_bytes(manifest.batch_context).decode()),
            )
    kind = "response" if spec.task_kind == "rubric" else "pair"
    source_id = next(s.source_id for s in manifest.sources if s.role == kind)
    for record_id in _input_ids(repository, run_id, source_id, kind):
        record = builder.lookup(kind, record_id)
        for planned in plan_record(
            spec, record, template_text=template, capabilities=manifest.capabilities
        ):
            pair = planned.pair
            left = builder.lookup("response", pair.left_item_id) if pair else None
            right = builder.lookup("response", pair.right_item_id) if pair else None
            assert left is None or isinstance(left, ResponseItem)
            assert right is None or isinstance(right, ResponseItem)
            dependency = _request_dependency(
                manifest.configuration_sha256, planned, record, left, right
            )
            attempt_id, key = initial_batch_member_ids(run_id, planned.request_uid)
            output_commitment_sha256 = None
            if isinstance(manifest, ExecutableRunManifestV21):
                from judgmentllm.vertex_batch_transport import (
                    compile_member as compile_vertex,
                )

                compiled = compile_vertex(
                    spec,
                    manifest.batch_context.scope(),
                    planned,
                    builder.lookup,
                    member_key=key,
                    template=template,
                )
                prompt_bytes, payload_bytes, row = (
                    compiled.prompt,
                    compiled.payload,
                    compiled.row,
                )
                output_commitment_sha256 = compiled.output_commitment_sha256
                task_ids = tuple(task.task_id for task in planned.tasks)
            elif gemini:
                from judgmentllm.gemini_batch_transport import compile_member

                compiled = compile_member(
                    spec,
                    planned,
                    builder.lookup,
                    member_key=key,
                    template=template,
                    ordinary=ordinary_gemini_batch(manifest),
                )
                prompt_bytes, payload_bytes, row = (
                    compiled.prompt,
                    compiled.payload,
                    compiled.row,
                )
                output_commitment_sha256 = compiled.output_commitment_sha256
                task_ids = tuple(task.task_id for task in planned.tasks)
            else:
                assert adapter is not None
                rendered = render_batch_request(
                    spec,
                    template,
                    planned,
                    builder.lookup,
                    selection=getattr(manifest, "output_selection", None),
                )
                wire = adapter.prepare(spec, dependency, rendered)
                if not batch_wire(wire):  # pyright: ignore[reportUnnecessaryIsInstance]
                    raise IntegrityError(
                        "batch compiler requires its V2 output commitment"
                    )
                prompt_bytes = rendered.text.encode("utf-8")
                payload_bytes = wire.payload
                row = encode_row(key, wire)
                task_ids = wire.task_ids
            framed_size = len(row) + len(suffix)
            if len(prefix) + framed_size > limits.max_input_bytes:
                if ordinary_partition is not None:
                    raise LifecycleError(
                        "validation",
                        f"One {route} request needs {len(prefix) + framed_size} "
                        f"encoded bytes, above the {limits.max_input_bytes}-byte Batch job limit",
                    )
                raise IntegrityError("one batch member exceeds the sealed input limit")
            demand = padded_input_tokens(len(row)) if estimate_queue else 0
            if queue_budget is not None and demand > queue_budget:
                raise LifecycleError(
                    "validation",
                    f"One {route} request has an estimated demand of {demand} "
                    f"input tokens, above the {queue_budget}-token Batch planning allowance",
                )
            if starts_shard(
                limits,
                len(shard_members),
                spool.tell(),
                len(separator) + framed_size,
            ):
                flush(
                    "request_count"
                    if len(shard_members) >= limits.max_members
                    else "input_bytes"
                )
            elif queue_budget is not None and queued_tokens + demand > queue_budget:
                flush("queue_tokens")
            queued_tokens += demand
            if spill and pending_members == 0:
                transactions.enter_context(
                    repository.execution_transaction(run_id, builder.owner_token)
                )
            prompt = content(builder, prompt_bytes, "text/plain")
            payload = content(builder, payload_bytes, "application/json")
            member = BatchMemberV1(
                run_id=run_id,
                shard_id=stable_id("native-batch-shard", run_id, shard_ordinal),
                member_key=key,
                request_uid=planned.request_uid,
                attempt_id=attempt_id,
                position=ordinal,
                dependency_sha256=dependency.dependency_sha256,
                membership_sha256=semantic_digest("attempt-membership", list(task_ids)),
                prompt=prompt,
                payload=payload,
                row_sha256=bytes_digest(row),
                row_bytes=len(row),
                output_commitment_sha256=output_commitment_sha256,
            )
            with repository.execution_transaction(run_id, builder.owner_token):
                for task in planned.tasks:
                    repository.create_task(
                        TaskRecord(
                            run_id=run_id,
                            scheduling_ordinal=task_ordinal,
                            **task.model_dump(exclude={"schema_version"}),
                        )
                    )
                    task_ordinal += 1
                repository.create_request(
                    RequestRecord(
                        run_id=run_id,
                        request_uid=planned.request_uid,
                        scheduling_ordinal=ordinal,
                        dependency_sha256=dependency.dependency_sha256,
                    ),
                    task_ids,
                )
                repository.create_attempt(
                    AttemptRecord(
                        run_id=run_id,
                        request_uid=planned.request_uid,
                        attempt_id=attempt_id,
                        attempt_number=1,
                        prompt_sha256=prompt.sha256,
                        payload_sha256=payload.sha256,
                        membership_sha256=member.membership_sha256,
                    ),
                    task_ids,
                )
                repository.transition(
                    "request", run_id, planned.request_uid, "prepared"
                )
            if shard_members:
                spool.write(separator)
            shard_members.append(member)
            spool.write(row)
            ordinal += 1
            if spill:
                pending_members += 1
                if pending_members == 128:
                    transactions.close()
                    pending_members = 0
            checkpoint("after_batch_member_preparation", planned.request_uid)
    flush("end_of_run")
    return shard_ordinal, ordinal, index.hexdigest()


def members_for(prepared: PreparedRun, shard_id: str) -> Iterator[BatchMemberV1]:
    for row in prepared.repository.connection.execute(
        "SELECT record_json,receipt_sha256,member_key,attempt_id,position FROM batch_prepared_members WHERE run_id=? AND shard_id=? ORDER BY position",
        (prepared.manifest.run_id, shard_id),
    ):
        member = BatchMemberV1.model_validate_json(row[0])
        if bytes_digest(canonical_bytes(member)) != row[1]:
            raise IntegrityError("batch member receipt differs from its index")
        if isinstance(prepared.manifest, ExecutableRunManifestV15) and (
            member.member_key,
            member.attempt_id,
            member.position,
        ) != (row["member_key"], row["attempt_id"], row["position"]):
            raise IntegrityError("Gemini Batch member index differs from its receipt")
        prepared.retained_content.verify(
            prepared.repository.get_registered_artifact(
                prepared.manifest.run_id, row[1]
            )
        )
        yield member


def verified_gemini_study_members(
    prepared: PreparedRun,
    shard: BatchShardV1,
    *,
    check: Callable[[], None] | None = None,
) -> tuple[BatchMemberV1, ...]:
    manifest = prepared.manifest
    if not isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        raise IntegrityError("Gemini study members require their original seal")
    members: list[BatchMemberV1] = []
    for member in islice(members_for(prepared, shard.shard_id), shard.member_count + 1):
        if check is not None:
            check()
        if (member.run_id, member.shard_id) != (manifest.run_id, shard.shard_id):
            raise IntegrityError("Gemini study member is outside its partition")
        members.append(member)
    if (
        len(members) != shard.member_count
        or shard_membership_digest(manifest, members) != shard.membership_sha256
    ):
        raise IntegrityError("Gemini study partition membership differs from its seal")
    return tuple(members)


def reconstruct(
    prepared: PreparedRun, adapter: BatchAdapter, member: BatchMemberV1
) -> tuple[RequestDependency, BatchPreparedRequest]:
    dependency = prepared.dependency_for_request(member.request_uid)
    from judgmentllm.execution.retry import subset_dependency

    selected = prepared.repository.attempt_task_ids(
        prepared.manifest.run_id, member.attempt_id
    )
    dependency = subset_dependency(dependency, selected)
    with capture_exemplar_spans(
        enabled=prepared.manifest.capture == "full" and bool(prepared.spec.exemplars)
    ) as spans:
        rendered = prepared.render_attempt(dependency)
    if spans and bytes_digest(rendered.text.encode("utf-8")) != member.prompt.sha256:
        with use_retained_exemplar_blocks(
            _retained_member_exemplars(prepared, member, dependency.request, spans)
        ):
            rendered = prepared.render_attempt(dependency)
    from judgmentllm.anthropic_batch_transport import ANTHROPIC_BATCH_NATIVE_MODELS

    manifest = prepared.manifest
    openai_direct = (
        isinstance(manifest, ExecutableRunManifestV13)
        and manifest.task_kind == "rubric"
        and manifest.batch_context.endpoint == "responses"
        and manifest.batch_context.model in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
        and manifest.execution.cache_policy == "off"
        and isinstance(rendered, RenderedProductionPromptV1)
        and rendered.output_commitment.selection.policy == "native"
    )
    anthropic_direct = (
        isinstance(manifest, ExecutableRunManifestV14)
        and manifest.batch_context.model in ANTHROPIC_BATCH_NATIVE_MODELS
        and manifest.task_kind == "rubric"
        and isinstance(rendered, RenderedAnthropicPromptV1)
        and rendered.output_commitment.selection.policy == "native"
    )
    if (
        (openai_direct or anthropic_direct or manifest.cache_policy_version == 3)
        and manifest.capture == "full"
        and prepared.spec.exemplars
        and bytes_digest(rendered.text.encode("utf-8")) != member.prompt.sha256
    ):
        # Canonical RunSpec snapshots can reorder exemplar mapping keys. Reuse the
        # verified original bytes at the structurally rederived marker offsets.
        # The exact payload and row are checked below, including marker placement.
        original = prepared.retained_content.read(member.prompt)
        update: dict[str, object] = {"text": original.decode("utf-8")}
        if manifest.cache_policy_version == 3:
            if len(original) != len(rendered.text.encode("utf-8")):
                raise IntegrityError(
                    "Reopened cache prompt length differs from its seal"
                )
            if (
                isinstance(rendered, RenderedProductionPromptV1)
                and rendered.explicit_cache
            ):
                cache = rendered.explicit_cache
                update["explicit_cache"] = cache.model_copy(
                    update={
                        "prefixes": tuple(
                            marker.model_copy(
                                update={
                                    "prefix_sha256": bytes_digest(
                                        original[: marker.prefix_bytes]
                                    )
                                }
                            )
                            for marker in cache.prefixes
                        )
                    }
                )
            elif isinstance(rendered, RenderedAnthropicPromptV1):
                update["cache_prefixes"] = tuple(
                    marker.model_copy(
                        update={
                            "prefix_sha256": bytes_digest(
                                original[: marker.prefix_bytes]
                            )
                        }
                    )
                    for marker in rendered.cache_prefixes
                )
        rendered = rendered.model_copy(update=update)
    wire = adapter.prepare(prepared.spec, dependency, rendered)
    if not batch_wire(wire) or (  # pyright: ignore[reportUnnecessaryIsInstance]
        wire.payload_sha256 != member.payload.sha256
        or wire.prompt_sha256 != member.prompt.sha256
        or dependency.dependency_sha256 != member.dependency_sha256
        or bytes_digest(encode_row(member.member_key, wire)) != member.row_sha256
    ):
        raise IntegrityError("batch member reconstruction differs from its seal")
    return dependency, wire


def _verify_gemini_artifact(
    prepared: PreparedRun,
    identity: ArtifactIdentity,
    digest: str,
    size: int,
    media: str,
) -> None:
    if (identity.sha256, identity.byte_length, identity.media_type) != (
        digest,
        size,
        media,
    ) or (identity.relative_path is not None) != (prepared.manifest.capture == "full"):
        raise IntegrityError("Gemini Batch bytes or capture differ from the seal")
    prepared.retained_content.verify(identity)


def _retained_member_exemplars(
    prepared: PreparedRun,
    member: BatchMemberV1,
    request: PlannedRequest,
    spans: list[_ProtectedSpan],
) -> dict[str, str]:
    spec = prepared.spec
    try:
        return retained_exemplar_blocks(
            request_exemplars(
                spec.exemplars,
                request.trait_ids,
                project=isinstance(spec, RunSpecV3)
                and spec.prompt.exemplar_projection == "request_traits",
            ),
            prepared.retained_content.read(member.prompt),
            spans,
        )
    except ValueError:
        return {}


def reconstruct_gemini_member(
    prepared: PreparedRun,
    member: BatchMemberV1,
    request: PlannedRequest,
    *,
    active_legacy_gemini: bool = False,
) -> GeminiCompiledMember:
    # Keep the owned historical V16 reconstruction and its acceptance
    # boundary identical. The protected-span recovery is for its reader.
    spec = prepared.spec
    projected = (
        isinstance(spec, RunSpecV3)
        and spec.prompt.exemplar_projection == "request_traits"
    )
    if active_legacy_gemini and not projected:
        with use_retained_exemplar_blocks(
            {
                example.exemplar_id: _exemplar_text(example)
                for example in prepared.spec.exemplars
            }
        ):
            compiled = _compile_gemini_member(prepared, member, request)
    else:
        with capture_exemplar_spans(
            enabled=prepared.manifest.capture == "full"
            and bool(prepared.spec.exemplars)
        ) as spans:
            compiled = _compile_gemini_member(prepared, member, request)
        if (len(compiled.row), bytes_digest(compiled.row)) != (
            member.row_bytes,
            member.row_sha256,
        ) and spans:
            with use_retained_exemplar_blocks(
                _retained_member_exemplars(prepared, member, request, spans)
            ):
                compiled = _compile_gemini_member(prepared, member, request)
    if (len(compiled.row), bytes_digest(compiled.row)) != (
        member.row_bytes,
        member.row_sha256,
    ):
        raise IntegrityError("Gemini Batch row differs from the source plan")
    if compiled.output_commitment_sha256 != member.output_commitment_sha256:
        raise IntegrityError(
            "Gemini Batch member output commitment differs from its seal"
        )
    return compiled


def _compile_gemini_member(
    prepared: PreparedRun, member: BatchMemberV1, request: PlannedRequest
) -> GeminiCompiledMember:
    from judgmentllm.gemini_batch_transport import compile_member

    if isinstance(prepared.manifest, ExecutableRunManifestV21):
        from judgmentllm.vertex_batch_transport import compile_member as compile_vertex

        compiled = compile_vertex(
            prepared.spec,
            prepared.manifest.batch_context.scope(),
            request,
            prepared._get,  # pyright: ignore[reportPrivateUsage]
            member_key=member.member_key,
            template=prepared.template,
        )
    else:
        compiled = compile_member(
            prepared.spec,
            request,
            prepared._get,  # pyright: ignore[reportPrivateUsage]
            member_key=member.member_key,
            template=prepared.template,
            ordinary=ordinary_gemini_batch(prepared.manifest),
        )
    return compiled


@contextmanager
def owned_gemini_input(
    prepared: PreparedRun,
    shard: BatchShardV1,
    members: Iterable[BatchMemberV1],
    *,
    check: Callable[[], None],
) -> Generator[BatchUpload]:
    """Use the exact sealed bytes, or rebuild one ephemeral input for minimal capture."""
    manifest = prepared.manifest
    check()
    if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        path = prepared.store.verify(shard.input)
        if path is not None:
            check()
            with open_regular_file(path, byte_length=shard.input.byte_length) as stream:
                yield BatchUpload(shard.input, stream)
            return
    with TemporaryFile("w+b", buffering=0) as spool:
        digest = sha256()
        for member in members:
            check()
            dependency = prepared.dependency_for_request(member.request_uid)
            row = reconstruct_gemini_member(prepared, member, dependency.request).row
            digest.update(row)
            if spool.write(row) != len(row):
                raise OSError("Gemini Batch staged upload write was incomplete")
        if (spool.tell(), digest.hexdigest()) != (
            shard.input.byte_length,
            shard.input.sha256,
        ):
            raise IntegrityError("Gemini Batch upload differs from its seal")
        yield BatchUpload(shard.input, spool)


def iter_verified_openai_study_shards(
    repository: Repository, manifest: ExecutableRunManifestV13
) -> Iterator[OpenAIBatchShardV1]:
    """Read a sealed original shard index in pages without opening member bodies."""
    run_id = manifest.run_id
    digest = sha256(b"judgmentllm.batch-index.v1\n")
    siblings = members = 0
    for shard in rows(
        repository,
        "batch_preparations",
        run_id,
        OpenAIBatchShardV1,
        through=manifest.batch_shard_count - 1,
        bounded_reads=True,
    ):
        if (shard.run_id, shard.ordinal, shard.shard_id, shard.context) != (
            run_id,
            siblings,
            stable_id("native-batch-shard", run_id, siblings),
            manifest.batch_context,
        ):
            raise IntegrityError("OpenAI Batch shard differs from the seal")
        digest.update(canonical_bytes(shard) + b"\n")
        siblings += 1
        members += shard.member_count
        yield shard
    if (siblings, members, digest.hexdigest()) != (
        manifest.batch_shard_count,
        manifest.batch_member_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("OpenAI Batch shard index differs from the seal")


def iter_verified_gemini_study_shards(
    repository: Repository,
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21,
) -> Iterator[BatchShardV1]:
    """Verify the sealed job directory before reopening an owned study invocation."""
    run_id = manifest.run_id
    digest = sha256(b"judgmentllm.batch-index.v1\n")
    shards = members = 0
    for shard in rows(
        repository,
        "batch_preparations",
        run_id,
        shard_model(manifest.batch_context),
        bounded_reads=True,
        through=manifest.batch_shard_count - 1,
    ):
        if (
            (shard.run_id, shard.ordinal, shard.shard_id, shard.context)
            != (
                run_id,
                shards,
                stable_id("native-batch-shard", run_id, shards),
                manifest.batch_context,
            )
            or shard.member_count > manifest.batch_context.limits.max_members
            or shard.input.byte_length > manifest.batch_context.limits.max_input_bytes
        ):
            raise IntegrityError("Gemini study Batch shard differs from the seal")
        digest.update(canonical_bytes(shard) + b"\n")
        shards += 1
        members += shard.member_count
        yield shard
    if (shards, members, digest.hexdigest()) != (
        manifest.batch_shard_count,
        manifest.batch_member_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("Gemini study Batch directory differs from the seal")


def iter_verified_batch_shards(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    *,
    through: int | None = None,
    bounded_reads: bool = False,
) -> Iterator[tuple[BatchShardV1, tuple[BatchMemberV1, ...]]]:
    """Read the sealed shard index and its committed member registrations."""
    run_id = manifest.run_id
    member_end = (
        None
        if through is None
        else manifest.batch_member_count
        + max(0, through + 1 - manifest.batch_shard_count)
        - 1
    )
    if (
        isinstance(
            manifest,
            (
                ExecutableRunManifestV13,
                ExecutableRunManifestV14,
                ExecutableRunManifestV20,
                ExecutableRunManifestV21,
            ),
        )
        and through is not None
        and through >= manifest.batch_shard_count
    ):
        member_end = repository.connection.execute(
            "SELECT max(m.position) FROM batch_prepared_members m JOIN batch_preparations p "
            "ON p.run_id=m.run_id AND p.shard_id=m.shard_id WHERE p.run_id=? AND p.ordinal<=?",
            (run_id, through),
        ).fetchone()[0]
    members = rows(
        repository,
        "batch_prepared_members",
        run_id,
        BatchMemberV1,
        through=member_end,
        bounded_reads=bounded_reads,
    )
    index = sha256(b"judgmentllm.batch-index.v1\n")
    initial_shards = initial_members = position = 0
    gemini_children: Iterator[BatchShardV1] | None = None
    if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        from judgmentllm.execution._gemini_study_retry import retry_shards

        gemini_children = retry_shards(repository, manifest)
    messages = (
        manifest.ordinary_partition
        if isinstance(manifest, ExecutableRunManifestV14)
        else None
    )
    for ordinal, shard in enumerate(
        rows(
            repository,
            "batch_preparations",
            run_id,
            shard_model(manifest.batch_context),
            through=through,
            bounded_reads=bounded_reads,
        )
    ):
        initial = ordinal < manifest.batch_shard_count
        partition = (
            manifest.ordinary_partition
            if isinstance(manifest, ExecutableRunManifestV13)
            else None
        )
        max_members = manifest.batch_context.limits.max_members
        if (
            partition is not None
            and partition.envelope_version >= 2
            and (initial or partition.envelope_version >= 3)
        ):
            max_members = partition.max_requests
        if messages is not None and messages.envelope_version == 2:
            max_members = messages.max_requests
            if shard.input.byte_length > messages.max_input_bytes:
                raise IntegrityError(
                    "Anthropic Batch job exceeds its sealed byte limit"
                )
        if (shard.run_id, shard.ordinal) != (run_id, ordinal) or (
            shard.member_count > max_members
        ):
            raise IntegrityError("Batch shard differs from preparation")
        if initial:
            if isinstance(manifest, ExecutableRunManifestV13):
                partition = manifest.ordinary_partition
                if (
                    partition is not None
                    and partition.envelope_version >= 2
                    and (
                        shard.member_count > partition.max_requests
                        or shard.input.byte_length > partition.max_input_bytes
                    )
                ):
                    raise IntegrityError("OpenAI Batch job exceeds its sealed envelope")
            if shard.shard_id != stable_id("native-batch-shard", run_id, ordinal) or (
                shard.context != manifest.batch_context
            ):
                raise IntegrityError("Batch shard differs from the seal")
            index.update(canonical_bytes(shard) + b"\n")
            initial_shards += 1
            initial_members += shard.member_count
        elif gemini_children is not None:
            if next(gemini_children, None) != shard:
                raise IntegrityError(
                    "Gemini Batch child differs from its retry authorization"
                )
        elif isinstance(manifest, ExecutableRunManifestV15) or (
            not isinstance(manifest, ExecutableRunManifestV13)
            and not isinstance(manifest, ExecutableRunManifestV14)
            and shard.member_count != 1
        ):
            raise IntegrityError("Batch contains an unexpected child shard")
        group = tuple(islice(members, shard.member_count))
        registered = repository.connection.execute(
            "SELECT b.position,b.attempt_id,p.position,p.member_key "
            "FROM batch_members b LEFT JOIN batch_prepared_members p "
            "ON p.run_id=b.run_id AND p.shard_id=b.batch_uid AND p.attempt_id=b.attempt_id "
            "WHERE b.run_id=? AND b.batch_uid=? ORDER BY b.position LIMIT ?",
            (run_id, shard.shard_id, shard.member_count + 1),
        )
        if (
            len(group) != shard.member_count
            or tuple(tuple(row) for row in registered)
            != tuple(
                (offset, m.attempt_id, m.position, m.member_key)
                for offset, m in enumerate(group)
            )
            or shard.membership_sha256 != shard_membership_digest(manifest, group)
        ):
            raise IntegrityError("Batch membership differs from preparation")
        for member in group:
            if (member.run_id, member.shard_id, member.position) != (
                run_id,
                shard.shard_id,
                position,
            ):
                raise IntegrityError("Batch member position differs from preparation")
            position += 1
        if not initial and isinstance(manifest, ExecutableRunManifestV13):
            from judgmentllm.execution._openai_batch_retry_dispatch import (
                has_legacy_retry_authorization,
                verify_retry_members,
            )

            if not has_legacy_retry_authorization(repository, manifest, shard, group):
                verify_retry_members(repository, manifest, shard, group)
        if not initial and isinstance(manifest, ExecutableRunManifestV14):
            from judgmentllm.execution.anthropic_batch_retry import (
                read_plan,
                verify_retry_members,
            )

            if read_plan(repository, run_id) is not None:
                if not isinstance(shard, AnthropicBatchShardV1):
                    raise IntegrityError(
                        "Anthropic Batch retry has another provider shard"
                    )
                verify_retry_members(repository, manifest, shard, group)
            elif manifest.ordinary_partition is not None or len(group) != 1:
                raise IntegrityError(
                    "Anthropic Batch contains an unexpected child shard"
                )
        yield shard, group
    if next(members, None) is not None or (
        initial_shards,
        initial_members,
        index.hexdigest(),
    ) != (
        manifest.batch_shard_count,
        manifest.batch_member_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("Batch shard index differs from the seal")


def verify_batches(
    prepared: PreparedRun,
    *,
    artifacts: ArtifactStore | None = None,
    active_gemini: bool = False,
) -> None:
    manifest = prepared.manifest
    if not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15):
        return
    gemini = isinstance(manifest, ExecutableRunManifestV15)
    limits = manifest.batch_context.limits
    if gemini:
        from judgmentllm.gemini_batch_transport import (
            batch_context,
            execution_context,
            study_execution_context,
        )

        context = (
            study_execution_context(
                prepared.spec,
                manifest.batch_context.study_capacity,
                ordinary=ordinary_gemini_batch(manifest),
            )
            if isinstance(manifest, ExecutableRunManifestV20)
            else manifest.batch_context
            if isinstance(manifest, ExecutableRunManifestV21)
            else execution_context(prepared.spec)
            if isinstance(manifest, ExecutableRunManifestV16)
            else batch_context(prepared.spec)
        )
        marker = prepared.repository.connection.execute(
            "SELECT context_json FROM batch_runs WHERE run_id=?", (manifest.run_id,)
        ).fetchone()
        if (
            context != manifest.batch_context
            or marker is None
            or marker[0] != canonical_bytes(context).decode()
        ):
            raise IntegrityError("Gemini Batch context differs from its seal")
    rebuilt_shard = rebuilt_members = rebuilt_size = 0
    index = sha256(b"judgmentllm.batch-index.v1\n")
    count = shards = children = 0
    dependencies = iter(prepared.iter_request_dependencies())
    retry_directory: Iterator[BatchShardV1] | None = None
    if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        from judgmentllm.execution._gemini_study_retry import retry_shards

        retry_directory = retry_shards(prepared.repository, manifest)
    for shard in rows(
        prepared.repository,
        "batch_preparations",
        manifest.run_id,
        shard_model(manifest.batch_context),
        artifacts=artifacts,
    ):
        if shard.ordinal >= manifest.batch_shard_count:
            if retry_directory is not None:
                if next(retry_directory, None) != shard:
                    raise IntegrityError(
                        "Gemini retry shard differs from its authorized directory"
                    )
                for member in verified_gemini_study_members(prepared, shard):
                    dependency = prepared.dependency_for_request(member.request_uid)
                    reconstruct_gemini_member(prepared, member, dependency.request)
                continue
            if isinstance(manifest, ExecutableRunManifestV15):
                raise IntegrityError(
                    "Gemini Batch preparation contains an unsealed shard"
                )
            if shard.ordinal != manifest.batch_shard_count + children:
                raise IntegrityError("retry shard order differs from authorization")
            verify_child_shard(prepared, shard, manifest)
            children += 1
            continue
        if shard.ordinal != shards:
            raise IntegrityError("batch shard order differs from seal")
        if shard.context != manifest.batch_context:
            raise IntegrityError("initial shard acquired a different context")
        stored_members = members_for(prepared, shard.shard_id)
        if gemini:
            if shard.run_id != manifest.run_id or shard.shard_id != stable_id(
                "native-batch-shard", manifest.run_id, shard.ordinal
            ):
                raise IntegrityError(
                    "Gemini Batch shard identity differs from the source plan"
                )
            members = tuple(islice(stored_members, limits.max_members + 1))
            if len(members) > limits.max_members:
                raise IntegrityError(
                    "Gemini Batch shard exceeds the sealed member limit"
                )
            crosswalk = prepared.repository.connection.execute(
                "SELECT position,attempt_id FROM batch_members WHERE run_id=? AND batch_uid=? ORDER BY position LIMIT ?",
                (manifest.run_id, shard.shard_id, limits.max_members + 1),
            ).fetchall()
            if tuple(tuple(row) for row in crosswalk) != tuple(
                (offset, member.attempt_id) for offset, member in enumerate(members)
            ):
                raise IntegrityError(
                    "Gemini Batch shard crosswalk differs from its members"
                )
        else:
            prepared.retained_content.verify(shard.input)
            members = tuple(stored_members)
        if (
            len(members) != shard.member_count
            or shard_membership_digest(manifest, members) != shard.membership_sha256
        ):
            raise IntegrityError("batch shard membership differs from seal")
        shard_digest = sha256()
        shard_size = 0
        for member in members:
            dependency = next(dependencies, None)
            if (
                dependency is None
                or dependency.request.request_uid != member.request_uid
            ):
                raise IntegrityError(
                    "batch member differs from the original request plan"
                )
            task_ids = tuple(task.task_id for task in dependency.request.tasks)
            if (
                prepared.repository.request_task_ids(
                    manifest.run_id, member.request_uid
                )
                != task_ids
                or prepared.repository.attempt_task_ids(
                    manifest.run_id, member.attempt_id
                )
                != task_ids
                or member.dependency_sha256 != dependency.dependency_sha256
                or member.member_key
                != semantic_digest(
                    "batch-member-key-v1",
                    [manifest.run_id, member.request_uid, member.attempt_id],
                )
            ):
                raise IntegrityError(
                    "batch member task crosswalk differs from the source plan"
                )
            if member.position != count:
                raise IntegrityError("batch member order differs from seal")
            attempt = prepared.repository.get_attempt(
                manifest.run_id, member.attempt_id
            )
            if (
                attempt.payload_sha256,
                attempt.prompt_sha256,
                attempt.membership_sha256,
            ) != (
                member.payload.sha256,
                member.prompt.sha256,
                member.membership_sha256,
            ):
                raise IntegrityError("batch attempt differs from sealed member")
            if gemini:
                request = prepared.repository.get_request(
                    manifest.run_id, member.request_uid
                )
                if (
                    member.run_id != manifest.run_id
                    or member.shard_id != shard.shard_id
                    or request.scheduling_ordinal != member.position
                    or request.dependency_sha256 != dependency.dependency_sha256
                    or member.attempt_id
                    != stable_id("attempt", manifest.run_id, member.request_uid, 1)
                    or attempt.request_uid != member.request_uid
                    or attempt.attempt_number != 1
                    or attempt.authorization_id is not None
                    or member.parent_receipt_sha256 is not None
                    or member.membership_sha256
                    != semantic_digest("attempt-membership", list(task_ids))
                ):
                    raise IntegrityError(
                        "Gemini Batch attempt identity differs from the source plan"
                    )
                compiled = reconstruct_gemini_member(
                    prepared,
                    member,
                    dependency.request,
                    active_legacy_gemini=active_gemini
                    and type(manifest) is ExecutableRunManifestV16,
                )
                size = len(compiled.row)
                if size > limits.max_input_bytes:
                    raise IntegrityError(
                        "Gemini Batch row differs from the source plan"
                    )
                if starts_shard(limits, rebuilt_members, rebuilt_size, size):
                    rebuilt_shard += 1
                    rebuilt_members = rebuilt_size = 0
                if shard.ordinal != rebuilt_shard:
                    raise IntegrityError(
                        "Gemini Batch shard boundary differs from the source plan"
                    )
                rebuilt_members += 1
                rebuilt_size += size
                shard_digest.update(compiled.row)
                shard_size += size
                _verify_gemini_artifact(
                    prepared,
                    member.prompt,
                    bytes_digest(compiled.prompt),
                    len(compiled.prompt),
                    "text/plain",
                )
                _verify_gemini_artifact(
                    prepared,
                    member.payload,
                    bytes_digest(compiled.payload),
                    len(compiled.payload),
                    "application/json",
                )
            else:
                prepared.retained_content.verify(member.prompt)
                prepared.retained_content.verify(member.payload)
            count += 1
        if gemini:
            _verify_gemini_artifact(
                prepared,
                shard.input,
                shard_digest.hexdigest(),
                shard_size,
                "application/x-ndjson",
            )
        index.update(canonical_bytes(shard) + b"\n")
        shards += 1
    if next(dependencies, None) is not None or (shards, count, index.hexdigest()) != (
        manifest.batch_shard_count,
        manifest.batch_member_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("batch preparation index differs from manifest")


def verify_child_shard(
    prepared: PreparedRun,
    shard: BatchShardV1,
    manifest: NativeBatchManifest,
) -> None:
    from judgmentllm.execution.retry import subset_dependency

    members = tuple(members_for(prepared, shard.shard_id))
    content = prepared.retained_content
    if isinstance(manifest, ExecutableRunManifestV13):
        from judgmentllm.execution._openai_batch_retry_dispatch import (
            has_legacy_retry_authorization,
            verify_retry_members,
        )

        if not has_legacy_retry_authorization(
            prepared.repository, manifest, shard, members
        ):
            verify_retry_members(prepared.repository, manifest, shard, members)
            for member in members:
                content.verify(member.prompt)
                content.verify(member.payload)
            content.verify(shard.input)
            return
    if isinstance(manifest, ExecutableRunManifestV14):
        from judgmentllm.execution.anthropic_batch_retry import (
            read_plan,
            verify_retry_members,
        )

        if read_plan(prepared.repository, manifest.run_id) is not None:
            if not isinstance(shard, AnthropicBatchShardV1):
                raise IntegrityError("Anthropic Batch retry has another provider shard")
            verify_retry_members(prepared.repository, manifest, shard, members)
            for member in members:
                content.verify(member.prompt)
                content.verify(member.payload)
            content.verify(shard.input)
            return
        if manifest.ordinary_partition is not None:
            raise IntegrityError("Anthropic Batch wave retry lacks its authorization")
    if shard.member_count != 1 or len(members) != 1:
        raise IntegrityError("retry shard must bind its one authorized attempt")
    member = members[0]
    attempt = prepared.repository.get_attempt(manifest.run_id, member.attempt_id)
    if attempt.attempt_number <= 1 or attempt.authorization_id is None:
        raise IntegrityError("retry shard lacks scientific authorization")
    reference = f"batch/retry-contexts/{bytes_digest(attempt.authorization_id.encode('utf-8'))}.json"
    context = read_reference(
        prepared.repository, manifest.run_id, reference, type(manifest.batch_context)
    )
    if context != shard.context or (
        shard.context.service_id,
        shard.context.protocol,
        shard.context.limits,
    ) != (
        manifest.batch_context.service_id,
        manifest.batch_context.protocol,
        manifest.batch_context.limits,
    ):
        raise IntegrityError("retry shard context differs from its authorization")
    tasks = prepared.repository.attempt_task_ids(manifest.run_id, member.attempt_id)
    dependency = subset_dependency(
        prepared.dependency_for_request(member.request_uid), tasks
    )
    initial = prepared.repository.get_attempt_for_request(
        manifest.run_id, member.request_uid, attempt_number=1
    )
    if initial is None or member.parent_receipt_sha256 is None:
        raise IntegrityError("retry shard lacks its original proven member")
    artifact = prepared.repository.get_artifact(
        manifest.run_id, member.parent_receipt_sha256
    )
    parent = member_receipt_model(manifest.batch_context).model_validate_json(
        prepared.store.read(artifact)
    )
    if (
        parent.identity.run_id,
        parent.identity.request_uid,
        parent.identity.attempt_id,
    ) != (
        manifest.run_id,
        member.request_uid,
        initial.attempt_id,
    ) or not prepared.repository.connection.execute(
        "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND receipt_sha256=?",
        (manifest.run_id, initial.attempt_id, member.parent_receipt_sha256),
    ).fetchone():
        raise IntegrityError("retry parent receipt differs from original evidence")
    if (
        member.member_key
        != semantic_digest(
            "batch-member-key-v1",
            [manifest.run_id, member.request_uid, member.attempt_id],
        )
        or member.shard_id
        != stable_id(
            "native-batch-retry-shard", manifest.run_id, attempt.authorization_id
        )
        or member.position
        != manifest.batch_member_count + shard.ordinal - manifest.batch_shard_count
        or member.dependency_sha256 != dependency.dependency_sha256
        or member.membership_sha256
        != semantic_digest("attempt-membership", list(tasks))
        or shard.membership_sha256 != shard_membership_digest(manifest, (member,))
        or (member.payload.sha256, member.prompt.sha256, member.membership_sha256)
        != (attempt.payload_sha256, attempt.prompt_sha256, attempt.membership_sha256)
    ):
        raise IntegrityError("retry member differs from its authorized crosswalk")
    for identity in (shard.input, member.prompt, member.payload):
        prepared.store.verify(identity)


def batch_wire(value: object) -> TypeGuard[BatchPreparedRequest]:
    from judgmentllm.anthropic_batch_transport import PreparedAnthropicBatchRequest
    from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest

    return isinstance(
        value,
        (PreparedRequestV2, PreparedOpenAIBatchRequest, PreparedAnthropicBatchRequest),
    )


def render_batch_request(
    spec: RunSpecification,
    template: str | None,
    request: Any,
    lookup: Any,
    selection: SchemaSelectionV2 | None = None,
) -> RenderedAssessmentPrompt | RenderedProductionPromptV1 | RenderedAnthropicPromptV1:
    if spec.provider == "anthropic" and spec.execution.mode == "batch_native":
        from judgmentllm.anthropic_batch_transport import (
            render_request as render_anthropic_batch,
        )

        return render_anthropic_batch(spec, template, request, lookup)
    if spec.provider == "openai" and spec.execution.mode == "batch_native":
        from judgmentllm.openai_batch_transport import render_request

        return render_request(spec, template, request, lookup)
    return _render_request(spec, template, request, lookup, selection=selection)
