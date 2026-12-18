"""Stream and index an original Developer result File for a study seal."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from hashlib import sha256
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, BinaryIO

from pydantic import Field

from judgmentllm._gemini_batch_wire import BatchWireError, checked_generated_file
from judgmentllm.batch_models import BatchCursorV1, BatchShardV1
from judgmentllm.config import RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_file import DeveloperFileScan, StreamedFile
from judgmentllm.execution._gemini_batch_result_index import (
    GeminiBatchResultIndexV1,
    iter_result_index,
    write_result_index,
)
from judgmentllm.execution.native_batch import BudgetExhausted
from judgmentllm.gemini_batch_models import (
    GeminiBatchJobV1,
    GeminiStudyBatchFileV1,
)
from judgmentllm.persistence.artifacts import open_regular_file
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import register
from judgmentllm.preparation.batch import verified_gemini_study_members
from judgmentllm.transport import _contract

if TYPE_CHECKING:
    from judgmentllm.execution.gemini_batch import GeminiBatchSession

# Calls are made under the same Gemini session owner as the original File.
# pyright: reportPrivateUsage=false


class GeminiStudyMediaV1(EvidenceModel):
    binding: GeminiStudyBatchFileV1
    media: ArtifactIdentity
    wire_sha256: SHA256 | None
    wire_bytes: int = Field(ge=0)
    provider_sha256: SHA256 | None
    index: GeminiBatchResultIndexV1
    observed_members: int = Field(ge=0)
    incomplete: bool


class GeminiStudyCursorV1(BatchCursorV1):
    media_offset: int = Field(ge=0)


MEDIA = "gemini-study-media:"


async def collect_study_file(
    session: GeminiBatchSession,
    shard: BatchShardV1,
    submission: SubmissionRecord,
    status: GeminiBatchJobV1,
) -> None:
    with ExitStack() as files:
        await _collect_study_file(session, shard, submission, status, files)


async def _collect_study_file(
    session: GeminiBatchSession,
    shard: BatchShardV1,
    submission: SubmissionRecord,
    status: GeminiBatchJobV1,
    files: ExitStack,
) -> None:
    from judgmentllm.execution.gemini_batch import SOURCE

    prepared = session.prepared
    assert (
        prepared is not None
        and isinstance(prepared.spec, RunSpecV3)
        and status.output_file is not None
    )
    original = session._accepted(shard, submission)
    identifier = submission.submission_id
    session._claim(identifier)
    members = {
        member.member_key: member
        for member in verified_gemini_study_members(
            prepared, shard, check=session.io.read_ready
        )
    }
    proof = session._load(MEDIA + identifier, GeminiStudyMediaV1)
    position = session._load(SOURCE + identifier, GeminiStudyCursorV1)
    minimal = session.manifest.capture == "minimal"
    local: BinaryIO | None = None
    if proof is None or minimal and (position is None or not position.exhausted):
        if await session._read_job(original) != status:
            raise BatchWireError("Gemini study Batch original Job changed")
        output_file = status.output_file
        source_limit = shard.member_count * session.transport.max_record_bytes

        def checked(raw: bytes):
            return checked_generated_file(
                raw, output_file, max_source_bytes=source_limit
            )

        identity = await session.transport.metadata(
            "file", identifier, output_file, checked
        )
        if identity.size is not None and (
            identity.size + 2 * session.transport.context().max_control_bytes
            > session.io.byte_limit - session.io.bytes
        ):
            session.collection_budget_unfit = True
            raise BudgetExhausted
        binding = GeminiStudyBatchFileV1(
            submission_id=identifier,
            create_sha256=(created := bytes_digest(canonical_bytes(original))),
            status_sha256=(terminal := bytes_digest(canonical_bytes(status))),
            source_id=semantic_digest(
                "gemini-batch-study-source-v1", [created, terminal, identity.size]
            ),
            name=output_file,
            size=identity.size,
        )
        with TemporaryFile("w+b", buffering=0) as scratch:
            spool = StreamedFile(
                scratch, session.transport, diagnostics=False, source_limit=source_limit
            )
            scanner = DeveloperFileScan(
                session.transport,
                session.io,
                members.keys(),
                version=3,
                native_comparative=session.native_comparative,
                committed_rows=None,
                stage=spool.stage,
                record_count_limit=2 * shard.member_count,
                retain_terminal_codes=True,
            )

            def receive(chunk: bytes) -> None:
                if spool.length + len(chunk) > source_limit:
                    raise BatchWireError(
                        "Gemini study result exceeds the sealed source limit"
                    )
                spool.receive(chunk, scanner.frame)

            await session.transport.read(
                "media",
                identifier,
                output_file,
                size=identity.size,
                provider_sha256=identity.provider_sha256,
                consume=receive,
            )
            if (
                await session.transport.metadata(
                    "file", identifier, output_file, checked
                )
                != identity
                or await session._read_job(original) != status
            ):
                raise BatchWireError(
                    "Gemini study File or original Job changed after EOF"
                )
            spool.finish(scanner.frame)

            def selected_bytes() -> Iterator[bytes]:
                for candidate in scanner.accepted_frames():
                    session.io.read_ready()
                    yield spool.checked_bytes(candidate.staged, candidate.row) + b"\n"

            if minimal:
                local = files.enter_context(TemporaryFile("w+b", buffering=0))
                digest = sha256()
                for raw in selected_bytes():
                    if local.write(raw) != len(raw):
                        raise OSError("Gemini study result spool write was incomplete")
                    digest.update(raw)
                media = session.store.hash_only(
                    digest.hexdigest(), local.tell(), "application/x-ndjson"
                )
            else:
                media = session.store.put_stream(
                    selected_bytes(), "application/x-ndjson"
                )
            index = write_result_index(
                session.store,
                binding.source_id,
                (candidate.row for candidate in scanner.accepted_frames()),
            )
            incomplete = index.row_count != shard.member_count or bool(
                scanner.malformed
                or scanner.missing_key
                or scanner.unknown
                or scanner.withheld
                or scanner.conflicts
                or scanner.invalid
            )
            exact = not incomplete and all(
                candidate.row.original_sha256 is not None
                for candidate in scanner.accepted_frames()
            )
            verified = GeminiStudyMediaV1(
                binding=binding,
                media=media,
                wire_sha256=spool.digest.hexdigest() if exact else None,
                wire_bytes=spool.length,
                provider_sha256=identity.provider_sha256 if exact else None,
                index=index,
                observed_members=index.row_count,
                incomplete=incomplete,
            )
            if proof is not None and proof != verified:
                raise BatchWireError(
                    "Gemini study replay differs from its original File"
                )
            if proof is None:
                with session.repository.execution_transaction(
                    session.run_id, session.token
                ):
                    for artifact in (media, *(page.artifact for page in index.pages)):
                        register(session.repository, session.run_id, artifact)
                    session._fact(MEDIA + identifier, verified)
                session.checkpoint("after_gemini_study_media", identifier)
            proof = verified
    if (
        proof.binding.submission_id != identifier
        or proof.binding.create_sha256 != bytes_digest(canonical_bytes(original))
        or proof.binding.status_sha256 != bytes_digest(canonical_bytes(status))
        or proof.binding.source_id != proof.index.source_id
        or proof.observed_members != proof.index.row_count
        or proof.observed_members > shard.member_count
    ):
        raise IntegrityError("Gemini study File evidence differs from its original Job")

    index_sha256 = bytes_digest(canonical_bytes(proof.index))
    if position is not None and (
        position.index_sha256 != index_sha256
        or position.source_id != proof.binding.source_id
        or position.submission_id != identifier
        or position.run_id != session.run_id
        or position.exhausted != (position.position == proof.index.row_count)
    ):
        raise IntegrityError("Gemini study cursor differs from its original File")
    if position is not None and position.exhausted:
        return
    if local is None:
        path = session.store._path(proof.media)
        if path is None:
            raise IntegrityError("Gemini study File media proof is unavailable")
        local = files.enter_context(
            open_regular_file(path, byte_length=proof.media.byte_length)
        )
    rows = local
    start = position.position if position else 0
    prefix = position.prefix_sha256 if position else None
    offset = position.media_offset if position else 0
    rows.seek(offset)
    for ordinal, row, next_prefix in iter_result_index(
        session.store, proof.index, position=start, prefix_sha256=prefix
    ):
        if session.io.result_rows >= session.io.options.max_result_rows:
            return
        session.io.physical_step()
        raw = rows.readline(session.transport.max_record_bytes + 1)
        if not raw.endswith(b"\n") or bytes_digest(raw[:-1]) != (
            row.original_sha256 or row.screened_sha256
        ):
            raise IntegrityError(
                "Gemini study retained File row differs from its index"
            )
        member = members.get(row.key)
        if member is None:
            raise IntegrityError("Gemini study File contains a foreign member")
        screened = session.transport.screen_member(
            raw[:-1],
            {row.key},
            replay=True,
            native_comparative=session.native_comparative,
        )
        if bytes_digest(screened[3]) != row.screened_sha256:
            raise IntegrityError(
                "Gemini study File screened evidence differs from its index"
            )
        dependency = prepared.dependency_for_request(member.request_uid)
        contract = _contract(prepared.spec, dependency.request, presentation_version=2)
        session.save_screened_member(
            member,
            submission,
            proof.binding.source_id,
            ordinal,
            raw[:-1],
            screened,
            dependency,
            contract,
            session.io.read_ready,
        )
        next_position = ordinal + 1
        if next_position == proof.index.row_count and rows.read(1):
            raise IntegrityError("Gemini study retained File contains additional rows")
        session._fact(
            SOURCE + identifier,
            GeminiStudyCursorV1(
                run_id=session.run_id,
                submission_id=identifier,
                source_id=proof.binding.source_id,
                position=next_position,
                index_sha256=index_sha256,
                prefix_sha256=next_prefix,
                exhausted=next_position == proof.index.row_count,
                media_offset=rows.tell(),
            ),
        )
        session.io.result_rows += 1
    if not proof.index.row_count:
        session._fact(
            SOURCE + identifier,
            GeminiStudyCursorV1(
                run_id=session.run_id,
                submission_id=identifier,
                source_id=proof.binding.source_id,
                position=0,
                index_sha256=index_sha256,
                prefix_sha256=semantic_digest(
                    "gemini-batch-index-origin-v1", proof.binding.source_id
                ),
                exhausted=True,
                media_offset=0,
            ),
        )
