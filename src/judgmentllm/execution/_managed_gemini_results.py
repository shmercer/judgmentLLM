"""Stream original Gemini Developer study Files into checked member admission."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from hashlib import sha256
from tempfile import TemporaryFile
from typing import BinaryIO, Literal

from judgmentllm._batch_progress import managed_collection_progress
from judgmentllm._gemini_batch_wire import BatchWireError, checked_generated_file
from judgmentllm.batch_models import BatchCursorV1, BatchResultExpiryV1, BatchShardV1
from judgmentllm.config import RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_file import DeveloperFileScan, StreamedFile
from judgmentllm.execution._gemini_batch_result_index import (
    GeminiBatchResultIndexV1,
    iter_result_index,
    write_result_index,
)
from judgmentllm.execution._gemini_study_file import (
    MEDIA,
    GeminiStudyCursorV1,
    GeminiStudyMediaV1,
)
from judgmentllm.execution._gemini_study_release import RELEASE
from judgmentllm.execution._managed_gemini_operations import ManagedGeminiOperations
from judgmentllm.execution.gemini_batch import FAILURE, SOURCE, read_gemini_job
from judgmentllm.execution.managed_batch_results import (
    BatchResultScope,
    commit_screened_batch_row,
)
from judgmentllm.execution.native_batch import BudgetExhausted, project_batch_finish
from judgmentllm.gemini_batch_models import (
    GeminiBatchCreateReceiptV1,
    GeminiBatchFailureV1,
    GeminiBatchJobV1,
    GeminiStudyBatchFileV1,
    GeminiStudyBatchJobV1,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import ArtifactIdentity, IntegrityError
from judgmentllm.persistence.native_batch import fact, latest, register
from judgmentllm.preparation.batch import (
    reconstruct_gemini_member,
    verified_gemini_study_members,
)
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.storage import storage_write
from judgmentllm.transport import _contract

# pyright: reportPrivateUsage=false


def record_job_fact(
    ops: ManagedGeminiOperations,
    job: str,
    entity: str,
    model: EvidenceModel,
    *,
    kind: str = "cursor",
) -> None:
    owner = ops.owner
    with owner.repository() as repository:

        def store() -> None:
            fact(repository, owner.run_id, owner.owner.token, kind, entity, model)

        repository.record_reserved_fact(
            ReservedEvidence(
                owner.run_id,
                job,
                semantic_digest("managed-gemini-job-fact-v1", [kind, entity, model]),
                16 * 1024 + 4 * len(canonical_bytes(model)),
            ),
            owner.owner.token,
            store,
        )


async def poll_gemini_job(
    ops: ManagedGeminiOperations,
    receipt: GeminiBatchCreateReceiptV1,
) -> GeminiBatchJobV1:
    job = receipt.instance_id
    with ops.owner.repository(read_only=True) as repository:
        previous = latest(
            repository,
            ops.owner.run_id,
            "status",
            job,
            GeminiStudyBatchJobV1,
            require_retained=True,
        )
    if previous is not None and previous.state != "running":
        return previous
    current = await read_gemini_job(ops.transport, GeminiStudyBatchJobV1, receipt)
    if current != previous:
        record_job_fact(ops, job, job, current, kind="status")
    return current


class _IndexPages:
    """Each page is bounded by the Gemini index writer and retained under the job reserve."""

    def __init__(
        self,
        ops: ManagedGeminiOperations,
        job: str,
        expected: GeminiBatchResultIndexV1 | None = None,
        *,
        scope: BatchResultScope | None = None,
    ) -> None:
        self.ops = ops
        self.job = job
        self.expected = iter(expected.pages) if expected is not None else None
        self.scope = scope

    def put_stream(self, pieces: Iterable[bytes], media_type: str) -> ArtifactIdentity:
        raw = b"".join(pieces)
        digest = bytes_digest(raw)
        identity = ArtifactIdentity(
            sha256=digest,
            byte_length=len(raw),
            media_type=media_type,
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        if self.expected is not None:
            page = next(self.expected, None)
            if page is None or page.artifact != identity:
                raise BatchWireError(
                    "Gemini study replay differs from its original File"
                )
            return identity
        return self.ops.owner.stage_retained_evidence(
            self.job, f"index/{digest}", identity, (raw,)
        )

    def read(self, identity: ArtifactIdentity, *, max_bytes: int) -> bytes:
        with (
            self.ops.owner.repository(read_only=True)
            if self.scope is None
            else nullcontext(self.scope.repository)
        ) as repository:
            return repository.read_retained_artifact(
                self.ops.owner.run_id, identity, max_bytes=max_bytes
            )


async def _scan_source(
    ops: ManagedGeminiOperations,
    shard: BatchShardV1,
    receipt: GeminiBatchCreateReceiptV1,
    status: GeminiBatchJobV1,
    keys: set[str],
    local: BinaryIO,
    expected: GeminiStudyMediaV1 | None,
) -> tuple[GeminiStudyMediaV1, BatchResultExpiryV1 | None]:
    budget, adapter = ops.budget, ops.transport
    job, output = receipt.instance_id, status.output_file
    assert output is not None

    async def current_job() -> GeminiBatchJobV1:
        return await read_gemini_job(adapter, GeminiStudyBatchJobV1, receipt)

    if await current_job() != status:
        raise BatchWireError("Gemini study Batch original Job changed")
    source_limit = min(
        adapter.max_source_bytes, shard.member_count * adapter.max_record_bytes
    )

    def check_metadata(raw: bytes):
        return checked_generated_file(raw, output, max_source_bytes=source_limit)

    metadata = await adapter.metadata("file", job, output, check_metadata)
    progress = managed_collection_progress()
    if progress is not None:
        progress.begin_source(job, metadata.size)
    if (
        metadata.size if metadata.size is not None else source_limit
    ) + 2 * adapter.context().max_control_bytes > budget.byte_limit - budget.bytes:
        raise BudgetExhausted
    created, terminal = (
        bytes_digest(canonical_bytes(receipt)),
        bytes_digest(canonical_bytes(status)),
    )
    binding = GeminiStudyBatchFileV1(
        submission_id=job,
        create_sha256=created,
        status_sha256=terminal,
        source_id=semantic_digest(
            "gemini-batch-study-source-v1", [created, terminal, metadata.size]
        ),
        name=output,
        size=metadata.size,
    )
    with (
        storage_write(
            "staging the Gemini Batch result file",
            ops.owner.root,
            required_bytes=2 * metadata.size if metadata.size is not None else None,
        ),
        TemporaryFile("w+b", buffering=0, dir=ops.owner.root) as scratch,
    ):
        spool = StreamedFile(
            scratch, adapter, diagnostics=False, source_limit=source_limit
        )
        scanner = DeveloperFileScan(
            adapter,
            budget,
            keys,
            version=3,
            native_comparative=ops.manifest.native_comparative,
            committed_rows=None,
            stage=spool.stage,
            record_count_limit=2 * shard.member_count,
            retain_terminal_codes=True,
        )

        def receive(piece: bytes) -> None:
            if spool.length + len(piece) > source_limit:
                raise BatchWireError(
                    "Gemini study result exceeds the sealed source limit"
                )
            spool.receive(piece, scanner.frame)
            if progress is not None:
                progress.receive(len(piece))

        await adapter.read(
            "media",
            job,
            output,
            size=metadata.size,
            provider_sha256=metadata.provider_sha256,
            consume=receive,
        )
        if (
            await adapter.metadata("file", job, output, check_metadata) != metadata
            or await current_job() != status
        ):
            raise BatchWireError("Gemini study File or original Job changed after EOF")
        spool.finish(scanner.frame)
        digest = sha256()
        for candidate in scanner.accepted_frames():
            budget.read_ready()
            raw = spool.checked_bytes(candidate.staged, candidate.row) + b"\n"
            if local.write(raw) != len(raw):
                raise OSError("Gemini study screened spool write was incomplete")
            digest.update(raw)
        media = ArtifactStore.hash_only(
            digest.hexdigest(), local.tell(), "application/x-ndjson"
        )
        index = write_result_index(
            _IndexPages(ops, job, expected.index if expected is not None else None),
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
        if ops.manifest.capture == "full":
            media = media.model_copy(
                update={"relative_path": f"objects/{media.sha256[:2]}/{media.sha256}"}
            )
            local.seek(0)
            ops.owner.stage_retained_evidence(
                job, "gemini-media", media, iter(lambda: local.read(65_536), b"")
            )
        proof = GeminiStudyMediaV1(
            binding=binding,
            media=media,
            wire_sha256=spool.digest.hexdigest() if exact else None,
            wire_bytes=spool.length,
            provider_sha256=metadata.provider_sha256 if exact else None,
            index=index,
            observed_members=index.row_count,
            incomplete=incomplete,
        )
        expiry = (
            BatchResultExpiryV1(
                remote_job_id=receipt.remote_id,
                file_id=output,
                expires_at=metadata.expires_at,
                basis="provider_file_metadata",
            )
            if metadata.expires_at is not None
            else None
        )
        return proof, expiry


def _initial_cursor(
    ops: ManagedGeminiOperations, proof: GeminiStudyMediaV1
) -> GeminiStudyCursorV1:
    source = proof.binding.source_id
    return GeminiStudyCursorV1(
        run_id=ops.owner.run_id,
        submission_id=proof.binding.submission_id,
        source_id=source,
        position=0,
        index_sha256=bytes_digest(canonical_bytes(proof.index)),
        prefix_sha256=semantic_digest("gemini-batch-index-origin-v1", source),
        exhausted=proof.index.row_count == 0,
        media_offset=0,
    )


def _publish_source(
    ops: ManagedGeminiOperations,
    proof: GeminiStudyMediaV1,
    cursor: GeminiStudyCursorV1,
    expiry: BatchResultExpiryV1 | None,
) -> None:
    owner = ops.owner
    run, token, job = owner.run_id, owner.owner.token, cursor.submission_id
    with owner.repository() as repository:

        def publish() -> None:
            for artifact in (
                proof.media,
                *(page.artifact for page in proof.index.pages),
            ):
                register(repository, run, artifact)
            fact(repository, run, token, "cursor", MEDIA + job, proof)
            fact(repository, run, token, "cursor", SOURCE + job, cursor)
            if expiry is not None:
                fact(
                    repository,
                    run,
                    token,
                    "cursor",
                    "result-expiry:" + proof.binding.source_id,
                    expiry,
                )

        repository.record_reserved_fact(
            ReservedEvidence(
                run,
                job,
                semantic_digest("managed-gemini-study-source-v1", proof),
                64 * 1024 + 32 * 1024 * len(proof.index.pages),
            ),
            token,
            publish,
        )
    if ops.fault is not None:
        ops.fault("after_gemini_study_media", job)


async def collect_gemini_study_file(
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    shard: BatchShardV1,
    receipt: GeminiBatchCreateReceiptV1,
    status: GeminiBatchJobV1,
) -> Literal["more", "released", "withheld"]:
    owner, budget = ops.owner, ops.budget
    run, job = owner.run_id, receipt.instance_id
    assert isinstance(prepared.spec, RunSpecV3)
    with (
        owner.snapshot_repository() as repository,
        prepared.use_managed_repository(repository),
    ):
        submission = repository.get_submission(run, job)
        if (submission.certainty, submission.batch_uid, submission.remote_id) != (
            "accepted",
            shard.shard_id,
            status.remote_id,
        ):
            raise IntegrityError("Managed Gemini result lacks its exact accepted Job")
        proof = latest(
            repository,
            run,
            "cursor",
            MEDIA + job,
            GeminiStudyMediaV1,
            require_retained=True,
        )
        cursor = latest(
            repository,
            run,
            "cursor",
            SOURCE + job,
            GeminiStudyCursorV1,
            require_retained=True,
        )
        if (proof is None) != (cursor is None):
            raise IntegrityError("Managed Gemini source lacks its checked cursor")
        if proof is not None and cursor is not None:
            _check_source(ops, shard, receipt, status, proof, cursor)
        members = {
            member.member_key: member
            for member in verified_gemini_study_members(
                prepared, shard, check=budget.read_ready
            )
        }
    if proof is not None and cursor is not None and cursor.exhausted:
        return _settle_job(ops, shard, proof, cursor)
    with (
        storage_write(
            "staging the screened Gemini Batch result file",
            owner.root,
            required_bytes=proof.media.byte_length
            if proof is not None and proof.media.relative_path is not None
            else None,
        ),
        TemporaryFile("w+b", buffering=0, dir=owner.root) as local,
        BatchResultScope(owner, budget) as scope,
    ):
        if proof is None or proof.media.relative_path is None:
            checked, expiry = await _scan_source(
                ops,
                shard,
                receipt,
                status,
                set(members),
                local,
                proof,
            )
            if proof is None:
                proof, cursor = checked, _initial_cursor(ops, checked)
                _publish_source(ops, proof, cursor, expiry)
            elif proof != checked:
                raise BatchWireError(
                    "Gemini study replay differs from its original File"
                )
        else:
            if scope.progress is not None:
                scope.progress.begin_source(job, proof.media.byte_length)
            with (
                owner.snapshot_repository() as repository,
                repository.open_retained_artifact(
                    run, proof.media, max_bytes=proof.media.byte_length
                ) as source,
            ):
                while piece := source.read(65_536):
                    budget.read_ready()
                    if local.write(piece) != len(piece):
                        raise OSError(
                            "Managed Gemini result spool write was incomplete"
                        )
                    if scope.progress is not None:
                        scope.progress.receive(len(piece))
        assert cursor is not None
        _check_source(ops, shard, receipt, status, proof, cursor)
        local.seek(cursor.media_offset)
        for position, row, next_prefix in iter_result_index(
            _IndexPages(ops, job, scope=scope),
            proof.index,
            position=cursor.position,
            prefix_sha256=cursor.prefix_sha256,
        ):
            if scope.at_limit:
                break
            budget.physical_step()
            raw = local.readline(ops.transport.max_record_bytes + 1)
            if not raw.endswith(b"\n") or bytes_digest(raw[:-1]) != (
                row.original_sha256 or row.screened_sha256
            ):
                raise IntegrityError(
                    "Managed Gemini File row differs from its checked index"
                )
            raw = raw[:-1]
            scope.start_row(len(raw))
            member = members.get(row.key)
            if member is None:
                raise IntegrityError("Managed Gemini File contains a foreign member")
            screened = ops.transport.screen_member(
                raw,
                {row.key},
                replay=True,
                native_comparative=ops.manifest.native_comparative,
            )
            if bytes_digest(screened[3]) != row.screened_sha256 or screened[4] != (
                row.original_sha256 is not None
            ):
                raise IntegrityError(
                    "Managed Gemini screened evidence differs from its index"
                )
            with prepared.use_managed_repository(scope.repository):
                dependency = prepared.dependency_for_request(member.request_uid)
                compiled = reconstruct_gemini_member(
                    prepared, member, dependency.request
                )
                if (bytes_digest(compiled.payload), bytes_digest(compiled.prompt)) != (
                    member.payload.sha256,
                    member.prompt.sha256,
                ):
                    raise IntegrityError(
                        "Managed Gemini member payload differs from its original request"
                    )
                contract = _contract(
                    prepared.spec, dependency.request, presentation_version=2
                )
            next_cursor = cursor.model_copy(
                update={
                    "position": position + 1,
                    "prefix_sha256": next_prefix,
                    "media_offset": local.tell(),
                    "exhausted": position + 1 == proof.index.row_count,
                }
            )
            if next_cursor.exhausted and local.read(1):
                raise IntegrityError(
                    "Managed Gemini retained File contains additional rows"
                )
            if ops.fault is not None:
                ops.fault("before_gemini_batch_cursor", job)
            commit_screened_batch_row(
                owner,
                ops.manifest,
                prepared.spec,
                member,
                dependency,
                ops.transport.parse(screened[1]),
                contract,
                submission,
                cursor,
                next_cursor,
                SOURCE + job,
                raw,
                screened,
                scope=scope,
            )
            cursor = next_cursor
    return _settle_job(ops, shard, proof, cursor) if cursor.exhausted else "more"


def _check_source(
    ops: ManagedGeminiOperations,
    shard: BatchShardV1,
    receipt: GeminiBatchCreateReceiptV1,
    status: GeminiBatchJobV1,
    proof: GeminiStudyMediaV1,
    cursor: GeminiStudyCursorV1,
) -> None:
    initial = _initial_cursor(ops, proof)
    if (
        (
            proof.binding.submission_id,
            proof.binding.name,
            proof.binding.create_sha256,
            proof.binding.status_sha256,
        )
        != (
            receipt.instance_id,
            status.output_file,
            bytes_digest(canonical_bytes(receipt)),
            bytes_digest(canonical_bytes(status)),
        )
        or proof.binding.source_id != proof.index.source_id
        or proof.observed_members != proof.index.row_count
        or proof.observed_members > shard.member_count
        or (cursor.run_id, cursor.submission_id, cursor.source_id, cursor.index_sha256)
        != (
            initial.run_id,
            initial.submission_id,
            initial.source_id,
            initial.index_sha256,
        )
        or not 0 <= cursor.position <= proof.index.row_count
        or cursor.exhausted != (cursor.position == proof.index.row_count)
        or not 0 <= cursor.media_offset <= proof.media.byte_length
        or (cursor.media_offset == proof.media.byte_length) != cursor.exhausted
    ):
        raise IntegrityError("Managed Gemini cursor differs from its original File")


def _settle_job(
    ops: ManagedGeminiOperations,
    shard: BatchShardV1,
    proof: GeminiStudyMediaV1,
    cursor: GeminiStudyCursorV1,
) -> Literal["released", "withheld"]:
    owner = ops.owner
    run, job = owner.run_id, cursor.submission_id
    with owner.repository() as repository:
        count = repository.connection.execute(
            "SELECT count(*) FROM batch_member_receipts r JOIN batch_prepared_members m "
            "ON r.run_id=m.run_id AND r.member_key=m.member_key AND r.attempt_id=m.attempt_id "
            "WHERE r.run_id=? AND r.submission_id=? AND m.shard_id=? "
            "AND json_extract(r.record_json,'$.source_id')=? "
            "AND EXISTS (SELECT 1 FROM results s WHERE s.run_id=r.run_id AND s.attempt_id=r.attempt_id)",
            (run, job, shard.shard_id, cursor.source_id),
        ).fetchone()[0]
        if not cursor.exhausted or count != proof.index.row_count:
            raise IntegrityError(
                "Managed Gemini EOF lacks its exact scientific member set"
            )
        released = not proof.incomplete and count == shard.member_count

        def finish() -> None:
            if released:
                release = BatchCursorV1.model_validate(
                    cursor.model_dump(include=set(BatchCursorV1.model_fields))
                )
                fact(
                    repository, run, owner.owner.token, "cursor", RELEASE + job, release
                )
            project_batch_finish(repository, run, owner.owner.token)
            repository.release_operation_capacity(run, job)

        repository.record_reserved_fact(
            ReservedEvidence(
                run,
                job,
                semantic_digest("managed-gemini-study-settlement-v1", cursor),
                64 * 1024,
            ),
            owner.owner.token,
            finish,
        )
        return "released" if released else "withheld"


def fail_gemini_source(ops: ManagedGeminiOperations, job: str) -> None:
    record_job_fact(
        ops,
        job,
        FAILURE + job,
        GeminiBatchFailureV1(submission_id=job, code="source_integrity"),
    )


def settle_gemini_terminal_job(
    ops: ManagedGeminiOperations,
    receipt: GeminiBatchCreateReceiptV1,
    status: GeminiBatchJobV1,
) -> None:
    """Release unused headroom for a verified terminal job with no result File."""
    owner = ops.owner
    run, job = owner.run_id, receipt.instance_id
    if (
        status.state not in ("failed", "cancelled")
        or status.output_file is not None
        or (
            status.submission_id,
            status.remote_id,
            status.model,
            status.input_file,
            status.member_count,
        )
        != (
            job,
            receipt.remote_id,
            receipt.model,
            receipt.input.file,
            receipt.member_count,
        )
    ):
        raise IntegrityError(
            "Managed Gemini terminal disposition differs from its accepted job"
        )
    with owner.repository() as repository:
        if (
            latest(
                repository,
                run,
                "status",
                job,
                GeminiStudyBatchJobV1,
                require_retained=True,
            )
            != status
        ):
            raise IntegrityError(
                "Managed Gemini terminal disposition lacks its original status"
            )
        repository.record_reserved_fact(
            ReservedEvidence(
                run,
                job,
                semantic_digest("managed-gemini-terminal-no-source-v1", status),
                64 * 1024,
            ),
            owner.owner.token,
            lambda: repository.release_operation_capacity(run, job),
        )
