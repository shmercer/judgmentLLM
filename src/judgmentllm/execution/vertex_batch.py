"""Vertex originals on the shared native Batch operation and member journal."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import httpx2

from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
    OpenAIBatchCollectionV1,
    VertexStudyExecutionContextV1,
    operation_receipt_model,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution._gemini_study_release import verified_release
from judgmentllm.execution.native_batch import (
    BatchSession,
    GeminiInvocationBudget,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError, SubmissionRecord
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    read_reference,
    rows,
    stopped,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import (
    owned_gemini_input,
    verified_gemini_study_members,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV21
from judgmentllm.providers._vertex_batch_adc import VertexBatchADC
from judgmentllm.providers.batch_protocol import BatchAdapter
from judgmentllm.providers.protocol import ParsedResponse, ProviderResponse
from judgmentllm.providers.vertex_batch import VertexBatchClient
from judgmentllm.providers.vertex_batch_response import parse_vertex_member
from judgmentllm.vertex_batch_evidence import (
    VertexBatchAuthorityV1,
    VertexBatchEvidenceError,
    VertexBatchPartition,
)
from judgmentllm.vertex_batch_models import (
    VertexBatchCreateReceiptV1,
    VertexBatchStatusV1,
    VertexBatchUploadReceiptV1,
    vertex_job_state,
)
from judgmentllm.vertex_batch_transport import configured_scope

if TYPE_CHECKING:
    from judgmentllm.execution.native_batch import Fault

_AUTHORITY = "vertex-batch-authority"
_PENDING = ("PENDING", "RUNNING")


def collection_summary(repository: Repository, run_id: str) -> OpenAIBatchCollectionV1:
    failed, pending = repository.connection.execute(
        "SELECT coalesce(sum(terminal_failure),0),coalesce(sum(NOT exhausted AND "
        "(NOT terminal_failure OR output_bound)),0) FROM ("
        "SELECT coalesce(json_extract(f.record_json,'$.job.state') IN "
        "('JOB_STATE_FAILED','JOB_STATE_PARTIALLY_SUCCEEDED','JOB_STATE_CANCELLED','JOB_STATE_EXPIRED') "
        "OR (json_extract(f.record_json,'$.job.state')='JOB_STATE_SUCCEEDED' "
        "AND json_extract(f.record_json,'$.job.output_sha256') IS NULL),0) terminal_failure, "
        "json_extract(f.record_json,'$.job.output_sha256') IS NOT NULL output_bound, "
        "EXISTS(SELECT 1 FROM batch_facts f "
        "WHERE f.run_id=s.run_id AND f.kind='cursor' AND f.entity_id='vertex-result:'||s.submission_id "
        "AND json_extract(f.record_json,'$.exhausted')=1) exhausted "
        "FROM submissions s LEFT JOIN batch_facts f ON f.fact_seq=(SELECT max(t.fact_seq) "
        "FROM batch_facts t WHERE t.run_id=s.run_id AND t.kind='status' AND t.entity_id=s.submission_id) "
        "WHERE s.run_id=? AND s.batch_uid IS NOT NULL "
        "AND s.certainty='accepted')",
        (run_id,),
    ).fetchone()
    codes = tuple(
        row[0]
        for row in repository.connection.execute(
            "SELECT DISTINCT CASE WHEN status='invalid' THEN 'row_invalid_output' "
            "ELSE 'row_provider_error' END FROM results WHERE run_id=? AND "
            "(status='invalid' OR json_extract(record_json,'$.error_kind')='provider_error') "
            "ORDER BY 1",
            (run_id,),
        )
    )
    return OpenAIBatchCollectionV1(
        failed_sources=failed, pending_sources=pending, codes=codes
    )


def _bigquery_pending(resource: Mapping[str, object]) -> bool:
    value = resource.get("status")
    return (
        isinstance(value, dict)
        and cast(dict[str, object], value).get("state") in _PENDING
    )


class VertexReceiptAdapter:
    """The shared journal uses this subset of the native adapter interface."""

    def __init__(self, context: VertexStudyExecutionContextV1):
        self.seal = context
        self.identity = context.service_id

    def context(self) -> VertexStudyExecutionContextV1:
        return self.seal

    def decode_receipt(
        self, raw: bytes, intent: BatchOperationIntentV1
    ) -> BatchOperationReceiptV1:
        model = operation_receipt_model(self.seal, intent.kind)
        receipt = model.model_validate_json(raw)
        if (
            raw != canonical_bytes(receipt)
            or intent.kind not in ("upload", "create")
            or intent.sequence != 1
            or intent.service_id != self.identity
            or receipt.outcome != "accepted"
            or (receipt.instance_id, receipt.intent_sha256)
            != (intent.instance_id, bytes_digest(canonical_bytes(intent)))
        ):
            raise IntegrityError(
                "Vertex Batch receipt differs from its original intent"
            )
        return receipt

    def parse(
        self, response: ProviderResponse, *, strict_output: bool = False
    ) -> ParsedResponse:
        return parse_vertex_member(response)


class VertexBatchSession(BatchSession):
    gemini_execution = True

    def __init__(
        self,
        run_id: str,
        root: Path,
        context: VertexStudyExecutionContextV1,
        budget: GeminiInvocationBudget,
        fault: Fault | None,
        http: httpx2.AsyncClient,
    ) -> None:
        super().__init__(
            run_id,
            root,
            cast(BatchAdapter, VertexReceiptAdapter(context)),
            budget,
            fault,
        )
        if (
            not isinstance(self.manifest, ExecutableRunManifestV21)
            or self.manifest.batch_context != context
        ):
            self.close()
            raise IntegrityError("Vertex Batch adapter differs from its original seal")
        self.context = context
        self.http = http
        self.io = budget
        self.status_model = VertexBatchStatusV1
        self.pending = False

    def __enter__(self) -> VertexBatchSession:
        return self

    def open_sources(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        self.budget.read_ready()
        self.prepared = open_prepared_run(
            self.run_id,
            store=self.root,
            spec=spec,
            use_frozen_snapshot=use_frozen_snapshot,
            _gemini_owner_token=self.token,
        )
        if self.prepared.manifest != self.manifest:
            raise IntegrityError("Vertex Batch seal changed during reopen")
        self.budget.read_ready()

    def guard(self) -> None:
        self.budget.read_ready()
        self.repository.require_owner(self.run_id, self.token)

    def _send_guard(self) -> None:
        self.guard()
        if stopped(self.repository, self.run_id):
            raise LifecycleError("validation", "Vertex Batch run has a local stop")

    async def authorize(self, *, submitting: bool) -> None:
        expected = self.context.scope()
        if configured_scope() != expected:
            raise LifecycleError(
                "validation", "Select the original Vertex Batch project and dataset"
            )
        prior = latest(
            self.repository,
            self.run_id,
            "cursor",
            _AUTHORITY,
            VertexBatchAuthorityV1,
            require_retained=True,
        )
        if prior is None and not submitting:
            raise LifecycleError(
                "validation", "Vertex Batch has no original submission authority"
            )
        self.adc = await self.budget.call(
            lambda: VertexBatchADC.discover(
                expected.runtime,
                expected.dataset,
                http=self.http,
                deadline=self.budget.deadline,
            )
        )
        current = self.adc.authority
        if current.scope_sha256 != expected.scope_sha256 or prior not in (
            None,
            current,
        ):
            raise LifecycleError(
                "validation", "Vertex Batch authority differs from the original run"
            )
        self.authority_sha256 = bytes_digest(canonical_bytes(current))
        if prior is None:
            if (
                self.repository.connection.execute(
                    "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1",
                    (self.run_id,),
                ).fetchone()
                is not None
            ):
                raise IntegrityError(
                    "Vertex Batch operation has no original ADC authority"
                )
            fact(
                self.repository, self.run_id, self.token, "cursor", _AUTHORITY, current
            )

    def client(self, shard: BatchShardV1) -> VertexBatchClient:
        partition = VertexBatchPartition(
            self.context.scope(),
            semantic_digest(
                "vertex-batch-partition-v1",
                [self.manifest_sha256, self.run_id, shard.shard_id],
            ),
            self.context.model,
            shard.member_count,
            shard.input.sha256,
            shard.input.byte_length,
            self.context.study_capacity,
        )
        return VertexBatchClient(
            partition,
            self.adc.authority,
            http=self.http,
            access=self.adc.access,
            deadline=self.budget.deadline,
            network_step=self.io.physical_step,
            receive_bytes=self.io.receive_bytes,
        )

    def _shards(self) -> Iterator[BatchShardV1]:
        return rows(
            self.repository, "batch_preparations", self.run_id, self.shard_model
        )

    def _operation(
        self,
        shard: BatchShardV1,
        kind: Literal["create", "upload"],
        payload_sha256: str,
    ) -> tuple[str, BatchOperationIntentV1 | None]:
        logical = semantic_digest(
            "batch-operation-logical-v1",
            [
                self.manifest_sha256,
                self.run_id,
                shard.shard_id,
                kind,
                self.adapter.identity,
            ],
        )
        record = self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? "
            "AND shard_id=? AND kind=?",
            (self.run_id, shard.shard_id, kind),
        ).fetchall()
        if not record:
            return logical, None
        if len(record) != 1:
            raise IntegrityError("Vertex Batch partition has repeated send intents")
        raw, digest = record[0]
        intent = BatchOperationIntentV1.model_validate_json(raw)
        encoded = canonical_bytes(intent)
        if (
            (
                intent.run_id,
                intent.manifest_sha256,
                intent.shard_id,
                intent.kind,
                intent.logical_id,
                intent.instance_id,
                intent.service_id,
                intent.payload_sha256,
            )
            != (
                self.run_id,
                self.manifest_sha256,
                shard.shard_id,
                kind,
                logical,
                semantic_digest("batch-operation-instance-v1", [logical, 1]),
                self.adapter.identity,
                payload_sha256,
            )
            or intent.sequence != 1
            or bytes_digest(encoded) != digest
            or self.store.read(self.repository.get_artifact(self.run_id, digest))
            != encoded
        ):
            raise IntegrityError(
                "Vertex Batch intent differs from the original partition"
            )
        return logical, intent

    def _recover_receipt(
        self, intent: BatchOperationIntentV1
    ) -> BatchOperationReceiptV1 | None:
        current = self.operation_receipt(intent)
        if current is None:
            current = read_reference(
                self.repository,
                self.run_id,
                self.receipt_reference(intent.instance_id),
                operation_receipt_model(self.context, intent.kind),
                bounded_reads=True,
            )
        if current is not None:
            self.adapter.decode_receipt(canonical_bytes(current), intent)
            existing = latest(
                self.repository,
                self.run_id,
                "operation",
                intent.instance_id,
                operation_receipt_model(self.context, intent.kind),
                require_retained=True,
            )
            if existing is None:
                self.guard()
                if intent.kind == "create":
                    self.assert_create_projection_consistent(intent, current)
                artifact = self.publish_receipt(intent, current)
                self.project_receipt(intent, current, artifact)
            elif existing != current:
                raise IntegrityError(
                    "Vertex Batch receipt conflicts with its projection"
                )
        return current

    def _verify_upload(
        self,
        shard: BatchShardV1,
        client: VertexBatchClient,
        receipt: BatchOperationReceiptV1 | None,
    ) -> VertexBatchUploadReceiptV1:
        if (
            not isinstance(receipt, VertexBatchUploadReceiptV1)
            or receipt.authority_sha256 != self.authority_sha256
            or receipt.remote_id != client.partition.load_id
            or (
                receipt.staging.operation_id,
                receipt.staging.payload_sha256,
                receipt.staging.byte_length,
                receipt.staging.table.rows,
            )
            != (
                client.partition.operation_id,
                shard.input.sha256,
                shard.input.byte_length,
                shard.member_count,
            )
        ):
            raise IntegrityError(
                "Vertex Batch load receipt differs from its sealed input"
            )
        return receipt

    async def _stage(
        self, shard: BatchShardV1, client: VertexBatchClient, *, submit: bool
    ) -> VertexBatchUploadReceiptV1 | None:
        logical, intent = self._operation(shard, "upload", shard.input.sha256)
        if (
            intent is not None
            and (receipt := self._recover_receipt(intent)) is not None
        ):
            return self._verify_upload(shard, client, receipt)
        if intent is None and not submit:
            return None
        prepared = self.prepared
        assert prepared is not None
        members = verified_gemini_study_members(prepared, shard, check=self.guard)
        load = await client.read_load() if intent is not None else None
        if load is None and submit:
            with owned_gemini_input(
                prepared, shard, members, check=self.guard
            ) as payload:
                if intent is None:
                    self._send_guard()
                    intent = self.register_intent(
                        shard, "upload", payload, None, logical, 1, None
                    )
                load = await client.stage_input(payload, guard=self._send_guard)
        if load is None or _bigquery_pending(load):
            self.pending = True
            return None
        assert intent is not None
        staged = await client.verify_input(
            load,
            expected_members={
                member.member_key: member.row_sha256 for member in members
            },
        )
        receipt = VertexBatchUploadReceiptV1(
            instance_id=intent.instance_id,
            intent_sha256=bytes_digest(canonical_bytes(intent)),
            outcome="accepted",
            remote_id=client.partition.load_id,
            authority_sha256=self.authority_sha256,
            staging=staged,
        )
        self.guard()
        self.accept_receipt(intent, receipt)
        return receipt

    async def _create(
        self,
        shard: BatchShardV1,
        client: VertexBatchClient,
        upload: VertexBatchUploadReceiptV1,
        *,
        submit: bool,
    ) -> None:
        body = canonical_bytes(client.partition.create_request())
        logical, intent = self._operation(shard, "create", bytes_digest(body))
        if submit or intent is not None:
            assert self.prepared is not None
            verified_gemini_study_members(self.prepared, shard, check=self.guard)
        if intent is not None:
            if self._recover_receipt(intent) is not None:
                return
            job = await client.recover_job()
        elif submit:
            self._send_guard()
            intent = self.register_intent(
                shard, "create", body, client.partition.load_id, logical, 1, None
            )
            job = await client.create_job(upload.staging, guard=self._send_guard)
        else:
            return
        if job is None:
            self.pending = True
            return
        remote = f"{client.partition.scope.job_parent}/batchPredictionJobs/{job.job_id}"
        receipt = VertexBatchCreateReceiptV1(
            instance_id=intent.instance_id,
            intent_sha256=bytes_digest(canonical_bytes(intent)),
            outcome="accepted",
            remote_id=remote,
            authority_sha256=self.authority_sha256,
            staging_sha256=bytes_digest(canonical_bytes(upload)),
            job=job,
        )
        self.assert_create_projection_consistent(intent, receipt)
        self.guard()
        self.accept_receipt(intent, receipt)

    async def recover_operations(self) -> None:
        unresolved = self.repository.connection.execute(
            "SELECT DISTINCT p.ordinal FROM batch_preparations p JOIN batch_operations o "
            "ON o.run_id=p.run_id AND o.shard_id=p.shard_id WHERE p.run_id=? "
            "AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.run_id=p.run_id "
            "AND s.batch_uid=p.shard_id AND s.certainty='accepted') ORDER BY p.ordinal",
            (self.run_id,),
        ).fetchall()
        for (ordinal,) in unresolved:
            (shard,) = rows(
                self.repository,
                "batch_preparations",
                self.run_id,
                self.shard_model,
                after=ordinal - 1,
                through=ordinal,
            )
            self.guard()
            client = self.client(shard)
            upload = await self._stage(shard, client, submit=False)
            if upload is not None:
                await self._create(shard, client, upload, submit=False)

    async def submit(self, *, retry_id: str | None = None) -> None:
        from judgmentllm.execution._gemini_study_retry import dispatch_shards

        if stopped(self.repository, self.run_id):
            return
        for shard, accepted in self.accepted_jobs():
            if not verified_release(
                self, shard, accepted, self.wait_status(accepted), vertex=True
            ):
                self.pending = True
                return
        manifest = self.manifest
        assert isinstance(manifest, ExecutableRunManifestV21)
        for shard in dispatch_shards(self.repository, manifest, retry_id):
            if self.accepted_submission(shard.shard_id) is not None:
                continue
            client = self.client(shard)
            await client.read_dataset()
            upload = await self._stage(shard, client, submit=True)
            if upload is not None:
                await self._create(shard, client, upload, submit=True)
            self.pending = True
            return

    def wait_create_receipt(
        self, shard: BatchShardV1, submission: SubmissionRecord
    ) -> VertexBatchCreateReceiptV1:
        client = self.client(shard)
        intent, receipt = self.accepted_create(submission)
        _, load_intent = self._operation(shard, "upload", shard.input.sha256)
        upload = self._verify_upload(
            shard, client, self.operation_receipt(load_intent) if load_intent else None
        )
        _, expected = self._operation(
            shard,
            "create",
            bytes_digest(canonical_bytes(client.partition.create_request())),
        )
        if (
            not isinstance(receipt, VertexBatchCreateReceiptV1)
            or expected != intent
            or intent.remote_id != client.partition.load_id
            or receipt.authority_sha256 != self.authority_sha256
            or receipt.staging_sha256 != bytes_digest(canonical_bytes(upload))
            or receipt.job.operation_id != client.partition.operation_id
            or receipt.remote_id
            != f"{client.partition.scope.job_parent}/batchPredictionJobs/{receipt.job.job_id}"
        ):
            raise IntegrityError(
                "Vertex Batch acceptance differs from its original partition"
            )
        return receipt

    async def poll_job(self, shard: BatchShardV1, submission: SubmissionRecord) -> bool:
        receipt = self.wait_create_receipt(shard, submission)
        previous = self.wait_status(submission)
        if previous is not None and not isinstance(previous, VertexBatchStatusV1):
            raise IntegrityError("Vertex Batch status has an incompatible receipt")
        client = self.client(shard)
        job = await client.read_job(receipt.job if previous is None else previous.job)
        state = vertex_job_state(job)
        assert receipt.remote_id is not None
        status = VertexBatchStatusV1(
            submission_id=submission.submission_id,
            remote_id=receipt.remote_id,
            state=state,
            job=job,
        )
        if (
            previous is not None
            and previous.job.end_time is not None
            and previous.job != job
        ):
            if (
                previous.job.output_sha256 is not None
                or previous.job.model_copy(update={"output_sha256": job.output_sha256})
                != job
            ):
                raise VertexBatchEvidenceError("Vertex Batch terminal state changed")
        self.guard()
        self.write_fact("status", submission.submission_id, status)
        return state != "running"

    def wait_sources(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: BatchStatusEvidenceV1,
    ) -> Literal["ready", "pending", "settled", "failed"]:
        from judgmentllm.execution._vertex_batch_results import SOURCE

        if not isinstance(status, VertexBatchStatusV1):
            raise IntegrityError("Vertex Batch status has an incompatible receipt")
        if status.job.end_time is None:
            return "pending"
        if status.job.output_sha256 is None:
            if vertex_job_state(status.job) == "completed":
                return "failed"
            return "settled"
        cursor = latest(
            self.repository,
            self.run_id,
            "cursor",
            SOURCE + submission.submission_id,
            BatchCursorV1,
            require_retained=True,
        )
        return "settled" if cursor is not None and cursor.exhausted else "ready"

    async def collect_wait_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        await self.collect()

    async def collect(self) -> None:
        from judgmentllm.execution._vertex_batch_results import collect_vertex_result

        for shard, submission in self.accepted_jobs():
            status = self.wait_status(submission)
            if status is None or status.state == "running":
                self.pending = True
                continue
            if not isinstance(status, VertexBatchStatusV1):
                raise IntegrityError(
                    "Vertex Batch result has an incompatible status receipt"
                )
            if self.wait_sources(shard, submission, status) != "ready":
                continue
            self.pending |= not await collect_vertex_result(
                self, shard, submission, status
            )
            if self.budget.waiting or self.pending:
                return
