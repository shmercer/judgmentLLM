"""Checked File and Batch operations for the configured Gemini Developer route."""

from __future__ import annotations

import hmac
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from tempfile import TemporaryFile
from typing import Literal

from judgmentllm._gemini_batch_wire import (
    BatchWireCleanupError,
    BatchWireError,
    BatchWirePending,
    acknowledged_resource,
    checked_file,
    checked_job,
)
from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchProviderPressureV1,
    BatchShardV1,
    GeminiStudyExecutionShardV1,
    operation_receipt_model,
)

# pyright: reportPrivateUsage=false
from judgmentllm.execution._batch_processing import (
    PRESSURE,
    ProviderProcessingPressure,
    require_processing_room,
    reserve_gemini_upload,
    reserve_processing,
    retain_provider_pressure,
)
from judgmentllm.execution._gemini_study_release import RELEASE
from judgmentllm.execution._gemini_study_retry import require_managed_retry_partition
from judgmentllm.execution._managed_gemini_cache import ManagedGeminiCacheSpool
from judgmentllm.execution.gemini_batch import (
    _CONFIGURED_BINDING,
    CARRIER,
    HTTP,
    GeminiBatchSession,
    configured_credential_binding,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    Fault,
    GeminiInvocationBudget,
    commit_managed_operation_receipt,
    original_operation_id,
    verify_operation_receipt,
)
from judgmentllm.gemini_batch_models import (
    CONFIGURED_DEVELOPER_ROUTE,
    GeminiBatchCarrierV1,
    GeminiBatchCreateReceiptV1,
    GeminiBatchCredentialBindingV1,
    GeminiBatchHTTPV1,
    GeminiBatchInputV1,
    GeminiStudyBatchInputV1,
)
from judgmentllm.gemini_transport import model_path
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    ManagedBatchDispatchV1,
    read_batch_dispatch,
    register_batch_approval,
    require_current_batch_approval,
    require_registered_batch_approval,
)
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
)
from judgmentllm.persistence.models import ArtifactIdentity, IntegrityError
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    read_registered_metadata,
    stopped,
)
from judgmentllm.preparation.batch import members_for, reconstruct_gemini_member
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV16,
    ExecutableRunManifestV20,
)
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.gemini_batch import GeminiBatchAdapter, create_body
from judgmentllm.storage import storage_write


class GeminiCreateDeferred(Exception):
    """No new create intent was admitted in the current wait window."""


class ManagedGeminiOperations:
    def can_advance_original(self) -> bool:
        # A short polling window should leave time to receive and commit a
        # create acknowledgement. This is an admission floor, not a deadline
        # extension or a guarantee that the provider will acknowledge in time.
        return self.dispatch != "advance" or self.budget.remaining() >= 3

    def __init__(
        self,
        owner: ManagedExecutor,
        transport: GeminiBatchAdapter,
        budget: GeminiInvocationBudget,
        manifest: ExecutableRunManifestV16,
        seal: str,
        fault: Fault | None,
        *,
        dispatch: Literal["submit", "advance", "retry"] | None,
    ) -> None:
        if (
            transport.route != CONFIGURED_DEVELOPER_ROUTE
            or manifest.expanded_file_route not in (None, transport.route)
            or transport.context() != manifest.batch_context
            or seal != bytes_digest(canonical_bytes(manifest))
        ):
            raise LifecycleError(
                "validation",
                "Gemini Developer Batch requires its original configured seal",
            )
        self.owner = owner
        self.transport = transport
        self.budget = budget
        self.manifest = manifest
        self.model = model_path(transport.context().model)
        self.seal = seal
        self.fault = fault
        self.dispatch: Literal["submit", "advance", "retry"] | None = dispatch
        run_id, token = owner.run_id, owner.owner.token
        with (
            owner.repository() as repository,
            repository.execution_transaction(run_id, token),
        ):
            binding = read_reference(
                repository, run_id, _CONFIGURED_BINDING, GeminiBatchCredentialBindingV1
            )
            carrier = latest(
                repository,
                run_id,
                "cursor",
                CARRIER,
                GeminiBatchCarrierV1,
                require_retained=True,
            )
            if (binding is None) != (carrier is None):
                raise IntegrityError("Managed Gemini credential evidence is incomplete")
            if carrier is None and (
                repository.connection.execute(
                    "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1", (run_id,)
                ).fetchone()
                is not None
            ):
                raise IntegrityError(
                    "Managed Gemini operation lacks its original account"
                )
            if carrier is None and dispatch in (None, "retry"):
                raise LifecycleError(
                    "validation", "Gemini Developer Batch has no configured submission"
                )
            if carrier is None and stopped(repository, run_id):
                raise LifecycleError(
                    "validation", "Managed Gemini Batch scheduling was stopped"
                )
            source, key = GeminiBatchSession._configured_key()
            checked = configured_credential_binding(
                run_id, seal, transport.identity, source, key, binding
            )
            credential_binding_sha256 = bytes_digest(canonical_bytes(checked))
            expected = GeminiBatchCarrierV1(
                run_id=run_id,
                manifest_sha256=seal,
                route=transport.route,
                carrier="configured_credential",
                credential_binding_sha256=credential_binding_sha256,
            )
            if carrier is None:
                put(repository, run_id, checked, reference=_CONFIGURED_BINDING)
                fact(repository, run_id, token, "cursor", CARRIER, expected)
            elif carrier != expected:
                raise IntegrityError(
                    "Managed Gemini carrier differs from the original submission"
                )
            self.carrier_sha256 = bytes_digest(canonical_bytes(expected))
            self.approval = ManagedBatchApprovalV1(
                run_id=run_id,
                catalog_generation_sha256=bytes_digest(repository.original_generation),
                manifest_sha256=seal,
                provider="gemini",
                endpoint=manifest.batch_context.endpoint,
                model=manifest.batch_context.model,
                service_id=transport.identity,
                provider_approval_sha256=self.carrier_sha256,
            )
            if carrier is None:
                register_batch_approval(repository, self.approval)
            else:
                require_registered_batch_approval(repository, self.approval)

        def check_original_credential() -> None:
            owner.require_live()
            current_source, current_key = GeminiBatchSession._configured_key()
            if current_source != source or not hmac.compare_digest(current_key, key):
                raise LifecycleError(
                    "validation",
                    "Configured Gemini credential differs from the original submission",
                )

        def check_credential() -> None:
            budget.read_ready()
            check_original_credential()

        transport._bind_live_key(key, check_credential)
        self._processing_key = key
        self.named_cache = (
            ManagedGeminiCacheSpool(
                owner,
                manifest,
                budget,
                credential_binding_sha256,
                key,
                check_original_credential,
            )
            if isinstance(manifest, ExecutableRunManifestV20)
            and manifest.gemini_cache_binding_version == 1
            else None
        )
        transport.bind(
            budget, self._diagnostic, file_version=manifest.gemini_file_version
        )

    def _diagnostic(self, record: GeminiBatchHTTPV1) -> str:
        record = record.model_copy(update={"carrier_sha256": self.carrier_sha256})
        run_id, token = self.owner.run_id, self.owner.owner.token
        with self.owner.repository() as repository:
            entity = HTTP + record.call_id + ":" + record.phase

            def publish() -> None:
                fact(repository, run_id, token, "cursor", entity, record)
                if (
                    isinstance(self.manifest, ExecutableRunManifestV20)
                    and self.manifest.original_admission is not None
                    and record.stage in ("start", "finalize", "create")
                    and record.phase == "completion"
                    and record.status == 429
                ):
                    retain_provider_pressure(
                        repository,
                        run_id,
                        token,
                        record.scope_id,
                        "create" if record.stage == "create" else "upload",
                    )

            digest = bytes_digest(canonical_bytes(record))
            if (
                repository.connection.execute(
                    "SELECT 1 FROM authority_reservations WHERE run_id=? AND operation_id=? AND remaining>0",
                    (run_id, record.scope_id),
                ).fetchone()
                is not None
            ):
                repository.record_reserved_fact(
                    ReservedEvidence(run_id, record.scope_id, digest, 8192),
                    token,
                    publish,
                )
            else:
                publish()
        if record.phase == "headers" and self.fault is not None:
            self.fault("after_gemini_batch_headers", record.scope_id)
        return digest

    def _read_operation(
        self,
        repository: AuthorityRepository,
        shard: BatchShardV1,
        kind: Literal["upload", "create"],
        uploaded: GeminiBatchInputV1 | None = None,
    ) -> tuple[BatchOperationIntentV1 | None, BatchOperationReceiptV1 | None]:
        run_id = self.owner.run_id
        entries = repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND shard_id=? AND kind=? LIMIT 2",
            (run_id, shard.shard_id, kind),
        ).fetchall()
        if not entries:
            return None, None
        raw, digest = entries[0]
        intent = BatchOperationIntentV1.model_validate_json(raw)
        file = uploaded.file if uploaded is not None else None
        logical, instance = original_operation_id(run_id, shard.shard_id, kind, file)
        payload_sha = (
            bytes_digest(create_body(uploaded.file))
            if uploaded is not None
            else self._upload_identity(repository, shard, intent.payload_sha256).sha256
        )
        if (
            len(entries) != 1
            or kind == "create"
            and uploaded is None
            or (intent.kind, intent.run_id, intent.shard_id, intent.sequence)
            != (kind, run_id, shard.shard_id, 1)
            or (
                intent.logical_id,
                intent.instance_id,
                intent.remote_id,
                intent.payload_sha256,
            )
            != (logical, instance, file, payload_sha)
            or (intent.manifest_sha256, intent.service_id)
            != (self.seal, self.transport.identity)
            or canonical_bytes(intent) != raw.encode()
            or read_registered_metadata(repository, run_id, digest) != raw.encode()
            or read_batch_dispatch(repository, intent).approval != self.approval
            or (read_batch_dispatch(repository, intent).action == "retry")
            != (shard.ordinal >= self.manifest.batch_shard_count)
        ):
            raise IntegrityError(
                "Managed Gemini operation differs from its original intent"
            )
        model = operation_receipt_model(shard.context, kind)
        receipt = read_reference(
            repository,
            run_id,
            BatchSession.receipt_reference(instance),
            model,
            registered=True,
        )
        projected = latest(
            repository, run_id, "operation", instance, model, require_retained=True
        )
        if projected != receipt:
            raise IntegrityError(
                "Managed Gemini operation lacks its original named receipt"
            )
        if receipt is not None:
            receipt = verify_operation_receipt(self.transport, intent, receipt)
            if kind == "create":
                self._bind_job(repository, receipt, shard=shard, uploaded=uploaded)
        return intent, receipt

    def _bind_job(
        self,
        repository: AuthorityRepository,
        receipt: BatchOperationReceiptV1,
        *,
        shard: BatchShardV1,
        uploaded: GeminiBatchInputV1 | None,
    ) -> None:
        if (
            not isinstance(receipt, GeminiBatchCreateReceiptV1)
            or uploaded is None
            or (
                receipt.input,
                receipt.model,
                receipt.member_count,
                receipt.carrier_sha256,
            )
            != (uploaded, self.model, shard.member_count, self.carrier_sha256)
            or repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND remote_id=? "
                "AND certainty='accepted' AND submission_id<>? LIMIT 1",
                (self.owner.run_id, receipt.remote_id, receipt.instance_id),
            ).fetchone()
            is not None
        ):
            raise IntegrityError("Managed Gemini Job lacks its original File binding")

    def original(
        self, shard: BatchShardV1
    ) -> tuple[GeminiBatchInputV1 | None, GeminiBatchCreateReceiptV1 | None, bool]:
        """Read the original operation receipts, leaving an unknown acceptance held."""
        with self.owner.repository(read_only=True) as repository:
            upload, receipt = self._read_operation(repository, shard, "upload")
            if upload is not None and receipt is None:
                return None, None, True
            uploaded = (
                self._upload_binding(repository, shard, upload, receipt)
                if upload is not None and receipt is not None
                else None
            )
            create, created = self._read_operation(
                repository, shard, "create", uploaded
            )
        if created is not None and not isinstance(created, GeminiBatchCreateReceiptV1):
            raise IntegrityError("Managed Gemini create receipt has an invalid type")
        return uploaded, created, create is not None and created is None

    def _upload_identity(
        self,
        repository: AuthorityRepository,
        shard: BatchShardV1,
        payload_sha256: str,
        *,
        require_window: bool = False,
    ) -> ArtifactIdentity:
        if self.named_cache is None:
            return shard.input
        return self.named_cache.read(
            repository, shard, payload_sha256, require_window=require_window
        )

    def _upload_binding(
        self,
        repository: AuthorityRepository,
        shard: BatchShardV1,
        upload: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
    ) -> GeminiBatchInputV1:
        model = (
            GeminiStudyBatchInputV1
            if isinstance(self.manifest, ExecutableRunManifestV20)
            else GeminiBatchInputV1
        )
        identity = self._upload_identity(repository, shard, upload.payload_sha256)
        return model.model_validate(
            dict(
                upload_intent=receipt.instance_id,
                upload_receipt=bytes_digest(canonical_bytes(receipt)),
                file=receipt.remote_id,
                sha256=identity.sha256,
                size=identity.byte_length,
            )
        )

    @contextmanager
    def _input(
        self, prepared: PreparedRun, shard: BatchShardV1
    ) -> Generator[BatchUpload]:
        with (
            storage_write(
                "staging the Gemini Batch upload",
                self.owner.root,
                required_bytes=shard.input.byte_length,
            ),
            TemporaryFile("w+b", buffering=0, dir=self.owner.root) as spool,
        ):
            digest = sha256()

            def write(piece: bytes) -> None:
                self.budget.read_ready()
                digest.update(piece)
                if spool.write(piece) != len(piece):
                    raise OSError(
                        "Managed Gemini Batch input spool write was incomplete"
                    )

            with (
                self.owner.repository(read_only=True) as repository,
                prepared.use_managed_repository(repository),
            ):
                if shard.input.relative_path is not None:
                    with repository.open_retained_artifact(
                        self.owner.run_id,
                        shard.input,
                        max_bytes=shard.input.byte_length,
                    ) as source:
                        while piece := source.read(65_536):
                            write(piece)
                else:
                    for member in members_for(prepared, shard.shard_id):
                        self.budget.read_ready()
                        dependency = prepared.dependency_for_request(member.request_uid)
                        write(
                            reconstruct_gemini_member(
                                prepared, member, dependency.request
                            ).row
                        )
            if (spool.tell(), digest.hexdigest()) != (
                shard.input.byte_length,
                shard.input.sha256,
            ):
                raise IntegrityError("Managed Gemini Batch input differs from its seal")
            spool.seek(0)
            yield BatchUpload(shard.input, spool)

    async def submit(
        self,
        prepared: PreparedRun,
        shard: BatchShardV1,
        uploaded: GeminiBatchInputV1 | None,
    ) -> GeminiBatchCreateReceiptV1:
        if self.dispatch is None:
            raise IntegrityError(
                "Managed Gemini Batch requires an explicit submit or wave advance"
            )
        if (
            isinstance(self.manifest, ExecutableRunManifestV20)
            and self.manifest.original_admission is not None
        ):
            if (
                not isinstance(shard, GeminiStudyExecutionShardV1)
                or shard.estimated_input_tokens is None
            ):
                raise IntegrityError("Gemini study job lacks its processing estimate")
            with self.owner.repository(read_only=True) as repository:
                require_processing_room(
                    repository,
                    self.owner.run_id,
                    provider="gemini",
                    key=self._processing_key,
                    model=self.model,
                    demand=shard.estimated_input_tokens,
                    capacity=self.manifest.execution.batch_capacity,
                    job_limit=None,
                )

        def verify_retry() -> None:
            with self.owner.repository(read_only=True) as repository:
                require_managed_retry_partition(
                    repository, self.approval, shard, check=self.budget.read_ready
                )

        if self.dispatch == "retry":
            verify_retry()
        if uploaded is None:
            self.transport._prepare_upload()
            if self.named_cache is None:
                with self._input(prepared, shard) as payload:
                    await self._send(shard, payload)
            else:
                async with self.named_cache.stage(
                    prepared,
                    shard,
                    verify_retry=verify_retry if self.dispatch == "retry" else None,
                ) as payload:
                    await self._send(shard, payload)
            with self.owner.repository(read_only=True) as repository:
                upload, file_receipt = self._read_operation(repository, shard, "upload")
                if upload is None or file_receipt is None:
                    raise IntegrityError(
                        "Gemini Batch File lacks its original upload receipt"
                    )
                uploaded = self._upload_binding(repository, shard, upload, file_receipt)
        await self.transport.metadata(
            "input",
            uploaded.upload_intent,
            uploaded.file,
            lambda raw: checked_file(
                raw,
                name=uploaded.file,
                source="UPLOADED",
                size=uploaded.size,
                digest=bytes.fromhex(uploaded.sha256),
            ),
        )
        if not self.can_advance_original():
            raise GeminiCreateDeferred
        receipt = await self._send(shard, uploaded)
        assert isinstance(receipt, GeminiBatchCreateReceiptV1)
        return receipt

    async def _send(
        self,
        shard: BatchShardV1,
        payload: BatchUpload | GeminiBatchInputV1,
    ) -> BatchOperationReceiptV1:
        action = self.dispatch
        if action is None:
            raise IntegrityError(
                "Managed Gemini Batch requires an explicit dispatch control"
            )
        self.budget.remaining()
        uploaded = payload if isinstance(payload, GeminiBatchInputV1) else None
        kind: Literal["create", "upload"] = (
            "create" if uploaded is not None else "upload"
        )
        if isinstance(payload, BatchUpload):
            body = payload.identity
            if self.named_cache is None and body != shard.input:
                raise IntegrityError(
                    "Managed Gemini upload differs from its sealed input"
                )
            reserve = 256 * 1024
        else:
            raw = create_body(payload.file)
            body = ArtifactStore.hash_only(
                bytes_digest(raw), len(raw), "application/json"
            )
            source_bytes = min(
                self.transport.max_source_bytes,
                shard.member_count * self.transport.max_record_bytes,
            )
            reserve = 2 * 1024**2 + shard.member_count * 256 * 1024
            reserve += source_bytes * (16 if self.manifest.capture == "full" else 4)
        run_id = self.owner.run_id
        remote = uploaded.file if uploaded is not None else None
        logical, instance = original_operation_id(run_id, shard.shard_id, kind, remote)
        intent = BatchOperationIntentV1(
            run_id=run_id,
            shard_id=shard.shard_id,
            kind=kind,
            sequence=1,
            logical_id=logical,
            instance_id=instance,
            manifest_sha256=self.seal,
            service_id=self.transport.identity,
            owner_token=self.owner.owner.token,
            remote_id=remote,
            payload_sha256=body.sha256,
        )

        def bind(
            repository: AuthorityRepository, admitted: BatchOperationIntentV1
        ) -> None:
            kept = repository.connection.execute(
                "SELECT record_json FROM batch_preparations WHERE run_id=? AND shard_id=?",
                (run_id, shard.shard_id),
            ).fetchone()
            if (
                kept is None
                or kept[0] != canonical_bytes(shard).decode()
                or admitted != intent
            ):
                raise IntegrityError(
                    "Managed Gemini dispatch lacks its sealed partition"
                )
            parallel = (
                isinstance(self.manifest, ExecutableRunManifestV20)
                and self.manifest.original_admission == "provider_capacity"
            )
            blocked = (
                repository.connection.execute(
                    "SELECT 1 FROM batch_preparations p WHERE p.run_id=? AND p.ordinal<? "
                    "AND NOT EXISTS (SELECT 1 FROM submissions s "
                    "WHERE s.run_id=p.run_id AND s.batch_uid=p.shard_id AND s.certainty='accepted') LIMIT 1",
                    (run_id, shard.ordinal),
                )
                if parallel
                else repository.connection.execute(
                    "SELECT 1 FROM batch_preparations p WHERE p.run_id=? AND p.ordinal<? "
                    "AND NOT EXISTS (SELECT 1 FROM submissions s JOIN batch_facts f "
                    "ON f.run_id=s.run_id AND f.kind='cursor' AND f.entity_id=?||s.submission_id "
                    "WHERE s.run_id=p.run_id AND s.batch_uid=p.shard_id AND s.certainty='accepted') LIMIT 1",
                    (run_id, shard.ordinal, RELEASE),
                )
            ).fetchone()
            if action == "retry":
                require_managed_retry_partition(
                    repository, self.approval, shard, check=self.budget.read_ready
                )
            elif (
                shard.ordinal >= self.manifest.batch_shard_count or blocked is not None
            ):
                raise IntegrityError(
                    "Managed Gemini original lacks its required predecessor evidence"
                )
            if kind == "upload" and body != self._upload_identity(
                repository, shard, body.sha256, require_window=True
            ):
                raise IntegrityError(
                    "Managed Gemini upload differs from its sealed input"
                )
            if parallel and kind == "upload":
                reserve_gemini_upload(
                    repository, intent, self._processing_key, body.byte_length
                )
            if uploaded is not None:
                upload, receipt = self._read_operation(repository, shard, "upload")
                if (
                    upload is None
                    or receipt is None
                    or uploaded
                    != self._upload_binding(repository, shard, upload, receipt)
                ):
                    raise IntegrityError(
                        "Managed Gemini create lacks its original upload"
                    )
                self._upload_identity(
                    repository, shard, uploaded.sha256, require_window=True
                )
                if parallel:
                    if not isinstance(shard, GeminiStudyExecutionShardV1):
                        raise IntegrityError(
                            "Gemini capacity requires a sealed study job"
                        )
                    if shard.estimated_input_tokens is None:
                        raise IntegrityError(
                            "Gemini study job lacks its processing estimate"
                        )
                    reserve_processing(
                        repository,
                        intent,
                        provider="gemini",
                        key=self._processing_key,
                        model=self.model,
                        demand=shard.estimated_input_tokens,
                        capacity=self.manifest.execution.batch_capacity,
                        job_limit=None,
                    )

        permit = self.owner.commit_batch_intent(
            intent,
            body,
            evidence_bytes=reserve,
            admission_limit=2**63 - 1,
            bind=bind,
            dispatch=ManagedBatchDispatchV1(
                approval=self.approval,
                action=action,
                intent_sha256=bytes_digest(canonical_bytes(intent)),
            ),
        )
        crossed = 0

        def guard() -> None:
            nonlocal crossed
            if crossed == 0:
                permit.consume(intent.instance_id)
            elif kind == "upload" and crossed == 1:
                # The same guarded transport admits exactly one start and one finalize.
                self.owner.require_live()
                require_current_batch_approval(self.approval)
            else:
                raise IntegrityError(
                    "Managed Gemini mutation exceeded its authorized substeps"
                )
            crossed += 1

        committed: BatchOperationReceiptV1 | None = None

        def acknowledge(raw: bytes) -> None:
            nonlocal committed
            self.budget.read_ready()
            if self.fault is not None:
                self.fault("after_batch_forward", intent.instance_id)
            fields: dict[str, object] = dict(
                instance_id=intent.instance_id,
                intent_sha256=bytes_digest(canonical_bytes(intent)),
                outcome="accepted",
            )
            if uploaded is None:
                fields["remote_id"] = acknowledged_resource(
                    raw,
                    "files",
                    size=body.byte_length,
                    digest=bytes.fromhex(body.sha256),
                )
            else:
                name = acknowledged_resource(raw, "batches")
                checked_job(
                    raw,
                    expected_name=name,
                    expected_model=self.model,
                    expected_input=uploaded.file,
                    count=shard.member_count,
                    acknowledgement=True,
                )
                fields.update(
                    remote_id=name,
                    model=self.model,
                    input=uploaded,
                    member_count=shard.member_count,
                    carrier_sha256=self.carrier_sha256,
                )
            receipt = operation_receipt_model(shard.context, kind).model_validate(
                fields
            )
            commit_managed_operation_receipt(
                self.owner,
                self.transport,
                intent,
                receipt,
                bind=partial(self._bind_job, shard=shard, uploaded=uploaded)
                if uploaded is not None
                else None,
            )
            committed = receipt
            if self.fault is not None:
                self.fault("after_gemini_managed_receipt", intent.instance_id)

        try:
            if isinstance(payload, BatchUpload):
                await self.transport.upload(
                    intent, payload, guard=guard, acknowledge=acknowledge
                )
            else:
                await self.transport.create(
                    intent,
                    self.model,
                    payload.file,
                    guard=guard,
                    acknowledge=acknowledge,
                )
        except BatchWireCleanupError:
            raise
        except (BatchWireError, BatchWirePending):
            with self.owner.repository(read_only=True) as repository:
                pressure = latest(
                    repository,
                    run_id,
                    "cursor",
                    PRESSURE + intent.instance_id,
                    BatchProviderPressureV1,
                    require_retained=True,
                )
            if (
                committed is None
                and pressure is not None
                and (pressure.operation_id, pressure.operation)
                == (intent.instance_id, intent.kind)
            ):
                raise ProviderProcessingPressure from None
            raise
        if committed is None:
            raise IntegrityError(
                "Managed Gemini Batch returned without a checked receipt"
            )
        return committed
