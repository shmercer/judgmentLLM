"""Second-stage Gemini Developer Batch sealing under the original owner."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Sequence
from contextlib import asynccontextmanager, closing, contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from itertools import islice
from tempfile import TemporaryFile

from judgmentllm.batch_models import BatchMemberV1, BatchShardV1
from judgmentllm.config import RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution.gemini_cache import (
    GeminiCacheCohort,
    GeminiCacheIntent,
    GeminiCacheLifetime,
    GeminiCachePlan,
    GeminiCacheReceipt,
    GeminiCacheUnresolved,
    RunOwnedGeminiCache,
    gemini_batch_cache_row,
    gemini_cache_generations,
    iter_original_gemini_caches,
    seal_gemini_cache_plan,
)
from judgmentllm.execution.native_batch import BudgetExhausted, GeminiInvocationBudget
from judgmentllm.gemini_transport import (
    GEMINI_BATCH_CACHE_DEFAULT_SECONDS,
    GEMINI_BATCH_CACHE_REQUIRED_SECONDS,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.batch import (
    reconstruct_gemini_member,
    verified_gemini_study_members,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV20
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.gemini import GeminiAdapter, GeminiRequestRejected
from judgmentllm.providers.protocol import SubmissionUncertain, TransportNotSubmitted
from judgmentllm.storage import storage_write

_FINAL_SPOOL_MEDIA = "application/vnd.judgmentllm.gemini-cache-batch+json"


class _Generation(EvidenceModel):
    cohort: GeminiCacheCohort
    intent_sha256: SHA256
    receipt_sha256: SHA256


class _FinalSpool(EvidenceModel):
    """A versioned exact File upload identity independent of its original plan."""

    shard_sha256: SHA256
    identity: ArtifactIdentity
    generations: tuple[_Generation, ...]


def _reference(shard: BatchShardV1, payload_sha256: str) -> str:
    return f"receipts/gemini-cache/batch-v1/{shard.shard_id}/{payload_sha256}.json"


def _shard_digest(shard: BatchShardV1) -> str:
    return semantic_digest("gemini-named-batch-science-v1", shard)


class ManagedGeminiCacheSpool:
    def __init__(
        self,
        owner: ManagedExecutor,
        manifest: ExecutableRunManifestV20,
        budget: GeminiInvocationBudget,
        credential_binding_sha256: str,
        key: str,
        check: Callable[[], None],
    ) -> None:
        self.owner = owner
        self.manifest = manifest
        self.budget = budget
        self.credential_binding_sha256 = credential_binding_sha256
        self.key = key
        self.check = check

    @contextmanager
    def _borrow(self) -> Generator[tuple[Repository, str]]:
        with self.owner.repository() as repository:
            yield repository, self.owner.owner.token

    def _plans(
        self,
        prepared: PreparedRun,
        shard: BatchShardV1,
        members: Iterable[BatchMemberV1],
    ) -> Generator[tuple[str, GeminiCachePlan, bytes]]:
        with (
            self.owner.repository(read_only=True) as repository,
            prepared.use_managed_repository(repository),
        ):
            for member in members:
                self.budget.read_ready()
                dependency = prepared.dependency_for_request(member.request_uid)
                compiled = reconstruct_gemini_member(
                    prepared, member, dependency.request
                )
                prefix = compiled.named_cache_prefix
                if prefix is None:
                    raise IntegrityError(
                        "Gemini Batch member lacks its named-cache prefix"
                    )
                cohort = GeminiCacheCohort(
                    run_id=self.owner.run_id,
                    manifest_sha256=prepared.manifest_sha256,
                    credential_binding_sha256=self.credential_binding_sha256,
                    model=self.manifest.batch_context.model,
                    prefix_sha256=prefix.prefix_sha256,
                    representation_sha256=semantic_digest(
                        "gemini-named-batch-user-text-prefix-v1", shard.context
                    ),
                )
                yield (
                    member.member_key,
                    seal_gemini_cache_plan(
                        cohort,
                        compiled.prompt.decode("utf-8"),
                        prefix,
                        compiled.payload,
                    ),
                    compiled.payload,
                )

    def _record_budget(self, row: bytes) -> int:
        if len(row) > self.manifest.batch_context.limits.max_record_bytes:
            raise IntegrityError("Gemini cache-bound Batch row exceeds its sealed cap")
        return len(row)

    async def _generation(
        self,
        cache: RunOwnedGeminiCache,
        adapter: GeminiAdapter,
        plan: GeminiCachePlan,
        ttl_seconds: int,
        max_creates: int | None,
        batch_retry_partition: str | None,
        verify_retry: Callable[[], None] | None,
    ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt]:
        required = GEMINI_BATCH_CACHE_REQUIRED_SECONDS

        def ready(_: GeminiCacheIntent) -> None:
            self.budget.remaining()
            # The cache create adds one step to start, finalize, metadata and create.
            if self.budget.options.max_io_steps - self.budget.steps < 5:
                raise BudgetExhausted

        intent, receipt = cache.reserve(
            plan,
            ttl_seconds=ttl_seconds,
            required_seconds=required,
            authorize_create=ready,
            max_creates=max_creates,
            batch_retry_partition=batch_retry_partition,
        )
        if receipt is not None:
            return intent, receipt

        async def forward() -> None:
            self.check()
            if verify_retry is not None:
                verify_retry()
            self.budget.physical_step()
            cache.arm_create(intent)

        try:
            async with asyncio.timeout_at(self.budget.deadline):
                ack = await adapter.create_named_cache(
                    plan, intent, authorize_forward=forward
                )
        except TimeoutError:
            raise BudgetExhausted from None
        except TransportNotSubmitted as error:
            if isinstance(error, GeminiRequestRejected):
                cache.record_rejection(intent)
            raise IntegrityError(
                "Gemini cache creation stopped before original Batch submission"
            ) from None
        except SubmissionUncertain:
            raise GeminiCacheUnresolved(
                "Original Gemini cache creation is unresolved. Possible charges remain."
            ) from None
        return intent, cache.record_acceptance(intent, ack, required_seconds=required)

    @asynccontextmanager
    async def stage(
        self,
        prepared: PreparedRun,
        shard: BatchShardV1,
        *,
        verify_retry: Callable[[], None] | None = None,
    ) -> AsyncGenerator[BatchUpload]:
        if not isinstance(prepared.spec, RunSpecV3):
            raise IntegrityError("Gemini named Batch requires its sealed specification")
        with (
            self.owner.repository(read_only=True) as repository,
            prepared.use_managed_repository(repository),
        ):
            members = verified_gemini_study_members(
                prepared, shard, check=self.budget.read_ready
            )
        limits = self.manifest.batch_context.limits
        upper_bytes = sum(
            self._record_budget(gemini_batch_cache_row(key, plan, original, None))
            for key, plan, original in self._plans(prepared, shard, members)
        )
        if upper_bytes > limits.max_input_bytes:
            raise IntegrityError(
                "Gemini cache-bound Batch File may exceed its sealed cap"
            )
        ttl_seconds = (
            prepared.spec.prompt.gemini_cache_ttl_seconds
            or GEMINI_BATCH_CACHE_DEFAULT_SECONDS
        )
        max_creates = prepared.spec.prompt.gemini_cache_max_creates
        cache = RunOwnedGeminiCache(self._borrow, self.check)
        adapter = GeminiAdapter(
            self.manifest.batch_context.endpoint, self.manifest.batch_context.model
        )
        adapter.original_live_credential.bind_original(self.key)
        generations: dict[str, tuple[GeminiCacheIntent, GeminiCacheReceipt]] = {}
        run_id = self.owner.run_id
        try:
            with (
                storage_write(
                    "staging the cache-bound Gemini Batch upload",
                    self.owner.root,
                    required_bytes=upper_bytes,
                ),
                TemporaryFile("w+b", buffering=0, dir=self.owner.root) as spool,
            ):
                digest = sha256()
                offset = 0
                while offset < len(members):
                    missing = None
                    with closing(
                        self._plans(prepared, shard, islice(members, offset, None))
                    ) as plans:
                        for key, plan, original in plans:
                            generation = generations.get(plan.cohort.identity)
                            if generation is None:
                                missing = plan
                                break
                            row = gemini_batch_cache_row(
                                key, plan, original, generation
                            )
                            size = self._record_budget(row)
                            digest.update(row)
                            if spool.write(row) != size:
                                raise OSError(
                                    "Gemini cache-bound Batch File write was incomplete"
                                )
                            offset += 1
                    if missing is not None:
                        # The managed read scope is released before owner writes or network I/O.
                        generations[missing.cohort.identity] = await self._generation(
                            cache,
                            adapter,
                            missing,
                            ttl_seconds,
                            max_creates,
                            shard.shard_id if verify_retry is not None else None,
                            verify_retry,
                        )
                if not 0 < spool.tell() <= upper_bytes:
                    raise IntegrityError(
                        "Gemini cache-bound Batch File exceeds its sealed cap"
                    )
                identity = ArtifactStore.hash_only(
                    digest.hexdigest(), spool.tell(), shard.input.media_type
                )
                binding = _FinalSpool(
                    shard_sha256=_shard_digest(shard),
                    identity=identity,
                    generations=tuple(
                        _Generation(
                            cohort=intent.cohort,
                            intent_sha256=intent.identity,
                            receipt_sha256=sha256(canonical_bytes(receipt)).hexdigest(),
                        )
                        for intent, receipt in generations.values()
                    ),
                )
                self.check()
                with (
                    self.owner.repository() as repository,
                    repository.execution_transaction(run_id, self.owner.owner.token),
                ):
                    store = repository.receipt_store(run_id)
                    record = store.put(
                        canonical_bytes(binding),
                        _FINAL_SPOOL_MEDIA,
                    )
                    store.publish_reference(record, _reference(shard, identity.sha256))
                    repository.register_artifact(run_id, record)
                spool.seek(0)
                yield BatchUpload(identity, spool)
        finally:
            await self.budget.close_reader(adapter)

    def read(
        self,
        repository: Repository,
        shard: BatchShardV1,
        payload_sha256: str,
        *,
        require_window: bool = False,
    ) -> ArtifactIdentity:
        return read_gemini_cache_spool(
            repository,
            self.manifest,
            shard,
            payload_sha256,
            self.credential_binding_sha256,
            require_window=require_window,
        )


def read_gemini_cache_spool(
    repository: Repository,
    manifest: ExecutableRunManifestV20,
    shard: BatchShardV1,
    payload_sha256: str,
    credential_binding_sha256: str,
    *,
    require_window: bool = False,
) -> ArtifactIdentity:
    """Read the exact final File binding without configuration or provider access."""
    return _read_gemini_cache_spool(
        repository,
        manifest,
        shard,
        payload_sha256,
        credential_binding_sha256,
        require_window=require_window,
    ).identity


def _read_gemini_cache_spool(
    repository: Repository,
    manifest: ExecutableRunManifestV20,
    shard: BatchShardV1,
    payload_sha256: str,
    credential_binding_sha256: str,
    *,
    require_window: bool = False,
) -> _FinalSpool:
    run_id = manifest.run_id
    store = repository.receipt_store(run_id)
    try:
        raw = store.read_reference(
            _reference(shard, payload_sha256),
            max_bytes=1024 + 1024 * shard.member_count,
        )
        record = _FinalSpool.model_validate_json(raw)
        retained = repository.get_registered_artifact(run_id, sha256(raw).hexdigest())
        if (
            raw != canonical_bytes(record)
            or (retained.media_type, retained.byte_length)
            != (_FINAL_SPOOL_MEDIA, len(raw))
            or record.shard_sha256 != _shard_digest(shard)
            or record.identity.sha256 != payload_sha256
            or record.identity.relative_path is not None
            or record.identity.media_type != shard.input.media_type
            or not 0
            < record.identity.byte_length
            <= manifest.batch_context.limits.max_input_bytes
            or not 0 < len(record.generations) <= shard.member_count
            or len({item.cohort.identity for item in record.generations})
            != len(record.generations)
        ):
            raise ValueError("Gemini Batch File binding differs")
    except (ValueError, FileNotFoundError):
        raise IntegrityError(
            "Managed Gemini upload lacks its exact final cache binding"
        ) from None
    manifest_sha256 = repository.get_manifest(run_id).artifact.sha256
    window = datetime.now(UTC).timestamp() + GEMINI_BATCH_CACHE_REQUIRED_SECONDS
    for item in record.generations:
        cohort = item.cohort
        if (
            cohort.run_id,
            cohort.manifest_sha256,
            cohort.credential_binding_sha256,
            cohort.model,
        ) != (
            run_id,
            manifest_sha256,
            credential_binding_sha256,
            manifest.batch_context.model,
        ):
            raise IntegrityError(
                "Gemini Batch File uses a cache outside its original scope"
            )
        for intent, candidate, _ in gemini_cache_generations(store, cohort):
            if intent.identity == item.intent_sha256:
                receipt = candidate
                break
        else:
            raise IntegrityError(
                "Gemini Batch File cache create identity was not found"
            )
        if (
            receipt is None
            or sha256(canonical_bytes(receipt)).hexdigest() != item.receipt_sha256
        ):
            raise IntegrityError("Gemini Batch File lacks its verified cache receipt")
        if require_window and receipt.expires_at <= window:
            raise GeminiCacheLifetime(
                "The original Gemini Batch File cache may expire during processing. "
                "Its original resource binding was preserved."
            )
    return record


def retry_cache_bindings(
    repository: Repository,
    manifest: ExecutableRunManifestV20,
    partitions: Sequence[BatchShardV1],
) -> tuple[int, int, int]:
    """Count bound, reused and unused resources without double-counting storage."""
    from judgmentllm.batch_models import BatchOperationIntentV1
    from judgmentllm.execution.gemini_batch import CARRIER
    from judgmentllm.gemini_batch_models import GeminiBatchCarrierV1
    from judgmentllm.persistence.native_batch import latest, read_registered_metadata

    run_id = manifest.run_id
    carrier = latest(
        repository,
        run_id,
        "cursor",
        CARRIER,
        GeminiBatchCarrierV1,
        require_retained=True,
    )
    owned_partitions = frozenset(shard.shard_id for shard in partitions)
    owned = {
        intent.identity
        for intent, receipt, _ in iter_original_gemini_caches(repository, run_id)
        if intent.batch_retry_partition in owned_partitions and receipt is not None
    }
    bound: set[str] = set()
    for shard in partitions:
        for (digest,) in repository.connection.execute(
            "SELECT intent_sha256 FROM batch_operations WHERE run_id=? AND shard_id=? AND kind='upload'",
            (run_id, shard.shard_id),
        ):
            intent = BatchOperationIntentV1.model_validate_json(
                read_registered_metadata(repository, run_id, digest)
            )
            if (
                carrier is None
                or carrier.credential_binding_sha256 is None
                or intent.shard_id != shard.shard_id
            ):
                raise IntegrityError(
                    "Gemini retry cache lacks its original carrier or partition."
                )
            binding = _read_gemini_cache_spool(
                repository,
                manifest,
                shard,
                intent.payload_sha256,
                carrier.credential_binding_sha256,
            )
            bound.update(generation.intent_sha256 for generation in binding.generations)
    return len(bound), len(bound - owned), len(owned - bound)
