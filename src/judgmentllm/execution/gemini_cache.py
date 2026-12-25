"""Run-owned Gemini named cache intents, exact bindings, and immutable receipts."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, TypeVar, cast

from pydantic import Field, model_validator

from judgmentllm.batch_models import GeminiCacheUsageV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_transport import model_path
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    ManagedSchedulingStopped,
    OwnershipError,
)
from judgmentllm.persistence.receipt_store import ReceiptReader, ReceiptWriter
from judgmentllm.persistence.repository import Repository
from judgmentllm.production_transport import CachePrefixV1, split_cache_blocks
from judgmentllm.providers.protocol import TransportNotSubmitted

_RECORD_BYTES = 16_384
_RESOURCE = re.compile(r"cachedContents/[A-Za-z0-9_-]{1,200}")
_MEDIA = "application/vnd.judgmentllm.gemini-cache+json"
_INTENT_MEDIA = "application/vnd.judgmentllm.gemini-cache-intent+json"
_CREATE_RECEIPT_BYTES = 65_536
_COHORT_NAME = re.compile(r"[0-9a-f]{64}")
_INTENT_NAME = re.compile(r"[1-9][0-9]*-intent\.json")
_Record = TypeVar("_Record", bound=EvidenceModel)


class GeminiCacheUnresolved(IntegrityError):
    """An original create may have incurred a charge and must remain fenced."""


class GeminiCacheLifetime(IntegrityError):
    """A resource is not suitable for the requested dispatch window."""


class GeminiCacheCreateLimit(GeminiCacheLifetime):
    """The count of checked cache creation intents reached the sealed cap."""

    def __init__(self, limit: int):
        self.limit = limit
        super().__init__("The saved run's Gemini cache creation limit is exhausted.")


def gemini_cache_intent_count(repository: Repository, run_id: str) -> int:
    return int(
        repository.connection.execute(
            "SELECT count(*) FROM artifacts WHERE run_id=? AND media_type=?",
            (run_id, _INTENT_MEDIA),
        ).fetchone()[0]
    )


class GeminiCacheCohort(EvidenceModel):
    run_id: ID
    manifest_sha256: SHA256
    credential_binding_sha256: SHA256
    model: ID
    prefix_sha256: SHA256
    representation_sha256: SHA256

    @property
    def identity(self) -> str:
        return semantic_digest("gemini-run-cache-cohort-v1", self)


class GeminiCacheIntent(EvidenceModel):
    cohort: GeminiCacheCohort
    generation: int = Field(gt=0)
    ttl_seconds: int = Field(gt=0)
    payload_sha256: SHA256
    forwarding_version: Literal[1] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    batch_retry_partition: ID | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def identity(self) -> str:
        return semantic_digest("gemini-cache-create-v1", self)


class GeminiCacheReceipt(EvidenceModel):
    intent_sha256: SHA256
    remote_id: str = Field(pattern=r"^cachedContents/[A-Za-z0-9_-]{1,200}$")
    created_at: int = Field(ge=0)
    expires_at: int = Field(gt=0)
    total_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def valid_lifetime(self) -> GeminiCacheReceipt:
        if self.created_at >= self.expires_at:
            raise ValueError("Cached resource expiry must follow creation.")
        return self

    @property
    def storage_token_seconds(self) -> int | None:
        if self.total_tokens is None:
            return None
        return self.total_tokens * (self.expires_at - self.created_at)


class _CreatePhase(EvidenceModel):
    intent_sha256: SHA256


class GeminiCacheDispatchBinding(EvidenceModel):
    dispatch_sha256: SHA256
    original_payload_sha256: SHA256
    cache_create_sha256: SHA256
    cache_receipt_sha256: SHA256
    final_payload_sha256: SHA256
    final_payload_bytes: int = Field(gt=0)


class _LiveCacheSelection(EvidenceModel):
    dispatch_sha256: SHA256
    original_payload_sha256: SHA256
    generation: int = Field(gt=0)
    intent_sha256: SHA256
    predecessor_sha256: SHA256 | None


@dataclass(frozen=True)
class GeminiCachePlan:
    cohort: GeminiCacheCohort
    original_payload_sha256: str
    prefix: str = field(repr=False)
    suffix: str = field(repr=False)

    def create_body(self, ttl_seconds: int) -> bytes:
        return _json_wire(
            {
                "model": model_path(self.cohort.model),
                "ttl": f"{ttl_seconds}s",
                "contents": _user_contents(self.prefix),
            }
        )


def _json_wire(value: dict[str, object]) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False).encode("utf-8")


def _user_contents(text: str) -> list[dict[str, object]]:
    return [{"parts": [{"text": text}], "role": "user"}]


def _object(raw: bytes) -> dict[str, object]:
    from judgmentllm.output_contracts import decode_assessment_output

    try:
        value = decode_assessment_output(raw)
    except (UnicodeError, ValueError, TypeError):
        raise IntegrityError("Gemini cache wire object is invalid.") from None
    if not isinstance(value, dict):
        raise IntegrityError("Gemini cache wire object is invalid.")
    return cast(dict[str, object], value)


def seal_gemini_cache_plan(
    cohort: GeminiCacheCohort, prompt: str, boundary: CachePrefixV1, original: bytes
) -> GeminiCachePlan:
    """Keep the original scientific prompt exact and use its protected boundary."""
    prefix, suffix = split_cache_blocks(prompt, (boundary,))
    payload = _object(original)
    if (
        cohort.prefix_sha256 != boundary.prefix_sha256
        or payload.get("contents") != _user_contents(prompt)
        or set(payload) - {"contents", "generationConfig", "serviceTier"}
    ):
        raise IntegrityError(
            "Gemini cache plan differs from the exact scientific request."
        )
    return GeminiCachePlan(cohort, bytes_digest(original), prefix, suffix)


def bind_gemini_cache_wire(
    plan: GeminiCachePlan,
    original: bytes,
    intent: GeminiCacheIntent,
    receipt: GeminiCacheReceipt,
) -> bytes:
    """Return the final exact GenerateContent wire bytes for this generation."""
    if (
        bytes_digest(original) != plan.original_payload_sha256
        or intent.cohort != plan.cohort
        or receipt.intent_sha256 != intent.identity
    ):
        raise IntegrityError("Gemini request differs from its original cache binding.")
    return _named_request(plan, original, receipt.remote_id)


def _named_request(plan: GeminiCachePlan, original: bytes, resource: str) -> bytes:
    values = _object(original)
    if (
        values.get("contents") != _user_contents(plan.prefix + plan.suffix)
        or bytes_digest(plan.prefix.encode("utf-8")) != plan.cohort.prefix_sha256
        or "cachedContent" in values
    ):
        raise IntegrityError("Gemini request differs from its sealed cache plan.")
    del values["contents"]
    return _json_wire(
        {
            "contents": _user_contents(plan.suffix),
            "cachedContent": resource,
            **values,
        }
    )


def gemini_batch_cache_row(
    member_key: str,
    plan: GeminiCachePlan,
    original: bytes,
    generation: tuple[GeminiCacheIntent, GeminiCacheReceipt] | None,
) -> bytes:
    """With no generation, measure the longest accepted resource encoding."""
    body = (
        bind_gemini_cache_wire(plan, original, *generation)
        if generation is not None
        else _named_request(plan, original, "cachedContents/" + "A" * 200)
    )
    return b'{"key":"' + member_key.encode("ascii") + b'","request":' + body + b"}\n"


def _epoch(value: object) -> int:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("Gemini cache timestamp is invalid.")
    return int(datetime.fromisoformat(value[:-1] + "+00:00").timestamp())


def _create_receipt(intent: GeminiCacheIntent, raw: bytes) -> GeminiCacheReceipt:
    if len(raw) > _CREATE_RECEIPT_BYTES:
        raise GeminiCacheUnresolved("Gemini cache acknowledgment exceeds its bound.")
    try:
        value = _object(raw)
        resource = value.get("name")
        usage = value.get("usageMetadata")
        if (
            not isinstance(resource, str)
            or _RESOURCE.fullmatch(resource) is None
            or value.get("model") != model_path(intent.cohort.model)
        ):
            raise ValueError("Gemini cache fields differ.")
        tokens = (
            cast(dict[str, object], usage).get("totalTokenCount")
            if isinstance(usage, dict)
            else None
        )
        return GeminiCacheReceipt(
            intent_sha256=intent.identity,
            remote_id=resource,
            created_at=_epoch(value.get("createTime")),
            expires_at=_epoch(value.get("expireTime")),
            total_tokens=tokens
            if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0
            else None,
        )
    except (IntegrityError, ValueError, TypeError, OverflowError, OSError):
        raise GeminiCacheUnresolved(
            "Gemini cache creation could not be verified. Possible charges remain unresolved."
        ) from None


def _ref(cohort: GeminiCacheCohort, generation: int, suffix: str) -> str:
    return f"receipts/gemini-cache/{cohort.identity}/{generation}-{suffix}.json"


def _read(store: ReceiptReader, path: str, schema: type[_Record]) -> _Record | None:
    try:
        raw = store.read_reference(path, max_bytes=_RECORD_BYTES)
    except FileNotFoundError:
        return None
    try:
        result = schema.model_validate_json(raw)
        if canonical_bytes(result) != raw:
            raise ValueError("Noncanonical cache record.")
        return result
    except ValueError:
        raise IntegrityError("Gemini cache generation record differs.") from None


def _publish(store: ReceiptWriter[object], name: str, record: EvidenceModel) -> None:
    store.publish_reference(store.put(canonical_bytes(record), _MEDIA), name)


def gemini_cache_generations(
    store: ReceiptReader, cohort: GeminiCacheCohort
) -> Iterator[tuple[GeminiCacheIntent, GeminiCacheReceipt | None, bool]]:
    """Read each generation once, including unresolved or rejected attempts."""
    generation = 1
    while intent := _read(store, _ref(cohort, generation, "intent"), GeminiCacheIntent):
        receipt = _read(store, _ref(cohort, generation, "accepted"), GeminiCacheReceipt)
        rejection = _read(store, _ref(cohort, generation, "rejected"), _CreatePhase)
        if (
            intent.cohort != cohort
            or intent.generation != generation
            or receipt is not None
            and receipt.intent_sha256 != intent.identity
            or rejection is not None
            and rejection.intent_sha256 != intent.identity
            or receipt is not None
            and rejection is not None
        ):
            raise IntegrityError("Gemini cache generation identity conflicts.")
        yield intent, receipt, rejection is not None
        if receipt is None and rejection is None:
            return
        generation += 1


def _create_phase(store: ReceiptReader, intent: GeminiCacheIntent, phase: str) -> bool:
    record = _read(store, _ref(intent.cohort, intent.generation, phase), _CreatePhase)
    if record is not None and record.intent_sha256 != intent.identity:
        raise IntegrityError("Gemini cache create boundary differs from its intent.")
    return record is not None


def _registered(repository: Repository, intent: GeminiCacheIntent) -> bool:
    return (
        repository.connection.execute(
            "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=? AND media_type=?",
            (
                intent.cohort.run_id,
                bytes_digest(canonical_bytes(intent)),
                _INTENT_MEDIA,
            ),
        ).fetchone()
        is not None
    )


def _create_unsent(
    repository: Repository, store: ReceiptReader, intent: GeminiCacheIntent
) -> bool:
    if _create_phase(store, intent, "forward"):
        return False
    if intent.forwarding_version == 1 or _create_phase(store, intent, "legacy-unsent"):
        return True
    # The old executor could forward only after registration committed.
    return not _registered(repository, intent)


def iter_original_gemini_caches(
    repository: Repository, run_id: str
) -> Iterator[tuple[GeminiCacheIntent, GeminiCacheReceipt | None, bool]]:
    """Discover validated run-owned cache generations for credential-free status."""
    rows = repository.connection.execute(
        "SELECT sha256,byte_length,media_type,relative_path FROM artifacts "
        "WHERE run_id=? AND media_type=? ORDER BY sha256",
        (run_id, _INTENT_MEDIA),
    )
    cohorts: dict[str, GeminiCacheCohort] = {}
    manifest = repository.get_run(run_id).manifest_sha256
    if manifest is None:
        return
    store = repository.receipt_store(run_id)

    def add_cohort(intent: GeminiCacheIntent) -> None:
        cohort = intent.cohort
        if cohort.run_id != run_id or cohort.manifest_sha256 != manifest:
            raise IntegrityError("Gemini cache intent differs from its original run.")
        cohorts[cohort.identity] = cohort

    for row in rows:
        artifact = ArtifactIdentity.model_validate(dict(row))
        raw = repository.read_retained_artifact(
            run_id, artifact, max_bytes=_RECORD_BYTES
        )
        try:
            intent = GeminiCacheIntent.model_validate_json(raw)
            if canonical_bytes(intent) != raw:
                raise ValueError("Noncanonical Gemini cache intent.")
        except ValueError:
            raise IntegrityError("Registered Gemini cache intent is invalid.") from None
        if (
            _read(
                store,
                _ref(intent.cohort, intent.generation, "intent"),
                GeminiCacheIntent,
            )
            != intent
        ):
            raise IntegrityError(
                "Registered Gemini cache intent lacks its original reference."
            )
        add_cohort(intent)
    # Filesystem references are durable before their SQLite registration commits.
    # Inspect their original namespace even when that transaction was interrupted.
    if isinstance(store, ArtifactStore):
        directory = store.reference_path("receipts/gemini-cache")
        if directory.exists():
            for folder in directory.iterdir():
                if not _COHORT_NAME.fullmatch(folder.name):
                    continue
                first = store.reference_path(
                    f"receipts/gemini-cache/{folder.name}/1-intent.json"
                )
                intent = _read(
                    store, first.relative_to(store.root).as_posix(), GeminiCacheIntent
                )
                if intent is not None:
                    if intent.cohort.identity != folder.name or intent.generation != 1:
                        raise IntegrityError(
                            "Gemini cache namespace differs from its cohort."
                        )
                    add_cohort(intent)
                elif any(
                    _INTENT_NAME.fullmatch(item.name) for item in folder.iterdir()
                ):
                    raise IntegrityError(
                        "Gemini cache generation sequence is incomplete."
                    )
    for cohort in cohorts.values():
        yield from gemini_cache_generations(store, cohort)


def gemini_cache_usage(
    repository: Repository,
    run_id: str,
    *,
    retry_partitions: tuple[str, ...] | None = None,
) -> GeminiCacheUsageV1 | None:
    """Aggregate each confirmed named resource once, including prior generations."""
    creates = unresolved = rejected = unsent = reported = prefix_tokens = storage = 0
    resources: set[str] = set()
    store = repository.receipt_store(run_id)
    for intent, receipt, was_rejected in iter_original_gemini_caches(
        repository, run_id
    ):
        if (
            retry_partitions is not None
            and intent.batch_retry_partition not in retry_partitions
        ):
            continue
        creates += 1
        if receipt is None:
            if was_rejected:
                rejected += 1
            elif _create_unsent(repository, store, intent):
                unsent += 1
            else:
                unresolved += 1
            continue
        if receipt.remote_id in resources:
            continue
        resources.add(receipt.remote_id)
        if receipt.total_tokens is not None:
            reported += 1
            prefix_tokens += receipt.total_tokens
            assert receipt.storage_token_seconds is not None
            storage += receipt.storage_token_seconds
    if not creates:
        return None
    return GeminiCacheUsageV1(
        create_intents=creates,
        confirmed_resources=len(resources),
        unresolved_creates=unresolved,
        rejected_creates=rejected,
        unsent_creates=unsent,
        resources_with_usage=reported,
        confirmed_prefix_tokens=prefix_tokens if reported else None,
        estimated_storage_token_seconds=storage if reported else None,
    )


class RunOwnedGeminiCache:
    """Coordinate a create under the caller's original run lock and authority.

    The route supplies checked repository/owner access, live ownership and
    credential validation, and the protected SDK forwarding boundary. That
    boundary must check outbound bytes and screen acknowledgment privacy.
    """

    def __init__(
        self,
        borrow: Callable[[], AbstractContextManager[tuple[Repository, str]]],
        require_live: Callable[[], None],
    ) -> None:
        self._borrow = borrow
        self._require_live = require_live

    @contextmanager
    def _local(
        self, cohort: GeminiCacheCohort
    ) -> Generator[tuple[Repository, ReceiptWriter[object]]]:
        self._require_live()
        with (
            self._borrow() as (repository, token),
            repository.execution_transaction(cohort.run_id, token),
        ):
            if (
                repository.get_manifest(cohort.run_id).artifact.sha256
                != cohort.manifest_sha256
            ):
                raise IntegrityError("Gemini cache requires the original sealed run.")
            yield repository, repository.receipt_store(cohort.run_id)

    @staticmethod
    def _live_generation(
        store: ReceiptWriter[object],
        plan: GeminiCachePlan,
        generations: tuple[
            tuple[GeminiCacheIntent, GeminiCacheReceipt | None, bool], ...
        ],
        dispatch: str,
        required_seconds: int,
        now: Callable[[], datetime],
        create: Callable[[], GeminiCacheIntent],
        resume_unsent: Callable[[GeminiCacheIntent], None],
    ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt | None]:
        """Pin one pre-bind successor per physical dispatch under the cache fence."""
        root = f"receipts/gemini-cache/live-selection/{dispatch}"
        binding = _read(
            store,
            f"receipts/gemini-cache/dispatch/{dispatch}.json",
            GeminiCacheDispatchBinding,
        )

        def usable(intent: GeminiCacheIntent, receipt: GeminiCacheReceipt) -> bool:
            if receipt.expires_at - receipt.created_at > intent.ttl_seconds:
                raise GeminiCacheLifetime(
                    "The existing Gemini cache exceeds its sealed lifetime."
                )
            return receipt.expires_at > now().timestamp() + required_seconds

        if binding is not None:
            if (
                binding.dispatch_sha256 != dispatch
                or binding.original_payload_sha256 != plan.original_payload_sha256
            ):
                raise IntegrityError(
                    "The Gemini cache binding differs from its saved dispatch."
                )
            for intent, receipt, _ in generations:
                if (
                    receipt is not None
                    and intent.batch_retry_partition is None
                    and intent.identity == binding.cache_create_sha256
                    and bytes_digest(canonical_bytes(receipt))
                    == binding.cache_receipt_sha256
                    and usable(intent, receipt)
                ):
                    return intent, receipt
            raise GeminiCacheLifetime(
                "The bound Gemini cache lacks its required lifetime."
            )

        initial = _read(store, f"{root}/initial.json", _LiveCacheSelection)
        successor = _read(store, f"{root}/successor.json", _LiveCacheSelection)

        def select(
            intent: GeminiCacheIntent, predecessor: GeminiCacheIntent | None = None
        ) -> _LiveCacheSelection:
            choice = _LiveCacheSelection(
                dispatch_sha256=dispatch,
                original_payload_sha256=plan.original_payload_sha256,
                generation=intent.generation,
                intent_sha256=intent.identity,
                predecessor_sha256=predecessor.identity if predecessor else None,
            )
            name = "successor" if predecessor is not None else "initial"
            _publish(store, f"{root}/{name}.json", choice)
            return choice

        def checked(
            choice: _LiveCacheSelection, predecessor: _LiveCacheSelection | None = None
        ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt | None, bool]:
            if not (
                choice.dispatch_sha256 == dispatch
                and choice.original_payload_sha256 == plan.original_payload_sha256
                and choice.generation <= len(generations)
                and choice.predecessor_sha256
                == (predecessor.intent_sha256 if predecessor else None)
                and (
                    predecessor is None
                    or choice.generation == predecessor.generation + 1
                )
            ):
                raise IntegrityError(
                    "The Gemini live cache selection differs from its dispatch."
                )
            generation = generations[choice.generation - 1]
            if (
                generation[0].identity != choice.intent_sha256
                or generation[0].batch_retry_partition is not None
            ):
                raise IntegrityError(
                    "The Gemini live cache selection differs from its cohort."
                )
            return generation

        if initial is None:
            if successor is not None:
                raise IntegrityError(
                    "The Gemini cache successor lacks its original selection."
                )
            if not generations:
                intent = create()
                select(intent)
                return intent, None
            initial = select(generations[-1][0])

        original, receipt, rejected = checked(initial)
        if successor is not None:
            intent, receipt, rejected = checked(successor, predecessor=initial)
        else:
            intent = original

        if receipt is not None and usable(intent, receipt):
            return intent, receipt
        if rejected:
            raise GeminiCacheLifetime("The selected Gemini cache create was rejected.")
        if receipt is None:
            resume_unsent(intent)
            return intent, None
        if successor is not None:
            raise GeminiCacheLifetime(
                "The Gemini live cache successor cannot cover dispatch."
            )

        # An adjacent generation is the single successor for this predecessor.
        # Other dispatches with the same cohort can reuse it under their own fence.
        if original.generation == len(generations):
            intent = create()
            select(intent, original)
            return intent, None
        intent, receipt, rejected = generations[original.generation]
        if intent.batch_retry_partition is not None:
            raise IntegrityError(
                "A Batch cache generation cannot replace a live dispatch resource."
            )
        select(intent, original)
        if rejected or receipt is not None and not usable(intent, receipt):
            raise GeminiCacheLifetime(
                "The Gemini live cache successor cannot cover dispatch."
            )
        if receipt is None:
            resume_unsent(intent)
        return intent, receipt

    def reserve(
        self,
        plan: GeminiCachePlan,
        *,
        ttl_seconds: int,
        required_seconds: int,
        authorize_create: Callable[[GeminiCacheIntent], None],
        max_creates: int | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        batch_retry_partition: str | None = None,
        live_dispatch_sha256: str | None = None,
    ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt | None]:
        """Return a usable generation or durably reserve one unsent create."""
        if (
            type(ttl_seconds) is not int
            or type(required_seconds) is not int
            or not ttl_seconds > required_seconds >= 0
        ):
            raise GeminiCacheLifetime(
                "Choose a cache lifetime beyond the dispatch window."
            )
        raw = plan.create_body(ttl_seconds)
        cohort = plan.cohort
        with self._local(cohort) as (repository, store):
            if batch_retry_partition is not None and not repository.managed_authority:
                raise IntegrityError(
                    "Gemini cache retry requires managed Batch authority."
                )

            def require_create_slot() -> None:
                if (
                    max_creates is not None
                    and gemini_cache_intent_count(repository, cohort.run_id)
                    >= max_creates
                ):
                    raise GeminiCacheCreateLimit(max_creates)

            generations = tuple(gemini_cache_generations(store, cohort))

            def resume_unsent(prior: GeminiCacheIntent) -> None:
                if not _create_unsent(repository, store, prior):
                    raise GeminiCacheUnresolved(
                        "Original Gemini cache creation is unresolved. Possible charges remain."
                    )
                if prior.batch_retry_partition not in (None, batch_retry_partition):
                    raise GeminiCacheUnresolved(
                        "Resume the original Gemini Batch cache creation."
                    )
                if (prior.ttl_seconds, prior.payload_sha256) != (
                    ttl_seconds,
                    bytes_digest(raw),
                ):
                    raise IntegrityError(
                        "Unsent Gemini cache intent differs from its exact payload."
                    )
                if not _registered(repository, prior):
                    require_create_slot()
                authorize_create(prior)
                if prior.forwarding_version is None:
                    _publish(
                        store,
                        _ref(cohort, prior.generation, "legacy-unsent"),
                        _CreatePhase(intent_sha256=prior.identity),
                    )
                identity = store.put(canonical_bytes(prior), _INTENT_MEDIA)
                repository.register_artifact(cohort.run_id, identity)

            def create_next() -> GeminiCacheIntent:
                require_create_slot()
                intent = GeminiCacheIntent(
                    cohort=cohort,
                    generation=len(generations) + 1,
                    ttl_seconds=ttl_seconds,
                    payload_sha256=bytes_digest(raw),
                    forwarding_version=1,
                    batch_retry_partition=batch_retry_partition,
                )
                authorize_create(intent)
                identity = store.put(canonical_bytes(intent), _INTENT_MEDIA)
                store.publish_reference(
                    identity, _ref(cohort, intent.generation, "intent")
                )
                repository.register_artifact(cohort.run_id, identity)
                return intent

            if live_dispatch_sha256 is not None:
                if (
                    not repository.managed_authority
                    or batch_retry_partition is not None
                    or not _COHORT_NAME.fullmatch(live_dispatch_sha256)
                ):
                    raise IntegrityError(
                        "Gemini live cache selection requires managed live authority."
                    )
                return self._live_generation(
                    store,
                    plan,
                    generations,
                    live_dispatch_sha256,
                    required_seconds,
                    now,
                    create_next,
                    resume_unsent,
                )
            if generations:
                prior, receipt, rejected = generations[-1]
                if receipt is None and not rejected:
                    resume_unsent(prior)
                    return prior, None
                current = now().timestamp()
                if receipt is not None and receipt.expires_at > current:
                    if receipt.expires_at - receipt.created_at > prior.ttl_seconds:
                        raise GeminiCacheLifetime(
                            "The existing Gemini cache exceeds its sealed lifetime."
                        )
                    if receipt.expires_at > current + required_seconds:
                        return prior, receipt
                    if batch_retry_partition is None:
                        raise GeminiCacheLifetime(
                            "The existing Gemini cache may expire during this dispatch."
                        )
            if batch_retry_partition is not None and any(
                prior.batch_retry_partition == batch_retry_partition
                for prior, _, _ in generations
            ):
                raise GeminiCacheLifetime(
                    "The Gemini Batch retry cache successor cannot cover dispatch."
                )
            return create_next(), None

    def arm_create(self, intent: GeminiCacheIntent) -> None:
        """Commit the one-use forwarding permit before the SDK sends exact bytes."""
        cohort = intent.cohort
        with self._local(cohort) as (repository, store):
            if (
                repository.managed_authority
                and repository.get_run(cohort.run_id).state == "cancelled"
            ):
                raise ManagedSchedulingStopped(
                    "Local scheduling stopped before cache creation."
                )
            self._require_intent(store, intent)
            if (
                not _registered(repository, intent)
                or not _create_unsent(repository, store, intent)
                or _create_phase(store, intent, "rejected")
                or _read(
                    store,
                    _ref(cohort, intent.generation, "accepted"),
                    GeminiCacheReceipt,
                )
                is not None
            ):
                raise OwnershipError(
                    "The original Gemini cache create permit is unavailable."
                )
            _publish(
                store,
                _ref(cohort, intent.generation, "forward"),
                _CreatePhase(intent_sha256=intent.identity),
            )

    def record_rejection(self, intent: GeminiCacheIntent) -> None:
        cohort = intent.cohort
        with self._local(cohort) as (_, store):
            self._require_intent(store, intent)
            if (
                _read(
                    store,
                    _ref(cohort, intent.generation, "accepted"),
                    GeminiCacheReceipt,
                )
                is not None
            ):
                raise IntegrityError("Accepted Gemini cache cannot be rejected.")
            _publish(
                store,
                _ref(cohort, intent.generation, "rejected"),
                _CreatePhase(intent_sha256=intent.identity),
            )

    @staticmethod
    def _require_intent(store: ReceiptReader, intent: GeminiCacheIntent) -> None:
        if (
            _read(
                store,
                _ref(intent.cohort, intent.generation, "intent"),
                GeminiCacheIntent,
            )
            != intent
        ):
            raise IntegrityError(
                "Gemini cache acknowledgment lacks its original create intent."
            )

    def record_acceptance(
        self,
        intent: GeminiCacheIntent,
        ack: bytes,
        *,
        required_seconds: int,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> GeminiCacheReceipt:
        """Keep the sanitized original acknowledgment before making it available."""
        receipt = _create_receipt(intent, ack)
        cohort = intent.cohort
        with self._local(cohort) as (repository, store):
            self._require_intent(store, intent)
            if _create_unsent(repository, store, intent):
                raise IntegrityError(
                    "Gemini cache acceptance lacks its forwarding permit."
                )
            for existing, found, rejected in iter_original_gemini_caches(
                repository, cohort.run_id
            ):
                if existing == intent and rejected:
                    raise IntegrityError("Rejected Gemini cache cannot be accepted.")
                if (
                    existing != intent
                    and found is not None
                    and found.remote_id == receipt.remote_id
                ):
                    raise GeminiCacheUnresolved(
                        "Gemini cache creation returned a prior resource identity. "
                        "Possible charges remain unresolved."
                    )
            _publish(store, _ref(cohort, intent.generation, "accepted"), receipt)
        if (
            receipt.expires_at <= now().timestamp() + required_seconds
            or receipt.expires_at - receipt.created_at > intent.ttl_seconds
        ):
            raise GeminiCacheLifetime(
                "The new Gemini cache lifetime differs from the dispatch policy."
            )
        return receipt

    async def obtain(
        self,
        plan: GeminiCachePlan,
        *,
        ttl_seconds: int,
        required_seconds: int,
        authorize_create: Callable[[GeminiCacheIntent], None],
        create: Callable[[bytes, Callable[[], None]], Awaitable[bytes]],
        max_creates: int | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt]:
        """Use the same-thread repository for create and receipt coordination."""
        intent, receipt = self.reserve(
            plan,
            ttl_seconds=ttl_seconds,
            required_seconds=required_seconds,
            authorize_create=authorize_create,
            max_creates=max_creates,
            now=now,
        )
        if receipt is not None:
            return intent, receipt
        crossed = False

        def authorize_forward() -> None:
            nonlocal crossed
            if crossed:
                raise OwnershipError(
                    "The original Gemini cache create permit was spent."
                )
            self.arm_create(intent)
            crossed = True

        try:
            ack = await create(plan.create_body(intent.ttl_seconds), authorize_forward)
        except TransportNotSubmitted:
            if crossed:
                self.record_rejection(intent)
            raise
        if not crossed:
            raise GeminiCacheUnresolved(
                "Gemini cache transport did not cross its checked boundary."
            )
        return intent, self.record_acceptance(
            intent,
            ack,
            required_seconds=required_seconds,
            now=now,
        )

    def seal_dispatch(
        self,
        plan: GeminiCachePlan,
        original: bytes,
        intent: GeminiCacheIntent,
        receipt: GeminiCacheReceipt,
        *,
        dispatch_sha256: str,
        max_request_bytes: int,
        verify_unsent: Callable[[], None] | None = None,
    ) -> tuple[bytes, GeminiCacheDispatchBinding]:
        """Bind one physical dispatch to verified original receipt and final bytes."""
        payload = bind_gemini_cache_wire(plan, original, intent, receipt)
        if type(max_request_bytes) is not int or len(payload) > max_request_bytes:
            raise IntegrityError(
                "Gemini cache-bound request exceeds the provider size cap."
            )
        cohort = plan.cohort
        binding = GeminiCacheDispatchBinding(
            dispatch_sha256=dispatch_sha256,
            original_payload_sha256=plan.original_payload_sha256,
            cache_create_sha256=intent.identity,
            cache_receipt_sha256=bytes_digest(canonical_bytes(receipt)),
            final_payload_sha256=bytes_digest(payload),
            final_payload_bytes=len(payload),
        )
        with self._local(cohort) as (_, store):
            if (
                _read(
                    store, _ref(cohort, intent.generation, "intent"), GeminiCacheIntent
                )
                != intent
                or _read(
                    store,
                    _ref(cohort, intent.generation, "accepted"),
                    GeminiCacheReceipt,
                )
                != receipt
            ):
                raise IntegrityError(
                    "Gemini dispatch lacks its verified original cache receipt."
                )
            primary = f"receipts/gemini-cache/dispatch/{dispatch_sha256}.json"
            previous = _read(store, primary, GeminiCacheDispatchBinding)
            destination = primary
            if (
                previous is not None
                and previous != binding
                and verify_unsent is not None
            ):
                verify_unsent()
                old_intent = next(
                    (
                        item
                        for item, old_receipt, _ in gemini_cache_generations(
                            store, cohort
                        )
                        if old_receipt is not None
                        and item.identity == previous.cache_create_sha256
                        and bytes_digest(canonical_bytes(old_receipt))
                        == previous.cache_receipt_sha256
                        and old_receipt.expires_at <= datetime.now(UTC).timestamp()
                    ),
                    None,
                )
                if (
                    previous.dispatch_sha256 != dispatch_sha256
                    or previous.original_payload_sha256 != plan.original_payload_sha256
                    or old_intent is None
                    or old_intent.generation >= intent.generation
                ):
                    raise IntegrityError(
                        "Gemini dispatch replacement differs from its expired original binding."
                    )
                destination = f"receipts/gemini-cache/dispatch/{dispatch_sha256}/{intent.generation}.json"
            _publish(store, destination, binding)
        return payload, binding
