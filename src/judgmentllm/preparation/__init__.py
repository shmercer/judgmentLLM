"""Provider-free immutable preparation services (internal, not lifecycle APIs).

Use local runtime stores and existing per-run OS ownership. Interrupted scans
never restart under the same run identity.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, cast

import yaml

from judgmentllm import __version__, gemini_types, vertex_types
from judgmentllm.batch_models import (
    GEMINI_BATCH_EXECUTION,
    GEMINI_BATCH_PREPARATION,
    VERTEX_BATCH_EXECUTION,
    BatchLimitsV1,
    GeminiBatchContextV1,
    GeminiBatchExecutionContextV1,
    GeminiStudyExecutionContextV1,
    OpenAIOrdinaryPartitionV1,
    VertexStudyExecutionContextV1,
    parse_gemini_execution_context,
)
from judgmentllm.config import (
    ORIGINAL_LIVE_ROUTES,
    InputSpec,
    RunSpec,
    RunSpecification,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
    _load_run_spec,  # pyright: ignore[reportPrivateUsage]
    load_run_spec,
    parse_document,
    validate_run_spec,
    validate_run_spec_json,
)
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.io import InputError, _revalidate_record  # pyright: ignore[reportPrivateUsage]
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_selection import NativeExecutionScopeUnavailable
from judgmentllm.output_commitments import resolve_schema_selection
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.generation import build_generation_commitment
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ExecutionModel,
    ManifestReference,
    NotFoundError,
    OwnershipError,
    RunRecord,
    SchemaVersionError,
    utc_now,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    Repository,
    verification_scratch_directory,
)
from judgmentllm.persistence.schema import _CHECKSUMS  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.sources import SourceRecord
from judgmentllm.planning import CapabilityProfile, ValidationIssue, plan_run
from judgmentllm.preparation.capture import SourceBuilder as _Builder  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.freezing import (
    AuthoredInputInvalid,
    FileGenerationWitnesses,
    FileSignature,
    PreparationError,
    apfs_source_signature,
    chunks,
    open_original_apfs_source,
    require_signature,
    signature,
    verify_original,
)
from judgmentllm.preparation.historical_wire import (
    HistoricalWire,
    batch_manifest_wire,
    foreign_original,
    manifest_wire,
)
from judgmentllm.preparation.index import ParsingContext, RecordLocator, read_record
from judgmentllm.preparation.manifest import (
    CategoryCommitment,
    ExecutableManifest,
    ExecutableRunManifest,
    ExecutableRunManifestV2,
    ExecutableRunManifestV3,
    ExecutableRunManifestV4,
    ExecutableRunManifestV5,
    ExecutableRunManifestV8,
    ExecutableRunManifestV12,
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV16,
    ExecutableRunManifestV17,
    ExecutableRunManifestV18,
    ExecutableRunManifestV19,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
    ExemplarCommitment,
    FrozenSnapshotAuthorization,
    ManagedLiveRetryPolicy,
    NativeBatchManifest,
    SourceCommitment,
    SourceDiscrepancy,
    TemplateCommitment,
    TemplateCommitmentV2,
    TemplateCommitmentV3,
    TraitCommitment,
    assessment_digest,
    configuration_digest,
    parse_executable_manifest,
)
from judgmentllm.preparation.records import index_digest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.session import PreparedRun as PreparedRun
from judgmentllm.preparation.session import RequestDependency as RequestDependency
from judgmentllm.preparation.store_identity import (
    new_original_live_store_identity_version,
)

if TYPE_CHECKING:
    from judgmentllm.anthropic_transport import AnthropicProductionContext
    from judgmentllm.batch_job_plan import BatchJobSizeV1
    from judgmentllm.production_transport import ProductionContext
    from judgmentllm.providers.batch_protocol import BatchAdapter
    from judgmentllm.transport import TransportContext


def _checkpoint(stage: str, source_id: str | None = None) -> None:
    """Deterministic fault-injection seam; receives identities, never content."""


def _memory_source(
    path: Path, *, apfs_bound: bool = False
) -> tuple[bytes, FileSignature, str]:
    """Read one assessment document in memory with independent verification."""
    with open_original_apfs_source(path) if apfs_bound else path.open("rb") as stream:
        generation = (
            apfs_source_signature(path, stream)
            if apfs_bound
            else signature(path, stream)
        )
        data = bytearray()
        for block in chunks(stream):
            data.extend(block)
        require_signature(path, generation, stream)
    raw = bytes(data)
    digest = bytes_digest(raw)
    verify_original(path, generation, digest, len(raw))
    return raw, generation, digest


def _read_record(
    stream: BinaryIO, spec: InputSpec, locator: RecordLocator, context: ParsingContext
) -> ResponseItem | PairTask:
    """Forward the facade fault-injection seam for existing sessions."""
    return read_record(stream, spec, locator, context)


def _manifest(
    builder: _Builder,
    spec: RunSpecification,
    origin: Path | None,
    template: str | None,
    capabilities: CapabilityProfile | None,
    transport_context: TransportContext
    | ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None = None,
    *,
    gemini_batch: GeminiBatchContextV1 | None = None,
    gemini_direct_envelope: bool = False,
    gemini_expanded_result_file: bool = False,
    gemini_stream_result_file: bool = False,
    staged_batch_partition: bool = False,
    managed_live_retry: ManagedLiveRetryPolicy | None = None,
) -> ExecutableManifest:
    assert not isinstance(spec, RunSpecV4)
    plan = plan_run(spec, capabilities=capabilities)
    if gemini_batch is not None:
        from judgmentllm.gemini_batch_transport import batch_specification_bytes

        raw = batch_specification_bytes(
            spec,
            study=isinstance(
                gemini_batch,
                (GeminiStudyExecutionContextV1, VertexStudyExecutionContextV1),
            ),
        )
    else:
        raw = canonical_bytes(spec)
    identity = (
        builder.retain_bytes(raw)
        if spec.capture == "full"
        else ArtifactStore.hash_only(bytes_digest(raw), len(raw))
    )
    builder.repository.register_artifact(builder.run_id, identity)
    traits: list[TraitCommitment] = []
    if spec.rubric is not None:
        for trait in spec.rubric.traits:
            traits.append(
                TraitCommitment(
                    trait_id=trait.trait_id,
                    sha256=semantic_digest("trait", trait),
                    coding_kind=trait.coding_kind,
                    categories=tuple(
                        CategoryCommitment(
                            label_sha256=semantic_digest("category-label", level.label),
                            numeric_value=level.numeric_value,
                        )
                        for level in trait.resolved_levels
                    ),
                )
            )
    else:
        traits.extend(
            TraitCommitment(trait_id=c.trait_id, sha256=semantic_digest("criterion", c))
            for c in spec.criteria
        )
    from judgmentllm.transport_dispatch import context_protocol

    manifest_type = (
        vertex_types.ExecutableRunManifestV7
        if transport_context is not None
        and context_protocol(transport_context) == "vertex"
        else gemini_types.ExecutableRunManifestV6
        if transport_context is not None
        and context_protocol(transport_context) == "gemini"
        else ExecutableRunManifestV5
        if transport_context is not None
        and context_protocol(transport_context) == "anthropic"
        else ExecutableRunManifestV4
        if transport_context is not None
        and context_protocol(transport_context) == "production"
        else ExecutableRunManifestV3
        if spec.schema_version == 3
        else ExecutableRunManifestV2
        if spec.schema_version == 2
        else ExecutableRunManifest
    )
    template_type = (
        TemplateCommitmentV3
        if spec.schema_version == 3
        else TemplateCommitmentV2
        if spec.schema_version == 2
        else TemplateCommitment
    )
    manifest_data: dict[str, object] = dict(
        cache_policy_version=spec.cache_policy_version,
        run_id=builder.run_id,
        task_kind=spec.task_kind,
        capture=spec.capture,
        configuration_origin="file" if origin else "python",
        configuration_location=str(origin) if origin else None,
        configuration_sha256=configuration_digest(spec),
        assessment_sha256=assessment_digest(spec),
        specification=identity,
        sources=tuple(f.commitment for f in builder.sources),
        input=spec.input,
        pairs=spec.pairs,
        traits=tuple(traits),
        exemplars=tuple(
            ExemplarCommitment(
                exemplar_id=e.exemplar_id, sha256=semantic_digest("exemplar", e)
            )
            for e in spec.exemplars
        ),
        template=template_type(
            presentation_version=2,
            sha256=semantic_digest("prompt-template", template),
            preset=spec.prompt.preset,
            advanced=spec.prompt.advanced,
            limits_sha256=semantic_digest("render-limits", spec.prompt.limits),
        ),
        execution=spec.execution,
        trait_groups=plan.trait_groups,
        seed=spec.seed,
        allow_ties=spec.allow_ties,
        strict_capabilities=spec.strict_capabilities,
        generation=build_generation_commitment(
            spec, capabilities=capabilities.generation if capabilities else None
        ),
        capabilities=capabilities,
        recovery_policy="explicit_verified_snapshot"
        if spec.capture == "full"
        else "unchanged_originals",
        package_version=__version__,
    )
    if managed_live_retry is not None:
        manifest_data["managed_live_retry"] = managed_live_retry
    if spec.schema_version == 2:
        manifest_data["output_selection"] = resolve_schema_selection(spec, capabilities)
    if gemini_batch is not None:
        from judgmentllm.gemini_batch_transport import is_native_comparative

        gemini_manifest_type = (
            ExecutableRunManifestV21
            if isinstance(gemini_batch, VertexStudyExecutionContextV1)
            else ExecutableRunManifestV20
            if isinstance(gemini_batch, GeminiStudyExecutionContextV1)
            else ExecutableRunManifestV19
            if gemini_stream_result_file
            else ExecutableRunManifestV18
            if gemini_expanded_result_file
            else ExecutableRunManifestV17
            if gemini_direct_envelope
            else ExecutableRunManifestV16
            if isinstance(gemini_batch, GeminiBatchExecutionContextV1)
            else ExecutableRunManifestV15
        )
        manifest_data.update(
            batch_context=gemini_batch,
            native_comparative=is_native_comparative(spec),
            batch_shard_count=0,
            batch_member_count=0,
            batch_index_sha256="0" * 64,
        )
        if spec.provider == "gemini" and spec.cache_policy_version == 3:
            if gemini_manifest_type is not ExecutableRunManifestV20:
                raise PreparationError(
                    "Gemini Batch named caching requires a managed study partition"
                )
            manifest_data.update(cache_policy_version=3, gemini_cache_binding_version=1)
        if gemini_stream_result_file:
            from judgmentllm.batch_models import GEMINI_STREAM_RESULT_FILE_BYTES

            manifest_data["max_result_file_bytes"] = GEMINI_STREAM_RESULT_FILE_BYTES
        elif gemini_direct_envelope or gemini_expanded_result_file:
            from judgmentllm.batch_models import GEMINI_DIRECT_RESULT_FILE_BYTES

            manifest_data["max_result_file_bytes"] = GEMINI_DIRECT_RESULT_FILE_BYTES
        return gemini_manifest_type.model_validate(manifest_data)
    if spec.schema_version == 3 and spec.execution.mode == "batch_native":
        if spec.provider == "anthropic":
            from judgmentllm.anthropic_batch_transport import (
                batch_context as anthropic_batch_context,
            )
            from judgmentllm.anthropic_batch_transport import is_native_comparative

            manifest_data.update(
                batch_context=anthropic_batch_context(spec),
                native_comparative=is_native_comparative(spec),
                batch_shard_count=0,
                batch_member_count=0,
                batch_index_sha256="0" * 64,
            )
            return ExecutableRunManifestV14.model_validate(manifest_data)
        from judgmentllm.openai_batch_transport import (
            batch_context,
            is_native_comparative,
        )
        from judgmentllm.preparation.manifest import ExecutableRunManifestV13

        manifest_data.update(
            batch_context=batch_context(spec),
            native_comparative=is_native_comparative(spec),
            staged_partition=staged_batch_partition,
            batch_shard_count=0,
            batch_member_count=0,
            batch_index_sha256="0" * 64,
        )
        return ExecutableRunManifestV13.model_validate(manifest_data)
    if spec.schema_version == 3:
        from judgmentllm.transport_dispatch import context_digest

        if transport_context is None:
            raise PreparationError(
                "native-capable preparation requires transport context"
            )
        manifest_data.update(
            transport_context_sha256=context_digest(transport_context, spec=spec),
            initial_transport_count=0,
            initial_transport_sha256="0" * 64,
        )
        if spec.execution.original_only:
            from judgmentllm.preparation.store_identity import (
                original_live_store_digest,
                require_original_live_store_path,
            )

            require_original_live_store_path(builder.repository.root, builder.run_id)
            version = new_original_live_store_identity_version()
            if version is not None:
                manifest_data["original_live_store_identity_version"] = version
            manifest_data["original_live_store_sha256"] = original_live_store_digest(
                builder.repository.root, builder.run_id, version=version
            )
    if isinstance(spec, RunSpecV3) and manifest_type in (
        ExecutableRunManifestV4,
        ExecutableRunManifestV5,
        gemini_types.ExecutableRunManifestV6,
    ):
        from judgmentllm.service_tiers import service_policy

        manifest_data["service_policy"] = service_policy(spec)
    if isinstance(
        transport_context,
        (gemini_types.GeminiProductionContext, vertex_types.VertexProductionContext),
    ):
        manifest_data["google_wire_runtime"] = transport_context.google_wire_runtime
    return manifest_type.model_validate(manifest_data)


def _require_new_run(
    repository: Repository, run_id: str, *, only_gemini_batch: bool = False
) -> None:
    try:
        repository.get_run(run_id)
    except NotFoundError:
        return
    if only_gemini_batch and not _is_gemini_batch_preparation(repository, run_id):
        return
    raise PreparationError(
        "run already exists; reopen verified preparation or use a new run"
    )


def _preflight_prepare_destination(
    store: str | Path,
    run_id: str,
    *,
    only_gemini_batch: bool,
    gemini_execution: bool = False,
) -> None:
    database = Path(store).resolve() / "registry.sqlite3"
    if not database.exists():
        return
    try:
        inspection = ReadOnlyRepository(database.parent)
    except SchemaVersionError:
        with closing(
            sqlite3.connect(
                database.as_uri() + "?mode=ro",
                uri=True,
                timeout=5.0,
                isolation_level=None,
            )
        ) as probe:
            # A rolled-back first initialization leaves at most the catalog page.
            probe.execute("BEGIN")
            version = probe.execute("PRAGMA user_version").fetchone()[0]
            if (
                version == 0
                and probe.execute("PRAGMA page_count").fetchone() in ((0,), (1,))
                and probe.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                is None
                and probe.execute("PRAGMA quick_check(1)").fetchone() == ("ok",)
            ):
                return
            if version not in _CHECKSUMS:
                raise
        # Initialization may have committed between the read-only snapshots.
        inspection = ReadOnlyRepository(database.parent)
    with inspection:
        _require_new_run(inspection, run_id, only_gemini_batch=only_gemini_batch)
        inspection.require_preparation_root(gemini_execution=gemini_execution)


def _require_staged_batch_scope(spec: RunSpecification) -> None:
    from judgmentllm.openai_batch_transport import require_openai_batch

    if not (
        isinstance(spec, RunSpecV3)
        and spec.provider == "openai"
        and spec.endpoint == "responses"
        and spec.task_kind == "rubric"
        and spec.prompt.structured_output == "native"
        and spec.capture == "full"
        and spec.execution.cache_policy == "off"
    ):
        raise PreparationError(
            "Staged Batch requires full-capture OpenAI Responses native rubric settings"
        )
    require_openai_batch(spec)


def prepare_run(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path,
    run_id: str,
    capabilities: CapabilityProfile | None = None,
    exhaustive_rendering: bool = False,
    transport_context: TransportContext
    | ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None = None,
    _batch_adapter: BatchAdapter | None = None,
    _batch_job_targets: BatchJobSizeV1 | None = None,
    _ordinary_openai_batch: bool = False,
    _ordinary_anthropic_batch: bool = False,
    _anthropic_job_targets: BatchJobSizeV1 | None = None,
    _openai_partition_override: OpenAIOrdinaryPartitionV1 | None = None,
    _gemini_execution: bool = False,
    _gemini_study_capacity: GeminiBatchStudyCapacityV1 | None = None,
    _gemini_direct_envelope: bool = False,
    _gemini_expanded_result_file: bool = False,
    _gemini_stream_result_file: bool = False,
    _batch_phase: Callable[[Literal["indexing_inputs", "building_shards"]], None]
    | None = None,
    _managed_scope: ExitStack | None = None,
    _managed_live_auto: bool | None = None,
    _before_seal: Callable[[], None] | None = None,
) -> PreparedRun:
    """Freeze, validate, index and seal a new run under exclusive OS ownership.

    Interrupted scan rows are append-only: only a completely published verified
    manifest can be finished by open_prepared_run. Otherwise use a new run ID.
    All sources/records are checked; rendering uses bounded representatives unless
    exhaustive_rendering explicitly requests every response/group combination.
    """
    if type(exhaustive_rendering) is not bool:
        raise PreparationError("exhaustive_rendering must be a boolean")
    if _managed_live_auto is not None and (
        type(_managed_live_auto) is not bool or _managed_scope is None
    ):
        raise PreparationError("Generative live retry requires its managed store.")
    if _gemini_study_capacity is not None and (
        not _gemini_execution
        or _gemini_direct_envelope
        or _gemini_expanded_result_file
        or _gemini_stream_result_file
    ):
        raise PreparationError("Gemini study capacity requires its own execution seal")
    if _gemini_direct_envelope and (
        not _gemini_execution or isinstance(spec_or_path, RunSpecV4)
    ):
        raise PreparationError(
            "The Gemini direct fixture requires Batch execution preparation"
        )
    configured_file = _gemini_expanded_result_file or _gemini_stream_result_file
    if configured_file and (
        not _gemini_execution
        or _gemini_direct_envelope
        or _gemini_expanded_result_file
        and _gemini_stream_result_file
    ):
        raise PreparationError(
            "The expanded Gemini File requires configured Batch preparation"
        )
    if isinstance(spec_or_path, RunSpecV4):
        if _managed_scope is not None:
            raise PreparationError(
                "Managed Batch preparation requires a Batch configuration."
            )
        if configured_file:
            raise PreparationError(
                "The expanded Gemini File requires native JSON Schema Batch"
            )
        if _batch_job_targets is not None:
            _require_staged_batch_scope(spec_or_path)
        from judgmentllm.preparation.decisions import prepare_decisions_run

        if transport_context is not None:
            raise PreparationError("V4 cannot acquire legacy transport context")
        return prepare_decisions_run(
            spec_or_path,
            store=store,
            run_id=run_id,
            capabilities=capabilities,
        )
    assert not isinstance(spec_or_path, RunSpecV4)
    repository: Repository | None = None
    prepared: PreparedRun | None = None
    try:
        origin = (
            None
            if isinstance(spec_or_path, (RunSpec, RunSpecV2, RunSpecV3))
            else Path(spec_or_path).resolve()
        )
        initial: tuple[FileSignature, str] | None = None
        discovered: dict[str, tuple[FileSignature, str]] = {}
        concurrency_supplied: bool | None = None
        if origin is None:
            assert isinstance(spec_or_path, (RunSpec, RunSpecV2, RunSpecV3))
            concurrency_supplied = (
                "concurrency" in spec_or_path.execution.model_fields_set
            )
            spec = validate_run_spec(
                spec_or_path,
                _cache_policy_version=2
                if spec_or_path.cache_policy_version == 1
                else None,
            )
        else:
            raw, sig, digest = _memory_source(origin)
            # Bootstrap only in memory: privacy policy is unknown until parsed.
            data = parse_document(raw.decode("utf-8"), origin)
            if not isinstance(data, dict):
                raise PreparationError("configuration must contain an object")
            version = cast(dict[str, object], data).get("schema_version")
            if type(version) is int and version == 4:
                if _managed_scope is not None:
                    raise PreparationError(
                        "Managed Batch preparation requires a Batch configuration."
                    )
                if _batch_job_targets is not None:
                    raise PreparationError(
                        "Decisions cannot acquire staged Batch targets"
                    )
                from judgmentllm.preparation.decisions import prepare_decisions_run

                if transport_context is not None or _gemini_execution:
                    raise PreparationError("V4 cannot acquire legacy transport context")
                return prepare_decisions_run(
                    origin, store=store, run_id=run_id, capabilities=capabilities
                )
            capture = cast(dict[str, object], data).get("capture", "full")
            if capture not in ("full", "minimal"):
                raise PreparationError("capture must be full or minimal")

            # Validate through the existing loader; actual frozen reconstruction
            # below is checked against the initial root identity before sealing.
            def discover_document(path: Path) -> object:
                content, generation, sha256 = _memory_source(path)
                first = discovered.setdefault(str(path), (generation, sha256))
                if first != (generation, sha256):
                    raise PreparationError("source changed during initial discovery")
                return parse_document(content.decode("utf-8"), path)

            discovered[str(origin)] = (sig, digest)
            spec = _load_run_spec(origin, document_reader=discover_document)
            initial = sig, digest
        # Validate the freezer's snapshot before creating the run. The source
        # builder later verifies these discovered bytes during capture.
        if _batch_job_targets is not None:
            _require_staged_batch_scope(spec)
        if _managed_live_auto is not None:
            from judgmentllm.transport_dispatch import context_protocol

            expected = {
                "openai": "production",
                "anthropic": "anthropic",
                "gemini": "gemini",
            }
            if (
                not isinstance(spec, RunSpecV3)
                or (spec.provider, spec.endpoint) not in ORIGINAL_LIVE_ROUTES
                or spec.execution.mode == "batch_native"
                or spec.execution.original_only
                or spec.execution.cache_policy not in (None, "off", "explicit")
                or transport_context is None
                or context_protocol(transport_context) != expected.get(spec.provider)
                or _batch_adapter is not None
                or _gemini_execution
            ):
                raise PreparationError(
                    "Managed live retry requires a supported V3 live route."
                )
            if (
                _managed_live_auto
                and context_protocol(transport_context) == "production"
            ):
                from judgmentllm.production_transport import ProductionContext

                assert isinstance(transport_context, ProductionContext)
                transport_context = replace(
                    transport_context, managed_live_automatic_retry=True
                )
        elif _managed_scope is not None:
            from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
            from judgmentllm.providers.batch_mock import MockBatchAdapter
            from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

            supported = {
                "mock": MockBatchAdapter,
                "openai": OpenAIBatchAdapter,
                "anthropic": AnthropicBatchAdapter,
            }.get(spec.provider)
            managed_developer = spec.provider == "gemini" and _batch_adapter is None
            if spec.execution.mode != "batch_native" or (
                not managed_developer
                and (
                    supported is None
                    or not isinstance(_batch_adapter, supported)
                    or _gemini_execution
                )
            ):
                raise PreparationError(
                    "Managed Batch preparation requires its supported Batch adapter."
                )
            if _batch_adapter is not None:
                capabilities = _batch_adapter.capabilities(spec)
                _batch_adapter.validate(spec)
        gemini_batch = None
        if _gemini_execution or (
            spec.provider == "gemini" and spec.execution.mode == "batch_native"
        ):
            from judgmentllm.gemini_batch_transport import (
                batch_context,
                execution_context,
                has_study_controls,
                study_execution_context,
            )

            if (
                _gemini_study_capacity is not None
                and _gemini_study_capacity.backend == "vertex"
            ):
                from judgmentllm.vertex_batch_transport import (
                    configured_scope,
                    require_vertex_batch,
                )

                checked = require_vertex_batch(spec)
                vertex = configured_scope()
                gemini_batch = VertexStudyExecutionContextV1(
                    model=checked.model,
                    study_capacity=_gemini_study_capacity,
                    project=vertex.runtime.project,
                    location=vertex.runtime.location,
                    project_number=vertex.project_number,
                    dataset=vertex.dataset,
                    limits=_gemini_study_capacity.limits,
                )
            else:
                gemini_batch = (
                    study_execution_context(
                        spec,
                        _gemini_study_capacity,
                        ordinary=_managed_scope is not None,
                    )
                    if _gemini_study_capacity is not None
                    else execution_context(spec)
                    if _gemini_execution
                    else batch_context(spec)
                )
            if configured_file and (
                not isinstance(spec, RunSpecV3)
                or spec.prompt.structured_output != "native"
            ):
                raise PreparationError(
                    "The expanded Gemini File requires native JSON Schema Batch"
                )
            if _gemini_direct_envelope and (
                not isinstance(spec, RunSpecV3)
                or spec.task_kind != "rubric"
                or has_study_controls(spec)
            ):
                raise PreparationError(
                    "The Gemini direct fixture requires ordinary rubric settings"
                )
            if any(
                value is not None
                for value in (capabilities, transport_context, _batch_adapter)
            ):
                raise PreparationError(
                    "Gemini Batch preparation cannot acquire execution authority"
                )
        if _managed_scope is None:
            _preflight_prepare_destination(
                store,
                run_id,
                only_gemini_batch=gemini_batch is None,
                gemini_execution=_gemini_execution,
            )
            repository = Repository(store)
            _require_new_run(repository, run_id)
        profile = _revalidate_record(capabilities) if capabilities else None
        if spec.execution.mode == "batch_native":
            from judgmentllm.persistence.native_batch import require_storage
            from judgmentllm.providers.batch_mock import require_mock_batch

            if spec.provider == "openai":
                from judgmentllm.openai_batch_transport import require_openai_batch

                require_openai_batch(spec)
            elif spec.provider == "anthropic":
                from judgmentllm.anthropic_batch_transport import (
                    require_anthropic_batch,
                )

                require_anthropic_batch(spec)
            elif gemini_batch is None:
                require_mock_batch(spec)
            if repository is not None:
                require_storage(repository)
            if _batch_adapter is None and gemini_batch is None:
                raise PreparationError(
                    "native batch requires explicit batch preparation"
                )
        if spec.execution.mode == "bulk_live" and repository is not None:
            repository.require_bulk_storage()
            if transport_context is not None and getattr(
                transport_context, "kind", ""
            ).endswith(("-candidate-v1", "-qualification-v1")):
                raise PreparationError(
                    "bulk-live requires the ordinary production transport"
                )
        if (
            spec.schema_version == 3
            and transport_context is None
            and _batch_adapter is None
            and gemini_batch is None
        ):
            raise PreparationError(
                "native-capable preparation requires transport context"
            )
        if spec.schema_version != 3 and transport_context is not None:
            raise PreparationError(
                "historical preparation cannot acquire native transport"
            )
        if transport_context is not None:
            from judgmentllm.transport_dispatch import context_protocol

            protocol = context_protocol(transport_context)
            if spec.cache_policy_version == 3 and protocol not in {
                "production",
                "anthropic",
                "gemini",
            }:
                raise PreparationError(
                    "Explicit caching is unsupported for this live transport"
                )
            if protocol == "production":
                from judgmentllm.cache_policy import (
                    validate_openai_explicit_scope,
                    validate_openai_off,
                )
                from judgmentllm.production_transport import ProductionContext

                assert isinstance(transport_context, ProductionContext)
                if spec.cache_policy_version == 3:
                    validate_openai_explicit_scope(transport_context.scope)
                else:
                    validate_openai_off(transport_context.scope)
                if (spec.provider, spec.endpoint, spec.model) != (
                    transport_context.scope.provider,
                    transport_context.scope.endpoint,
                    transport_context.scope.model,
                ):
                    raise PreparationError("production transport scope differs")
        plan_run(spec, capabilities=profile)
        record = RunRecord(
            run_id=run_id,
            task_kind=spec.task_kind,
            provider=spec.provider,
            endpoint=spec.endpoint,
            model=spec.model,
            capture=spec.capture,
        )
        managed_live_policy = None
        with ExitStack() as stack:
            if _managed_scope is not None:
                from judgmentllm.persistence.authority_execution import managed_executor
                from judgmentllm.persistence.authority_repository import (
                    authority_repository,
                )
                from judgmentllm.persistence.runtime_provenance import (
                    record_managed_runtime_provenance,
                )

                with authority_repository(store) as catalog:
                    _require_new_run(catalog, run_id)
                    if isinstance(gemini_batch, GeminiBatchExecutionContextV1):
                        catalog.create_run(record, _gemini_batch_execution=gemini_batch)
                    elif gemini_batch is None:
                        catalog.create_run(record)
                    else:
                        with catalog.transaction():
                            catalog.create_run(record)
                            catalog.connection.execute(
                                "INSERT INTO batch_runs VALUES (?,?)",
                                (run_id, canonical_bytes(gemini_batch).decode()),
                            )
                    original_generation = catalog.original_generation
                if _managed_live_auto is not None:
                    managed_live_policy = ManagedLiveRetryPolicy(
                        catalog_generation_sha256=bytes_digest(original_generation),
                        automatic_retry=_managed_live_auto,
                    )
                record_managed_runtime_provenance(store, run_id, original_generation)
                executor = _managed_scope.enter_context(managed_executor(store, run_id))
                repository = _managed_scope.enter_context(executor.repository())
                token = executor.owner.token
            else:
                assert repository is not None
                if isinstance(
                    gemini_batch,
                    (GeminiBatchExecutionContextV1, VertexStudyExecutionContextV1),
                ):
                    repository.create_run(record, _gemini_batch_execution=gemini_batch)
                elif gemini_batch is None:
                    repository.create_run(record)
                else:
                    # Generic controls see the marker even after an interruption.
                    with repository.transaction():
                        repository.create_run(record)
                        repository.connection.execute(
                            "INSERT INTO batch_runs VALUES (?,?)",
                            (run_id, canonical_bytes(gemini_batch).decode()),
                        )
                ownership = stack.enter_context(ExecutorOwnership(repository, run_id))
                assert ownership.owner is not None
                token = ownership.owner.token
            builder = _Builder(
                repository,
                run_id,
                spec.capture,
                token,
                stack,
                checkpoint=_checkpoint,
                memory_source=_memory_source,
                record_reader=_read_record,
                apfs_live_sources=(
                    isinstance(spec, RunSpecV3)
                    and spec.execution.original_only
                    and new_original_live_store_identity_version() == 2
                ),
            )
            builder.initial_root = initial
            builder.discovered = discovered
            if origin is not None:
                spec = _load_run_spec(origin, document_reader=builder.document)
                if repository.get_run(run_id).capture != spec.capture:
                    raise PreparationError("capture changed during discovery")
                for frozen in builder.sources:
                    builder.register(frozen)
            template: str | None = None
            if spec.prompt.file is not None:
                frozen = builder.freeze(spec.prompt.file, "template", "text")
                builder.register(frozen)
                path = (
                    frozen.stage.verify()
                    if frozen.stage
                    else Path(frozen.commitment.original_location)
                )
                with path.open("r", encoding="utf-8") as stream:
                    template = stream.read()
                if frozen.stage is None:
                    verify_original(
                        path,
                        frozen.commitment.generation,
                        frozen.commitment.raw_sha256,
                        frozen.commitment.byte_length,
                    )
            builder.criterion_ids = {c.trait_id for c in spec.criteria}
            if _batch_phase is not None:
                _batch_phase("indexing_inputs")
            builder.index(spec.input, "response")
            if spec.pairs is not None:
                builder.index(spec.pairs, "pair")
            builder.validate_rendering(
                spec, template, profile, exhaustive=exhaustive_rendering
            )
            builder.finish()
            manifest = _manifest(
                builder,
                spec,
                origin,
                template,
                profile,
                transport_context,
                gemini_batch=gemini_batch,
                gemini_direct_envelope=_gemini_direct_envelope,
                gemini_expanded_result_file=_gemini_expanded_result_file,
                gemini_stream_result_file=_gemini_stream_result_file,
                staged_batch_partition=_batch_job_targets is not None,
                managed_live_retry=managed_live_policy,
            )
            if (
                isinstance(manifest, ExecutableRunManifestV20)
                and repository.managed_authority
            ):
                manifest = manifest.with_provider_capacity()
            if _batch_adapter is not None:
                if not isinstance(
                    manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
                ):
                    manifest = ExecutableRunManifestV12.model_validate(
                        {
                            **manifest.model_dump(),
                            "schema_version": 12,
                            "batch_context": _batch_adapter.context(),
                            "batch_shard_count": 0,
                            "batch_member_count": 0,
                            "batch_index_sha256": "0" * 64,
                        }
                    )
                elif manifest.batch_context != _batch_adapter.context():
                    raise PreparationError(
                        "batch adapter differs from the sealed context"
                    )
            if (
                isinstance(manifest, ExecutableRunManifestV15)
                or _batch_adapter is not None
            ):
                from judgmentllm.preparation.batch import (
                    iter_verified_batch_shards,
                    preseal_batches,
                )

                assert isinstance(
                    manifest, NativeBatchManifest | ExecutableRunManifestV15
                )
                if _batch_phase is not None:
                    _batch_phase("building_shards")
                from judgmentllm.anthropic_batch_transport import (
                    ORDINARY_MAX_INPUT_BYTES,
                    pilot_member_limit,
                )
                from judgmentllm.anthropic_batch_transport import (
                    ordinary_partition as anthropic_partition,
                )
                from judgmentllm.cache_policy import (
                    OPENAI_RESPONSES_BATCH_NATIVE_MODELS,
                )
                from judgmentllm.openai_batch_transport import ordinary_partition

                managed_explicit = (
                    repository.managed_authority and manifest.cache_policy_version == 3
                )
                processing_capacity = (
                    spec.execution.batch_capacity
                    if isinstance(spec, RunSpecV3)
                    else None
                )
                partition = (
                    (
                        _openai_partition_override
                        or (
                            ordinary_partition(spec, offline_explicit=True)
                            if managed_explicit
                            else ordinary_partition(spec)
                        )
                    )
                    if _ordinary_openai_batch
                    and isinstance(manifest, ExecutableRunManifestV13)
                    and manifest.batch_context.limits == BatchLimitsV1()
                    else None
                )
                if partition is not None and repository.managed_authority:
                    partition = partition.with_provider_capacity()
                messages_partition = None
                if (
                    _ordinary_anthropic_batch
                    and isinstance(manifest, ExecutableRunManifestV14)
                    and _batch_job_targets is None
                ):
                    if managed_explicit:
                        messages_partition = anthropic_partition(
                            spec, _anthropic_job_targets, offline_explicit=True
                        )
                    elif _anthropic_job_targets is not None:
                        messages_partition = anthropic_partition(
                            spec, _anthropic_job_targets
                        )
                    else:
                        messages_partition = anthropic_partition(spec)
                    original_concurrency_supplied = (
                        concurrency_supplied
                        if concurrency_supplied is not None
                        else "concurrency" in spec.execution.model_fields_set
                    )
                    if messages_partition is not None and repository.managed_authority:
                        if messages_partition.envelope_version == 2:
                            messages_partition = (
                                messages_partition.with_provider_capacity(
                                    spec.execution.concurrency
                                    if original_concurrency_supplied
                                    else None
                                )
                            )
                        elif original_concurrency_supplied:
                            messages_partition = messages_partition.model_copy(
                                update={
                                    "max_in_flight_jobs": spec.execution.concurrency
                                }
                            )
                if _anthropic_job_targets is not None and messages_partition is None:
                    raise ValueError(
                        "Job targets require ordinary Anthropic Batch preparation"
                    )
                if processing_capacity is not None and (
                    not isinstance(manifest, ExecutableRunManifestV20)
                    and (partition is None or partition.original_admission is None)
                    and (
                        messages_partition is None
                        or messages_partition.original_admission is None
                    )
                ):
                    raise ValueError(
                        "execution.batch_capacity requires the managed study partition"
                    )
                shard_count, member_count, digest = preseal_batches(
                    builder,
                    spec,
                    template,
                    manifest,
                    _batch_adapter,
                    _checkpoint,
                    targets=_batch_job_targets,
                    ordinary_partition=partition or messages_partition,
                )
                manifest = manifest.model_copy(
                    update={
                        "batch_shard_count": shard_count,
                        "batch_member_count": member_count,
                        "batch_index_sha256": digest,
                    }
                )
                if partition is not None and shard_count:
                    assert isinstance(manifest, ExecutableRunManifestV13)
                    wave_run = (
                        shard_count > 1
                        or member_count > 32
                        or _openai_partition_override is not None
                        or processing_capacity is not None
                        or manifest.cache_policy_version == 3
                        or manifest.batch_context.model
                        not in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
                    )
                    if not wave_run:
                        ((shard, _),) = iter_verified_batch_shards(repository, manifest)
                        wave_run = shard.input.byte_length > 131_072
                    if wave_run:
                        manifest = _revalidate_record(
                            manifest.model_copy(
                                update={"ordinary_partition": partition}
                            )
                        )
                if messages_partition is not None and shard_count:
                    assert isinstance(manifest, ExecutableRunManifestV14)
                    wave_run = (
                        messages_partition.envelope_version == 2 or shard_count > 1
                    )
                    if not wave_run:
                        ((shard, _),) = iter_verified_batch_shards(repository, manifest)
                        wave_run = (
                            member_count
                            > pilot_member_limit(
                                native_comparative=manifest.native_comparative
                            )
                            or shard.input.byte_length > ORDINARY_MAX_INPUT_BYTES
                        )
                    if wave_run:
                        manifest = _revalidate_record(
                            manifest.model_copy(
                                update={"ordinary_partition": messages_partition}
                            )
                        )
                if isinstance(manifest, ExecutableRunManifestV18) and shard_count != 1:
                    from judgmentllm.lifecycle_models import LifecycleError

                    raise LifecycleError(
                        "validation",
                        "The expanded Gemini File requires exactly one native Batch job",
                    )
                if isinstance(manifest, ExecutableRunManifestV17):
                    try:
                        manifest = _revalidate_record(manifest)
                    except ValueError:
                        raise PreparationError(
                            "invalid final Gemini direct envelope "
                            "(expected at most one rubric shard)"
                        ) from None
            if isinstance(manifest, ExecutableRunManifestV15):
                _verify_metadata(repository, manifest)
                prepared = PreparedRun(
                    repository,
                    manifest,
                    spec,
                    template,
                    None,
                    record_reader=_read_record,
                )
                prepared.verify_transport_index()
            if isinstance(
                manifest,
                (
                    ExecutableRunManifestV3,
                    ExecutableRunManifestV4,
                    ExecutableRunManifestV5,
                    vertex_types.ExecutableRunManifestV7,
                    gemini_types.ExecutableRunManifestV6,
                ),
            ):
                from judgmentllm.preparation.native import preseal_transports

                assert transport_context is not None and isinstance(spec, RunSpecV3)
                count, digest = preseal_transports(
                    builder,
                    spec,
                    template,
                    manifest,
                    transport_context,
                    _checkpoint,
                )
                manifest = manifest.model_copy(
                    update={
                        "initial_transport_count": count,
                        "initial_transport_sha256": digest,
                    }
                )
                # Independently verify the complete bounded index before a seal
                # can authorize execution. The same session is returned below.
                prepared = PreparedRun(
                    repository,
                    manifest,
                    spec,
                    template,
                    profile,
                    record_reader=_read_record,
                    transport_context=transport_context,
                )
                prepared.verify_compatibility(capabilities=profile)
                prepared.verify_transport_index()
            if repository.managed_authority and prepared is None:
                prepared = PreparedRun(
                    repository,
                    manifest,
                    spec,
                    template,
                    profile,
                    record_reader=_read_record,
                )
                prepared.verify_compatibility(capabilities=profile)
                prepared.verify_transport_index()
            artifact = builder.retain_bytes(
                canonical_bytes(manifest), "application/json"
            )
            if not repository.managed_authority:
                repository.register_artifact(run_id, artifact)
                builder.store.publish_manifest(artifact)
                _checkpoint("manifest_published")
            _checkpoint("before_seal")
            # Hashes were checked across the complete source set. Close the
            # publication window with a final generation sweep immediately
            # before the short sealing transaction; never adopt a new generation.
            for source in manifest.sources:
                require_signature(Path(source.original_location), source.generation)
            if _before_seal is not None:
                _before_seal()
            repository.seal_run(run_id, ManifestReference(artifact=artifact))
            _checkpoint("manifest_sealed")
        if prepared is None:
            prepared = PreparedRun(
                repository,
                manifest,
                spec,
                template,
                profile,
                record_reader=_read_record,
                transport_context=transport_context,
            )
        if not repository.managed_authority and not isinstance(
            prepared.manifest, ExecutableRunManifestV15
        ):
            prepared.verify_compatibility(capabilities=profile)
            prepared.verify_transport_index()
        if (
            isinstance(prepared.manifest, ExecutableRunManifestV4)
            and prepared.manifest.cache_policy_version == 3
        ):
            from judgmentllm.cache_advisory import publish_initial_cache_advisories

            publish_initial_cache_advisories(prepared)
        return prepared
    except BaseException as error:
        if prepared is not None:
            prepared.close()
        elif repository is not None:
            repository.close()
        if isinstance(error, NativeExecutionScopeUnavailable):
            raise
        if isinstance(error, InputError):
            raise AuthoredInputInvalid(
                "An authored response or pair input is invalid or unreadable."
            ) from None
        if isinstance(error, (OSError, ValueError, yaml.YAMLError)):
            raise PreparationError(
                "source/configuration validation failed during preparation"
            ) from None
        raise


@contextmanager
def prepare_managed_batch_run(
    spec: RunSpecification | str | Path,
    *,
    store: str | Path,
    run_id: str,
    adapter: BatchAdapter,
) -> Generator[PreparedRun]:
    """Seal a supported native Batch preparation in its original catalog."""
    with (
        ExitStack() as scope,
        prepare_run(
            spec,
            store=store,
            run_id=run_id,
            _batch_adapter=adapter,
            _managed_scope=scope,
        ) as prepared,
    ):
        yield prepared


def _compatible_package_version(producer: str, consumer: str) -> bool:
    """Allow only explicitly qualified, directional preparation compatibility.

    Package provenance remains immutable. Schema/serializer, content, payload and
    provider-evidence validation still apply independently when reopening a run.
    Future releases must qualify their own producer set rather than inherit a
    permissive version range.
    """
    producers = {
        "0.1.0a2": {"0.1.0a2"},
        "0.1.0a3": {"0.1.0a2", "0.1.0a3"},
        "0.1.0a4": {"0.1.0a2", "0.1.0a3", "0.1.0a4"},
    }
    return producer in producers.get(consumer, set())


def _load_manifest(
    repository: Repository,
    run_id: str,
    *,
    unsealed: bool,
    allow_v12_posix_read: bool = False,
    registered_manifest: bool = False,
    max_manifest_bytes: int | None = None,
    artifacts: ArtifactStore | None = None,
    published_raw: bytes | None = None,
) -> ExecutableManifest:
    run = repository.get_run(run_id)
    store: ArtifactStore | None = None
    try:
        if repository.managed_authority:
            if unsealed or run.manifest_sha256 is None or published_raw is not None:
                raise PreparationError(
                    "managed preparation requires its sealed manifest"
                )
            from judgmentllm.persistence.native_batch import BATCH_METADATA_MAX_BYTES

            limit = BATCH_METADATA_MAX_BYTES
            if max_manifest_bytes is not None:
                limit = min(limit, max_manifest_bytes)
            identity = repository.get_manifest(run_id).artifact
            raw = repository.receipt_store(run_id).read_reference(
                "manifest.json", max_bytes=limit
            )
            if len(raw) != identity.byte_length or bytes_digest(raw) != identity.sha256:
                raise PreparationError(
                    "managed manifest differs from its committed seal"
                )
        else:
            directory = repository.run_directory(run_id)
            fixed = directory / "manifest.json"
            if fixed.is_symlink() or not fixed.is_file():
                raise PreparationError(
                    "no complete published manifest; incomplete preparation requires a new run"
                )
            store = artifacts or ArtifactStore(
                directory, create=False, bounded_reads=registered_manifest
            )
            if registered_manifest:
                from judgmentllm.persistence.native_batch import (
                    BATCH_METADATA_MAX_BYTES,
                )

                sealed = run.manifest_sha256
                if sealed is None:
                    raise PreparationError("run has no sealed manifest")
                identity = repository.get_registered_artifact(run_id, sealed)
                with open_regular_file(
                    fixed,
                    byte_length=identity.byte_length,
                    max_bytes=(
                        BATCH_METADATA_MAX_BYTES
                        if max_manifest_bytes is None
                        else min(max_manifest_bytes, BATCH_METADATA_MAX_BYTES)
                    ),
                ) as stream:
                    raw = stream.read(identity.byte_length + 1)
                if len(raw) != identity.byte_length or bytes_digest(raw) != sealed:
                    raise PreparationError(
                        "published manifest differs from its registered identity"
                    )
                if store.verify(identity) is None:
                    raise PreparationError(
                        "published manifest lacks its retained object"
                    )
            else:
                raw = fixed.read_bytes() if published_raw is None else published_raw
        manifest = parse_executable_manifest(raw)
    except (ValueError, OSError):
        raise PreparationError("published manifest is invalid or incomplete") from None
    encoding = canonical_bytes(manifest)
    storage_schema = repository.connection.execute("PRAGMA user_version").fetchone()[0]
    if encoding != raw and (
        not unsealed
        and type(manifest) is ExecutableRunManifestV2
        and manifest.capture == "full"
        and storage_schema == 3
    ):
        encoding = manifest_wire(manifest, raw).encode(manifest)
    elif (
        encoding != raw
        and allow_v12_posix_read
        and isinstance(repository, ReadOnlyRepository)
        and not unsealed
        and run.manifest_sha256 is not None
        and type(manifest) is ExecutableRunManifestV12
        and manifest.capture == "full"
        and storage_schema == 4
    ):
        encoding = batch_manifest_wire(manifest, raw)
    if manifest.run_id != run_id or encoding != raw:
        raise PreparationError(
            "published manifest identity or encoding is inconsistent"
        )
    if store is not None and not registered_manifest:
        identity = repository.get_artifact(run_id, bytes_digest(raw))
        if store.read(identity) != raw:
            raise PreparationError(
                "published manifest conflicts with its immutable object"
            )
        if not unsealed and repository.get_manifest(run_id).artifact != identity:
            raise PreparationError(
                "published manifest conflicts with the database seal"
            )
    if manifest.managed_live_retry is not None:
        from judgmentllm.persistence.authority_repository import (
            AuthorityRepository,
        )

        if not isinstance(
            repository, AuthorityRepository
        ) or manifest.managed_live_retry.catalog_generation_sha256 != bytes_digest(
            repository.original_generation
        ):
            raise PreparationError("Managed live retry requires the original catalog.")
    if isinstance(manifest, ExecutableRunManifestV8):
        manifest.verify_bound_start_identity(repository.root, run.created_at)
    if (
        isinstance(manifest, ExecutableRunManifestV15)
        and not repository.native_batch_supported
    ):
        raise PreparationError("Gemini Batch preparation requires schema 4")
    if repository.native_batch_supported:
        marker = repository.connection.execute(
            "SELECT context_json FROM batch_runs WHERE run_id=?", (run_id,)
        ).fetchone()
        if (marker is not None) != isinstance(
            manifest, NativeBatchManifest | ExecutableRunManifestV15
        ):
            raise PreparationError("batch marker differs from frozen manifest")
        if marker is not None:
            assert isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15)
            if marker[0] != canonical_bytes(manifest.batch_context).decode():
                raise PreparationError("batch context differs from frozen manifest")
    if (repository.decisions_version(run_id) == 4) != (
        manifest.schema_version in (8, 9, 10, 11)
    ):
        raise PreparationError("Decisions marker differs from frozen manifest")
    if (run.task_kind, run.provider, run.endpoint, run.model, run.capture) != (
        manifest.task_kind,
        manifest.generation.provider,
        manifest.generation.endpoint,
        manifest.generation.model,
        manifest.capture,
    ):
        raise PreparationError("manifest run identity is inconsistent")
    if not _compatible_package_version(manifest.package_version, __version__):
        raise PreparationError("prepared software version is incompatible")
    return manifest


def _preflight_v12_write(repository: Repository, run_id: str) -> None:
    """Check published mock Batch provenance while the caller uses a read-only registry."""
    if repository.connection.execute("PRAGMA user_version").fetchone()[0] != 4:
        return
    run = repository.get_run(run_id)
    marker = repository.connection.execute(
        "SELECT 1 FROM batch_runs WHERE run_id=? "
        "AND json_extract(context_json,'$.protocol')='mock-native-batch-v1'",
        (run_id,),
    ).fetchone()
    if marker is None:
        from judgmentllm.output_contracts import decode_assessment_output

        fixed = repository.run_directory(run_id) / "manifest.json"
        if fixed.is_symlink() or not fixed.is_file():
            return
        try:
            data = decode_assessment_output(fixed.read_bytes())
        except (ValueError, OSError):
            return
        version = (
            cast(dict[str, object], data).get("schema_version")
            if isinstance(data, dict)
            else None
        )
        if type(version) is not int or version != 12:
            return
    manifest = _load_manifest(repository, run_id, unsealed=run.manifest_sha256 is None)
    if type(manifest) is not ExecutableRunManifestV12 or any(
        foreign_original(source.original_location) for source in manifest.sources
    ):
        raise PreparationError("native V12 source provenance is required for writes")


def _gemini_batch_scope(repository: Repository, run_id: str) -> str | None:
    if repository.connection.execute("PRAGMA user_version").fetchone()[0] != 4:
        return None
    run = repository.get_run(run_id)
    marker = repository.connection.execute(
        "SELECT context_json, json_extract(context_json,'$.protocol') FROM batch_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    protocol = marker[1] if marker is not None else None
    marked = protocol in (
        GEMINI_BATCH_PREPARATION,
        GEMINI_BATCH_EXECUTION,
        VERTEX_BATCH_EXECUTION,
    )
    provider = "vertex" if protocol == VERTEX_BATCH_EXECUTION else "gemini"
    gemini = (run.provider, run.endpoint) == (provider, "models.generate_content")
    if not marked and not gemini:
        return None
    if marker is not None:
        try:
            context = (
                parse_gemini_execution_context(marker[0])
                if protocol == GEMINI_BATCH_EXECUTION
                else VertexStudyExecutionContextV1.model_validate_json(marker[0])
                if protocol == VERTEX_BATCH_EXECUTION
                else GeminiBatchContextV1.model_validate_json(marker[0])
            )
        except ValueError:
            raise PreparationError("invalid Gemini Batch preparation marker") from None
        if (
            not gemini
            or context.model != run.model
            or canonical_bytes(context).decode() != marker[0]
        ):
            raise PreparationError(
                "Gemini Batch preparation marker conflicts with its run"
            )
    fixed = repository.run_directory(run_id) / "manifest.json"
    if run.manifest_sha256 is not None or fixed.exists() or fixed.is_symlink():
        manifest = _load_manifest(
            repository, run_id, unsealed=run.manifest_sha256 is None
        )
        expected = (
            manifest.batch_context.protocol
            if isinstance(manifest, ExecutableRunManifestV15)
            else None
        )
        if expected != (protocol if marked else None):
            raise PreparationError(
                "Gemini Batch preparation marker conflicts with its manifest"
            )
    return protocol if marked else None


def _is_gemini_batch_preparation(repository: Repository, run_id: str) -> bool:
    return _gemini_batch_scope(repository, run_id) is not None


def preflight_run_write(
    repository: Repository,
    run_id: str,
    *,
    gemini_execution: bool = False,
    decisions_manifest_max_bytes: int | None = None,
) -> None:
    if decisions_manifest_max_bytes is not None:
        # Handoff publication already selected a sealed Decisions run. Verify
        # its exact registered bytes and route markers without a Batch probe.
        manifest = _load_manifest(
            repository,
            run_id,
            unsealed=False,
            registered_manifest=True,
            max_manifest_bytes=decisions_manifest_max_bytes,
        )
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise PreparationError("Decisions export requires a sealed Decisions run")
        return
    _preflight_v12_write(repository, run_id)
    scope = _gemini_batch_scope(repository, run_id)
    if scope in (GEMINI_BATCH_EXECUTION, VERTEX_BATCH_EXECUTION) and gemini_execution:
        repository.require_preparation_root(gemini_execution=True)
        _load_manifest(repository, run_id, unsealed=False)
    elif scope is not None:
        from judgmentllm.lifecycle_models import LifecycleError

        raise LifecycleError(
            "unsupported_capability", "Gemini Batch is limited to offline preparation"
        )


def sealed_responses_context(repository: Repository, run: RunRecord) -> str | None:
    if run.manifest_sha256 is None or (run.provider, run.endpoint) != (
        "openai",
        "responses",
    ):
        return None
    manifest = _load_manifest(repository, run.run_id, unsealed=False)
    if isinstance(manifest, ExecutableRunManifestV4):
        return manifest.transport_context_sha256
    return None


def _verify_source_metadata(row: SourceRecord, source: SourceCommitment) -> None:
    expected_generation = source.generation.model_dump(exclude={"schema_version"})
    if (
        row.source_id != source.source_id
        or row.ordinal != source.ordinal
        or row.role != source.role
        or row.original_location != source.original_location
        or row.raw_sha256 != source.raw_sha256
        or row.byte_length != source.byte_length
        or row.canonical_sha256 != source.canonical_sha256
        or row.format != source.format
        or row.snapshot_sha256 != (source.snapshot.sha256 if source.snapshot else None)
        or json.loads(row.generation_json or "null") != expected_generation
    ):
        raise PreparationError("source metadata differs from manifest")


def _verify_metadata(repository: Repository, manifest: ExecutableManifest) -> None:
    rows = tuple(repository.iter_sources(manifest.run_id))
    if len(rows) != len(manifest.sources):
        raise PreparationError("source set differs from manifest")
    for row, source in zip(rows, manifest.sources, strict=True):
        _verify_source_metadata(row, source)
        if source.role in ("response", "pair"):
            kind = source.role
            digest, count = index_digest(
                repository.iter_input_records(manifest.run_id, kind)
            )
            if digest != source.index_sha256 or count != source.record_count:
                raise PreparationError("input index differs from manifest commitment")


def _restore_context(
    repository: Repository,
    manifest: ExecutableManifest,
    supplied: RunSpecification | None,
    historical_wire: HistoricalWire | None = None,
    *,
    read_only: bool = False,
    artifacts: ArtifactStore | None = None,
) -> tuple[RunSpecification, str | None]:
    store = (
        repository.receipt_store(manifest.run_id)
        if repository.managed_authority
        else artifacts
        or ArtifactStore(
            repository.run_directory(manifest.run_id),
            create=not read_only and not isinstance(manifest, ExecutableRunManifestV15),
            bounded_reads=read_only,
        )
    )
    if manifest.capture == "full":
        frozen = (
            historical_wire.restore()
            if historical_wire is not None
            else validate_run_spec_json(
                store.read(manifest.specification).decode("utf-8"),
                _cache_policy_version=manifest.cache_policy_version,
            )
        )
        spec = (
            validate_run_spec(
                supplied, _cache_policy_version=manifest.cache_policy_version
            )
            if supplied is not None
            else frozen
        )
    elif manifest.configuration_location is not None:
        by_location = {s.original_location: s for s in manifest.sources}

        def verified_document(path: Path) -> object:
            source = by_location.get(str(path))
            if source is None:
                raise PreparationError("configuration discovered an unfrozen source")
            data, sig, digest = (
                _memory_source(path)
                if source.generation.apfs_volume_id is None
                else _memory_source(path, apfs_bound=True)
            )
            if sig != source.generation or digest != source.raw_sha256:
                raise PreparationError(
                    "configuration source differs from frozen identity"
                )
            return parse_document(data.decode("utf-8"), path)

        frozen = _load_run_spec(
            manifest.configuration_location,
            document_reader=verified_document,
            cache_policy_version=manifest.cache_policy_version,
        )
        spec = (
            validate_run_spec(
                supplied, _cache_policy_version=manifest.cache_policy_version
            )
            if supplied is not None
            else frozen
        )
    else:
        if supplied is None:
            raise PreparationError(
                "minimal Python-origin preparation requires the original RunSpec"
            )
        spec = validate_run_spec(
            supplied, _cache_policy_version=manifest.cache_policy_version
        )
    if historical_wire is not None and supplied is not None:
        if canonical_bytes(spec) != historical_wire.specification.raw:
            raise PreparationError(
                "supplied specification differs from historical wire"
            )
    configuration = (
        historical_wire.configuration_digest(spec)
        if historical_wire is not None
        else configuration_digest(spec)
    )
    if (
        configuration != manifest.configuration_sha256
        or assessment_digest(spec) != manifest.assessment_sha256
    ):
        raise PreparationError(
            "configuration or assessment differs from immutable manifest"
        )
    raw = (
        historical_wire.specification.encode(spec)
        if historical_wire is not None
        else canonical_bytes(spec)
    )
    committed = (manifest.specification.sha256, manifest.specification.byte_length)
    if (
        isinstance(manifest, ExecutableRunManifestV15)
        and (bytes_digest(raw), len(raw)) != committed
    ):
        from judgmentllm.gemini_batch_transport import batch_specification_bytes

        # Earlier Gemini Batch specifications used the canonical encoding.
        raw = batch_specification_bytes(
            spec,
            study=isinstance(
                manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
            ),
        )
    if (bytes_digest(raw), len(raw)) != committed:
        raise PreparationError("validated specification artifact differs from manifest")
    template: str | None = None
    for source in manifest.sources:
        if source.role == "template":
            if source.snapshot is not None:
                # Match established universal newline template loading semantics.
                import io

                with io.TextIOWrapper(
                    io.BytesIO(store.read(source.snapshot)), encoding="utf-8"
                ) as stream:
                    template = stream.read()
            else:
                path = Path(source.original_location)
                data, sig, digest = (
                    _memory_source(path)
                    if source.generation.apfs_volume_id is None
                    else _memory_source(path, apfs_bound=True)
                )
                if sig != source.generation or digest != source.raw_sha256:
                    raise PreparationError(
                        "template source differs from frozen identity"
                    )
                template = (
                    data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                )
    return spec, template


def _source_discrepancies(
    manifest: ExecutableManifest,
) -> tuple[SourceDiscrepancy, ...]:
    discrepancies: list[SourceDiscrepancy] = []
    for source in manifest.sources:
        if foreign_original(source.original_location):
            discrepancies.append(
                SourceDiscrepancy(
                    source_id=source.source_id,
                    reason="missing_or_unreadable",
                    expected_sha256=source.raw_sha256,
                )
            )
            continue
        path = Path(source.original_location)
        try:
            verify_original(
                path, source.generation, source.raw_sha256, source.byte_length
            )
        except PreparationError:
            discrepancies.append(
                SourceDiscrepancy(
                    source_id=source.source_id,
                    reason="generation_or_content_changed"
                    if path.is_file()
                    else "missing_or_unreadable",
                    expected_sha256=source.raw_sha256,
                )
            )
    return tuple(discrepancies)


def open_prepared_run(
    run_id: str,
    *,
    store: str | Path,
    spec: RunSpecification | None = None,
    capabilities: CapabilityProfile | None = None,
    capability_resolver: Callable[[RunSpecification], CapabilityProfile] | None = None,
    use_frozen_snapshot: bool = False,
    owner_token: str | None = None,
    transport_context: TransportContext
    | ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None = None,
    _gemini_owner_token: str | None = None,
    _indexed_openai_batch: bool = False,
) -> PreparedRun:
    """Verify and reopen; explicit snapshot permission is scoped to this call.

    A registered prior authorization is evidence only. An unsealed published
    manifest can finish sealing only after full independent verification under
    ownership. Any earlier interrupted preparation requires a new run.

    A managed project opens a sealed, read-only session. Close it or use it as
    a context manager to release the original and its retained read scope.
    """
    from judgmentllm._lifecycle_store import status_repository
    from judgmentllm.persistence.authority import directory_uses_authority
    from judgmentllm.project_runs import pinned_operation

    with ExitStack() as opened:
        root = opened.enter_context(pinned_operation(Path(store), run_id, sends=False))
        if directory_uses_authority(root):
            repository = opened.enter_context(status_repository(root))
            prepared = _reopen_prepared_run(
                repository,
                run_id,
                scope=None,
                spec=spec,
                capabilities=capabilities,
                capability_resolver=capability_resolver,
                use_frozen_snapshot=use_frozen_snapshot,
                owner_token=owner_token,
                transport_context=transport_context,
                gemini_owner_token=_gemini_owner_token,
                indexed_openai_batch=_indexed_openai_batch,
            )
            prepared._hold_original_scope(opened.pop_all())  # pyright: ignore[reportPrivateUsage]
            return prepared
    with ReadOnlyRepository(store) as inspection:
        _preflight_v12_write(inspection, run_id)
        root = inspection.root
        scope = _gemini_batch_scope(inspection, run_id)
        gemini_batch = scope is not None
        if _gemini_owner_token is not None and scope not in (
            GEMINI_BATCH_EXECUTION,
            VERTEX_BATCH_EXECUTION,
        ):
            raise PreparationError("Gemini Batch reopen has incompatible ownership")
        if gemini_batch and (
            inspection.get_run(run_id).manifest_sha256 is None
            or use_frozen_snapshot
            or any(
                value is not None
                for value in (
                    capabilities,
                    capability_resolver,
                    owner_token,
                    transport_context,
                )
            )
        ):
            raise PreparationError(
                "Gemini Batch reopen requires a sealed run with unchanged originals"
            )
    repository = ReadOnlyRepository(root) if gemini_batch else Repository(root)
    return _reopen_prepared_run(
        repository,
        run_id,
        scope=scope,
        spec=spec,
        capabilities=capabilities,
        capability_resolver=capability_resolver,
        use_frozen_snapshot=use_frozen_snapshot,
        owner_token=owner_token,
        transport_context=transport_context,
        gemini_owner_token=_gemini_owner_token,
        indexed_openai_batch=_indexed_openai_batch,
    )


@contextmanager
def open_original_gemini_batch_run(
    run_id: str, *, root: Path, config: Path, manifest_sha256: str
) -> Generator[PreparedRun]:
    """Open the original configured Gemini Batch preparation for local inspection."""
    with ExitStack() as cleanup:
        database = root / "registry.sqlite3"
        wal = root / "registry.sqlite3-wal"
        journal = root / "registry.sqlite3-journal"
        if os.path.lexists(journal):
            raise PreparationError("Gemini Batch registry has a rollback journal")
        if not database.is_file():
            raise NotFoundError("durable registry was not found")
        files = FileGenerationWitnesses()
        files.record(database)
        has_wal = os.path.lexists(wal)
        if has_wal:
            files.record(wal)
        scratch = verification_scratch_directory(root, reject_internal_config=True)
        repository = ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch
        )
        cleanup.callback(repository.close)
        repository.connection.execute("BEGIN")
        if repository.get_run(run_id).manifest_sha256 != manifest_sha256:
            raise PreparationError("Gemini Batch requires the exact preparation seal")
        directory = repository.run_directory(run_id)
        identity = repository.get_registered_artifact(run_id, manifest_sha256)
        with files.open(directory / "manifest.json", identity.byte_length) as stream:
            raw = stream.read(identity.byte_length + 1)
        artifacts = ArtifactStore(
            directory, create=False, bounded_reads=True, verify_open=files.open
        )
        manifest = _load_manifest(
            repository, run_id, unsealed=False, artifacts=artifacts, published_raw=raw
        )
        if (
            not isinstance(manifest, ExecutableRunManifestV16)
            or isinstance(manifest, ExecutableRunManifestV17)
            or manifest.batch_shard_count != 1
        ):
            raise PreparationError(
                "Gemini Batch requires a V16, V18 or V19 preparation with one job"
            )
        if manifest.configuration_location != str(config):
            raise PreparationError(
                "Gemini Batch requires the original configuration path"
            )
        for source in manifest.sources:
            files.record(Path(source.original_location), source.generation)
        retained = (
            manifest.specification,
            *(
                source.snapshot
                for source in manifest.sources
                if source.snapshot is not None
            ),
        )
        for artifact in retained:
            path = artifacts._path(artifact)  # pyright: ignore[reportPrivateUsage]
            if path is not None:
                files.record(path)
        cleanup.pop_all()  # The reopened session now owns the repository.
    with _reopen_prepared_run(
        repository,
        run_id,
        scope=GEMINI_BATCH_EXECUTION,
        checked_manifest=manifest,
        original_config=config,
        checked_artifacts=artifacts,
    ) as prepared:
        files.require_unchanged()
        if has_wal != os.path.lexists(wal) or os.path.lexists(journal):
            raise PreparationError("Gemini Batch registry changed during verification")
        yield prepared


def _reopen_prepared_run(
    repository: Repository,
    run_id: str,
    *,
    scope: str | None,
    spec: RunSpecification | None = None,
    capabilities: CapabilityProfile | None = None,
    capability_resolver: Callable[[RunSpecification], CapabilityProfile] | None = None,
    use_frozen_snapshot: bool = False,
    owner_token: str | None = None,
    transport_context: TransportContext
    | ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None = None,
    gemini_owner_token: str | None = None,
    checked_manifest: ExecutableManifest | None = None,
    original_config: Path | None = None,
    checked_artifacts: ArtifactStore | None = None,
    indexed_openai_batch: bool = False,
) -> PreparedRun:
    gemini_batch = scope is not None
    prepared: PreparedRun | None = None
    try:
        run = repository.get_run(run_id)
        if capabilities is not None and capability_resolver is not None:
            raise PreparationError(
                "pass capabilities or a current capability resolver, not both"
            )
        unsealed = run.manifest_sha256 is None
        if repository.managed_authority and (
            unsealed or use_frozen_snapshot or checked_manifest is not None
        ):
            raise PreparationError(
                "managed reopen requires a sealed run and its originals"
            )
        with ExitStack() as stack:
            if gemini_owner_token is not None:
                repository.require_owner(run_id, gemini_owner_token)
            elif owner_token is not None:
                owner = repository.get_owner(run_id)
                if owner is None or owner.token != owner_token:
                    raise OwnershipError("executor owner token does not match")
            elif unsealed or use_frozen_snapshot:
                stack.enter_context(ExecutorOwnership(repository, run_id))
            manifest = checked_manifest or _load_manifest(
                repository, run_id, unsealed=unsealed
            )
            if (
                manifest.managed_live_retry is not None
                and manifest.managed_live_retry.automatic_retry
            ):
                from judgmentllm.production_transport import ProductionContext

                if isinstance(transport_context, ProductionContext):
                    transport_context = replace(
                        transport_context, managed_live_automatic_retry=True
                    )
            if manifest.original_live_store_sha256 is not None:
                from judgmentllm.preparation.store_identity import (
                    original_live_store_digest,
                )

                if (
                    unsealed
                    or use_frozen_snapshot
                    or manifest.original_live_store_sha256
                    != original_live_store_digest(
                        repository.root,
                        run_id,
                        version=manifest.original_live_store_identity_version,
                    )
                ):
                    raise PreparationError(
                        "original live execution requires its committed seal and original store"
                    )
            if (
                isinstance(manifest, ExecutableRunManifestV8)
                and (manifest.task_kind == "rubric" or manifest.requires_bound_seal)
                and manifest.bound_start_identity_sha256 is not None
                and (unsealed or use_frozen_snapshot)
            ):
                raise PreparationError(
                    "bound Decisions preparation requires a committed seal and unchanged originals"
                )
            if gemini_batch and (
                not isinstance(manifest, ExecutableRunManifestV15)
                or manifest.batch_context.protocol != scope
            ):
                raise PreparationError("Gemini Batch seal scope changed during reopen")
            _verify_metadata(repository, manifest)
            artifacts = (
                repository.receipt_store(run_id)
                if repository.managed_authority
                else checked_artifacts
                or ArtifactStore(
                    repository.run_directory(run_id), create=not gemini_batch
                )
            )
            historical_wire = None
            if unsealed and any(
                foreign_original(source.original_location)
                for source in manifest.sources
            ):
                raise PreparationError("foreign originals require a sealed preparation")
            raw_manifest = (
                None
                if unsealed or repository.managed_authority
                else artifacts.read(repository.get_manifest(run_id).artifact)
            )
            if raw_manifest is not None and canonical_bytes(manifest) != raw_manifest:
                if (
                    not use_frozen_snapshot
                    or manifest.capture != "full"
                    or type(manifest) is not ExecutableRunManifestV2
                    or repository.connection.execute("PRAGMA user_version").fetchone()[
                        0
                    ]
                    != 3
                ):
                    raise PreparationError(
                        "non-native manifest requires a sealed full historical snapshot"
                    )
                historical_wire = HistoricalWire.checked(
                    manifest,
                    raw_manifest,
                    artifacts.read(manifest.specification),
                )
            if not repository.managed_authority:
                for source in manifest.sources:
                    if source.snapshot is not None:
                        artifacts.verify(source.snapshot)
            discrepancies = _source_discrepancies(manifest)
            if discrepancies and (
                manifest.capture == "minimal" or not use_frozen_snapshot
            ):
                raise PreparationError(
                    "original sources changed or disappeared; continuation is blocked"
                )
            if original_config is not None:
                spec = load_run_spec(original_config)
                if (
                    not isinstance(spec, RunSpecV3)
                    or spec.prompt.structured_output != "native"
                ):
                    raise PreparationError("Gemini Batch requires native JSON Schema")
            current, template = _restore_context(
                repository, manifest, spec, historical_wire, artifacts=checked_artifacts
            )
            if isinstance(manifest, ExecutableRunManifestV13):
                from judgmentllm.openai_batch_transport import is_native_comparative

                if manifest.native_comparative != is_native_comparative(current):
                    raise PreparationError("OpenAI Batch comparative scope differs")
            elif isinstance(manifest, ExecutableRunManifestV14):
                from judgmentllm.anthropic_batch_transport import is_native_comparative

                if manifest.native_comparative != is_native_comparative(current):
                    raise PreparationError("Anthropic Batch comparative scope differs")
            elif isinstance(manifest, ExecutableRunManifestV15):
                from judgmentllm.gemini_batch_transport import (
                    batch_generation_capabilities,
                    is_native_comparative,
                )

                if manifest.native_comparative != is_native_comparative(current):
                    raise PreparationError("Gemini Batch comparative scope differs")
                if manifest.generation.capabilities != batch_generation_capabilities(
                    current
                ):
                    raise PreparationError(
                        "Gemini Batch offline capability scope differs"
                    )
            if capability_resolver is not None:
                capabilities = capability_resolver(current)
            profile = _revalidate_record(capabilities) if capabilities else None
            from judgmentllm.preparation.decisions import DecisionsPreparedRun

            prepared_type = (
                DecisionsPreparedRun
                if isinstance(manifest, ExecutableRunManifestV8)
                else PreparedRun
            )
            prepared = prepared_type(
                repository,
                manifest,
                current,
                template,
                profile,
                record_reader=_read_record,
                artifacts=checked_artifacts,
                transport_context=transport_context,
                historical_wire=historical_wire,
                authorized_sources=frozenset(d.source_id for d in discrepancies)
                if use_frozen_snapshot and manifest.capture == "full"
                else frozenset(),
            )
            if repository.managed_authority:
                for source in manifest.sources:
                    if source.snapshot is not None:
                        prepared._managed_source_stream(source)  # pyright: ignore[reportPrivateUsage]
            prepared.verify_compatibility(capabilities=profile)
            if indexed_openai_batch:
                from judgmentllm.preparation.batch import (
                    iter_verified_openai_study_shards,
                )

                if (
                    unsealed
                    or owner_token is None
                    or use_frozen_snapshot
                    or not isinstance(manifest, ExecutableRunManifestV13)
                    or manifest.ordinary_partition is None
                    or manifest.ordinary_partition.envelope_version != 3
                ):
                    raise PreparationError(
                        "Indexed Batch reopen requires its sealed owned study run"
                    )
                repository.require_owner(run_id, owner_token)
                for _ in iter_verified_openai_study_shards(repository, manifest):
                    pass
            elif gemini_owner_token is not None and isinstance(
                manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
            ):
                from judgmentllm.execution._gemini_study_retry import retry_shards
                from judgmentllm.preparation.batch import (
                    iter_verified_gemini_study_shards,
                )

                for _ in iter_verified_gemini_study_shards(repository, manifest):
                    pass
                for _ in retry_shards(repository, manifest):
                    pass
            elif gemini_owner_token is not None:
                PreparedRun.verify_transport_index(prepared, active_gemini=True)
            else:
                prepared.verify_transport_index()
            # Independently reparse every locator before completing an interrupted
            # seal. Ordinary reopened lookups verify selected records on demand.
            if unsealed:
                if run.state != "created":
                    raise PreparationError("incomplete run state cannot be sealed")
                for _ in prepared.iter_responses():
                    pass
                for _ in prepared.iter_pairs():
                    pass
                # Recheck earlier originals after potentially long index validation.
                if _source_discrepancies(manifest) != discrepancies:
                    raise PreparationError(
                        "sources changed while recovering preparation"
                    )
            if use_frozen_snapshot and manifest.capture == "full":
                authorization = FrozenSnapshotAuthorization(
                    operation_id=uuid.uuid4().hex,
                    run_id=run_id,
                    manifest_sha256=prepared.manifest_sha256,
                    discrepancies=discrepancies,
                    occurred_at=utc_now(),
                )
                repository.register_artifact(
                    run_id,
                    artifacts.put(canonical_bytes(authorization), "application/json"),
                )
            if unsealed:
                identity = repository.get_artifact(run_id, prepared.manifest_sha256)
                repository.seal_run(
                    run_id,
                    ManifestReference(artifact=identity),
                    decisions_spec=current if isinstance(current, RunSpecV4) else None,
                )
        return prepared
    except BaseException as error:
        if prepared is not None:
            prepared.close()
        else:
            repository.close()
        if isinstance(error, (ValueError, OSError, yaml.YAMLError)):
            raise PreparationError(
                "prepared source or manifest validation failed"
            ) from None
        raise


def iter_snapshot_authorizations(
    run_id: str,
    *,
    store: str | Path,
) -> Iterator[FrozenSnapshotAuthorization]:
    """Independently discover verified audit evidence; grants no permission."""
    with Repository(store) as repository:
        digest = repository.get_manifest(run_id).artifact.sha256
        artifacts = ArtifactStore(repository.run_directory(run_id))
        for identity in repository.iter_artifacts(run_id):
            if (
                identity.media_type != "application/json"
                or identity.relative_path is None
            ):
                continue
            raw = artifacts.read(identity)
            try:
                value = json.loads(raw)
                if (
                    not isinstance(value, dict)
                    or cast(dict[str, object], value).get("kind")
                    != "frozen_snapshot_authorization"
                ):
                    continue
                authorization = FrozenSnapshotAuthorization.model_validate_json(raw)
            except ValueError:
                raise PreparationError(
                    "snapshot authorization evidence is invalid"
                ) from None
            if (
                authorization.run_id != run_id
                or authorization.manifest_sha256 != digest
            ):
                raise PreparationError(
                    "snapshot authorization evidence has inconsistent scope"
                )
            yield authorization


class InputValidationReport(ExecutionModel):
    valid: bool
    response_count: int = 0
    pair_count: int = 0
    source_count: int = 0
    issues: tuple[ValidationIssue, ...] = ()


def validate_inputs(
    spec_or_path: RunSpecification | str | Path,
    *,
    capabilities: CapabilityProfile | None = None,
    exhaustive_rendering: bool = False,
) -> InputValidationReport:
    """Complete offline validation using the same pipeline in a private local store.

    Capture follows the requested policy. The private store is removed on exit;
    minimal capture never writes assessment text even during validation.
    Set exhaustive_rendering=True to additionally render every actual request;
    default rendering checks bounded static representatives only.
    """
    import tempfile

    try:
        # Resolve via the same verified loader but keep original references by
        # validating the path itself below. prepare_run's private metadata store
        # uses requested capture; cleanup is unconditional and no user store exists.
        with tempfile.TemporaryDirectory(prefix="judgmentllm-validation-") as temporary:
            with prepare_run(
                spec_or_path,
                store=temporary,
                run_id="validation",
                capabilities=capabilities,
                exhaustive_rendering=exhaustive_rendering,
            ) as prepared:
                return InputValidationReport(
                    valid=True,
                    response_count=sum(
                        s.record_count
                        for s in prepared.manifest.sources
                        if s.role == "response"
                    ),
                    pair_count=sum(
                        s.record_count
                        for s in prepared.manifest.sources
                        if s.role == "pair"
                    ),
                    source_count=len(prepared.manifest.sources),
                )
    except (PreparationError, ValueError):
        return InputValidationReport(
            valid=False,
            issues=(
                ValidationIssue(
                    code="invalid_inputs",
                    field="input",
                    message="source/configuration validation failed",
                    severity="error",
                ),
            ),
        )
