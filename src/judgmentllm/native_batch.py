"""Public native-batch lifecycle and bounded collection of accepted work."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from asyncio import sleep
from collections.abc import Awaitable, Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, TypeVar, Unpack

from judgmentllm._batch_progress import (
    BatchProgressReporter,
    managed_collection_progress,
    observe_managed_collection,
    preparation_progress,
)
from judgmentllm._lifecycle_store import discover_store, status_repository
from judgmentllm._lifecycle_store import resolve_control_run as resolve_run
from judgmentllm._lifecycle_store import resolve_run as resolve_run_for_inspection
from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
    AnthropicBatchContextV1,
    AnthropicBatchCreateProofV1,
    AnthropicOriginalJobV1,
    AnthropicStudyCapacityV1,
    BatchCollectionDiagnosticV1,
    BatchControlOptionsV1,
    BatchDiagnosticV1,
    BatchMockOptions,
    BatchOccurrenceCrosswalkV1,
    BatchOperationReceiptV1,
    BatchOriginalAuditV1,
    BatchProviderPressureV1,
    BatchResultExpiryV1,
    BatchRunStatusV1,
    BatchSubmitLimitsV1,
    GeminiBatchExecutionContextV1,
    GeminiStudyCapacityStatusV1,
    OpenAIBatchCreateProofV1,
    OpenAIJobOptionsV1,
    OpenAIStudyCapacityV1,
    padded_input_tokens,
)
from judgmentllm.config import RunSpecification, RunSpecV3, RunSpecV4
from judgmentllm.execution._openai_batch_retry_dispatch import OpenAIBatchRetryStatusV1
from judgmentllm.execution.anthropic_batch_retry import (
    AnthropicBatchRetryRequestV1,
    AnthropicBatchRetrySelectionV1,
    AnthropicBatchRetryStatusV1,
    RetryCommand,
)
from judgmentllm.execution.batch_crosswalk import (
    BatchCrosswalkFileV1,
    BatchResultCutV1,
    publish_batch_crosswalk,
    read_batch_result_cut,
)
from judgmentllm.execution.batch_exports import (
    BatchAuditReportV1,
    BatchAuditReportV2,
    BatchAuditReportV3,
    BatchAuditReportV4,
    BatchAuditReportV5,
)
from judgmentllm.execution.batch_rubric_schedule import (
    BatchRubricScheduleV1,
    BatchRubricScheduleV2,
    require_canonical_rubric_run_directory,
    write_batch_rubric_schedule,
)
from judgmentllm.execution.batch_terminal_outcomes import (
    BatchTerminalOutcomesV1,
    write_batch_terminal_outcomes,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    CollectWaitPass,
    CollectWaitScope,
    Fault,
    GeminiInvocationBudget,
    InvocationBudget,
)
from judgmentllm.execution.native_retry_public import NativeRetryUnsettledV1
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
    select_openai_batch_retry_candidates,
)
from judgmentllm.installed_identity import read_installed_identity
from judgmentllm.lifecycle import (
    _checked_spec,  # pyright: ignore[reportPrivateUsage]
    _errors,  # pyright: ignore[reportPrivateUsage]
    _no_event_loop,  # pyright: ignore[reportPrivateUsage]
    export_managed_preparation,
)
from judgmentllm.lifecycle_errors import BatchCollectionInterrupted
from judgmentllm.lifecycle_models import BatchProgress, LifecycleError, RetrySelection
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    IntegrityError,
    ManagedSchedulingStopped,
    NotFoundError,
)
from judgmentllm.persistence.native_batch import (
    detail,
    latest,
    record_stop,
    require_storage,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    Repository,
    run_directory_path,
    verification_scratch_directory,
)
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _preflight_v12_write,  # pyright: ignore[reportPrivateUsage]
    _require_new_run,  # pyright: ignore[reportPrivateUsage]
    preflight_run_write,  # pyright: ignore[reportPrivateUsage]
    prepare_run,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifest,
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV16,
    ExecutableRunManifestV17,
    ExecutableRunManifestV18,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
    NativeBatchManifest,
)
from judgmentllm.providers.batch_mock import MockBatchAdapter, require_mock_batch
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld
from judgmentllm.storage import StorageEstimateV1, estimate_manifest_storage

if TYPE_CHECKING:
    from judgmentllm.execution._anthropic_batch_admission import (
        StudyBatchFixtureAdmission,
    )
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        GeminiBatchRetryCandidateV1,
        GeminiBatchRetryInspectionV1,
    )
    from judgmentllm.execution._openai_batch_admission import StudyLimits
    from judgmentllm.execution._openai_batch_retry_dispatch import (
        OpenAIBatchRetryCommand,
    )
    from judgmentllm.execution.anthropic_batch import BoundBatchOutcome
    from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
    from judgmentllm.providers.gemini_batch import GeminiBatchAdapter
    from judgmentllm.study.execution import CredentialBinding


MAX_COLLECT_WAIT_SECONDS = 24 * 60 * 60
_MIN_COLLECT_PASS_INTERVAL = 30
_WaitStatus = TypeVar("_WaitStatus", bound=BatchRunStatusV1)


def _admit_anthropic_fixture(context: AnthropicBatchContextV1) -> AnthropicBatchAdapter:
    """Only the private offline test harness supplies a transport here."""
    raise LifecycleError(
        "unsupported_capability", "Anthropic Batch remote controls are disabled"
    )


def _admit_anthropic_study_fixture(
    run_id: str, root: Path, seal: str, selector: str
) -> StudyBatchFixtureAdmission:
    """Private installed-test seam. No production policy issuer is admitted."""
    raise LifecycleError(
        "unsupported_capability",
        "Anthropic study Batch requires independently reviewed production admission",
    )


async def _run_anthropic_study(
    identifier: str,
    root: Path,
    seal: str,
    *,
    selector: str,
    budget: InvocationBudget | None = None,
    approving: bool = False,
    fault: Fault | None = None,
) -> BoundBatchOutcome:
    from judgmentllm.execution._anthropic_batch_admission import (
        STUDY_CREDENTIAL_SELECTOR,
        HaikuStudyKeyringPolicyV1,
        StudyBatchFixtureAdmission,
        StudyBatchFixturePolicyV1,
    )
    from judgmentllm.execution.anthropic_batch import (
        _run_bound_control,  # pyright: ignore[reportPrivateUsage]
    )

    if selector != STUDY_CREDENTIAL_SELECTOR or "ANTHROPIC_API_KEY" in os.environ:
        raise LifecycleError(
            "validation",
            "Anthropic study Batch requires provider=anthropic and no ambient Anthropic key",
        )
    budget = budget or InvocationBudget(BatchControlOptionsV1())
    grant = _admit_anthropic_study_fixture(identifier, root, seal, selector)
    if (
        type(grant) is not StudyBatchFixtureAdmission
        or type(grant.policy)
        not in (StudyBatchFixturePolicyV1, HaikuStudyKeyringPolicyV1)
        or (grant.seal, grant.selector) != (seal, selector)
    ):
        raise LifecycleError(
            "validation", "Anthropic study Batch requires its exact sealed local policy"
        )
    if isinstance(grant.policy, HaikuStudyKeyringPolicyV1) and (
        budget.options.deadline_seconds > 30
        or budget.options.max_polls > 30
        or budget.options.max_io_steps > 1024
        or budget.options.max_result_rows > 128
    ):
        raise LifecycleError("validation", "Haiku Batch exceeds its collection bounds")
    return await _run_bound_control(
        identifier,
        root,
        grant,
        budget,
        approving=approving,
        fault=fault,
    )


def _anthropic_control_status(
    identifier: str,
    root: Path,
    budget: InvocationBudget,
    result: BoundBatchOutcome,
    *,
    under_ownership: bool = False,
) -> BatchRunStatusV1:
    status = _batch_status(identifier, root, preserve_files=not under_ownership)
    outcome = result.outcome
    if status.outcome == "error" or (budget.waiting and status.batch.conflicts):
        outcome = "error"
    collection = status.collection
    if collection is not None and (result.selection_pending or result.collection_codes):
        codes = {*collection.codes, *result.collection_codes}
        if result.collection_budget_unfit:
            codes.add("collection_budget_unfit")
        collection = collection.model_copy(
            update={
                "selection_pending": result.selection_pending,
                "codes": tuple(sorted(codes)),
            }
        )
    return status.model_copy(
        update={
            "outcome": outcome,
            "collection": collection,
            "create_receipt": result.create_receipt,
            "create_proof_sha256": result.create_proof_sha256,
        }
    )


def _admit_gemini_fixture(context: GeminiBatchExecutionContextV1) -> GeminiBatchAdapter:
    raise LifecycleError(
        "unsupported_capability", "Gemini Batch remote controls are disabled"
    )


class BatchContinuationV1(TypedDict, total=False):
    store: str | Path | None
    spec: RunSpecification | None
    use_frozen_snapshot: bool
    mock: BatchMockOptions | None
    options: BatchControlOptionsV1 | None
    _fault: Fault | None
    retry: RetrySelection | None
    gemini_keyring_seal: str | None
    gemini_developer_seal: str | None
    gemini_vertex_seal: str | None
    gemini_retry_download: bool
    anthropic_study_seal: str | None
    openai_study_seal: str | None
    openai_keyring_seal: str | None
    submit_limits: BatchSubmitLimitsV1 | None
    expected_create_proof_sha256: str | None
    publish_settled_cut: bool
    original_only: bool


def _batch_storage_estimate(
    repository: Repository,
    identifier: str,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    pending: int,
) -> StorageEstimateV1:
    from judgmentllm.execution.managed_batch_exports import (
        has_unpublished_batch_projection,
    )

    prepared_bytes, largest_input = repository.connection.execute(
        "SELECT sum(json_extract(record_json,'$.input.byte_length')),"
        "coalesce(max(json_extract(record_json,'$.input.byte_length')),0) "
        "FROM batch_preparations WHERE run_id=? AND ordinal<?",
        (identifier, manifest.batch_shard_count),
    ).fetchone()
    requests = manifest.batch_member_count
    tasks = (
        sum(
            source.record_count
            for source in manifest.sources
            if source.role == "response"
        )
        * len(manifest.traits)
        if manifest.task_kind == "rubric"
        else requests
    )
    return estimate_manifest_storage(
        repository.root,
        manifest,
        requests=requests,
        tasks=max(requests, tasks),
        pending_requests=pending,
        prepared_input_bytes=prepared_bytes,
        largest_staged_input=largest_input,
        unpublished_projection=pending == 0
        and has_unpublished_batch_projection(repository, identifier, manifest),
    )


def prepare_batch(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    run_id: str | None = None,
    mock: BatchMockOptions | None = None,
    enable_remote: bool = False,
    gemini_expanded_result_file: bool = False,
    gemini_stream_result_file: bool = False,
    openai_job_options: OpenAIJobOptionsV1 | None = None,
    job_size: BatchJobSizeV1 | None = None,
    progress: BatchProgress | None = None,
    automatic_retry: bool = False,
) -> BatchRunStatusV1:
    """Freeze all members and shards offline, with optional advisory progress."""
    return _prepare_batch(
        spec_or_path,
        store=store,
        run_id=run_id,
        mock=mock,
        enable_remote=enable_remote,
        gemini_expanded_result_file=gemini_expanded_result_file,
        gemini_stream_result_file=gemini_stream_result_file,
        openai_job_options=openai_job_options,
        job_size=job_size,
        progress=progress,
        automatic_retry=automatic_retry,
    )


def _prepare_batch(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    run_id: str | None = None,
    mock: BatchMockOptions | None = None,
    enable_remote: bool = False,
    gemini_expanded_result_file: bool = False,
    gemini_stream_result_file: bool = False,
    job_targets: BatchJobSizeV1 | None = None,
    openai_job_options: OpenAIJobOptionsV1 | None = None,
    job_size: BatchJobSizeV1 | None = None,
    progress: BatchProgress | None = None,
    automatic_retry: bool = False,
    _legacy_gemini_fixture: bool = False,
    _before_seal: Callable[[], None] | None = None,
) -> BatchRunStatusV1:
    """Allow targeted partitions only for developer-staged preparation."""
    with (
        _errors(run_id, Path(store) if store is not None else None),
        preparation_progress(progress) as report,
        ExitStack() as scope,
    ):
        spec = _checked_spec(spec_or_path)
        from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1

        gemini_study_capacity = (
            GeminiBatchStudyCapacityV1(backend="vertex")
            if spec.provider == "vertex" and spec.execution.mode == "batch_native"
            else None
        )
        if gemini_study_capacity is not None:
            enable_remote = True
        if job_size is not None:
            job_size = BatchJobSizeV1.model_validate(job_size)
            if openai_job_options is not None or job_targets is not None:
                raise ValueError("Use one Batch job size option")
            if spec.provider in ("gemini", "vertex"):
                gemini_study_capacity = GeminiBatchStudyCapacityV1(
                    backend="developer" if spec.provider == "gemini" else "vertex",
                    max_requests=job_size.max_requests,
                    max_input_bytes=job_size.max_input_bytes,
                )
                enable_remote = True
        if (
            spec.provider == "gemini"
            and isinstance(spec, RunSpecV3)
            and spec.execution.mode == "batch_native"
            and spec.prompt.structured_output == "native"
            and not _legacy_gemini_fixture
            and gemini_study_capacity is None
        ):
            gemini_study_capacity = GeminiBatchStudyCapacityV1(backend="developer")
            enable_remote = True
        if job_targets is not None:
            job_targets = BatchJobSizeV1.model_validate(job_targets)
        if gemini_expanded_result_file and gemini_stream_result_file:
            raise ValueError("Choose one Gemini result File envelope")
        if (
            gemini_study_capacity is not None
            and gemini_study_capacity.backend == "developer"
        ):
            gemini_expanded_result_file = gemini_stream_result_file = False
        if (
            gemini_expanded_result_file or gemini_stream_result_file
        ) and not enable_remote:
            raise ValueError("Gemini result File options require --enable-remote")
        if enable_remote and spec.provider not in ("gemini", "vertex"):
            raise ValueError("only Gemini Batch accepts execution preparation intent")
        openai = spec.provider == "openai" and spec.schema_version == 3
        partition_override = None
        if job_size is not None and spec.provider not in ("gemini", "vertex"):
            if openai:
                openai_job_options = OpenAIJobOptionsV1.model_validate(
                    job_size.model_dump()
                )
            elif spec.provider != "anthropic":
                raise ValueError(
                    "Job size options require ordinary OpenAI, Anthropic or Gemini Batch"
                )
        if openai_job_options is not None and (not openai or job_targets is not None):
            raise ValueError(
                "OpenAI job options require ordinary OpenAI Batch preparation"
            )
        root = discover_store(store, spec)
        from judgmentllm.project_runs import require_verified_batch_store

        require_verified_batch_store(root)
        managed = directory_uses_authority(root)
        configured_retry = (
            not isinstance(spec, RunSpecV4) and spec.execution.automatic_retry
        )
        if automatic_retry or configured_retry:
            from judgmentllm.anthropic_batch_transport import (
                ANTHROPIC_BATCH_NATIVE_MODELS,
            )
            from judgmentllm.cache_policy import OPENAI_RESPONSES_BATCH_NATIVE_MODELS
            from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS

            if (
                not managed
                or not isinstance(spec, RunSpecV3)
                or spec.execution.mode != "batch_native"
                or not (
                    spec.provider == "gemini"
                    and spec.endpoint == "models.generate_content"
                    and spec.model in GEMINI_BATCH_NATIVE_MODELS
                    and gemini_study_capacity is not None
                    and gemini_study_capacity.backend == "developer"
                    or openai
                    and spec.endpoint == "responses"
                    and spec.model in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
                    and job_targets is None
                    or spec.provider == "anthropic"
                    and spec.endpoint == "messages"
                    and spec.model in ANTHROPIC_BATCH_NATIVE_MODELS
                    and job_targets is None
                )
            ):
                raise ValueError(
                    "Automatic retry requires a supported ordinary managed native Batch run."
                )
            if not configured_retry:
                spec = spec.model_copy(
                    update={
                        "execution": spec.execution.model_copy(
                            update={"automatic_retry": True}
                        ),
                    }
                )
                spec_or_path = spec
        if spec.provider == "gemini" and spec.cache_policy_version == 3 and not managed:
            raise ValueError(
                "Gemini Batch named caching requires an original managed store"
            )
        if (
            not isinstance(spec, RunSpecV4)
            and spec.execution.batch_capacity is not None
            and (
                not isinstance(spec, RunSpecV3)
                or not managed
                or spec.provider not in ("openai", "anthropic", "gemini")
                or spec.prompt.structured_output != "native"
                or spec.execution.cache_policy != "off"
                and not (spec.provider == "gemini" and spec.cache_policy_version == 3)
                or job_targets is not None
                or (
                    openai_job_options is not None
                    and openai_job_options.queue_input_tokens is not None
                )
            )
        ):
            raise ValueError(
                "execution.batch_capacity requires a managed cache-off native provider "
                "route without a separate job-planning queue allowance"
            )
        if openai:
            from judgmentllm.openai_batch_transport import (
                ordinary_partition_override,
                require_openai_batch,
            )

            require_openai_batch(spec)
            if openai_job_options is not None:
                options = OpenAIJobOptionsV1.model_validate_json(
                    openai_job_options.model_dump_json()
                )
                partition_override = ordinary_partition_override(
                    spec, options, offline_explicit=managed
                )
            if mock is not None:
                raise ValueError("mock controls cannot configure an OpenAI Batch run")
        elif spec.provider == "anthropic":
            from judgmentllm.anthropic_batch_transport import require_anthropic_batch

            if mock is not None:
                raise ValueError(
                    "mock controls cannot configure an Anthropic Batch run"
                )
            require_anthropic_batch(spec)
        elif spec.provider == "gemini":
            from judgmentllm.gemini_batch_transport import (
                execution_context,
                require_gemini_batch,
            )

            if enable_remote:
                execution_context(
                    spec, ordinary=managed and gemini_study_capacity is not None
                )
            else:
                require_gemini_batch(spec)
            if mock is not None:
                raise ValueError("mock controls cannot configure a Gemini Batch run")
        elif spec.provider == "vertex":
            from judgmentllm.vertex_batch_transport import require_vertex_batch

            if (
                mock is not None
                or gemini_expanded_result_file
                or gemini_stream_result_file
            ):
                raise ValueError("Vertex Batch requires the regional BigQuery route")
            require_vertex_batch(spec)
        else:
            require_mock_batch(spec)
        if managed and spec.provider == "vertex":
            raise LifecycleError(
                "unsupported_capability",
                "Managed Vertex Batch preparation is unavailable",
            )
        identifier = run_id or uuid.uuid4().hex
        if not managed and (root / "registry.sqlite3").exists():
            with ReadOnlyRepository(root) as repository:
                require_storage(repository)
                _require_new_run(
                    repository, identifier, only_gemini_batch=spec.provider != "gemini"
                )
                repository.require_preparation_root(gemini_execution=enable_remote)
        if openai:
            from judgmentllm.openai_batch_transport import batch_context
            from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

            adapter = OpenAIBatchAdapter(batch_context(spec))
            adapter.validate(spec)
        elif spec.provider == "anthropic":
            from judgmentllm.anthropic_batch_transport import batch_context
            from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter

            adapter = AnthropicBatchAdapter(batch_context(spec))
            adapter.validate(spec)
        elif spec.provider not in ("gemini", "vertex"):
            options = mock or BatchMockOptions()
            adapter = MockBatchAdapter(
                options.ledger_path or root / "mock-batch-service.sqlite3",
                options,
                create=True,
            )
        else:
            adapter = None
        with prepare_run(
            spec_or_path,
            store=root,
            run_id=identifier,
            capabilities=adapter.capabilities(spec) if adapter is not None else None,
            exhaustive_rendering=True,
            _batch_adapter=adapter,
            _batch_job_targets=job_targets,
            _ordinary_openai_batch=openai and job_targets is None,
            _ordinary_anthropic_batch=spec.provider == "anthropic",
            _anthropic_job_targets=job_size if spec.provider == "anthropic" else None,
            _openai_partition_override=partition_override,
            _gemini_execution=enable_remote,
            _gemini_study_capacity=gemini_study_capacity,
            _gemini_expanded_result_file=gemini_expanded_result_file,
            _gemini_stream_result_file=gemini_stream_result_file,
            _batch_phase=(lambda stage: report(stage, None)) if report else None,
            _managed_scope=scope if managed else None,
            _before_seal=_before_seal,
        ):
            pass
        scope.close()
        if managed:
            export_managed_preparation(identifier, store=root)
        status = get_batch_status(identifier, store=root)
        if report is not None:
            report("prepared", status)
        return status


def get_batch_status(
    run_id: str | Path, *, store: str | Path | None = None, original_job_offset: int = 0
) -> BatchRunStatusV1:
    """Read status and its verified manifest seal from one local snapshot."""
    with _errors():
        selected = discover_store(store)
        if directory_uses_authority(selected):
            identifier, root = str(run_id), selected
        else:
            identifier, root = resolve_run_for_inspection(
                run_id, store, allow_v12_posix_read=True
            )
    return _batch_status(
        identifier,
        root,
        allow_v12_posix_read=True,
        original_job_offset=original_job_offset,
        include_storage=True,
    )


def _study_retry_selection_limit(  # pyright: ignore[reportUnusedFunction]
    run_id: str | Path, store: str | Path | None
) -> int:
    """Extend the portable selector only for a sealed study capacity run."""
    try:
        root = discover_store(store)
        if directory_uses_authority(root):
            with status_repository(root) as repository:
                manifest = _load_manifest(repository, str(run_id), unsealed=False)
        else:
            identifier, root = resolve_run_for_inspection(
                run_id, store, allow_v12_posix_read=True, preserve_files=True
            )
            with ReadOnlyRepository(
                root,
                preserve_files=True,
                scratch_directory=_batch_verification_scratch(root),
            ) as repository:
                manifest = _load_manifest(repository, identifier, unsealed=False)
    except (NotFoundError, FileNotFoundError):
        return 0
    except LifecycleError as error:
        if error.category == "not_found":
            return 0
        raise
    if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)) or (
        isinstance(manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14))
        and manifest.ordinary_partition is not None
        and manifest.ordinary_partition.envelope_version
        == (3 if isinstance(manifest, ExecutableRunManifestV13) else 2)
    ):
        return manifest.batch_member_count
    return 0


def _gemini_study_retry_backend(
    run_id: str, store: Path
) -> Literal["developer", "vertex"] | None:  # pyright: ignore[reportUnusedFunction]
    with _errors(run_id, store):
        root = discover_store(store)
        if directory_uses_authority(root):
            with status_repository(root) as repository:
                manifest = _load_manifest(repository, run_id, unsealed=False)
        else:
            scratch = _batch_verification_scratch(root)
            identifier, root = resolve_run_for_inspection(
                run_id,
                root,
                allow_v12_posix_read=True,
                preserve_files=True,
                scratch_directory=scratch,
            )
            with ReadOnlyRepository(
                root, preserve_files=True, scratch_directory=scratch
            ) as repository:
                manifest = _load_manifest(
                    repository, identifier, unsealed=False, allow_v12_posix_read=True
                )
        if isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
            return manifest.batch_context.study_capacity.backend
    return None


def inspect_gemini_batch_retry(
    run_id: str,
    *,
    store: str | Path,
    bundle_id: str,
    request_uids: Sequence[str] | None = None,
) -> GeminiBatchRetryInspectionV1:
    """Inspect structured terminal candidates from a named Gemini Batch cut."""
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        inspect_terminal_candidates,
    )

    root = Path(store).resolve()
    with _errors(run_id, root):
        _require_sha256(bundle_id, "Gemini study Batch audit ID")
        return inspect_terminal_candidates(run_id, root, bundle_id, request_uids)


def retry_gemini_batch(
    run_id: str,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
) -> BatchRunStatusV1:
    """Authorize the selected original failures and dispatch under original authority."""
    _no_event_loop("retry_gemini_batch")
    return asyncio.run(
        aretry_gemini_batch(
            run_id,
            store=store,
            bundle_id=bundle_id,
            retry_id=retry_id,
            request_uids=request_uids,
            spec=spec,
            options=options,
            wait_seconds=wait_seconds,
        )
    )


async def aretry_gemini_batch(
    run_id: str,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
    _require_first: bool = False,
    _resume: bool = False,
    _essay_scope: bool = False,
) -> BatchRunStatusV1:
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        inspect_terminal_candidates,
        require_gemini_retry_qualification,
    )
    from judgmentllm.providers.gemini_batch import GeminiBatchAdapter

    root = Path(store).resolve()
    entered = asyncio.get_running_loop().time()
    with _errors(run_id, root):
        if directory_uses_authority(root):
            with status_repository(root) as repository:
                manifest = _load_manifest(repository, run_id, unsealed=False)
                seal = repository.get_manifest(run_id).artifact.sha256
            if (
                not isinstance(manifest, ExecutableRunManifestV20)
                or manifest.native_batch_retry_version != 1
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed Gemini selected-member retry is unavailable on this saved seal",
                )
            _require_sha256(bundle_id, "Gemini study Batch audit ID")

            async def managed_pass(
                scheduled: CollectWaitPass | None, control: BatchControlOptionsV1
            ) -> BatchRunStatusV1:
                return await _control_managed_gemini_batch(
                    "wait"
                    if scheduled is not None
                    else "resume"
                    if _resume
                    else "submit",
                    run_id,
                    root,
                    seal,
                    entered if scheduled is None else asyncio.get_running_loop().time(),
                    spec=spec,
                    options=control,
                    scheduled=scheduled,
                    fault=None,
                    retry=(retry_id, bundle_id, request_uids),
                    require_first=_require_first,
                    essay_scope=_essay_scope,
                )

            if wait_seconds is None:
                return await managed_pass(None, options or BatchControlOptionsV1())
            return await _schedule_batch_wait(
                managed_pass,
                wait_seconds,
                entered=entered,
                options=options,
                advance_retry=True,
                long_pass=True,
            )
        backend = _gemini_study_retry_backend(run_id, root)
        if backend is None:
            raise LifecycleError(
                "validation", "Gemini retry requires a sealed study Batch run"
            )
        require_gemini_retry_qualification(backend)
        _require_sha256(bundle_id, "Gemini study Batch audit ID")
        inspection = inspect_terminal_candidates(
            run_id, root, bundle_id, request_uids, existing_retry=retry_id
        )
        with ReadOnlyRepository(root) as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
            seal = repository.get_manifest(run_id).artifact.sha256
        assert isinstance(
            manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
        )
        action: Literal["submit", "wait"] = "submit" if wait_seconds is None else "wait"
        registration = (retry_id, inspection)

        async def run_pass(
            scheduled: CollectWaitPass | None, control: BatchControlOptionsV1
        ) -> BatchRunStatusV1:
            if isinstance(manifest, ExecutableRunManifestV21):
                return await _control_vertex_batch(
                    action,
                    run_id,
                    root,
                    manifest,
                    spec,
                    control,
                    entered if scheduled is None else asyncio.get_running_loop().time(),
                    scheduled,
                    None,
                    study_retry=registration,
                )
            adapter = GeminiBatchAdapter._developer_live(  # pyright: ignore[reportPrivateUsage]
                manifest.batch_context, configured=True
            )
            if "max_io_steps" not in control.model_fields_set:
                context = manifest.batch_context
                control = control.model_copy(
                    update={
                        "max_io_steps": 1024
                        + context.max_source_bytes // 65_536
                        + 4 * context.limits.max_members,
                    }
                )
            budget = GeminiInvocationBudget(
                control,
                waiting=action == "wait",
                entered=entered
                if scheduled is None
                else asyncio.get_running_loop().time(),
            )
            if scheduled is not None:
                budget.schedule_pass(scheduled)
            return await _control_gemini(
                action,
                run_id,
                root,
                spec,
                adapter,
                budget,
                None,
                gemini_developer_seal=seal,
                study_retry=registration,
            )

        if wait_seconds is None:
            return await run_pass(None, options or BatchControlOptionsV1())
        return await _schedule_batch_wait(
            run_pass,
            wait_seconds,
            entered=entered,
            options=options,
            advance_retry=True,
            long_pass=True,
        )


def managed_batch_retry(
    run_id: str,
    *,
    store: Path,
    action: Literal["retry", "new", "resume", "outcome"] = "retry",
    inspect: bool = False,
    item_ids: Sequence[str] | None = None,
    pair_uids: Sequence[str] | None = None,
    request_uids: Sequence[str] | None = None,
    wait_seconds: float | None = None,
    _visit: Callable[
        [
            Repository,
            GeminiBatchRetryCandidateV1
            | OpenAIBatchRetryRequest
            | AnthropicBatchRetryRequestV1,
        ],
        None,
    ]
    | None = None,
) -> (
    BatchRunStatusV1
    | GeminiBatchRetryInspectionV1
    | OpenAIBatchRetrySelection
    | AnthropicBatchRetrySelectionV1
    | NativeRetryUnsettledV1
):
    """Retry a managed Batch using the saved run and its research identities."""
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        inspect_terminal_candidates,
    )
    from judgmentllm.execution._gemini_study_release import managed_original_settlements
    from judgmentllm.execution._gemini_study_retry import (
        managed_retry_plan,
        managed_retry_ready,
        managed_retry_selector,
        retry_shards,
    )
    from judgmentllm.execution.batch_retry_selection import (
        essay_retry_scope,
        research_request_uids,
    )
    from judgmentllm.execution.managed_batch_exports import (
        export_managed_batch_audit,
        find_managed_original_audit,
    )
    from judgmentllm.execution.native_retry_disposition import partition_disposition
    from judgmentllm.execution.native_retry_public import (
        managed_responses_or_messages_retry,
        retry_disposition,
    )
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.planning import stable_id

    root = store.resolve()
    with _errors(run_id, root):
        if not directory_uses_authority(root):
            raise LifecycleError(
                "unsupported_capability", "Use the saved managed Batch run."
            )
        if sum(value is not None for value in (item_ids, pair_uids, request_uids)) > 1:
            raise LifecycleError("validation", "Choose one kind of retry selector.")
        if (inspect or action in ("resume", "outcome")) and any(
            value is not None for value in (item_ids, pair_uids, request_uids)
        ):
            raise LifecycleError(
                "validation", "Inspect or reopen the retry using the saved run."
            )
        if (inspect or action == "outcome") and wait_seconds is not None:
            raise LifecycleError(
                "validation", "Offline retry inspection does not take a wait window."
            )
        with status_repository(root) as repository:
            assert isinstance(repository, AuthorityRepository)
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if (
                isinstance(manifest, ExecutableRunManifestV20)
                and manifest.native_batch_retry_version != 1
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "This saved Gemini Developer seal lacks checked selected-member retry authority. "
                    "Original recovery and named candidate inspection remain available.",
                )
            other_route = isinstance(
                manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
            )
            if not other_route and (
                not isinstance(manifest, ExecutableRunManifestV20)
                or manifest.native_batch_retry_version != 1
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "This saved run does not support the managed selector.",
                )
            essay_retry_id = None
            if item_ids is not None:
                essay_retry_id, request_uids = essay_retry_scope(
                    repository, run_id, item_ids
                )
            if pair_uids is not None:
                request_uids = research_request_uids(
                    repository, run_id, "pair_uid", pair_uids
                )
            if request_uids is not None and (
                not request_uids or len(set(request_uids)) != len(request_uids)
            ):
                raise LifecycleError(
                    "validation", "Select distinct original Batch requests."
                )
            retry_id = essay_retry_id or stable_id(
                "native-batch-retry-selector",
                run_id,
                None if request_uids is None else tuple(sorted(request_uids)),
            )
            plan = None
            shards = ()
            original_cut = None
            settled = False
            if isinstance(manifest, ExecutableRunManifestV20):
                plan = managed_retry_plan(
                    repository,
                    run_id,
                    None if action in ("resume", "outcome") else retry_id,
                )
                if plan is None and not inspect:
                    original_cut = find_managed_original_audit(
                        repository, manifest, newest=True
                    )
                settled = False
                if plan is not None:
                    retry_id = plan.retry_id
                    request_uids = managed_retry_selector(repository, plan)
                    shards = tuple(
                        retry_shards(repository, manifest, retry_id=retry_id)
                    )
                    settled = managed_retry_ready(repository, plan, shards) and all(
                        partition_disposition(repository, shard).closed
                        for shard in shards
                    )
        if isinstance(manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)):
            return managed_responses_or_messages_retry(
                root,
                manifest,
                retry_id,
                action=action,
                inspect=inspect,
                request_uids=request_uids,
                wait_seconds=wait_seconds,
                visit=_visit,
                essay_scope=item_ids is not None,
            )
        if inspect:
            return inspect_terminal_candidates(run_id, root, None, None, visit=_visit)
        if action == "outcome" or settled or (action == "resume" and plan is None):
            status = get_batch_status(run_id, store=root)
            if plan is None:
                return status
            with status_repository(root) as repository:
                assert isinstance(repository, AuthorityRepository)
                return retry_disposition(
                    repository,
                    status,
                    retry_id,
                    plan.bundle_id,
                    automatic=plan.automatic,
                    partitions=shards,
                    settled=settled,
                    empty=plan.member_count == 0,
                )
        if plan is None and original_cut is None:
            assert isinstance(manifest, ExecutableRunManifestV20)
            with status_repository(root) as repository:
                if (
                    len(managed_original_settlements(repository, manifest))
                    != manifest.batch_shard_count
                ):
                    raise LifecycleError(
                        "validation",
                        "Collect and verify the original Gemini Batch sources.",
                    )
        bundle_id = (
            plan.bundle_id
            if plan is not None
            else original_cut.bundle_id
            if original_cut is not None
            else export_managed_batch_audit(
                run_id, root, bundle_id=None
            ).manifest.bundle_id
        )
        _no_event_loop("managed_batch_retry")
        status = asyncio.run(
            aretry_gemini_batch(
                run_id,
                store=root,
                bundle_id=bundle_id,
                retry_id=retry_id,
                request_uids=request_uids,
                wait_seconds=wait_seconds,
                _require_first=action == "retry",
                _resume=plan is not None,
                _essay_scope=item_ids is not None and plan is None,
            )
        )

        with status_repository(root) as repository:
            assert isinstance(repository, AuthorityRepository)
            plan = managed_retry_plan(repository, run_id, retry_id)
            if plan is None:
                return status
            shards = tuple(retry_shards(repository, manifest, retry_id=retry_id))
            settled = managed_retry_ready(repository, plan, shards) and all(
                partition_disposition(repository, shard).closed for shard in shards
            )
            return retry_disposition(
                repository,
                status,
                retry_id,
                plan.bundle_id,
                automatic=plan.automatic,
                partitions=shards,
                settled=settled,
                empty=plan.member_count == 0,
            )


def get_batch_create_proof(
    run_id: str,
    *,
    store: str | Path,
    manifest_sha256: str,
    expected_create_proof_sha256: str | None = None,
    shard_id: str | None = None,
) -> AnthropicBatchCreateProofV1 | OpenAIBatchCreateProofV1:
    """Read the original ordinary create from the exact sealed run."""
    from judgmentllm.execution._openai_batch_admission import (
        read_ordinary_direct_create_proof,
    )
    from judgmentllm.execution.anthropic_batch import read_ordinary_create_proof

    with _errors():
        _require_sha256(manifest_sha256, "preparation seal")
        if expected_create_proof_sha256 is not None:
            _require_sha256(expected_create_proof_sha256, "create proof")
        root = Path(store).resolve()
        scratch = _batch_verification_scratch(root)
    with _errors(run_id, root):
        repository = ReadOnlyRepository(
            root, preserve_files=True, allow_wal_appends=True, scratch_directory=scratch
        )
        with repository:
            repository.connection.execute("BEGIN")
            if shard_id is not None:
                from judgmentllm.execution._anthropic_original_waves import (
                    read_wave_create_proof,
                )

                manifest = _load_manifest(
                    repository, run_id, unsealed=False, registered_manifest=True
                )
                if (
                    not isinstance(manifest, ExecutableRunManifestV14)
                    or manifest.ordinary_partition is None
                ):
                    raise LifecycleError(
                        "unsupported_capability",
                        "A shard selector requires an Anthropic original wave run",
                    )
                return read_wave_create_proof(
                    repository,
                    manifest,
                    manifest_sha256,
                    shard_id,
                    expected_create_proof_sha256,
                )
            if repository.get_run(run_id).provider == "openai":
                return read_ordinary_direct_create_proof(
                    repository, run_id, manifest_sha256, expected_create_proof_sha256
                )
            return read_ordinary_create_proof(
                repository, run_id, manifest_sha256, expected_create_proof_sha256
            )


def _require_sha256(value: object, label: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise LifecycleError("validation", f"{label} must be a SHA-256 digest")


def get_batch_crosswalk(
    run_id: str | Path, *, store: str | Path | None = None
) -> BatchOccurrenceCrosswalkV1:
    """Inspect sealed pairwise preparation and committed Batch members offline."""
    from judgmentllm.preparation.batch_crosswalk import read_batch_crosswalk

    with _errors():
        root = discover_store(store)
        managed = directory_uses_authority(root)
        identifier, root = (
            (str(run_id), root)
            if managed
            else resolve_run_for_inspection(run_id, store, allow_v12_posix_read=True)
        )
    with _errors(identifier, root), status_repository(root) as repository:
        if not managed:
            repository.connection.execute("BEGIN")
        manifest = _load_manifest(
            repository, identifier, unsealed=False, allow_v12_posix_read=True
        )
        if (
            not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15)
            or manifest.task_kind != "pairwise"
        ):
            raise LifecycleError(
                "validation", "crosswalk requires a sealed pairwise Batch run"
            )
        return read_batch_crosswalk(repository, manifest)


def export_batch_crosswalk(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    bundle_id: str | None = None,
    destination: str | Path | None = None,
) -> BatchCrosswalkFileV1:
    """Publish comparative membership JSONL from the current or named audit cut."""
    with _errors():
        if bundle_id is not None and not re.fullmatch(r"[0-9a-f]{64}", bundle_id):
            raise LifecycleError("validation", "bundle ID must be a SHA-256 digest")
        scratch = None
        if destination is not None or bundle_id is not None:
            reference = Path(run_id)
            root = (
                reference.resolve().parent.parent
                if store is None and reference.is_absolute()
                else discover_store(store)
            )
            scratch = _batch_verification_scratch(root)
        selected = discover_store(store)
        identifier, root = (
            (str(run_id), selected)
            if directory_uses_authority(selected)
            else resolve_run_for_inspection(
                run_id,
                store,
                allow_v12_posix_read=True,
                preserve_files=True,
                scratch_directory=scratch,
            )
        )
    with _errors(identifier, root):
        return publish_batch_crosswalk(
            identifier,
            root,
            bundle_id=bundle_id,
            destination=Path(destination) if destination is not None else None,
            scratch_directory=scratch,
        )


def _batch_verification_scratch(root: Path) -> Path:
    return verification_scratch_directory(root, reject_internal_config=True)


def get_managed_batch_result_cut(
    run_id: str, *, store: Path, scope: Literal["original", "cumulative"]
) -> BatchAuditReportV1:
    """Verify the saved original or latest cumulative named Batch audit offline."""
    from judgmentllm.execution.managed_batch_exports import (
        read_scoped_managed_batch_audit,
    )

    root = store.resolve()
    with _errors(run_id, root):
        if not directory_uses_authority(root):
            raise LifecycleError(
                "unsupported_capability", "Use a saved managed Batch run."
            )
        return read_scoped_managed_batch_audit(
            run_id, root, original=scope == "original"
        )


def get_batch_result_cut(
    run_id: str,
    *,
    store: str | Path,
    bundle_id: str,
    reader_sha256: str,
    audit_manifest_sha256: str | None = None,
    crosswalk_store: str | Path | None = None,
) -> BatchResultCutV1:
    """Verify an explicitly named audit and existing crosswalk without publication."""
    with _errors():
        identities: list[tuple[str, object]] = [
            ("bundle ID", bundle_id),
            ("reader identity", reader_sha256),
        ]
        if audit_manifest_sha256 is not None:
            identities.append(("audit manifest identity", audit_manifest_sha256))
        for label, value in identities:
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise LifecycleError("validation", f"{label} must be a SHA-256 digest")
        reader = read_installed_identity()
        if reader.package_payload_sha256 != reader_sha256:
            raise LifecycleError(
                "unsupported_capability",
                "installed build differs from the pinned Batch result reader",
            )
        root = Path(store).resolve()
        scratch = _batch_verification_scratch(root)
    with _errors(run_id, root):
        return read_batch_result_cut(
            run_id,
            root,
            bundle_id=bundle_id,
            reader=reader,
            scratch_directory=scratch,
            audit_manifest_sha256=audit_manifest_sha256,
            crosswalk_store=Path(crosswalk_store)
            if crosswalk_store is not None
            else None,
        )


def export_batch_terminal_outcomes(
    run_id: str,
    *,
    store: str | Path,
    bundle_id: str,
    source_manifest_sha256: str,
    audit_manifest_sha256: str,
    destination: str | Path,
) -> BatchTerminalOutcomesV1:
    """Export screened original-member diagnostics from a pinned Batch cut."""
    with _errors():
        for label, value in (
            ("bundle ID", bundle_id),
            ("preparation seal", source_manifest_sha256),
            ("audit manifest identity", audit_manifest_sha256),
        ):
            _require_sha256(value, label)
        root = Path(store).resolve()
        output = Path(destination).resolve()
        if (
            not output.is_dir()
            or output.is_relative_to(root)
            or root.is_relative_to(output)
        ):
            raise LifecycleError(
                "validation",
                "Batch terminal outcomes require an existing directory separate from the store",
            )
        scratch = _batch_verification_scratch(root)
    with _errors(run_id, root):
        return write_batch_terminal_outcomes(
            run_id,
            root,
            bundle_id=bundle_id,
            audit_manifest_sha256=audit_manifest_sha256,
            source_manifest_sha256=source_manifest_sha256,
            destination=output,
            scratch_directory=scratch,
        )


def export_batch_rubric_schedule(
    run_id: str,
    *,
    store: str | Path,
    destination: str | Path,
    source_manifest_sha256: str,
    bundle_id: str,
    audit_manifest_sha256: str,
    require_settled: bool = False,
    create_receipt_sha256: str | None = None,
    include_retries: bool = False,
) -> BatchRubricScheduleV1 | BatchRubricScheduleV2:
    """Verify a named ordinary rubric cut and write its original tasks outside the store."""
    with _errors(run_id):
        for label, value in (
            ("preparation seal", source_manifest_sha256),
            ("bundle ID", bundle_id),
            ("audit manifest identity", audit_manifest_sha256),
        ):
            _require_sha256(value, label)
        if create_receipt_sha256 is not None:
            _require_sha256(create_receipt_sha256, "Gemini create receipt")
        root = Path(store).resolve()
    with _errors(run_id, root):
        require_canonical_rubric_run_directory(root, run_directory_path(root, run_id))
        output = Path(destination).resolve()
        if (
            not output.is_dir()
            or output.is_relative_to(root)
            or root.is_relative_to(output)
        ):
            raise LifecycleError(
                "validation",
                "rubric schedule requires an existing directory separate from the store",
            )
        scratch = _batch_verification_scratch(root)
        return write_batch_rubric_schedule(
            run_id,
            root,
            destination=output,
            source_manifest_sha256=source_manifest_sha256,
            bundle_id=bundle_id,
            audit_manifest_sha256=audit_manifest_sha256,
            require_settled=require_settled,
            create_receipt_sha256=create_receipt_sha256,
            include_retries=include_retries,
            scratch_directory=scratch,
        )


def _observed_result_expirations(
    repository: Repository, identifier: str
) -> tuple[BatchResultExpiryV1, ...]:
    rows = repository.connection.execute(
        "SELECT entity_id FROM batch_facts WHERE run_id=? AND kind='cursor' "
        "AND entity_id LIKE 'result-expiry:%' GROUP BY entity_id ORDER BY max(fact_seq) DESC LIMIT 256",
        (identifier,),
    )
    return tuple(
        detail
        for (key,) in rows
        if (
            detail := latest(
                repository,
                identifier,
                "cursor",
                key,
                BatchResultExpiryV1,
                require_retained=True,
            )
        )
        is not None
    )


def _batch_status(
    identifier: str,
    root: Path,
    *,
    allow_v12_posix_read: bool = False,
    preserve_files: bool = False,
    original_job_offset: int = 0,
    include_storage: bool = False,
) -> BatchRunStatusV1:
    from judgmentllm.persistence.authority_execution import managed_executor_is_active
    from judgmentllm.persistence.authority_repository import AuthorityRepository

    with (
        _errors(identifier, root),
        status_repository(root, preserve=preserve_files) as repository,
    ):
        managed = repository.managed_authority
        if not managed:
            repository.connection.execute("BEGIN")
        try:
            if not allow_v12_posix_read and not managed:
                _preflight_v12_write(repository, identifier)
            manifest = _load_manifest(
                repository,
                identifier,
                unsealed=False,
                allow_v12_posix_read=allow_v12_posix_read,
            )
            if not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15):
                raise ValueError("run has no native batch manifest")
            run = repository.get_run(identifier)
            capacity_scheduled = (
                isinstance(
                    manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
                )
                and manifest.ordinary_partition is not None
                and manifest.ordinary_partition.original_admission
                == "provider_capacity"
            ) or (
                isinstance(manifest, ExecutableRunManifestV20)
                and manifest.original_admission == "provider_capacity"
            )
            batch_detail = detail(
                repository,
                identifier,
                manifest.batch_shard_count,
                report_accepted_collection=managed and capacity_scheduled,
                gemini_file_version=(
                    manifest.gemini_file_version
                    if isinstance(manifest, ExecutableRunManifestV16)
                    else 1
                ),
            )
            executor_active = (
                managed_executor_is_active(repository, identifier)
                if isinstance(repository, AuthorityRepository)
                else None
            )
            if (
                isinstance(repository, AuthorityRepository)
                and isinstance(manifest, ExecutableRunManifestV20)
                and manifest.native_batch_retry_version == 1
            ):
                from judgmentllm.execution._gemini_study_retry import (
                    gemini_retry_batch_detail,
                )

                batch_detail = gemini_retry_batch_detail(
                    repository, manifest, batch_detail
                )
            cache_usage = None
            if (
                isinstance(manifest, ExecutableRunManifestV20)
                and manifest.cache_policy_version == 3
            ):
                from judgmentllm.execution.gemini_cache import gemini_cache_usage

                cache_usage = gemini_cache_usage(repository, identifier)
                if cache_usage is not None and cache_usage.unresolved_creates:
                    batch_detail = batch_detail.model_copy(
                        update={"recovery_required": True}
                    )
            storage_estimate = (
                _batch_storage_estimate(
                    repository, identifier, manifest, batch_detail.missing_members
                )
                if managed and include_storage
                else None
            )
            collection = None
            provider_pressure: tuple[BatchProviderPressureV1, ...] = ()
            original = None
            openai_capacity = None
            gemini_capacity = None
            anthropic_capacity = None
            if managed and batch_detail.unresolved_operations:
                from judgmentllm.execution._batch_processing import (
                    unresolved_provider_pressure,
                )

                provider_pressure = unresolved_provider_pressure(repository, identifier)
            if isinstance(manifest, ExecutableRunManifestV13):
                if manifest.ordinary_partition is not None:
                    from judgmentllm.execution._openai_original_waves import (
                        STUDY_STATUS_PAGE_SIZE,
                        original_jobs,
                    )

                    partition = manifest.ordinary_partition
                    if partition.envelope_version == 3:
                        assert partition.requested is not None
                        next_offset = original_job_offset + STUDY_STATUS_PAGE_SIZE
                        openai_capacity = OpenAIStudyCapacityV1(
                            requested_requests=partition.requested.max_requests,
                            requested_input_bytes=partition.requested.max_input_bytes,
                            max_requests=partition.max_requests,
                            max_input_bytes=partition.max_input_bytes,
                            queue_source=partition.queue_source,
                            queue_input_tokens=partition.queue_input_tokens,
                            queue_utilization_percent=partition.utilization_percent,
                            queue_budget=partition.queue_budget,
                            request_ceiling_at_token_floor=min(
                                partition.max_requests,
                                partition.queue_budget // padded_input_tokens(0),
                            )
                            if partition.queue_budget is not None
                            else None,
                            result_record_bytes=OPENAI_ORDINARY_RESULT_RECORD_BYTES,
                            max_result_source_bytes=partition.source_bytes,
                            original_job_count=manifest.batch_shard_count,
                            next_job_ordinal=next_offset
                            if next_offset < manifest.batch_shard_count
                            else None,
                        )
                    assert run.manifest_sha256 is not None
                    original = original_jobs(
                        repository,
                        manifest,
                        run.manifest_sha256,
                        offset=original_job_offset,
                    )

                from judgmentllm.execution.openai_batch import collection_summary

                collection = collection_summary(repository, identifier)
            if isinstance(manifest, ExecutableRunManifestV14):
                from judgmentllm.execution.anthropic_batch import (
                    collection_summary as anthropic_collection_summary,
                )

                collection = anthropic_collection_summary(repository, identifier)
                if manifest.ordinary_partition is not None:
                    from judgmentllm.anthropic_batch_transport import (
                        ORDINARY_RESULT_RECORD_BYTES,
                    )
                    from judgmentllm.execution._anthropic_original_waves import (
                        STUDY_STATUS_PAGE_SIZE,
                        original_job_page,
                    )
                    from judgmentllm.execution._anthropic_original_waves import (
                        original_jobs as anthropic_original_jobs,
                    )

                    assert run.manifest_sha256 is not None
                    partition = manifest.ordinary_partition
                    if partition.envelope_version == 2:
                        assert partition.max_result_source_bytes is not None
                        original, accepted = original_job_page(
                            repository,
                            manifest,
                            run.manifest_sha256,
                            original_job_offset,
                        )
                        next_offset = original_job_offset + STUDY_STATUS_PAGE_SIZE
                        anthropic_capacity = AnthropicStudyCapacityV1(
                            max_requests=partition.max_requests,
                            max_input_bytes=partition.max_input_bytes,
                            max_in_flight_jobs=partition.processing_job_limit
                            or partition.original_job_limit,
                            result_record_bytes=ORDINARY_RESULT_RECORD_BYTES,
                            max_result_source_bytes=partition.max_result_source_bytes,
                            original_job_count=manifest.batch_shard_count,
                            accepted_original_jobs=accepted,
                            next_job_ordinal=next_offset
                            if next_offset < manifest.batch_shard_count
                            else None,
                        )
                    else:
                        original = anthropic_original_jobs(
                            repository, manifest, run.manifest_sha256
                        )
            if isinstance(manifest, ExecutableRunManifestV16):
                from judgmentllm.execution.gemini_batch import collection_summary

                collection = collection_summary(
                    repository,
                    identifier,
                    file_version=manifest.gemini_file_version,
                    study=isinstance(manifest, ExecutableRunManifestV20),
                )
            elif isinstance(manifest, ExecutableRunManifestV21):
                from judgmentllm.execution.vertex_batch import (
                    collection_summary as vertex_collection,
                )

                collection = vertex_collection(repository, identifier)
            if isinstance(
                manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
            ):
                from judgmentllm.execution.gemini_batch import (
                    STUDY_JOB_PAGE_SIZE,
                    study_original_jobs,
                )

                context = manifest.batch_context
                offset = original_job_offset + STUDY_JOB_PAGE_SIZE
                gemini_capacity = GeminiStudyCapacityStatusV1(
                    backend=context.study_capacity.backend,
                    max_requests=context.limits.max_members,
                    max_input_bytes=context.limits.max_input_bytes,
                    result_record_bytes=context.limits.max_record_bytes,
                    max_result_source_bytes=context.max_source_bytes,
                    original_job_count=manifest.batch_shard_count,
                    accepted_original_jobs=repository.connection.execute(
                        "SELECT count(*) FROM submissions s JOIN batch_preparations p "
                        "ON p.run_id=s.run_id AND p.shard_id=s.batch_uid WHERE s.run_id=? "
                        "AND s.certainty='accepted' AND p.ordinal<?",
                        (identifier, manifest.batch_shard_count),
                    ).fetchone()[0],
                    next_job_ordinal=offset
                    if offset < manifest.batch_shard_count
                    else None,
                )
                original = study_original_jobs(
                    repository, manifest, original_job_offset
                )
            if original_job_offset < 0 or (
                original_job_offset
                and openai_capacity is None
                and gemini_capacity is None
                and anthropic_capacity is None
            ):
                raise ValueError(
                    "Original job offset requires a nonnegative study Batch offset"
                )
            expirations = ()
            if include_storage and managed:
                expirations = _observed_result_expirations(repository, identifier)
                if isinstance(manifest, ExecutableRunManifestV14) and original:
                    expirations += tuple(
                        BatchResultExpiryV1(
                            remote_job_id=job.acceptance.create_receipt.remote_id,
                            file_id=None,
                            expires_at=datetime.fromisoformat(
                                job.acceptance.create_receipt.created_at
                            )
                            + timedelta(days=29),
                            basis="documented_anthropic_retention",
                        )
                        for job in original
                        if isinstance(job, AnthropicOriginalJobV1)
                        and job.acceptance is not None
                    )
        finally:
            if not managed:
                repository.connection.execute("ROLLBACK")
        directory = repository.run_directory(identifier)
        capacity = (
            manifest.execution.batch_capacity
            if isinstance(
                manifest,
                (
                    ExecutableRunManifestV13,
                    ExecutableRunManifestV14,
                    ExecutableRunManifestV20,
                ),
            )
            else None
        )
        processing_capacity = None
        original_progress = None
        if (
            managed
            and capacity_scheduled
            and run.provider in ("openai", "anthropic", "gemini")
        ):
            from judgmentllm.execution._batch_processing import (
                openai_processing_capacity,
                original_processing_progress,
                processing_capacity_report,
            )

            if (
                isinstance(manifest, ExecutableRunManifestV13)
                and manifest.ordinary_partition is not None
            ):
                capacity = openai_processing_capacity(
                    capacity, manifest.ordinary_partition
                )
            original_progress = original_processing_progress(
                repository, identifier, run.provider, manifest.batch_shard_count
            )
            if capacity is not None:
                processing_capacity = processing_capacity_report(
                    repository,
                    identifier,
                    provider=run.provider,
                    model=run.model,
                    capacity=capacity,
                )
        return BatchRunStatusV1(
            result_expirations=expirations,
            storage_estimate=storage_estimate,
            collection=collection,
            original_jobs=original,
            openai_capacity=openai_capacity,
            gemini_capacity=gemini_capacity,
            gemini_cache_usage=cache_usage,
            anthropic_capacity=anthropic_capacity,
            provider_pressure=provider_pressure,
            original_progress=original_progress,
            processing_capacity=processing_capacity,
            run_id=identifier,
            run_status=run.state,
            source_manifest_sha256=run.manifest_sha256,
            outcome="error"
            if not isinstance(manifest, ExecutableRunManifestV16)
            and collection is not None
            and (collection.failed_sources or collection.prelude_failed)
            else "partial"
            if (
                isinstance(manifest, ExecutableRunManifestV16)
                or gemini_capacity is not None
            )
            and (gemini_capacity is None or run.state != "completed")
            and collection is not None
            and any(code.startswith("row_") for code in collection.codes)
            else "ok",
            batch=batch_detail,
            executor_active=executor_active,
            artifacts={
                "store": str(root),
                "run_directory": str(directory),
                "registry": None if managed else str(root / "registry.sqlite3"),
                "manifest": str(directory / "manifest.json"),
            },
        )


def _sealed_gemini_manifest(
    repository: Repository,
    identifier: str,
    manifest: ExecutableRunManifest,
    seal: str,
) -> ExecutableRunManifestV16:
    if isinstance(manifest, ExecutableRunManifestV20):
        raise LifecycleError(
            "unsupported_capability",
            "Gemini Developer study Batch requires its configured credential seal",
        )
    if (
        not isinstance(manifest, ExecutableRunManifestV16)
        or isinstance(manifest, (ExecutableRunManifestV17, ExecutableRunManifestV18))
        or seal != repository.get_manifest(identifier).artifact.sha256
    ):
        raise LifecycleError(
            "validation", "Gemini keyring Batch requires the exact V16 seal"
        )
    if manifest.native_comparative:
        raise LifecycleError(
            "unsupported_capability", "Gemini native comparative Batch is offline only"
        )
    return manifest


async def _control_managed_batch(
    action: str,
    identifier: str,
    root: Path,
    seal: str | None,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None,
    keyring: bool,
    other_scope: bool,
    limits: BatchSubmitLimitsV1 | None,
    fault: Fault | None,
    original_only: bool,
) -> BatchRunStatusV1:
    if (
        other_scope
        or (seal is not None and (limits is not None or action == "wait"))
        or (original_only and (seal is not None or limits is not None))
        or action not in ("submit", "poll", "collect", "resume", "wait")
    ):
        raise LifecycleError(
            "unsupported_capability",
            "Managed remote Batch controls require the qualified provider controller",
        )
    from judgmentllm.execution._managed_openai_ordinary import (
        run_managed_openai_ordinary,
    )
    from judgmentllm.execution._managed_openai_study import (
        run_managed_openai_study,
    )

    with _errors(identifier, root), ExitStack() as ownership:
        provider = None
        if seal is None:
            with status_repository(root) as repository:
                provider = repository.get_run(identifier).provider
        original_owner = None
        budget.original_jobs_only = original_only
        if original_only and provider == "openai":
            if budget.advances_original_waves:
                raise LifecycleError(
                    "validation", "Original-only OpenAI Batch cannot advance waves"
                )
        elif original_only:
            from judgmentllm.execution.anthropic_batch_retry import read_plan
            from judgmentllm.persistence.authority import ManagedCatalog
            from judgmentllm.persistence.authority_execution import managed_executor

            original_owner = ownership.enter_context(
                managed_executor(ManagedCatalog(root, wait_for_scope=True), identifier)
            )
            with original_owner.repository(read_only=True) as repository:
                manifest = _load_manifest(repository, identifier, unsealed=False)
                if (
                    not isinstance(manifest, ExecutableRunManifestV14)
                    or manifest.ordinary_partition is None
                    or manifest.cache_policy_version == 3
                    and manifest.ordinary_partition.original_admission
                    != "provider_capacity"
                ):
                    raise LifecycleError(
                        "unsupported_capability",
                        "Original-only mode requires an Anthropic original wave run",
                    )
                if read_plan(repository, identifier) is not None:
                    raise LifecycleError(
                        "validation",
                        "Original-only Anthropic Batch operation refused: a retry is registered",
                    )
        interrupted = False
        stream_interrupted = False
        receipt = None
        try:
            if seal is None:
                if provider == "anthropic" and limits is None:
                    from judgmentllm.execution._managed_anthropic_ordinary import (
                        run_managed_anthropic_ordinary,
                    )

                    receipt = await run_managed_anthropic_ordinary(
                        action,
                        root,
                        identifier,
                        budget,
                        spec=spec,
                        fault=fault,
                        executor=original_owner,
                    )
                else:
                    receipt = await run_managed_openai_ordinary(
                        action,
                        root,
                        identifier,
                        budget,
                        spec=spec,
                        limits=limits,
                        fault=fault,
                    )
            else:
                await run_managed_openai_study(
                    root,
                    identifier,
                    seal,
                    budget,
                    spec=spec,
                    submitting=action == "submit",
                    keyring=keyring,
                    poll=action == "poll",
                    collect=action in ("collect", "resume"),
                    fault=fault,
                )
        except BatchCollectionInterrupted:
            interrupted = stream_interrupted = True
        except (
            BudgetExhausted,
            OSError,
            BatchEvidenceWithheld,
            ManagedSchedulingStopped,
        ):
            interrupted = True
        if (progress := managed_collection_progress()) is not None:
            progress.verifying()
        status = _batch_status(identifier, root)
        if stream_interrupted:
            status = status.model_copy(
                update={
                    "batch_collection_diagnostic": BatchCollectionDiagnosticV1(
                        code="batch_stream_interrupted"
                    ),
                }
            )
        scheduled = budget.scheduled
        if scheduled is not None:
            batch = status.batch
            if (
                not scheduled.advances_jobs
                and batch.accepted_collection_pending is not None
            ):
                # Prepared jobs can remain unsent throughout a collect-only wait.
                scheduled.pending = bool(
                    batch.unresolved_operations or batch.accepted_collection_pending
                )
            else:
                scheduled.pending |= bool(
                    batch.unresolved_operations
                    or batch.accepted_jobs
                    and batch.recovery_required
                )
            scheduled.local_progress |= budget.result_rows > 0
            scheduled.interrupted |= interrupted
            scheduled.interrupted |= bool(
                status.provider_pressure
                and not status.batch.accepted_collection_pending
            )
        if action == "submit" and receipt is not None:
            status = status.model_copy(update={"create_receipt": receipt})
        if status.outcome == "ok" and (
            interrupted
            or status.batch.unresolved_operations
            or action == "submit"
            and status.batch.accepted_jobs < status.batch.jobs
            or action in ("collect", "resume", "wait")
            and status.batch.recovery_required
        ):
            status = status.model_copy(update={"outcome": "partial"})
        if original_owner is not None:
            return _managed_original_anthropic_audit(identifier, root, budget, status)
        if (
            seal is None
            and action in ("collect", "resume", "wait")
            and not interrupted
            and not original_only
        ):
            _retain_managed_retry_audit(root, status)
        return status


def _retain_managed_retry_audit(root: Path, status: BatchRunStatusV1) -> None:
    """Retain the original and settled cumulative cuts through ordinary collection."""
    from judgmentllm.execution.managed_batch_exports import (
        export_managed_batch_audit,
        has_unpublished_batch_projection,
    )
    from judgmentllm.persistence.authority_repository import AuthorityRepository

    if status.batch.recovery_required or status.batch.local_stop:
        return
    run_id = status.run_id
    with status_repository(root) as repository:
        assert isinstance(repository, AuthorityRepository)
        manifest = _load_manifest(repository, run_id, unsealed=False)
        eligible_scope = (
            isinstance(manifest, ExecutableRunManifestV20)
            and manifest.native_batch_retry_version == 1
        ) or (
            isinstance(manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14))
            and manifest.ordinary_partition is not None
            and manifest.ordinary_partition.original_admission == "provider_capacity"
        )
        if (
            not isinstance(manifest, NativeBatchManifest)
            or not eligible_scope
            or status.batch.jobs < manifest.batch_shard_count
            or status.batch.accepted_jobs + status.batch.fenced_retry_jobs
            != status.batch.jobs
            or not has_unpublished_batch_projection(repository, run_id, manifest)
        ):
            return
    export_managed_batch_audit(run_id, root, bundle_id=None)


def _managed_original_anthropic_audit(
    identifier: str, root: Path, budget: InvocationBudget, status: BatchRunStatusV1
) -> BatchRunStatusV1:
    """Publish the exact original projection before releasing the run executor."""
    from judgmentllm.execution.managed_batch_exports import export_managed_batch_audit

    scheduled = budget.scheduled
    if scheduled is not None:
        scheduled.owned_original_anthropic = True
    if scheduled is not None and _batch_wait_pending(status, scheduled):
        next_poll = asyncio.get_running_loop().time()
        if not scheduled.local_progress:
            next_poll += max(
                _MIN_COLLECT_PASS_INTERVAL, budget.options.poll_interval_seconds
            )
        if next_poll < scheduled.deadline:
            scheduled.original_next_poll_at = next_poll
            return status
    if not status.batch.accepted_jobs or status.outcome == "error":
        return status
    if (progress := managed_collection_progress()) is not None:
        progress.transition("publishing")
    audit = export_managed_batch_audit(identifier, root, bundle_id=None)
    if (
        not isinstance(audit, BatchAuditReportV3)
        or audit.manifest.cut.source_manifest_sha256 != status.source_manifest_sha256
    ):
        raise IntegrityError("Original-only Batch audit differs from the owned pass")
    return status.model_copy(
        update={
            "original_audit": BatchOriginalAuditV1(
                bundle_id=audit.manifest.bundle_id,
                audit_manifest_sha256=bytes_digest(canonical_bytes(audit.manifest)),
            )
        }
    )


async def _control_managed_gemini_batch(
    action: str,
    identifier: str,
    root: Path,
    seal: str,
    entered: float,
    *,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1 | None,
    scheduled: CollectWaitPass | None,
    fault: Fault | None,
    retry: tuple[str, str, Sequence[str] | None] | None = None,
    require_first: bool = False,
    essay_scope: bool = False,
    original_jobs_only: bool = False,
) -> BatchRunStatusV1:
    from judgmentllm.execution._managed_gemini import run_managed_gemini

    with _errors(identifier, root):
        if original_jobs_only and scheduled is not None and scheduled.advance_waves:
            raise LifecycleError(
                "validation", "Original-only Gemini Batch cannot advance waves"
            )
        try:
            pending, failed = await run_managed_gemini(
                action,
                root,
                identifier,
                seal,
                entered,
                spec=spec,
                options=options,
                scheduled=scheduled,
                fault=fault,
                retry=retry,
                require_first=require_first,
                essay_scope=essay_scope,
                original_jobs_only=original_jobs_only,
            )
        except ManagedSchedulingStopped:
            pending, failed = True, False
        if (progress := managed_collection_progress()) is not None:
            progress.verifying()
        status = _batch_status(identifier, root)
        if scheduled is not None:
            scheduled.pending |= pending
            scheduled.interrupted |= bool(
                status.provider_pressure
                and not status.batch.accepted_collection_pending
            )
        if (
            not pending
            and action in ("collect", "resume", "wait")
            and not original_jobs_only
        ):
            _retain_managed_retry_audit(root, status)
        if failed:
            return status.model_copy(update={"outcome": "error"})
        if status.outcome == "ok" and (
            pending
            and action != "poll"
            or status.batch.unresolved_operations
            or action != "poll"
            and status.batch.accepted_jobs + status.batch.fenced_retry_jobs
            < status.batch.jobs
            or action in ("collect", "wait", "resume")
            and status.batch.recovery_required
        ):
            return status.model_copy(update={"outcome": "partial"})
        return status


def _ordinary_managed_gemini_seal(
    action: str,
    root: Path,
    run_id: str,
    *,
    explicit_seal: str | None,
    alternate_scope: tuple[object, ...],
    excluded: tuple[bool, ...],
) -> str | None:
    if explicit_seal is not None:
        return explicit_seal
    if (
        action not in ("submit", "poll", "collect", "wait", "resume")
        or any(excluded)
        or any(value is not None for value in alternate_scope)
    ):
        return None
    with status_repository(root) as repository:
        saved = repository.get_run(run_id)
        if saved.provider != "gemini":
            return None
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if (
            isinstance(manifest, ExecutableRunManifestV20)
            and manifest.original_admission == "provider_capacity"
        ):
            return saved.manifest_sha256
    return None


def _validate_explicit_gemini_control(
    action: str,
    seal: str | None,
    *,
    store: str | Path | None,
    alternate_scope: tuple[object, ...],
    excluded: tuple[bool, ...],
) -> None:
    if seal is None:
        return
    _require_sha256(seal, "Gemini Developer manifest")
    if (
        store is None
        or any(excluded)
        or any(value is not None for value in alternate_scope)
    ):
        raise LifecycleError(
            "validation",
            "Gemini Developer Batch requires an explicit store and its original sealed settings",
        )
    if action not in ("submit", "poll", "collect", "wait", "resume"):
        raise LifecycleError(
            "unsupported_capability",
            "Gemini Developer Batch supports only submit and read recovery",
        )


def _control_budget(
    action: str,
    options: BatchControlOptionsV1 | None,
    entered: float,
    collection_entered: float | None,
    retry: RetrySelection | None,
    anthropic_study_seal: str | None,
    scheduled: CollectWaitPass | None,
) -> InvocationBudget:
    settings = options or BatchControlOptionsV1()
    if anthropic_study_seal is not None and action in ("collect", "resume"):
        budget = InvocationBudget(
            settings.model_copy(update={"max_polls": 1}), waiting=True
        )
    elif action == "wait":
        if retry is not None:
            raise ValueError("batch wait cannot accept a retry selection")
        budget = InvocationBudget(settings, waiting=True)
        if scheduled is not None:
            budget.schedule_pass(scheduled)
    else:
        budget = InvocationBudget(settings)
    if collection_entered is not None:
        budget.deadline = min(
            budget.deadline, entered + budget.options.deadline_seconds
        )
    return budget


async def _control(
    action: Literal["submit", "poll", "collect", "wait", "resume", "cancel", "stop"],
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    spec: RunSpecification | None = None,
    use_frozen_snapshot: bool = False,
    mock: BatchMockOptions | None = None,
    options: BatchControlOptionsV1 | None = None,
    _fault: Fault | None = None,
    retry: RetrySelection | None = None,
    gemini_keyring_seal: str | None = None,
    gemini_developer_seal: str | None = None,
    gemini_vertex_seal: str | None = None,
    gemini_retry_download: bool = False,
    anthropic_study_seal: str | None = None,
    openai_study_seal: str | None = None,
    openai_keyring_seal: str | None = None,
    submit_limits: BatchSubmitLimitsV1 | None = None,
    expected_create_proof_sha256: str | None = None,
    publish_settled_cut: bool = False,
    original_only: bool = False,
    scheduled: CollectWaitPass | None = None,
    collection_entered: float | None = None,
) -> BatchRunStatusV1:
    from judgmentllm.execution._openai_batch_admission import (
        CREATE_EVIDENCE_ERRORS,
        admit_study,
        control_ordinary_responses,
        create_proof_mismatch,
        has_study_approval,
        ordinary_direct_scope,
        require_legacy_openai_scope,
        study_seconds_remaining,
    )

    entered = (
        asyncio.get_running_loop().time()
        if collection_entered is None
        else collection_entered
    )
    waiting = action == "wait"
    with _errors():
        selected_store = discover_store(store)
        if gemini_vertex_seal is not None:
            _require_sha256(gemini_vertex_seal, "Vertex Gemini manifest")
            if (
                store is None
                or use_frozen_snapshot
                or publish_settled_cut
                or original_only
                or gemini_retry_download
                or any(
                    item is not None
                    for item in (
                        gemini_developer_seal,
                        gemini_keyring_seal,
                        anthropic_study_seal,
                        openai_study_seal,
                        openai_keyring_seal,
                        mock,
                        retry,
                        expected_create_proof_sha256,
                        submit_limits,
                    )
                )
                or action in ("cancel", "stop")
            ):
                raise LifecycleError(
                    "validation",
                    "Vertex Batch requires an explicit store and its original sealed settings",
                )
        if original_only and action not in ("collect", "wait", "resume"):
            raise LifecycleError(
                "validation", "original_only requires batch collect or resume"
            )
        if gemini_retry_download and (
            action != "collect" or gemini_developer_seal is None
        ):
            raise LifecycleError(
                "validation",
                "Gemini download retry requires batch collect without --wait and the original V19 seal",
            )
        _validate_explicit_gemini_control(
            action,
            gemini_developer_seal,
            store=store,
            alternate_scope=(
                gemini_keyring_seal,
                anthropic_study_seal,
                openai_study_seal,
                openai_keyring_seal,
                mock,
                retry,
                expected_create_proof_sha256,
                submit_limits,
            ),
            excluded=(use_frozen_snapshot, publish_settled_cut),
        )
        if publish_settled_cut and (
            action not in ("collect", "wait")
            or expected_create_proof_sha256 is None
            or retry is not None
        ):
            raise LifecycleError(
                "validation",
                "Settled cut publication requires receipt-bound batch collect",
            )
        if expected_create_proof_sha256 is not None:
            _require_sha256(expected_create_proof_sha256, "create proof")
            if action not in ("collect", "wait", "resume") or any(
                value is not None
                for value in (
                    gemini_keyring_seal,
                    anthropic_study_seal,
                    openai_study_seal,
                    openai_keyring_seal,
                )
            ):
                raise LifecycleError(
                    "validation",
                    "Create proof requires ordinary Anthropic or OpenAI direct Batch collection",
                )
        if openai_keyring_seal is not None:
            if openai_study_seal is not None:
                raise LifecycleError(
                    "validation", "Choose one OpenAI Batch credential source"
                )
            openai_study_seal = openai_keyring_seal
        if openai_study_seal is not None and (
            store is None
            or re.fullmatch(r"[0-9a-f]{64}", openai_study_seal) is None
            or any(
                value is not None
                for value in (mock, gemini_keyring_seal, anthropic_study_seal)
            )
            or use_frozen_snapshot
        ):
            raise LifecycleError(
                "validation",
                "OpenAI study Batch requires the exact seal, explicit store and original settings",
            )
        if anthropic_study_seal is not None:
            if (
                store is None
                or re.fullmatch(r"[0-9a-f]{64}", anthropic_study_seal) is None
            ):
                raise ValueError(
                    "Anthropic study Batch requires an explicit store and seal"
                )
            if (
                any(
                    value is not None
                    for value in (spec, mock, retry, gemini_keyring_seal)
                )
                or use_frozen_snapshot
            ):
                raise ValueError(
                    "Anthropic study Batch requires its original sealed settings"
                )
            if action not in ("submit", "collect", "wait", "resume"):
                raise LifecycleError(
                    "unsupported_capability",
                    "Anthropic study Batch admits only submit and receipt-backed collection",
                )
        if gemini_keyring_seal is not None and (
            store is None or re.fullmatch(r"[0-9a-f]{64}", gemini_keyring_seal) is None
        ):
            raise ValueError(
                "Gemini keyring Batch requires an explicit store and exact manifest SHA-256"
            )
        budget = _control_budget(
            action,
            options,
            entered,
            collection_entered,
            retry,
            anthropic_study_seal,
            scheduled,
        )
        if directory_uses_authority(selected_store):
            configured_gemini = _ordinary_managed_gemini_seal(
                action,
                selected_store,
                str(run_id),
                explicit_seal=gemini_developer_seal,
                alternate_scope=(
                    gemini_vertex_seal,
                    gemini_keyring_seal,
                    anthropic_study_seal,
                    openai_study_seal,
                    mock,
                    retry,
                    expected_create_proof_sha256,
                    submit_limits,
                ),
                excluded=(use_frozen_snapshot, publish_settled_cut),
            )
            if (
                configured_gemini is not None
                and gemini_vertex_seal is None
                and not gemini_retry_download
            ):
                return await _control_managed_gemini_batch(
                    action,
                    str(run_id),
                    selected_store,
                    configured_gemini,
                    entered,
                    spec=spec,
                    options=options,
                    scheduled=scheduled,
                    fault=_fault,
                    original_jobs_only=original_only,
                )
            return await _control_managed_batch(
                action,
                str(run_id),
                selected_store,
                openai_study_seal,
                budget,
                spec=spec,
                keyring=openai_keyring_seal is not None,
                fault=_fault,
                limits=submit_limits,
                original_only=original_only,
                other_scope=bool(
                    publish_settled_cut
                    or gemini_retry_download
                    or use_frozen_snapshot
                    or any(
                        value is not None
                        for value in (
                            mock,
                            retry,
                            gemini_keyring_seal,
                            gemini_developer_seal,
                            gemini_vertex_seal,
                            anthropic_study_seal,
                            expected_create_proof_sha256,
                        )
                    )
                ),
            )
        identifier, root, preserve = resolve_run(run_id, store)
    with _errors(identifier, root), ExitStack() as inspection:
        repository = inspection.enter_context(
            ReadOnlyRepository(
                root, preserve_files=preserve, allow_wal_appends=preserve
            )
        )
        preflight_run_write(repository, identifier, gemini_execution=True)
        manifest = _load_manifest(repository, identifier, unsealed=False)
        if expected_create_proof_sha256 is not None and not isinstance(
            manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Create proof requires ordinary Anthropic Batch collection",
            )
        if gemini_retry_download and (
            not isinstance(manifest, ExecutableRunManifestV16)
            or manifest.gemini_file_version != 3
        ):
            raise LifecycleError(
                "validation", "Gemini download retry requires a V19 preparation"
            )
        if gemini_developer_seal is not None and (
            not isinstance(manifest, ExecutableRunManifestV16)
            or isinstance(manifest, ExecutableRunManifestV17)
            or (
                not isinstance(manifest, ExecutableRunManifestV20)
                and manifest.batch_shard_count != 1
            )
            or gemini_developer_seal
            != repository.get_manifest(identifier).artifact.sha256
        ):
            raise LifecycleError(
                "validation",
                "Gemini Developer Batch requires the exact V16 seal and one job, "
                "or an exact V18 or V19 seal and one job",
            )
        if not isinstance(manifest, NativeBatchManifest):
            raise ValueError("run has no native batch manifest")
        if (
            isinstance(manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14))
            and manifest.cache_policy_version == 3
        ):
            provider = (
                "OpenAI"
                if isinstance(manifest, ExecutableRunManifestV13)
                else "Anthropic"
            )
            raise LifecycleError(
                "unsupported_capability",
                f"{provider} explicit-cache Batch remote controls require separate qualification",
            )
        if (
            isinstance(manifest, ExecutableRunManifestV21)
            or gemini_vertex_seal is not None
        ):
            if (
                not isinstance(manifest, ExecutableRunManifestV21)
                or gemini_vertex_seal is None
                or gemini_vertex_seal
                != repository.get_manifest(identifier).artifact.sha256
            ):
                raise LifecycleError(
                    "validation",
                    "Vertex Batch requires the exact regional BigQuery manifest seal",
                )
            assert action in ("submit", "poll", "collect", "wait", "resume")
            inspection.close()
            return await _control_vertex_batch(
                action,
                identifier,
                root,
                manifest,
                spec,
                options,
                entered,
                scheduled,
                _fault,
            )
        anthropic_wave = (
            manifest
            if isinstance(manifest, ExecutableRunManifestV14)
            and manifest.ordinary_partition is not None
            else None
        )
        if original_only and anthropic_wave is None:
            raise LifecycleError(
                "unsupported_capability",
                "Original-only collection requires an ordinary Anthropic Batch wave run",
            )
        if (
            isinstance(manifest, ExecutableRunManifestV13)
            and manifest.staged_partition
            and action != "stop"
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Staged OpenAI Batch preparation has no remote controls",
            )
        comparative = (
            isinstance(manifest, ExecutableRunManifestV13)
            and manifest.native_comparative
        )
        if (
            scheduled is not None
            and scheduled.advance_waves
            and not isinstance(manifest, ExecutableRunManifestV20)
            and not (
                isinstance(
                    manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
                )
                and manifest.ordinary_partition is not None
            )
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Advancing waves requires an ordinary Batch wave run",
            )
        if anthropic_wave is not None:
            partition = anthropic_wave.ordinary_partition
            assert partition is not None
            if (
                partition.envelope_version == 2
                and scheduled is not None
                and "deadline_seconds" not in budget.options.model_fields_set
            ):
                budget.deadline = scheduled.deadline
            from judgmentllm.execution._anthropic_original_waves import (
                control_original_waves as control_messages_waves,
            )

            inspection.close()
            if action in ("collect", "resume"):
                ordinary_budget = InvocationBudget(budget.options, waiting=True)
                ordinary_budget.deadline = min(
                    ordinary_budget.deadline, budget.deadline
                )
                budget = ordinary_budget
            result = await control_messages_waves(
                action,
                identifier,
                root,
                anthropic_wave,
                budget,
                spec=spec,
                limits=submit_limits,
                fault=_fault,
                original_only=original_only,
                unsupported=any(
                    value is not None
                    for value in (
                        mock,
                        retry,
                        openai_study_seal,
                        anthropic_study_seal,
                        gemini_keyring_seal,
                        gemini_developer_seal,
                        expected_create_proof_sha256,
                    )
                )
                or use_frozen_snapshot
                or publish_settled_cut,
            )
            if original_only:
                assert result.owned_status is not None
                if scheduled is not None:
                    scheduled.owned_original_anthropic = True
                return result.owned_status
            return _anthropic_control_status(identifier, root, budget, result)
        if (
            isinstance(manifest, ExecutableRunManifestV13)
            and manifest.ordinary_partition is not None
        ):
            from judgmentllm.execution._openai_original_waves import (
                control_original_waves,
            )

            return await control_original_waves(
                action,
                identifier,
                root,
                manifest,
                budget,
                spec=spec,
                limits=submit_limits,
                fault=_fault,
                alternate_authorities=(
                    openai_study_seal,
                    gemini_keyring_seal,
                    anthropic_study_seal,
                    mock,
                    retry,
                    expected_create_proof_sha256,
                ),
                use_frozen_snapshot=use_frozen_snapshot,
                publish_settled_cut=publish_settled_cut,
            )
        ordinary_comparative = (
            comparative and openai_study_seal is None and action != "stop"
        )
        ordinary_direct = (
            isinstance(manifest, ExecutableRunManifestV13)
            and openai_study_seal is None
            and gemini_keyring_seal is None
            and anthropic_study_seal is None
            and action != "stop"
            and not has_study_approval(repository, identifier)
            and ordinary_direct_scope(
                repository, manifest, spec, polling=action == "poll"
            )
        )
        if expected_create_proof_sha256 is not None and not (
            ordinary_direct or isinstance(manifest, ExecutableRunManifestV14)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Create proof requires ordinary Anthropic or OpenAI direct Batch collection",
            )
        if publish_settled_cut and manifest.task_kind != "rubric":
            raise LifecycleError(
                "unsupported_capability",
                "Settled cut publication requires ordinary direct rubric Batch",
            )
        ordinary_responses = ordinary_comparative or ordinary_direct
        if submit_limits is not None and not (
            ordinary_responses and action == "submit"
        ):
            raise LifecycleError(
                "validation",
                "Submission limits require ordinary OpenAI Responses Batch submit",
            )
        receipt_backed_read = (comparative or ordinary_direct) and action in (
            "poll",
            "collect",
            "wait",
            "resume",
        )
        if isinstance(manifest, ExecutableRunManifestV13):
            if ordinary_direct and action == "cancel":
                raise LifecycleError(
                    "unsupported_capability",
                    "OpenAI direct rubric Batch remote cancellation is disabled",
                )
            if comparative and action != "stop":
                if action == "cancel":
                    raise LifecycleError(
                        "unsupported_capability",
                        "OpenAI native comparative Batch remote cancellation is disabled",
                    )
                if openai_study_seal is not None and openai_keyring_seal is None:
                    raise LifecycleError(
                        "validation",
                        "OpenAI native comparative Batch requires its original keyring seal",
                    )
                if openai_keyring_seal is not None and not has_study_approval(
                    repository, identifier
                ):
                    raise LifecycleError(
                        "validation",
                        "OpenAI study Batch requires its original committed approval",
                    )
            if retry is not None:
                raise LifecycleError(
                    "unsupported_capability",
                    "OpenAI Batch retry requires a verified original account and new upload authority. "
                    "Use batch retry with a saved audit for ordinary OpenAI Responses Batch retries",
                )
            if (
                action != "stop"
                and openai_study_seal is None
                and not (ordinary_comparative and action == "submit")
                and has_study_approval(repository, identifier)
            ):
                raise LifecycleError(
                    "validation", "OpenAI study Batch requires its original seal"
                )
        if openai_study_seal is not None:
            if (
                not isinstance(manifest, ExecutableRunManifestV13)
                or openai_study_seal
                != repository.get_manifest(identifier).artifact.sha256
            ):
                raise LifecycleError(
                    "validation", "OpenAI study Batch requires its exact V13 seal"
                )
            if action not in ("submit", "poll", "collect", "wait", "resume"):
                raise LifecycleError(
                    "unsupported_capability",
                    "OpenAI study Batch supports only submit and read recovery",
                )
        if gemini_keyring_seal is not None:
            _sealed_gemini_manifest(
                repository, identifier, manifest, gemini_keyring_seal
            )
        if anthropic_study_seal is not None:
            _require_anthropic_study_seal(
                repository, identifier, manifest, anthropic_study_seal
            )
    if anthropic_study_seal is not None:
        from judgmentllm.execution._anthropic_batch_admission import (
            STUDY_CREDENTIAL_SELECTOR,
        )

        with _errors(identifier, root):
            result = await _run_anthropic_study(
                identifier,
                root,
                anthropic_study_seal,
                selector=STUDY_CREDENTIAL_SELECTOR,
                budget=budget,
                fault=_fault,
            )
            return _anthropic_control_status(identifier, root, budget, result)
    if isinstance(manifest, ExecutableRunManifestV16):
        return await _control_gemini_for_manifest(
            action,
            identifier,
            root,
            manifest,
            spec,
            options,
            entered,
            scheduled,
            _fault,
            gemini_keyring_seal=gemini_keyring_seal,
            gemini_developer_seal=gemini_developer_seal,
            gemini_retry_download=gemini_retry_download,
            incompatible=mock is not None or use_frozen_snapshot or retry is not None,
        )
    anthropic_adapter = None
    if isinstance(manifest, ExecutableRunManifestV14):
        with _errors(identifier, root):
            from judgmentllm.execution.anthropic_batch import (
                control_ordinary_batch,
                ordinary_batch_scope,
            )

            scope = ordinary_batch_scope(manifest)
            if scope is not None:
                ordinary_budget = budget
                if action in ("collect", "resume"):
                    ordinary_budget = InvocationBudget(budget.options, waiting=True)
                    ordinary_budget.deadline = min(
                        ordinary_budget.deadline, budget.deadline
                    )
                original = await control_ordinary_batch(
                    action,
                    identifier,
                    root,
                    ordinary_budget,
                    scope=scope,
                    spec=spec,
                    unsupported_controls=mock is not None
                    or retry is not None
                    or use_frozen_snapshot,
                    fault=_fault,
                    expected_create_proof_sha256=expected_create_proof_sha256,
                )
                if original is not None:
                    return _anthropic_control_status(
                        identifier, root, ordinary_budget, original
                    )
            if expected_create_proof_sha256 is not None:
                raise LifecycleError(
                    "unsupported_capability",
                    "Create proof requires ordinary Anthropic Batch collection",
                )
            if waiting or manifest.native_comparative:
                raise LifecycleError(
                    "unsupported_capability",
                    "Anthropic Batch remote controls are disabled",
                )
            if mock is not None:
                raise ValueError(
                    "mock controls cannot configure an Anthropic Batch run"
                )
            anthropic_adapter = _admit_anthropic_fixture(manifest.batch_context)
            if anthropic_adapter.context() != manifest.batch_context:
                raise ValueError("Anthropic Batch fixture context differs from seal")
    if action == "cancel" and anthropic_adapter is None:
        with _errors(identifier, root), Repository(root) as repository:
            with ExecutorOwnership(repository, identifier) as ownership:
                assert ownership.owner is not None
                if isinstance(manifest, ExecutableRunManifestV13):
                    require_legacy_openai_scope(repository, identifier)
                record_stop(repository, identifier, ownership.owner.token, remote=True)
    openai = isinstance(manifest, ExecutableRunManifestV13)
    from judgmentllm.execution.anthropic_batch import AnthropicBatchSession
    from judgmentllm.execution.openai_batch import OpenAIBatchSession

    if anthropic_adapter is not None:
        adapter = anthropic_adapter
        session_type = AnthropicBatchSession
    elif isinstance(manifest, ExecutableRunManifestV13):
        with _errors(identifier, root):
            from judgmentllm.openai_batch_transport import require_sdk
            from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

            if mock is not None:
                raise ValueError("mock controls cannot configure an OpenAI Batch run")
            if expected_create_proof_sha256 is None:
                require_sdk()
            adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
            adapter.reconcile_uploads = not (
                comparative or ordinary_direct
            ) and action not in (
                "poll",
                "wait",
            )
            session_type = OpenAIBatchSession
    else:
        adapter = MockBatchAdapter(
            (mock.ledger_path if mock else None) or root / "mock-batch-service.sqlite3",
            mock or BatchMockOptions(),
        )
        session_type = BatchSession
    exhausted = False
    wait_outcome: Literal["ok", "partial", "error"] = "ok"
    status = None
    receipt = None
    create_receipt = None
    verified_create_proof_sha256 = None
    with (
        _errors(identifier, root),
        session_type(identifier, root, adapter, budget, _fault) as session,
    ):
        try:
            if openai_study_seal is not None:
                assert isinstance(session, OpenAIBatchSession)
                session.open_sources(spec, False)
                admit_study(
                    session,
                    openai_study_seal,
                    submitting=action == "submit",
                    keyring=openai_keyring_seal is not None,
                )
                if scheduled is not None:
                    assert session.study_expires_at is not None
                    scheduled.approval_expires_at = session.study_expires_at
                    now = asyncio.get_running_loop().time()
                    budget.deadline = min(
                        budget.deadline,
                        now + study_seconds_remaining(session.study_expires_at),
                    )
            elif ordinary_responses:
                assert isinstance(session, OpenAIBatchSession)
                try:
                    receipt = await control_ordinary_responses(
                        session,
                        submitting=action == "submit",
                        spec=spec,
                        use_frozen_snapshot=use_frozen_snapshot,
                        limits=submit_limits,
                        direct=ordinary_direct,
                        expected_create_proof_sha256=expected_create_proof_sha256,
                    )
                except CREATE_EVIDENCE_ERRORS:
                    if expected_create_proof_sha256 is not None:
                        raise create_proof_mismatch() from None
                    raise
                if receipt is not None:
                    verified_create_proof_sha256 = expected_create_proof_sha256
                    if (
                        not waiting
                        or (scheduled is not None and scheduled.scope is None)
                    ) and (not ordinary_direct or action != "submit"):
                        session.recover_create_receipts()
                    if action == "submit":
                        create_receipt = receipt
            elif isinstance(session, OpenAIBatchSession) and action != "stop":
                require_legacy_openai_scope(session.repository, identifier)
            if ordinary_responses and receipt is None:
                exhausted = True
            elif waiting:
                if not ordinary_responses and (
                    (scheduled is not None and scheduled.scope is None)
                    or (openai_keyring_seal is not None and scheduled is None)
                ):
                    session.recover_create_receipts()
                wait_outcome = await session.wait_collect(spec, use_frozen_snapshot)
            elif (comparative or ordinary_direct) and action == "submit":
                if not ordinary_responses:
                    await session.submit()
            elif receipt_backed_read:
                # Admission verified the original sender and retained receipts.
                # Project a receipt saved before interruption, then only read
                # the accepted job and its sources.
                assert isinstance(session, OpenAIBatchSession)
                if not ordinary_responses:
                    session.recover_create_receipts()
                if action == "poll":
                    await session.poll()
                else:
                    selected = await session.collect_ready(spec, use_frozen_snapshot)
                    if action == "resume" and not selected:
                        await session.poll()
                        await session.collect_ready(spec, use_frozen_snapshot)
            else:
                if action in ("cancel", "stop"):
                    session.stop(remote=action == "cancel")
                selected = False
                if isinstance(
                    session, (OpenAIBatchSession, AnthropicBatchSession)
                ) and action in (
                    "collect",
                    "resume",
                ):
                    selected = await session.collect_ready(spec, use_frozen_snapshot)
                    if selected and retry is not None:
                        exhausted = True  # The caller's retry is deferred.
                if action != "stop" and not selected:
                    if (
                        (openai or anthropic_adapter is not None)
                        and action
                        in (
                            "submit",
                            "resume",
                            "collect",
                        )
                        and session.prepared is None
                    ):
                        session.open_sources(spec, use_frozen_snapshot)
                    await session.recover_operations()
                    if not openai and action in ("submit", "collect", "resume"):
                        if anthropic_adapter is None:
                            session.open_sources(spec, use_frozen_snapshot)
                        from judgmentllm.preparation.batch_retry import (
                            recover_retry_preparations,
                        )

                        recover_retry_preparations(session)
                    if retry is not None:
                        if action != "resume":
                            raise ValueError(
                                "scientific retry requires explicit batch resume"
                            )
                        from judgmentllm.preparation.batch_retry import (
                            prepare_batch_retry,
                        )

                        prepare_batch_retry(session, retry)
                    if action in ("submit", "resume"):
                        await session.submit()
                    if action == "cancel":
                        await session.cancel_known()
                    if action in ("poll", "resume"):
                        await session.poll()
                    if action in ("collect", "resume"):
                        if isinstance(
                            session, (OpenAIBatchSession, AnthropicBatchSession)
                        ):
                            await session.collect_ready(spec, use_frozen_snapshot)
                        else:
                            await session.collect()
            if budget.external_cancelled():
                raise asyncio.CancelledError
            if not waiting or wait_outcome != "partial":
                session.finish()
        except BatchEvidenceWithheld:
            if not waiting:
                session.write_fact(
                    "withheld", identifier, BatchDiagnosticV1(code="unsafe_evidence")
                )
            exhausted = True
        except (BudgetExhausted, TimeoutError, OSError):
            if scheduled is not None:
                scheduled.interrupted = True
            if budget.external_cancelled():
                if not waiting and not receipt_backed_read:
                    session.stop(remote=False)
                raise asyncio.CancelledError from None
            if isinstance(
                session, (OpenAIBatchSession, AnthropicBatchSession)
            ) and action in (
                "collect",
                "resume",
                "wait",
            ):
                session.selection_pending = True
            exhausted = True
        except BaseException as error:
            if waiting and isinstance(error, asyncio.CancelledError):
                budget.latch_wait_cancellation(error)
            elif (
                not waiting and not receipt_backed_read and budget.external_cancelled()
            ):
                session.stop(remote=False)
            raise
        finally:
            if waiting or isinstance(
                session, (OpenAIBatchSession, AnthropicBatchSession)
            ):
                await budget.close_reader(session.adapter)
        if verified_create_proof_sha256 is not None:
            assert isinstance(session, OpenAIBatchSession)
            try:
                session.check_forward()
            except CREATE_EVIDENCE_ERRORS:
                raise create_proof_mismatch() from None
        if waiting:
            status = _batch_status(identifier, root)
    if status is None:
        status = get_batch_status(identifier, store=root)
    partial = exhausted or status.batch.unresolved_operations or status.batch.conflicts
    if action in ("collect", "resume", "wait"):
        partial = partial or status.batch.recovery_required
    acceptance_pending = status.batch.accepted_jobs != status.batch.jobs
    if action == "submit":
        partial = partial or acceptance_pending
    if (
        isinstance(session, (OpenAIBatchSession, AnthropicBatchSession))
        and session.selection_pending
        and status.collection is not None
    ):
        codes = set(status.collection.codes)
        if session.collection_budget_unfit:
            codes.add("collection_budget_unfit")
        status = status.model_copy(
            update={
                "collection": status.collection.model_copy(
                    update={
                        "selection_pending": True,
                        "codes": tuple(sorted(codes)),
                    }
                )
            }
        )
        partial = True
    if (
        wait_outcome == "error"
        or status.outcome == "error"
        or ((waiting or receipt_backed_read) and status.batch.conflicts)
    ):
        outcome = "error"
    elif waiting and (
        exhausted
        or wait_outcome == "partial"
        or acceptance_pending
        or status.batch.unresolved_operations
    ):
        outcome = "partial"
    else:
        outcome = "partial" if partial else "ok"
    return status.model_copy(
        update={
            "outcome": outcome,
            "create_receipt": create_receipt,
            "create_proof_sha256": verified_create_proof_sha256,
        }
    )


@dataclass(frozen=True)
class _GeminiDeveloperBatchScope:
    """Retired caller-provided scope, retained at the gated private boundary."""

    source_commit: str
    project: str
    model: str
    run_id: str
    root: Path
    manifest_sha256: str
    options: BatchControlOptionsV1


async def _control_gemini_developer(  # pyright: ignore[reportUnusedFunction]
    action: Literal["submit", "resume"],
    scope: _GeminiDeveloperBatchScope,
    credential_binding: CredentialBinding,
    *,
    spec: RunSpecification | None = None,
) -> BatchRunStatusV1:
    """Keep live dispatch closed until a trusted runner owns Batch admission."""
    # The study runner independently verifies one synchronous generation call.
    # Caller-provided Batch scope and fingerprints do not carry that authority.
    raise LifecycleError(
        "unsupported_capability",
        "Gemini Batch Developer requires a trusted Batch credential binding",
    )


async def _control_gemini_for_manifest(
    action: Literal["submit", "poll", "collect", "wait", "resume", "cancel", "stop"],
    identifier: str,
    root: Path,
    manifest: ExecutableRunManifestV16,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1 | None,
    entered: float,
    scheduled: CollectWaitPass | None,
    fault: Fault | None,
    *,
    gemini_keyring_seal: str | None,
    gemini_developer_seal: str | None,
    gemini_retry_download: bool,
    incompatible: bool,
) -> BatchRunStatusV1:
    with _errors(identifier, root):
        if (
            isinstance(manifest, ExecutableRunManifestV17)
            and gemini_keyring_seal is not None
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini direct result envelope is fixture only",
            )
        if (
            isinstance(manifest, ExecutableRunManifestV18)
            and gemini_developer_seal is None
        ):
            raise LifecycleError(
                "unsupported_capability",
                "The expanded Gemini File requires the configured Developer seal",
            )
        if action in ("cancel", "stop"):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Batch remote cancellation is disabled",
            )
        if incompatible:
            raise ValueError(
                "Gemini Batch requires original sources and its sealed settings"
            )
        if gemini_keyring_seal is None and gemini_developer_seal is None:
            adapter = _admit_gemini_fixture(manifest.batch_context)
        else:
            from judgmentllm.providers.gemini_batch import GeminiBatchAdapter

            adapter = GeminiBatchAdapter._developer_live(  # pyright: ignore[reportPrivateUsage]
                manifest.batch_context, configured=gemini_developer_seal is not None
            )
        gemini_options = options or BatchControlOptionsV1()
        if isinstance(manifest, ExecutableRunManifestV20):
            if gemini_developer_seal is None:
                raise LifecycleError(
                    "validation",
                    "Gemini study Batch requires its configured credential seal",
                )
            if "max_io_steps" not in gemini_options.model_fields_set:
                context = manifest.batch_context
                gemini_options = gemini_options.model_copy(
                    update={
                        "max_io_steps": 1024
                        + context.max_source_bytes // 65_536
                        + 4 * context.limits.max_members,
                    }
                )
        gemini_budget = GeminiInvocationBudget(
            gemini_options, waiting=action == "wait", entered=entered
        )
        if scheduled is not None:
            gemini_budget.schedule_pass(scheduled)
        return await _control_gemini(
            action,
            identifier,
            root,
            spec,
            adapter,
            gemini_budget,
            fault,
            gemini_keyring_seal=gemini_keyring_seal,
            gemini_developer_seal=gemini_developer_seal,
            gemini_retry_download=gemini_retry_download,
        )


async def _control_vertex_batch(
    action: Literal["submit", "poll", "collect", "wait", "resume"],
    identifier: str,
    root: Path,
    manifest: ExecutableRunManifestV21,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1 | None,
    entered: float,
    scheduled: CollectWaitPass | None,
    fault: Fault | None,
    *,
    study_retry: tuple[str, GeminiBatchRetryInspectionV1] | None = None,
) -> BatchRunStatusV1:
    import httpx2

    from judgmentllm.execution._gemini_study_retry import register_retry
    from judgmentllm.execution.vertex_batch import VertexBatchSession
    from judgmentllm.providers.vertex_batch import VertexBatchHTTPError
    from judgmentllm.vertex_batch_evidence import VertexBatchEvidenceError

    limits = options or BatchControlOptionsV1()
    if "max_io_steps" not in limits.model_fields_set:
        limits = limits.model_copy(
            update={
                "max_io_steps": 1024
                + 4 * manifest.batch_context.limits.max_members
                + manifest.batch_context.max_source_bytes // 65_536,
            }
        )
    budget = GeminiInvocationBudget(limits, waiting=action == "wait", entered=entered)
    if scheduled is not None:
        budget.schedule_pass(scheduled)
    partial = False
    async with httpx2.AsyncClient(
        transport=httpx2.AsyncHTTPTransport(retries=0, trust_env=False),
        trust_env=False,
        follow_redirects=False,
    ) as http:
        with VertexBatchSession(
            identifier, root, manifest.batch_context, budget, fault, http
        ) as session:
            try:
                session.open_sources(spec, False)
                submit = (
                    action == "submit"
                    or budget.advances_original_waves
                    or budget.advances_retry_jobs
                )
                await session.authorize(submitting=submit)
                if study_retry is not None:
                    register_retry(session, *study_retry)
                await session.recover_operations()
                if action == "wait":
                    result = await session.wait_collect(spec, False)
                    partial = result != "ok"
                elif action == "poll":
                    await session.poll()
                else:
                    if action == "resume":
                        await session.poll()
                    if action != "submit":
                        await session.collect()
                if submit:
                    await session.submit(
                        retry_id=study_retry[0] if study_retry is not None else None
                    )
                session.finish()
            except VertexBatchHTTPError as error:
                if error.status in (401, 403):
                    raise LifecycleError(
                        "validation",
                        "Check the original Vertex service account and its Vertex and BigQuery permissions",
                    ) from None
                partial = True
            except (BudgetExhausted, OSError):
                partial = True
                if scheduled is not None:
                    scheduled.interrupted = True
            except VertexBatchEvidenceError as error:
                raise LifecycleError("execution", str(error)) from None
    status = get_batch_status(identifier, store=root)
    detail = status.batch
    if scheduled is not None:
        scheduled.local_progress |= budget.result_rows > 0
        if budget.advances_original_waves or budget.advances_retry_jobs:
            scheduled.scope = None
            scheduled.pending |= session.pending
    outcome = (
        "error"
        if status.outcome == "error" or detail.conflicts
        else "partial"
        if partial
        or session.pending
        or detail.unresolved_operations
        or (action != "poll" and detail.accepted_jobs != detail.jobs)
        or action in ("wait", "collect", "resume")
        and (detail.recovery_required or status.outcome == "partial")
        else "ok"
    )
    return status.model_copy(update={"outcome": outcome})


async def _control_gemini(
    action: Literal["submit", "poll", "collect", "wait", "resume"],
    identifier: str,
    root: Path,
    spec: RunSpecification | None,
    adapter: GeminiBatchAdapter,
    budget: GeminiInvocationBudget,
    fault: Fault | None,
    *,
    gemini_keyring_seal: str | None = None,
    gemini_developer_seal: str | None = None,
    gemini_retry_download: bool = False,
    study_retry: tuple[str, GeminiBatchRetryInspectionV1] | None = None,
) -> BatchRunStatusV1:
    from judgmentllm._gemini_batch_wire import BatchWireError
    from judgmentllm.execution._gemini_study_retry import register_retry
    from judgmentllm.execution.gemini_batch import GeminiBatchSession
    from judgmentllm.persistence.native_batch import stopped

    outcome: Literal["ok", "partial", "error"] = "ok"
    session = GeminiBatchSession(
        identifier, root, adapter, budget, fault, retry_download=gemini_retry_download
    )
    cleanup_failed = False
    with session:
        try:
            if gemini_retry_download and (
                stopped(session.repository, identifier)
                or session.repository.get_run(identifier).state == "cancelled"
            ):
                raise LifecycleError(
                    "validation",
                    "Gemini download retry requires a run without a local stop",
                )
            session.open_sources(spec, False)
            if gemini_developer_seal is not None:
                admitted = session.admit_configured(
                    gemini_developer_seal,
                    submitting=action == "submit"
                    or (
                        session.study
                        and (
                            budget.advances_original_waves or budget.advances_retry_jobs
                        )
                    ),
                )
                if admitted:
                    if study_retry is not None:
                        register_retry(session, *study_retry)
                    if not gemini_retry_download and (
                        budget.scheduled is None or budget.scheduled.scope is None
                    ):
                        await session.recover_operations()
                    session.freeze_wait_jobs()
            elif gemini_keyring_seal is None:
                session.bind_carrier()
                if action in ("submit", "resume"):
                    await session.recover_operations()
                session.freeze_wait_jobs()
                admitted = True
            else:
                admitted = await session.admit_keyring(
                    gemini_keyring_seal,
                    submitting=action == "submit",
                )
            if admitted:
                if action == "submit":
                    await session.submit(
                        retry_id=study_retry[0] if study_retry is not None else None
                    )
                elif action == "poll":
                    await session.poll()
                elif action in ("wait", "resume"):
                    await session.collect_pending()
                    if session.study and (
                        budget.advances_original_waves or budget.advances_retry_jobs
                    ):
                        await session.submit(
                            retry_id=study_retry[0] if study_retry is not None else None
                        )
                        assert budget.scheduled is not None
                        budget.scheduled.scope = None
                else:
                    await session.collect_ready()
            budget.read_ready()
            session.finish()
        except (BudgetExhausted, OSError):
            outcome = "partial"
            if budget.scheduled is not None:
                budget.scheduled.interrupted = True
        except BatchWireError as error:
            raise LifecycleError("execution", str(error)) from None
        finally:
            try:
                await budget.close_reader(adapter)
            except asyncio.CancelledError as error:
                try:
                    if not budget.waiting and budget.external_cancelled():
                        session.stop(remote=False)
                finally:
                    raise error from None
            except Exception:
                cleanup_failed = True
    status = get_batch_status(identifier, store=root)
    detail = status.batch
    collection = status.collection
    if session.study and budget.scheduled is not None:
        if budget.advances_original_waves or budget.advances_retry_jobs:
            capacity = status.gemini_capacity
            assert capacity is not None
            unsent = (
                capacity.accepted_original_jobs != capacity.original_job_count
                if budget.advances_original_waves
                else detail.accepted_jobs != detail.jobs
            )
            budget.scheduled.pending |= (
                unsent
                or session.created_study_job
                or collection is not None
                and collection.pending_sources > 0
            )
        budget.scheduled.local_progress |= (
            budget.result_rows > 0 or session.created_study_job
        )
    if session.collection_budget_unfit and collection is not None:
        collection = collection.model_copy(
            update={
                "selection_pending": True,
                "codes": tuple(sorted({*collection.codes, "collection_budget_unfit"})),
            }
        )
    if detail.conflicts or (
        action in ("poll", "collect", "wait", "resume")
        and collection is not None
        and collection.failed_sources
    ):
        outcome = "error"
    elif (
        outcome == "partial"
        or session.selection_pending
        or detail.unresolved_operations
        or action == "submit"
        and detail.accepted_jobs != detail.jobs
        or action in ("wait", "collect", "resume")
        and (
            status.outcome == "partial"
            or detail.recovery_required
            or detail.accepted_jobs != detail.jobs
        )
    ):
        outcome = "partial"
    if cleanup_failed and outcome == "ok":
        raise LifecycleError("execution", "Gemini Batch cleanup failed")
    if budget.scheduled is not None and cleanup_failed:
        budget.scheduled.interrupted = True
    return status.model_copy(update={"outcome": outcome, "collection": collection})


def _require_anthropic_study_seal(
    repository: Repository, identifier: str, manifest: ExecutableRunManifest, seal: str
) -> None:
    if (
        not isinstance(manifest, ExecutableRunManifestV14)
        or seal != repository.get_manifest(identifier).artifact.sha256
    ):
        raise LifecycleError(
            "validation", "Anthropic study Batch requires the exact V14 seal"
        )
    if manifest.cache_policy_version == 3:
        raise LifecycleError(
            "unsupported_capability",
            "Anthropic explicit-cache Batch remote controls require separate qualification",
        )


def _approve_anthropic_study_submit(  # pyright: ignore[reportUnusedFunction]
    run_id: str, *, store: Path, seal: str, selector: str
) -> str:
    _no_event_loop("Anthropic study Batch approval")
    with _errors():
        if re.fullmatch(r"[0-9a-f]{64}", seal) is None:
            raise ValueError(
                "Anthropic study Batch requires the exact manifest SHA-256"
            )
        identifier, root, preserve = resolve_run(run_id, store)
    with _errors(identifier, root):
        with ReadOnlyRepository(
            root, preserve_files=preserve, allow_wal_appends=preserve
        ) as repository:
            preflight_run_write(repository, identifier)
            _require_anthropic_study_seal(
                repository,
                identifier,
                _load_manifest(repository, identifier, unsealed=False),
                seal,
            )
        result = asyncio.run(
            _run_anthropic_study(
                identifier,
                root,
                seal,
                selector=selector,
                approving=True,
            )
        )
        if result.outcome != "ok":
            raise LifecycleError(
                "execution", "Anthropic study Batch approval did not complete"
            )
    return identifier


def _approve_openai_study_submit(  # pyright: ignore[reportUnusedFunction]
    run_id: str,
    *,
    store: Path,
    seal: str,
    selector: str,
    limits: StudyLimits,
    config: Path | None = None,
) -> str:
    from judgmentllm.execution._openai_batch_admission import (
        KEYRING_SELECTOR,
        SELECTOR,
        admit_study,
        approve_managed_study,
    )
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.openai_batch_transport import require_sdk
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    _no_event_loop("OpenAI Batch approval")
    with _errors():
        if re.fullmatch(r"[0-9a-f]{64}", seal) is None or selector not in (
            SELECTOR,
            KEYRING_SELECTOR,
        ):
            raise LifecycleError(
                "validation",
                "OpenAI study Batch approval requires the exact seal and an approved credential selector",
            )
        root = discover_store(store)
        if directory_uses_authority(root):
            spec = _checked_spec(config) if config is not None else None

            async def approve() -> None:
                approve_managed_study(
                    root,
                    run_id,
                    seal,
                    limits,
                    spec,
                    keyring=selector == KEYRING_SELECTOR,
                )

            with _errors(run_id, root):
                try:
                    asyncio.run(approve())
                except BudgetExhausted:
                    raise LifecycleError(
                        "execution", "OpenAI study Batch approval exceeded its deadline"
                    ) from None
            return run_id
        identifier, root, preserve = resolve_run(run_id, store)
        spec = _checked_spec(config) if config is not None else None
    with (
        _errors(identifier, root),
        ReadOnlyRepository(
            root, preserve_files=preserve, allow_wal_appends=preserve
        ) as repository,
    ):
        preflight_run_write(repository, identifier)
        manifest = _load_manifest(repository, identifier, unsealed=False)
        if (
            not isinstance(manifest, ExecutableRunManifestV13)
            or manifest.staged_partition
            or seal != repository.get_manifest(identifier).artifact.sha256
        ):
            raise LifecycleError(
                "validation", "OpenAI study Batch requires its exact V13 seal"
            )

    async def record() -> None:
        require_sdk()
        budget = InvocationBudget(BatchControlOptionsV1())
        adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
        session = OpenAIBatchSession(identifier, root, adapter, budget)
        with session:
            session.open_sources(spec, False)
            admit_study(
                session, seal, approving=limits, keyring=selector == KEYRING_SELECTOR
            )

    with _errors(identifier, root):
        try:
            asyncio.run(record())
        except BudgetExhausted:
            raise LifecycleError(
                "execution", "OpenAI study Batch approval exceeded its deadline"
            ) from None
    return identifier


def _approve_gemini_keyring_submit(  # pyright: ignore[reportUnusedFunction]
    run_id: str, *, store: Path, seal: str, selector: str, config: Path | None = None
) -> str:
    """Record local owner approval and return the approved run ID."""
    from judgmentllm.execution.gemini_batch import GeminiBatchSession
    from judgmentllm.providers.gemini_batch import GeminiBatchAdapter

    _no_event_loop("Gemini Batch approval")
    with _errors():
        if re.fullmatch(r"[0-9a-f]{64}", seal) is None:
            raise LifecycleError(
                "validation", "Gemini keyring Batch requires the manifest SHA-256"
            )
        identifier, root, preserve = resolve_run(run_id, store)
        spec = _checked_spec(config) if config is not None else None
    with (
        _errors(identifier, root),
        ReadOnlyRepository(
            root, preserve_files=preserve, allow_wal_appends=preserve
        ) as repository,
    ):
        preflight_run_write(repository, identifier, gemini_execution=True)
        manifest = _sealed_gemini_manifest(
            repository,
            identifier,
            _load_manifest(repository, identifier, unsealed=False),
            seal,
        )

    async def record() -> None:
        budget = GeminiInvocationBudget(
            BatchControlOptionsV1(),
            waiting=False,
            entered=asyncio.get_running_loop().time(),
        )
        adapter = GeminiBatchAdapter._developer_live(manifest.batch_context)  # pyright: ignore[reportPrivateUsage]
        # Approval never binds or starts a provider transport, and cancellation
        # only releases the owned local session.
        session = GeminiBatchSession(identifier, root, adapter, budget, None)
        with session:
            session.open_sources(spec, False)
            await session.admit_keyring(
                seal, submitting=False, approval_selector=selector
            )

    with _errors(identifier, root):
        try:
            asyncio.run(record())
        except (BudgetExhausted, OSError):
            raise LifecycleError(
                "execution", "Gemini Batch approval did not complete"
            ) from None
    return identifier


async def asubmit_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    return await _control("submit", run_id, **kwargs)


async def apoll_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    return await _control("poll", run_id, **kwargs)


async def acollect_batch(
    run_id: str | Path,
    *,
    wait: bool = False,
    wait_seconds: float | None = None,
    advance_waves: bool = False,
    progress: BatchProgress | None = None,
    **kwargs: Unpack[BatchContinuationV1],
) -> BatchRunStatusV1:
    """Collect one pass, or schedule bounded accepted-job passes with an overall wait."""
    entered = asyncio.get_running_loop().time()
    if advance_waves:
        if not wait:
            raise LifecycleError(
                "validation", "advance_waves requires batch collect --wait"
            )
        if wait_seconds is None:
            wait_seconds = MAX_COLLECT_WAIT_SECONDS
    if wait_seconds is not None:
        if not wait:
            raise LifecycleError(
                "validation", "wait_seconds requires batch collect --wait"
            )

    async def collect(reporter: BatchProgressReporter | None) -> BatchRunStatusV1:
        if wait_seconds is not None:
            status = await _wait_for_batch(
                run_id,
                wait_seconds,
                entered=entered,
                reporter=reporter,
                advance_waves=advance_waves,
                **kwargs,
            )
        else:
            status = await _control(
                "wait" if wait else "collect",
                run_id,
                collection_entered=entered,
                **kwargs,
            )
        if (
            kwargs.get("publish_settled_cut")
            and status.outcome == "ok"
            and status.create_proof_sha256 is not None
            and status.batch.accepted_jobs == 1
            and not status.batch.recovery_required
            and not status.batch.local_stop
        ):
            from judgmentllm.execution.batch_exports import export_batch_audit

            store = status.artifacts["store"]
            assert store is not None
            root = Path(store)
            if reporter is not None and reporter.collection is not None:
                reporter.collection.transition("publishing")
            with _errors(status.run_id, root):
                report = export_batch_audit(
                    status.run_id,
                    root,
                    publish_settled_for=status.create_proof_sha256,
                    scratch_directory=_batch_verification_scratch(root),
                )
            status = status.model_copy(update={"settled_cut": report.settled_cut})
        return status

    if progress is None:
        return await collect(None)
    reporter = BatchProgressReporter(
        progress, entered=entered, wait=wait, wait_seconds=wait_seconds
    )
    try:
        with observe_managed_collection(reporter):
            result = await collect(reporter)
    except (asyncio.CancelledError, KeyboardInterrupt):
        reporter.emit("interrupted")
        raise
    except LifecycleError as error:
        reporter.emit(
            "approval_expired" if error.reason == "batch_approval_expired" else "failed"
        )
        raise
    except Exception:
        reporter.emit("failed")
        raise
    else:
        reporter.complete(result)
        return result
    finally:
        reporter.timer.cancel()


async def _wait_for_batch(
    run_id: str | Path,
    wait_seconds: float,
    *,
    entered: float,
    reporter: BatchProgressReporter | None = None,
    advance_waves: bool = False,
    **kwargs: Unpack[BatchContinuationV1],
) -> BatchRunStatusV1:
    if kwargs.get("anthropic_study_seal") is not None:
        from judgmentllm.execution._anthropic_batch_admission import (
            study_seconds_remaining,
        )
    else:
        from judgmentllm.execution._openai_batch_admission import (
            study_seconds_remaining,
        )

    first_pass_entry: float | None = entered

    async def collect_pass(
        scheduled: CollectWaitPass, options: BatchControlOptionsV1
    ) -> BatchRunStatusV1:
        nonlocal run_id, first_pass_entry
        kwargs["options"] = options
        status = await _control(
            "wait",
            run_id,
            scheduled=scheduled,
            collection_entered=first_pass_entry,
            **kwargs,
        )
        first_pass_entry = None
        run_id = status.run_id
        kwargs["store"] = status.artifacts["store"]
        return status

    options = kwargs.get("options")
    long_gemini_pass = False
    if (
        options is not None
        and options.deadline_seconds > 30
        and (
            gemini_seal := kwargs.get("gemini_developer_seal")
            or kwargs.get("gemini_vertex_seal")
        )
        is not None
    ):
        try:
            status = get_batch_status(run_id, store=kwargs.get("store"))
        except LifecycleError as error:
            if error.category != "not_found":
                raise
        else:
            long_gemini_pass = (
                status.gemini_capacity is not None
                and status.source_manifest_sha256 == gemini_seal
                and status.gemini_capacity.backend
                == (
                    "vertex"
                    if kwargs.get("gemini_vertex_seal") is not None
                    else "developer"
                )
            )
    return await _schedule_batch_wait(
        collect_pass,
        wait_seconds,
        entered=entered,
        options=options,
        reporter=reporter,
        advance_waves=advance_waves,
        original_only=kwargs.get("original_only", False),
        study_seconds_remaining=study_seconds_remaining,
        long_pass=long_gemini_pass
        or _allows_anthropic_study_pass(run_id, kwargs.get("store"), options),
    )


def _batch_wait_pending(status: BatchRunStatusV1, scheduled: CollectWaitPass) -> bool:
    return (
        status.outcome == "partial"
        and scheduled.pending
        and not scheduled.interrupted
        and (
            status.collection is None
            or "collection_budget_unfit" not in status.collection.codes
        )
    )


def _allows_anthropic_study_pass(
    run_id: str | Path,
    store: str | Path | None,
    options: BatchControlOptionsV1 | None,
) -> bool:
    if options is None or options.deadline_seconds <= 30:
        return False
    try:
        with _errors():
            selected = discover_store(store)
            managed = directory_uses_authority(selected)
            identifier, root = (
                (str(run_id), selected)
                if managed
                else resolve_run_for_inspection(run_id, store)
            )
            with (
                status_repository(root)
                if managed
                else ReadOnlyRepository(root) as repository
            ):
                manifest = _load_manifest(repository, identifier, unsealed=False)
    except LifecycleError as error:
        if error.category == "not_found":
            return False
        raise
    return (
        isinstance(manifest, ExecutableRunManifestV14)
        and manifest.ordinary_partition is not None
        and manifest.ordinary_partition.envelope_version == 2
    )


async def _schedule_batch_wait(
    run_pass: Callable[
        [CollectWaitPass, BatchControlOptionsV1], Awaitable[_WaitStatus]
    ],
    wait_seconds: float,
    *,
    entered: float,
    options: BatchControlOptionsV1 | None,
    reporter: BatchProgressReporter | None = None,
    advance_waves: bool = False,
    advance_retry: bool = False,
    original_only: bool = False,
    study_seconds_remaining: Callable[[datetime], float] | None = None,
    long_pass: bool = False,
) -> _WaitStatus:
    loop = asyncio.get_running_loop()
    if not 0 < wait_seconds <= MAX_COLLECT_WAIT_SECONDS:
        raise LifecycleError(
            "validation",
            "Batch overall wait must be positive and at most 86400 seconds",
        )
    options = options or BatchControlOptionsV1()
    with _errors():
        options = BatchControlOptionsV1.model_validate_json(
            options.model_dump_json(exclude_unset=True)
        )
    pass_limit = MAX_COLLECT_WAIT_SECONDS if long_pass else 30
    if (
        options.deadline_seconds > pass_limit
        or options.max_polls > 30
        or options.poll_interval_seconds <= 0
    ):
        raise LifecycleError(
            "validation",
            f"extended batch wait requires a pass deadline of at most {pass_limit} seconds, "
            "a positive poll interval and at most 30 polling rounds per pass",
        )
    # Sleeping between passes keeps the run lock free between polling rounds.
    pass_options = BatchControlOptionsV1.model_validate(
        {**options.model_dump(exclude_unset=True), "max_polls": 1}
    )
    deadline = entered + wait_seconds
    if reporter is not None:
        reporter.deadline = deadline
    interval = max(_MIN_COLLECT_PASS_INTERVAL, options.poll_interval_seconds)
    scope: CollectWaitScope | None = None
    while True:
        scheduled = CollectWaitPass(
            deadline,
            scope=scope,
            advance_waves=advance_waves,
            advance_retry=advance_retry,
        )
        status = await run_pass(scheduled, pass_options)
        if not _batch_wait_pending(status, scheduled):
            return status
        if original_only and scheduled.owned_original_anthropic:
            if reporter is not None:
                reporter.observe(status)
            next_poll = scheduled.original_next_poll_at
            await sleep(
                max(0, (deadline if next_poll is None else next_poll) - loop.time())
            )
            if next_poll is None:
                return status
            scope = scheduled.scope
            continue
        remaining = deadline - loop.time()
        if remaining <= 0:
            return status
        store = status.artifacts["store"]
        assert store is not None
        if reporter is not None:
            reporter.observe(status)
        with _errors(status.run_id, Path(store)):
            expiry = scheduled.approval_expires_at
            if expiry is not None:
                assert study_seconds_remaining is not None
                remaining = min(remaining, study_seconds_remaining(expiry))
            await sleep(0 if scheduled.local_progress else min(interval, remaining))
            if loop.time() >= deadline:
                return status
            if expiry is not None:
                assert study_seconds_remaining is not None
                study_seconds_remaining(expiry)
        scope = scheduled.scope


async def aresume_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    return await _control("resume", run_id, **kwargs)


async def acancel_batch(
    run_id: str | Path,
    *,
    expected_cancel_seal: str | None = None,
    **kwargs: Unpack[BatchContinuationV1],
) -> BatchRunStatusV1:
    if expected_cancel_seal is None:
        return await _control("cancel", run_id, **kwargs)

    from judgmentllm.execution.managed_batch_cancel import cancel_managed_batch

    with _errors():
        root = discover_store(kwargs.get("store"))
        _require_sha256(expected_cancel_seal, "original Batch cancellation seal")
        if (
            kwargs.get("store") is None
            or not directory_uses_authority(root)
            or any(
                value
                for key, value in kwargs.items()
                if key not in {"store", "options"}
            )
        ):
            raise LifecycleError(
                "validation",
                "Provider cancellation requires the original managed Batch store and seal.",
            )
    identifier = str(run_id)
    with _errors(identifier, root):
        budget = InvocationBudget(kwargs.get("options") or BatchControlOptionsV1())
        try:
            report = await cancel_managed_batch(
                root, identifier, expected_cancel_seal, budget
            )
        except BudgetExhausted:
            raise LifecycleError(
                "execution",
                "The cancellation deadline ended. Inspect the original saved run.",
            ) from None
        status = _batch_status(identifier, root)
        cancellation = status.batch.managed_cancellation
        partial_pass = (
            report.additional_eligible
            or report.unattempted
            or report.read_failed
            or report.unknown
            or report.refused_before_forward
            or cancellation is not None
            and cancellation.unresolved
        )
        return status.model_copy(
            update={
                "outcome": "partial"
                if status.outcome == "ok" and partial_pass
                else status.outcome,
                "cancel_pass": report,
            }
        )


def _retry_scope(
    run_id: str | Path, store: str | Path, bundle_id: str
) -> tuple[str, Path, Path]:
    with _errors():
        _require_sha256(bundle_id, "Batch audit bundle ID")
        scratch = _batch_verification_scratch(Path(store).resolve())
        identifier, root = resolve_run_for_inspection(
            run_id, store, preserve_files=True, scratch_directory=scratch
        )
    return identifier, root, scratch


def _is_anthropic_retry(  # pyright: ignore[reportUnusedFunction]
    run_id: str, store: Path, bundle_id: str
) -> bool:
    if directory_uses_authority(store):
        with _errors(run_id, store), status_repository(store) as repository:
            return isinstance(
                _load_manifest(repository, run_id, unsealed=False),
                ExecutableRunManifestV14,
            )
    identifier, root, scratch = _retry_scope(run_id, store, bundle_id)
    with (
        _errors(identifier, root),
        ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch
        ) as repository,
    ):
        return isinstance(
            _load_manifest(repository, identifier, unsealed=False),
            ExecutableRunManifestV14,
        )


def inspect_anthropic_batch_retry(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    request_uids: Sequence[str] | None = None,
    expected_create_proof_sha256: str | None = None,
    _visit: Callable[[Repository, AnthropicBatchRetryRequestV1], None] | None = None,
) -> AnthropicBatchRetrySelectionV1:
    """Inspect verified original Messages Batch expirations without credentials."""
    from judgmentllm.execution.anthropic_batch_retry import inspect

    with _errors():
        selected = discover_store(store)
        managed = directory_uses_authority(selected)
        if managed:
            _require_sha256(bundle_id, "Batch audit bundle ID")
    if managed:
        from judgmentllm.persistence.authority import ManagedCatalog
        from judgmentllm.persistence.authority_repository import AuthorityRepository

        identifier = str(run_id)
        catalog = ManagedCatalog(selected, wait_for_scope=True)
        with _errors(identifier, selected), catalog.snapshot_session() as session:
            repository = AuthorityRepository(session)
            if expected_create_proof_sha256 is not None:
                _require_sha256(expected_create_proof_sha256, "Original create proof")
            manifest = _load_manifest(repository, identifier, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV14):
                raise LifecycleError(
                    "unsupported_capability",
                    "Retry requires an ordinary Anthropic Messages Batch",
                )
            return inspect(
                repository,
                manifest,
                root=selected,
                scratch=None,
                bundle_id=bundle_id,
                request_uids=request_uids,
                expected_create_proof_sha256=expected_create_proof_sha256,
                visit=_visit,
            )[0]
    identifier, root, scratch = _retry_scope(run_id, store, bundle_id)
    legacy = ReadOnlyRepository(root, preserve_files=True, scratch_directory=scratch)
    with _errors(identifier, root), legacy:
        if expected_create_proof_sha256 is not None:
            _require_sha256(expected_create_proof_sha256, "Original create proof")
        manifest = _load_manifest(legacy, identifier, unsealed=False)
        if not isinstance(manifest, ExecutableRunManifestV14):
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires an ordinary Anthropic Messages Batch",
            )
        return inspect(
            legacy,
            manifest,
            root=root,
            scratch=scratch,
            bundle_id=bundle_id,
            request_uids=request_uids,
            expected_create_proof_sha256=expected_create_proof_sha256,
        )[0]


async def aretry_anthropic_batch(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    expected_create_proof_sha256: str | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
    _fault: Fault | None = None,
    _concurrent_partitions: bool = False,
    _resume: bool = False,
    _automatic: bool = False,
) -> AnthropicBatchRetryStatusV1:
    """Submit a retry job or wait and advance a registered Messages wave retry."""
    entered = asyncio.get_running_loop().time()

    async def retry_pass(
        scheduled: CollectWaitPass | None, pass_options: BatchControlOptionsV1
    ) -> AnthropicBatchRetryStatusV1:
        return await _retry_anthropic_batch_pass(
            run_id,
            store,
            bundle_id,
            retry_id,
            request_uids,
            expected_create_proof_sha256,
            spec,
            pass_options,
            _fault,
            scheduled,
            concurrent_partitions=_concurrent_partitions,
            resume=_resume,
            automatic=_automatic,
        )

    if wait_seconds is None:
        return await retry_pass(None, options or BatchControlOptionsV1())
    return await _schedule_batch_wait(
        retry_pass,
        wait_seconds,
        entered=entered,
        options=options,
        advance_retry=True,
        long_pass=_allows_anthropic_study_pass(run_id, store, options),
    )


async def _retry_anthropic_batch_pass(
    run_id: str | Path,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None,
    expected_create_proof_sha256: str | None,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1,
    fault: Fault | None,
    scheduled: CollectWaitPass | None,
    *,
    concurrent_partitions: bool = False,
    resume: bool = False,
    automatic: bool = False,
) -> AnthropicBatchRetryStatusV1:
    selected = discover_store(store)
    if directory_uses_authority(selected):
        return await _retry_managed_anthropic_batch_pass(
            str(run_id),
            selected,
            bundle_id,
            retry_id,
            request_uids,
            expected_create_proof_sha256,
            spec,
            options,
            fault,
            scheduled,
            concurrent_partitions=concurrent_partitions,
            resume=resume,
            automatic=automatic,
        )
    from judgmentllm.execution._anthropic_original_waves import control_original_waves
    from judgmentllm.execution.anthropic_batch import (
        control_ordinary_batch,
        ordinary_batch_scope,
    )
    from judgmentllm.execution.anthropic_batch_retry import (
        command,
    )

    identifier, root, scratch = _retry_scope(run_id, store, bundle_id)
    with (
        _errors(identifier, root),
        ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch
        ) as repository,
    ):
        retry = command(retry_id, bundle_id, request_uids, expected_create_proof_sha256)
        preflight_run_write(repository, identifier, gemini_execution=True)
        manifest = _load_manifest(repository, identifier, unsealed=False)
        scope = (
            ordinary_batch_scope(manifest)
            if isinstance(manifest, ExecutableRunManifestV14)
            else None
        )
        if scope is None or not isinstance(manifest, ExecutableRunManifestV14):
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires an ordinary Anthropic Messages Batch",
            )
        if scheduled is not None and manifest.ordinary_partition is None:
            raise LifecycleError(
                "unsupported_capability",
                "Retry wait requires ordinary Anthropic Messages Batch waves",
            )
    with _errors(identifier, root):
        budget = _anthropic_retry_budget(manifest, options, scheduled)
        spec = _checked_spec(spec) if spec is not None else None
        if manifest.ordinary_partition is not None:
            result = await control_original_waves(
                "retry",
                identifier,
                root,
                manifest,
                budget,
                spec=spec,
                limits=None,
                fault=fault,
                unsupported=False,
                retry=retry,
                retry_scratch=scratch,
            )
        else:
            result = await control_ordinary_batch(
                "retry",
                identifier,
                root,
                budget,
                scope=scope,
                spec=spec,
                unsupported_controls=False,
                fault=fault,
                expected_create_proof_sha256=expected_create_proof_sha256,
                retry=retry,
                retry_scratch=scratch,
            )
        if result is None:
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires the ordinary configured Anthropic sender",
            )
        with ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch
        ) as repository:
            return _anthropic_retry_report(
                repository,
                manifest,
                retry,
                _anthropic_control_status(identifier, root, budget, result),
            )


def _anthropic_retry_budget(
    manifest: ExecutableRunManifestV14,
    options: BatchControlOptionsV1,
    scheduled: CollectWaitPass | None,
) -> InvocationBudget:
    budget = InvocationBudget(options, waiting=scheduled is not None)
    if scheduled is not None:
        budget.schedule_pass(scheduled)
        partition = manifest.ordinary_partition
        if (
            partition is not None
            and partition.envelope_version == 2
            and "deadline_seconds" not in options.model_fields_set
        ):
            budget.deadline = scheduled.deadline
    return budget


async def _retry_managed_anthropic_batch_pass(
    run_id: str,
    root: Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None,
    expected_create_proof_sha256: str | None,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1,
    fault: Fault | None,
    scheduled: CollectWaitPass | None,
    *,
    concurrent_partitions: bool = False,
    resume: bool = False,
    automatic: bool = False,
) -> AnthropicBatchRetryStatusV1:
    from judgmentllm.execution._managed_anthropic_ordinary import (
        run_managed_anthropic_ordinary,
    )
    from judgmentllm.execution.anthropic_batch_retry import command

    with _errors(run_id, root):
        _require_sha256(bundle_id, "Batch audit bundle ID")
        retry = command(
            retry_id, bundle_id, request_uids, expected_create_proof_sha256
        ).model_copy(
            update={
                "concurrent_partitions": concurrent_partitions,
                "automatic": automatic,
            }
        )
        with status_repository(root) as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
        if not isinstance(manifest, ExecutableRunManifestV14):
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires an ordinary Anthropic Messages Batch",
            )
        if scheduled is not None and manifest.ordinary_partition is None:
            raise LifecycleError(
                "unsupported_capability",
                "Retry wait requires ordinary Anthropic Messages Batch waves",
            )
        budget = _anthropic_retry_budget(manifest, options, scheduled)
        budget.resume_existing_retry = resume
        receipt = None
        interrupted = False
        try:
            receipt = await run_managed_anthropic_ordinary(
                "retry",
                root,
                run_id,
                budget,
                spec=spec,
                fault=fault,
                retry_command=retry,
            )
        except (BudgetExhausted, OSError, BatchEvidenceWithheld):
            interrupted = True
        status = _batch_status(run_id, root)
        if receipt is not None:
            status = status.model_copy(update={"create_receipt": receipt})
        with status_repository(root) as repository:
            response = _anthropic_retry_report(repository, manifest, retry, status)
        pending = bool(
            response.retried_requests < response.selected_requests
            or response.batch.unresolved_operations
            or scheduled is not None
            and response.batch.recovery_required
        )
        if scheduled is not None:
            scheduled.pending |= pending
            scheduled.local_progress |= budget.result_rows > 0
            scheduled.interrupted |= interrupted
        if (pending or interrupted) and response.outcome == "ok":
            return response.model_copy(update={"outcome": "partial"})
        return response


def _anthropic_retry_report(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    retry: RetryCommand,
    status: BatchRunStatusV1,
) -> AnthropicBatchRetryStatusV1:
    from judgmentllm.execution.anthropic_batch_retry import create_commitment, read_plan

    identifier, retry_id, bundle_id = manifest.run_id, retry.retry_id, retry.bundle_id
    plan = read_plan(repository, identifier, retry_id)
    if plan is None or plan.command != retry:
        raise LifecycleError(
            "partial_completion",
            "Anthropic Batch retry ended before attempt registration",
        )
    # Result keys are indexed by task before attempt. Use the attempt's
    # sealed task membership to avoid scanning the run for each attempt.
    successes = repository.connection.execute(
        "SELECT count(*) FROM attempts a WHERE a.run_id=? AND a.authorization_id=? "
        "AND a.state='normalized' AND NOT EXISTS ("
        "SELECT 1 FROM attempt_tasks t CROSS JOIN results r "
        "ON r.run_id=t.run_id AND r.task_id=t.task_id AND r.attempt_id=t.attempt_id "
        "WHERE t.run_id=a.run_id AND t.attempt_id=a.attempt_id AND r.status<>'complete')",
        (identifier, retry_id),
    ).fetchone()[0]
    retried = repository.connection.execute(
        "SELECT count(*) FROM batch_members m JOIN attempts a "
        "ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
        "WHERE m.run_id=? AND a.authorization_id=? "
        "AND EXISTS (SELECT 1 FROM submissions s WHERE s.run_id=m.run_id "
        "AND s.batch_uid=m.batch_uid AND s.certainty='accepted')",
        (identifier, retry_id),
    ).fetchone()[0]
    selected = len(plan.request_uids)
    return AnthropicBatchRetryStatusV1.model_validate(
        {
            **status.model_dump(),
            "retry_id": retry_id,
            "bundle_id": bundle_id,
            "audit_manifest_sha256": plan.audit_manifest_sha256,
            "retry_shard_id": plan.shards[0].shard_id,
            "retry_shard_ids": tuple(shard.shard_id for shard in plan.shards)
            if len(plan.shards) > 1
            else (),
            "create_proof_sha256": create_commitment(plan.original),
            "eligible_requests": plan.eligible_requests,
            "selected_requests": selected,
            "successful_requests": successes,
            "remaining_failed_requests": selected - successes,
            "retried_requests": retried,
        }
    )


def retry_anthropic_batch(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    expected_create_proof_sha256: str | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
    _concurrent_partitions: bool = False,
    _resume: bool = False,
    _automatic: bool = False,
) -> AnthropicBatchRetryStatusV1:
    _no_event_loop("retry_anthropic_batch")
    return asyncio.run(
        aretry_anthropic_batch(
            run_id,
            store=store,
            bundle_id=bundle_id,
            retry_id=retry_id,
            request_uids=request_uids,
            expected_create_proof_sha256=expected_create_proof_sha256,
            spec=spec,
            options=options,
            wait_seconds=wait_seconds,
            _concurrent_partitions=_concurrent_partitions,
            _resume=_resume,
            _automatic=_automatic,
        )
    )


def inspect_openai_batch_retry(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    request_uids: Sequence[str] | None = None,
    _visit: Callable[[Repository, OpenAIBatchRetryRequest], None] | None = None,
) -> OpenAIBatchRetrySelection:
    """Read the evidence for all or selected original requests without credentials."""
    with _errors():
        _require_sha256(bundle_id, "Batch audit bundle ID")
        selected = discover_store(store)
        if directory_uses_authority(selected):
            from judgmentllm.execution.openai_batch_retry import (
                select_managed_openai_batch_retry,
            )
            from judgmentllm.persistence.authority import ManagedCatalog
            from judgmentllm.persistence.authority_repository import AuthorityRepository

            catalog = ManagedCatalog(selected, wait_for_scope=True)
            with _errors(str(run_id), selected), catalog.snapshot_session() as session:
                return select_managed_openai_batch_retry(
                    AuthorityRepository(session),
                    str(run_id),
                    bundle_id=bundle_id,
                    request_uids=request_uids,
                    visit=_visit,
                )
        scratch = _batch_verification_scratch(Path(store).resolve())
        identifier, root = resolve_run_for_inspection(
            run_id,
            store,
            preserve_files=True,
            scratch_directory=scratch,
        )
    with _errors(identifier, root):
        return select_openai_batch_retry_candidates(
            root,
            identifier,
            bundle_id=bundle_id,
            request_uids=request_uids,
            scratch_directory=scratch,
        )


async def aretry_openai_batch(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
    _concurrent_partitions: bool = False,
    _resume: bool = False,
    _automatic: bool = False,
) -> OpenAIBatchRetryStatusV1:
    """Submit one job or explicitly wait and advance a saved retry selection."""
    from judgmentllm.execution._openai_batch_retry_dispatch import retry_command

    entered = asyncio.get_running_loop().time()
    with _errors():
        command = retry_command(retry_id, bundle_id, request_uids).model_copy(
            update={
                "concurrent_partitions": _concurrent_partitions,
                "automatic": _automatic,
            }
        )
        spec = _checked_spec(spec) if spec is not None else None
        selected = discover_store(store, spec)
        managed = directory_uses_authority(selected)
        if managed:
            identifier, root, scratch = str(run_id), selected, None
        else:
            identifier, root, _ = resolve_run(run_id, store, spec)
            scratch = _batch_verification_scratch(root)

    async def retry_pass(
        scheduled: CollectWaitPass | None, pass_options: BatchControlOptionsV1
    ) -> OpenAIBatchRetryStatusV1:
        if managed:
            return await _retry_managed_openai_batch_pass(
                identifier, root, command, spec, pass_options, scheduled, resume=_resume
            )
        assert scratch is not None
        return await _retry_openai_batch_pass(
            identifier, root, command, scratch, spec, pass_options, scheduled
        )

    if wait_seconds is None:
        return await retry_pass(None, options or BatchControlOptionsV1())
    return await _schedule_batch_wait(
        retry_pass, wait_seconds, entered=entered, options=options, advance_retry=True
    )


async def _retry_managed_openai_batch_pass(
    run_id: str,
    root: Path,
    command: OpenAIBatchRetryCommand,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1,
    scheduled: CollectWaitPass | None,
    *,
    resume: bool = False,
) -> OpenAIBatchRetryStatusV1:
    from judgmentllm.execution._managed_openai_ordinary import (
        run_managed_openai_ordinary,
    )
    from judgmentllm.execution._openai_batch_retry_dispatch import (
        RegisteredRetryPreparation,
        matches_retry_command,
        read_plan,
        retry_jobs,
        retry_journal,
        retry_shard_ids,
    )

    with _errors(run_id, root):
        with status_repository(root) as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV13):
                raise LifecycleError(
                    "unsupported_capability",
                    "Retry requires an ordinary OpenAI Responses Batch run",
                )
            if scheduled is not None and manifest.ordinary_partition is None:
                raise LifecycleError(
                    "unsupported_capability",
                    "Retry wait requires ordinary OpenAI Responses Batch waves",
                )
        budget = InvocationBudget(options, waiting=scheduled is not None)
        budget.resume_existing_retry = resume
        if scheduled is not None:
            budget.schedule_pass(scheduled)
        interrupted = False
        try:
            await run_managed_openai_ordinary(
                "retry",
                root,
                run_id,
                budget,
                spec=spec,
                limits=None,
                fault=None,
                retry_command=command,
            )
        except (BudgetExhausted, OSError, BatchEvidenceWithheld):
            interrupted = True
        with status_repository(root) as repository:
            plan = read_plan(repository, run_id, command.retry_id)
            if plan is None or not matches_retry_command(plan, command):
                raise LifecycleError(
                    "partial_completion",
                    "OpenAI Batch retry ended before checked authorization",
                )
            jobs = retry_jobs(plan)
            if isinstance(plan, RegisteredRetryPreparation):
                selected = sum(part.count for part in plan.preparation.selections)
                eligible = plan.preparation.eligible_requests
            else:
                selected = sum(len(job.request_uids) for job in jobs)
                eligible = jobs[0].eligible_requests
            accepted = successful = 0
            create = None
            for job in jobs:
                intents = retry_journal(repository, job)
                if len(intents) < 2:
                    break
                create_intent = intents[-1]
                submission = repository.get_submission(
                    run_id, create_intent.instance_id
                )
                if submission.certainty != "accepted":
                    break
                committed = latest(
                    repository,
                    run_id,
                    "operation",
                    submission.submission_id,
                    BatchOperationReceiptV1,
                    require_retained=True,
                )
                if (
                    committed is None
                    or committed.outcome != "accepted"
                    or committed.remote_id != submission.remote_id
                ):
                    raise IntegrityError(
                        "Managed OpenAI Batch retry acceptance differs from its receipt"
                    )
                create = committed
                accepted += job.shard.member_count
                successful += repository.connection.execute(
                    "SELECT count(*) FROM batch_prepared_members m WHERE m.run_id=? AND m.shard_id=? "
                    "AND NOT EXISTS (SELECT 1 FROM attempt_tasks t WHERE t.run_id=m.run_id AND t.attempt_id=m.attempt_id "
                    "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=t.run_id AND r.attempt_id=t.attempt_id "
                    "AND r.task_id=t.task_id AND r.status='complete'))",
                    (run_id, job.shard.shard_id),
                ).fetchone()[0]
        status = _batch_status(run_id, root)
        pending = (
            accepted != selected
            or scheduled is not None
            and status.batch.recovery_required
        )
        if scheduled is not None:
            scheduled.pending |= pending
            scheduled.local_progress |= budget.result_rows > 0
            scheduled.interrupted |= interrupted
        outcome = status.outcome
        if status.batch.conflicts:
            outcome = "error"
        elif outcome == "ok" and (pending or interrupted):
            outcome = "partial"
        shard_ids = retry_shard_ids(plan)
        return OpenAIBatchRetryStatusV1.model_validate(
            {
                **status.model_dump(),
                "outcome": outcome,
                "create_receipt": create,
                "retry_id": command.retry_id,
                "bundle_id": command.bundle_id,
                "audit_manifest_sha256": plan.audit_manifest_sha256,
                "retry_shard_id": shard_ids[0],
                "retry_shard_ids": shard_ids if len(shard_ids) > 1 else (),
                "eligible_requests": eligible,
                "selected_requests": selected,
                "retried_requests": accepted,
                "successful_requests": successful,
                "remaining_failed_requests": selected - successful,
            }
        )


async def _retry_openai_batch_pass(
    identifier: str,
    root: Path,
    command: OpenAIBatchRetryCommand,
    scratch: Path,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1,
    scheduled: CollectWaitPass | None,
) -> OpenAIBatchRetryStatusV1:
    from judgmentllm.execution._openai_batch_admission import (
        control_ordinary_responses,
        has_study_approval,
        ordinary_direct_scope,
    )
    from judgmentllm.execution._openai_batch_retry_dispatch import (
        RegisteredRetryPreparation,
        dispatch_retry,
        matches_retry_command,
        read_plan,
        retry_jobs,
        retry_shard_ids,
        retry_status_snapshot,
        wait_retry_pass,
    )
    from judgmentllm.execution._openai_original_waves import (
        allow_study_wave_verification,
        prepare_wave_retry,
    )
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.openai_batch_transport import require_sdk
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    with _errors(identifier, root), ReadOnlyRepository(root) as repository:
        budget = InvocationBudget(options, waiting=scheduled is not None)
        if scheduled is not None:
            budget.schedule_pass(scheduled)
        manifest = _load_manifest(repository, identifier, unsealed=False)
        if not (
            isinstance(manifest, ExecutableRunManifestV13)
            and manifest.batch_context.endpoint == "responses"
            and (
                manifest.batch_shard_count == 1
                or manifest.ordinary_partition is not None
            )
            and not manifest.staged_partition
            and manifest.cache_policy_version != 3
            and not has_study_approval(repository, identifier)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires an ordinary OpenAI Responses Batch run",
            )
        if scheduled is not None and manifest.ordinary_partition is None:
            raise LifecycleError(
                "unsupported_capability",
                "Retry wait requires ordinary OpenAI Responses Batch waves",
            )
        direct = ordinary_direct_scope(repository, manifest, spec, polling=False)
        if not direct and not manifest.native_comparative:
            raise LifecycleError(
                "unsupported_capability",
                "Retry requires an ordinary OpenAI Responses Batch sender",
            )
        require_sdk()

    adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
    with (
        _errors(identifier, root),
        OpenAIBatchSession(identifier, root, adapter, budget) as session,
    ):
        assert isinstance(session, OpenAIBatchSession)
        if session.manifest != manifest:
            raise IntegrityError("OpenAI Batch retry source manifest changed")
        outcome: Literal["ok", "partial", "error"] = "partial"
        waiting_jobs = ()
        partition = manifest.ordinary_partition
        expanded = partition is not None and partition.envelope_version >= 3
        size_recovery = (
            scheduled is not None
            and expanded
            and "deadline_seconds" not in options.model_fields_set
        )
        registering = False
        try:
            require_capacity = None
            plan = None
            if size_recovery:
                # Recovery reopens every prepared retry, including other retry IDs.
                (members,) = session.repository.connection.execute(
                    "SELECT count(*) FROM batch_prepared_members WHERE run_id=?",
                    (identifier,),
                ).fetchone()
                allow_study_wave_verification(budget, members=members, bytes_to_read=0)
            if scheduled is not None:
                plan = read_plan(session.repository, identifier, command.retry_id)
                if not expanded and (plan is None or len(retry_jobs(plan)) < 2):
                    raise LifecycleError(
                        "validation",
                        "Retry wait requires a registered multi-job retry selection",
                    )
                if plan is not None and not matches_retry_command(plan, command):
                    raise LifecycleError(
                        "validation",
                        "OpenAI Batch retry ID is bound to a different selection",
                    )
                waiting_jobs = retry_jobs(plan) if plan is not None else ()
            registering = expanded and (
                plan is None
                or isinstance(plan, RegisteredRetryPreparation)
                and not plan.complete
            )
            if manifest.ordinary_partition is not None:
                require_capacity = prepare_wave_retry(
                    session, command.retry_id, waiting_jobs=waiting_jobs
                )
            else:
                original = await control_ordinary_responses(
                    session,
                    submitting=False,
                    spec=spec,
                    use_frozen_snapshot=False,
                    limits=None,
                    direct=direct,
                    retrying=True,
                )
                if original is None:
                    raise LifecycleError(
                        "validation",
                        "OpenAI Batch retry requires the original accepted create receipt",
                    )
            if session.prepared is None:
                session.open_sources(spec, False)
            if size_recovery:
                budget.read_ready()
                assert scheduled is not None
                # Start the regular collection window after bounded local recovery.
                budget.deadline = min(
                    scheduled.deadline,
                    asyncio.get_running_loop().time() + options.deadline_seconds,
                )
            if scheduled is None:
                plan = await dispatch_retry(
                    session, command, scratch, require_capacity=require_capacity
                )
                outcome = "ok"
            elif registering:
                assert require_capacity is not None
                # Retry registration includes named-cut verification and a
                # final atomic projection for each prepared job. It uses the
                # authorized overall wait when no shorter pass was specified.
                # Provider calls always run in a separate, normally bounded pass.
                previous_deadline = budget.deadline
                if "deadline_seconds" not in options.model_fields_set:
                    budget.deadline = scheduled.deadline
                try:
                    plan = await dispatch_retry(
                        session,
                        command,
                        scratch,
                        require_capacity=require_capacity,
                        preparing_only=True,
                    )
                finally:
                    budget.deadline = previous_deadline
                scheduled.scope = CollectWaitScope(session.manifest_sha256, {})
                scheduled.pending = scheduled.local_progress = True
            else:
                assert plan is not None and require_capacity is not None
                outcome = await wait_retry_pass(
                    session, plan, spec, scratch, require_capacity
                )
                if outcome == "ok":
                    session.finish()
                if budget.external_cancelled():
                    raise asyncio.CancelledError
        except asyncio.CancelledError as error:
            budget.latch_wait_cancellation(error)
            raise
        except (BudgetExhausted, TimeoutError, OSError, BatchEvidenceWithheld):
            if budget.external_cancelled():
                raise asyncio.CancelledError from None
            if scheduled is not None:
                scheduled.interrupted = not (
                    expanded and registering and scheduled.local_progress
                )
                outcome = "partial"
            plan = read_plan(session.repository, identifier, command.retry_id)
            if plan is None:
                raise LifecycleError(
                    "partial_completion",
                    "OpenAI Batch retry ended before authorization",
                ) from None
            if (
                scheduled is not None
                and not scheduled.interrupted
                and scheduled.scope is None
            ):
                scheduled.scope = CollectWaitScope(session.manifest_sha256, {})
        finally:
            await budget.close_reader(adapter)
        # An admitted operation can commit its receipt before the deadline
        # prevents its await from returning. Report from the owned journal.
        counts, receipts = retry_status_snapshot(session, plan)
        create = receipts[-1] if receipts else None
        shard_ids = retry_shard_ids(plan)
        status = _batch_status(identifier, root)
        if scheduled is not None:
            if status.outcome == "error" or status.batch.conflicts:
                outcome = "error"
            elif outcome == "partial" and not scheduled.interrupted:
                assert scheduled.scope is not None
                accepted = {
                    receipt.instance_id: bytes_digest(canonical_bytes(receipt))
                    for receipt in receipts
                }
                if any(
                    accepted.get(instance) != digest
                    for instance, digest in scheduled.scope.receipts.items()
                ):
                    raise IntegrityError(
                        "OpenAI Batch accepted retry scope changed during wait"
                    )
                if accepted != scheduled.scope.receipts:
                    scheduled.scope = CollectWaitScope(
                        session.manifest_sha256, accepted
                    )
                    scheduled.pending = scheduled.local_progress = True
        elif counts["retried_requests"] != counts["selected_requests"]:
            outcome = "partial"
        return OpenAIBatchRetryStatusV1.model_validate(
            {
                **status.model_dump(),
                "outcome": outcome,
                "create_receipt": create,
                "retry_id": plan.retry_id,
                "bundle_id": plan.command.bundle_id,
                "audit_manifest_sha256": plan.audit_manifest_sha256,
                "retry_shard_id": shard_ids[0],
                "retry_shard_ids": shard_ids if len(shard_ids) > 1 else (),
                **counts,
            }
        )


def retry_openai_batch(
    run_id: str | Path,
    *,
    store: str | Path,
    bundle_id: str,
    retry_id: str,
    request_uids: Sequence[str] | None = None,
    spec: RunSpecification | None = None,
    options: BatchControlOptionsV1 | None = None,
    wait_seconds: float | None = None,
    _concurrent_partitions: bool = False,
    _resume: bool = False,
    _automatic: bool = False,
) -> OpenAIBatchRetryStatusV1:
    _no_event_loop("retry_openai_batch")
    return asyncio.run(
        aretry_openai_batch(
            run_id,
            store=store,
            bundle_id=bundle_id,
            retry_id=retry_id,
            request_uids=request_uids,
            spec=spec,
            options=options,
            wait_seconds=wait_seconds,
            _concurrent_partitions=_concurrent_partitions,
            _resume=_resume,
            _automatic=_automatic,
        )
    )


def submit_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    _no_event_loop("submit_batch")
    return asyncio.run(asubmit_batch(run_id, **kwargs))


def poll_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    _no_event_loop("poll_batch")
    return asyncio.run(apoll_batch(run_id, **kwargs))


def collect_batch(
    run_id: str | Path,
    *,
    wait: bool = False,
    wait_seconds: float | None = None,
    advance_waves: bool = False,
    progress: BatchProgress | None = None,
    **kwargs: Unpack[BatchContinuationV1],
) -> BatchRunStatusV1:
    _no_event_loop("collect_batch")
    return asyncio.run(
        acollect_batch(
            run_id,
            wait=wait,
            wait_seconds=wait_seconds,
            advance_waves=advance_waves,
            progress=progress,
            **kwargs,
        )
    )


def resume_batch(
    run_id: str | Path, **kwargs: Unpack[BatchContinuationV1]
) -> BatchRunStatusV1:
    _no_event_loop("resume_batch")
    return asyncio.run(aresume_batch(run_id, **kwargs))


def cancel_batch(
    run_id: str | Path,
    *,
    expected_cancel_seal: str | None = None,
    **kwargs: Unpack[BatchContinuationV1],
) -> BatchRunStatusV1:
    _no_event_loop("cancel_batch")
    return asyncio.run(
        acancel_batch(run_id, expected_cancel_seal=expected_cancel_seal, **kwargs)
    )


def stop_batch(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    expected_seal: str | None = None,
) -> BatchRunStatusV1:
    selected = discover_store(store)
    if expected_seal is not None:
        from judgmentllm.persistence.authority_execution import stop_managed_scheduling

        identifier = str(run_id)
        with _errors(identifier, selected):
            _require_sha256(expected_seal, "original Batch stop seal")
            if store is None or not directory_uses_authority(selected):
                raise LifecycleError(
                    "validation",
                    "Batch stop requires the original managed store and seal.",
                )
            stop_managed_scheduling(selected, identifier, expected_seal)
            return _batch_status(identifier, selected)
    if directory_uses_authority(selected):
        from judgmentllm.persistence.authority_execution import managed_executor

        identifier = str(run_id)
        _batch_status(identifier, selected)
        with (
            _errors(identifier, selected),
            managed_executor(selected, identifier) as executor,
            executor.repository() as repository,
        ):
            record_stop(repository, identifier, executor.owner.token, remote=False)
        return _batch_status(identifier, selected)
    with _errors():
        identifier, root = resolve_run_for_inspection(run_id, store)
    with _errors(identifier, root), ReadOnlyRepository(root) as inspection:
        preflight_run_write(inspection, identifier, gemini_execution=True)
    _batch_status(identifier, root, allow_v12_posix_read=False)
    with _errors(identifier, root), Repository(root) as repository:
        require_storage(repository)
        with ExecutorOwnership(repository, identifier) as ownership:
            assert ownership.owner is not None
            record_stop(repository, identifier, ownership.owner.token, remote=False)
    return _batch_status(identifier, root)


def export_batch_provenance(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    bundle_id: str | None = None,
    settled_audit_sha256: str | None = None,
) -> (
    BatchAuditReportV1
    | BatchAuditReportV2
    | BatchAuditReportV3
    | BatchAuditReportV4
    | BatchAuditReportV5
):
    """Publish or reopen the normalized/provenance bundle from one audit cut."""
    from judgmentllm.execution.batch_exports import export_batch_audit

    with _errors():
        selected = discover_store(store)
        if directory_uses_authority(selected):
            from judgmentllm.execution.managed_batch_exports import (
                export_managed_batch_audit,
            )

            if settled_audit_sha256 is not None:
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed Batch does not accept historical settlement authority",
                )
            if bundle_id is not None:
                _require_sha256(bundle_id, "bundle ID")
            with _errors(str(run_id), selected):
                return export_managed_batch_audit(
                    str(run_id), selected, bundle_id=bundle_id
                )
    if settled_audit_sha256 is not None:
        with _errors():
            _require_sha256(bundle_id, "bundle ID")
            _require_sha256(settled_audit_sha256, "settled audit manifest")
            if store is None or not isinstance(run_id, str):
                raise LifecycleError(
                    "validation",
                    "Settled audit verification requires the original store and run ID",
                )
            root = Path(store).resolve()
            scratch = _batch_verification_scratch(root)
        with _errors(run_id, root):
            return export_batch_audit(
                run_id,
                root,
                bundle_id=bundle_id,
                settled_audit_sha256=settled_audit_sha256,
                scratch_directory=scratch,
            )
    with _errors():
        identifier, root = resolve_run_for_inspection(
            run_id,
            store,
            allow_v12_posix_read=bundle_id is not None,
            preserve_files=bundle_id is not None,
        )
    with _errors(identifier, root):
        return export_batch_audit(identifier, root, bundle_id=bundle_id)
