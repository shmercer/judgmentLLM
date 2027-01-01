"""Shared public lifecycle services backed by the existing execution engine.

No provider request bodies, scheduling, result interpretation or export writers
are implemented here. Public controls remain independent of the CLI transport.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Coroutine, Generator, Iterable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal, cast

from pydantic import Field, TypeAdapter

from judgmentllm import gemini_types, vertex_types
from judgmentllm._lifecycle_store import (
    decode_cursor,
    discover_store,
    encode_cursor,
    inspect_run,
    require_store,
    resolve_control_run,
    resolve_run,
    status_repository,
)
from judgmentllm._live_progress import DecisionsProgressReporter, LiveProgressReporter
from judgmentllm.config import (
    ORIGINAL_LIVE_ROUTES,
    ConfigurationError,
    RunSpec,
    RunSpecification,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
    load_run_spec,
    parse_json,
    validate_run_spec,
)
from judgmentllm.decisions.handoff import (
    DecisionsDeliveryKind,
    DecisionsDeliveryV1,
    DecisionsHandoffReport,
    open_decisions_handoff,
    publish_decisions_handoff,
    read_decisions_delivery,
)
from judgmentllm.decisions.managed_cuts import (
    open_portable_decisions_handoff,
    publish_managed_decisions_handoff,
    read_portable_decisions_delivery,
)
from judgmentllm.decisions.provenance import (
    DecisionsProvenanceReportV1,
    export_decisions_provenance,
)
from judgmentllm.decisions.records import (
    GEMINI_DECISIONS_ROUTE,
    TYPESAFE_ROUTE,
    DecisionsPreparationBindingV1,
    GeminiDecisionsContextV1,
    TypeSafeDecisionsContextV1,
)
from judgmentllm.execution import execute_run, recover_run
from judgmentllm.execution.bulk_provenance import (
    BulkProvenanceReport,
    export_bulk_provenance,
)
from judgmentllm.execution.decisions_retry import (
    DecisionsEligibilityV1,
    DecisionsRetrySelectionV1,
    inspect_decisions_eligibility,
    register_decisions_retry,
)
from judgmentllm.execution.exports import export_run
from judgmentllm.execution.gemini_cache import (
    GeminiCacheLifetime,
    GeminiCacheUnresolved,
    gemini_cache_usage,
)
from judgmentllm.execution.live_retry_selection import LiveResearchID
from judgmentllm.execution.retry import (
    authorize_subset_retry,
    require_additional_attempts,
    require_explicit_retry_account,
)
from judgmentllm.lifecycle_errors import storage_identity_message
from judgmentllm.lifecycle_models import (
    ArtifactPaths,
    DecisionsExecutionPlanV1,
    DecisionsPreparationIdentityV1,
    DecisionsPreparationProofV1,
    DecisionsPreparationV1,
    DecisionsProgress,
    DecisionsProgressCountsV1,
    ErrorCategory,
    ExecutionPlan,
    ExportFile,
    GeminiDecisionsExecutionPlanV3,
    InputValidationReport,
    LifecycleError,
    LiveProgress,
    MockExecutionOptions,
    Progress,
    ProgressEvent,
    ResultManifest,
    RetrySelection,
    RunPage,
    RunStatus,
    RunSummary,
    TypeSafeDecisionsExecutionPlanV2,
    UsageSummary,
)
from judgmentllm.models import ID, VersionedModel
from judgmentllm.output_commitments import resolve_schema_selection
from judgmentllm.persistence._authority_io import (
    AuthorityVolumeError,
    FileIdentity,
    named_identity,
    qualify_volume,
    sync_file,
    verified_descriptor,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import (
    AuthorityBackpressure,
    AuthorityIdentityError,
    AuthorityNotReady,
    ManagedCatalog,
    directory_uses_authority,
)
from judgmentllm.persistence.authority_backup import (
    AuthorityBackupReport,
    create_verified_backup,
    verify_detached_backup,
)
from judgmentllm.persistence.authority_capacity import (
    AuthorityStorageReport,
    inspect_authority_storage,
)
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.models import (
    SHA256,
    IntegrityError,
    NotFoundError,
    OwnershipError,
    PersistenceError,
    RetryAuthorizationError,
)
from judgmentllm.persistence.namespace import sync_directory_path
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    RegistryScratchUnavailable,
    Repository,
)
from judgmentllm.planning import (
    CapabilityProfile,
    PreflightError,
    ValidationIssue,
    bulk_capabilities,
    bulk_execution_issue,
    validate_run,
)
from judgmentllm.preparation import PreparationError, prepare_run
from judgmentllm.preparation.freezing import AuthoredInputInvalid
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV4,
    ExecutableRunManifestV8,
    ExecutableRunManifestV9,
    ExecutableRunManifestV10,
    ExecutableRunManifestV11,
    ExecutableRunManifestV15,
)
from judgmentllm.preparation.store_identity import (
    OriginalLiveStoreIdentityUnavailable,
    OriginalLiveStorePathTooLong,
    PreparationIdentityUnavailable,
    new_preparation_identity,
    original_live_store_digest,
    require_original_live_store_path,
    require_preparation_identity,
)
from judgmentllm.providers import MockAdapter, MockScenario, ProviderError
from judgmentllm.storage import StorageWriteError, is_storage_full, storage_write

if TYPE_CHECKING:
    from judgmentllm.anthropic_transport import AnthropicProductionContext
    from judgmentllm.execution.batch_exports import (
        BatchAuditReportV1,
        BatchAuditReportV2,
        BatchAuditReportV4,
        BatchAuditReportV5,
    )
    from judgmentllm.production_transport import ProductionContext
    from judgmentllm.providers.protocol import ProviderAdapter


def _production_context(
    spec: RunSpecification,
) -> (
    ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None
):
    if isinstance(spec, RunSpecV4):
        _require_presentation(spec)
        return None
    if spec.provider == "vertex":
        if (
            not isinstance(spec, RunSpecV3)
            or spec.endpoint != "models.generate_content"
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Vertex AI execution requires schema_version 3 and endpoint models.generate_content",
            )
        from judgmentllm.vertex_transport import (
            production_context as vertex_context,
        )

        return vertex_context(spec)
    if spec.provider == "gemini":
        if (
            not isinstance(spec, RunSpecV3)
            or spec.endpoint != "models.generate_content"
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Developer execution requires schema_version 3 and endpoint models.generate_content",
            )
        from judgmentllm.gemini_transport import (
            production_context as gemini_context,
        )

        return gemini_context(spec)
    if spec.provider == "anthropic":
        if not isinstance(spec, RunSpecV3) or spec.endpoint != "messages":
            raise LifecycleError(
                "unsupported_capability",
                "Anthropic Messages execution requires schema_version 3 and endpoint messages",
            )
        from judgmentllm.anthropic_transport import (
            production_context as anthropic_context,
        )

        return anthropic_context(spec)
    if spec.provider != "openai":
        return None
    if not isinstance(spec, RunSpecV3):
        raise LifecycleError(
            "unsupported_capability",
            "OpenAI production execution requires explicit RunSpec version 3, including text mode",
        )
    if spec.endpoint not in ("responses", "chat.completions"):
        raise LifecycleError(
            "unsupported_capability",
            "OpenAI generative endpoints require responses or chat.completions; Decisions requires RunSpec V4",
        )
    from judgmentllm.production_transport import production_context

    return production_context(spec)


def _offline_context(
    spec: RunSpecification,
) -> (
    ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None
):
    return (
        _production_context(spec)
        if isinstance(spec, RunSpecV3) and spec.execution.mode != "batch_native"
        else None
    )


def _execution_adapter(
    provider: str,
    endpoint: str,
    model: str,
    store: Path,
    options: MockExecutionOptions | None,
    *,
    resume: bool,
    concurrency: int = 4,
    decisions: bool = False,
) -> ProviderAdapter:
    if decisions:
        from judgmentllm.providers.decisions_mock import (
            DecisionsScenarioV1,
            MockDecisionsAdapter,
        )

        if (provider, endpoint) == ("openai", "decisions"):
            if options is not None:
                raise LifecycleError(
                    "validation", "OpenAI Decisions does not accept mock controls"
                )
            from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter

            return OpenAIDecisionsAdapter(model, concurrency=concurrency)
        if (provider, endpoint) == TYPESAFE_ROUTE:
            if options is not None:
                raise LifecycleError(
                    "validation", "TypeSafe Jev does not accept mock controls"
                )
            from judgmentllm.providers.typesafe_decisions import (
                TypeSafeDecisionsAdapter,
            )

            return TypeSafeDecisionsAdapter(model, concurrency=concurrency)
        if (provider, endpoint) == GEMINI_DECISIONS_ROUTE:
            if options is not None:
                raise LifecycleError(
                    "validation", "Gemini Decisions does not accept mock controls"
                )
            from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter

            return GeminiDecisionsAdapter(model, concurrency=concurrency)
        if (provider, endpoint) != ("mock", "synthetic"):
            raise LifecycleError(
                "unsupported_capability",
                "production Decisions adapters are assigned to PRs C-E",
            )
        controls = (
            MockExecutionOptions.model_validate(dict(options))
            if options is not None
            else MockExecutionOptions()
        )
        scenario = (
            DecisionsScenarioV1()
            if controls.fixture_path is None
            else DecisionsScenarioV1.model_validate_json(
                controls.fixture_path.read_bytes()
            )
        )
        return MockDecisionsAdapter(
            controls.ledger_path or store / "mock-service.sqlite3",
            scenario=scenario,
            retrieval_available=controls.retrieval_available,
            reconciliation_available=controls.reconciliation_available,
        )
    if provider == "vertex":
        if options is not None or endpoint != "models.generate_content":
            raise LifecycleError(
                "unsupported_capability",
                "Vertex AI does not accept mock controls or other endpoints",
            )
        from judgmentllm.providers.vertex import VertexAdapter

        return VertexAdapter(endpoint, model, concurrency=concurrency)
    if provider == "gemini":
        if options is not None or endpoint != "models.generate_content":
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Developer does not accept mock controls or other endpoints",
            )
        from judgmentllm.providers.gemini import GeminiAdapter

        return GeminiAdapter(endpoint, model, concurrency=concurrency)
    if provider == "anthropic":
        if options is not None or endpoint != "messages":
            raise LifecycleError(
                "unsupported_capability",
                "Anthropic Messages does not accept mock controls or other endpoints",
            )
        from judgmentllm.providers.anthropic import AnthropicAdapter

        return AnthropicAdapter(endpoint, model, concurrency=concurrency)
    if provider == "openai":
        if options is not None:
            raise LifecycleError(
                "validation",
                "mock execution controls cannot authorize OpenAI execution",
            )
        if endpoint not in ("responses", "chat.completions"):
            raise LifecycleError(
                "unsupported_capability",
                "OpenAI endpoint must be responses or chat.completions",
            )
        from judgmentllm.providers.openai import OpenAIAdapter

        return OpenAIAdapter(endpoint, model, concurrency=concurrency)
    return _mock_adapter(provider, endpoint, store, options, resume=resume)


async def _close_adapter(adapter: ProviderAdapter) -> None:
    close = getattr(adapter, "aclose", None)
    if close is None:
        return

    async def owned_close() -> None:
        try:
            await asyncio.wait_for(close(), timeout=10.0)
        except Exception:
            raise LifecycleError(
                "execution", "provider client cleanup failed"
            ) from None

    pending = asyncio.create_task(owned_close())
    cancelled = False
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            cancelled = True
    pending.result()
    if cancelled:
        raise asyncio.CancelledError


class _MockFixture(VersionedModel):
    """Synthetic adapter scenarios, never arbitrary provider request bodies."""

    scenario: MockScenario = Field(default_factory=MockScenario)
    scenarios: dict[str, MockScenario] = Field(default_factory=dict)


def _checked_spec(spec_or_path: RunSpecification | str | Path) -> RunSpecification:
    return (
        validate_run_spec(spec_or_path)
        if isinstance(spec_or_path, (RunSpec, RunSpecV2, RunSpecV3, RunSpecV4))
        else load_run_spec(spec_or_path)
    )


def _safe_provider_diagnostic(error: BaseException) -> tuple[ErrorCategory, str] | None:
    """Unwrap only fixed adapter diagnostics, never arbitrary exception text."""
    from judgmentllm._auth import OriginalLiveCredentialMismatch
    from judgmentllm.native_selection import NativeExecutionScopeUnavailable

    if isinstance(error, OriginalLiveCredentialMismatch):
        return "validation", str(error)
    if isinstance(error, NativeExecutionScopeUnavailable):
        return "unsupported_capability", str(error)
    if (
        isinstance(error, LifecycleError)
        and error.category == "retry_account_unverified"
    ):
        return error.category, error.message

    from judgmentllm._bulk_dispatch import BulkTokenBoundError
    from judgmentllm.providers.anthropic import (
        AnthropicConfigurationError,
        AnthropicReadinessError,
    )
    from judgmentllm.providers.gemini import (
        GeminiConfigurationError,
        GeminiReadinessError,
    )
    from judgmentllm.providers.gemini_decisions import GeminiDecisionsConfigurationError
    from judgmentllm.providers.openai import (
        OpenAIConfigurationError,
        OpenAIReadinessError,
    )
    from judgmentllm.providers.typesafe_decisions import (
        TypeSafeConfigurationError,
        TypeSafeReadinessError,
    )
    from judgmentllm.providers.vertex import (
        VertexConfigurationError,
        VertexReadinessError,
    )
    from judgmentllm.vertex_config import VertexSetupError

    if isinstance(error, BulkTokenBoundError):
        return "validation", str(error)
    if isinstance(error, (GeminiCacheLifetime, GeminiCacheUnresolved)):
        return "execution", str(error)

    if isinstance(
        error,
        (
            OpenAIConfigurationError,
            TypeSafeConfigurationError,
            AnthropicConfigurationError,
            GeminiConfigurationError,
            GeminiDecisionsConfigurationError,
            VertexConfigurationError,
            VertexSetupError,
        ),
    ):
        return "unsupported_capability", str(error)

    if isinstance(
        error,
        (
            OpenAIReadinessError,
            TypeSafeReadinessError,
            AnthropicReadinessError,
            GeminiReadinessError,
            VertexReadinessError,
        ),
    ):
        return (
            "validation"
            if error.diagnostic_code in {"missing_credentials", "invalid_credentials"}
            else "unsupported_capability",
            str(error),
        )
    if isinstance(error, BaseExceptionGroup):
        group = cast(BaseExceptionGroup[BaseException], error)
        failures = tuple(_safe_provider_diagnostic(child) for child in group.exceptions)
        if (
            failures
            and failures[0] is not None
            and all(item == failures[0] for item in failures)
        ):
            return failures[0]
    return None


def _storage_failure(
    error: BaseException, store: Path | None
) -> StorageWriteError | None:
    if isinstance(error, StorageWriteError):
        return error
    if isinstance(error, LifecycleError):
        return error.storage_failure
    if isinstance(error, BaseExceptionGroup):
        group = cast(BaseExceptionGroup[BaseException], error)
        for child in group.exceptions:
            if failure := _storage_failure(child, store):
                return failure
        return None
    if store is not None and is_storage_full(error):
        return StorageWriteError("writing local run storage", store)
    return None


@contextmanager
def _errors(run_id: str | None = None, store: Path | None = None) -> Generator[None]:
    """Translate only safe categories; exception bodies never enter diagnostics."""
    try:
        yield
    except LifecycleError as error:
        raise LifecycleError(
            error.category,
            error.message,
            retryable=error.retryable,
            run_id=error.run_id or run_id,
            store=error.store or (str(store) if store else None),
            reason=error.reason,
            storage_failure=error.storage_failure,
        ) from None
    except AuthorityIdentityError as error:
        raise LifecycleError(
            "execution",
            storage_identity_message(error.reason),
            run_id=run_id,
            store=str(store) if store is not None else None,
            reason=error.reason,
        ) from None
    except Exception as error:
        if failure := _storage_failure(error, store):
            raise LifecycleError(
                "execution",
                str(failure),
                run_id=run_id,
                store=str(store) if store is not None else None,
                storage_failure=failure,
            ) from None
        category: ErrorCategory
        message: str
        readiness_failure = _safe_provider_diagnostic(error)
        if readiness_failure is not None:
            category, message = readiness_failure
        elif isinstance(error, NotFoundError):
            category, message = "not_found", "durable run or resource was not found"
        elif isinstance(error, OwnershipError):
            category, message = "execution", "run executor ownership is unavailable"
        elif isinstance(error, RetryAuthorizationError):
            category, message = (
                "validation",
                "retry selection, authorization, or submission budget is incompatible",
            )
        elif isinstance(error, PreparationIdentityUnavailable):
            category, message = (
                "unsupported_capability",
                "filesystem creation identity for grouped preparation proof is unavailable",
            )
        elif isinstance(error, RegistryScratchUnavailable):
            category, message = "validation", str(error)
        elif isinstance(error, OriginalLiveStoreIdentityUnavailable):
            category, message = "unsupported_capability", str(error)
        elif isinstance(error, OriginalLiveStorePathTooLong):
            category, message = "validation", str(error)
        elif isinstance(error, (AuthorityRuntimeError, AuthorityVolumeError)):
            category, message = "unsupported_capability", str(error)
        elif isinstance(error, AuthorityBackpressure):
            category, message = "execution", str(error)
        elif isinstance(error, AuthoredInputInvalid):
            category, message = "validation", str(error)
        elif isinstance(error, (IntegrityError, PersistenceError, sqlite3.Error)):
            category, message = (
                "execution",
                "durable run integrity or storage operation failed",
            )
        elif isinstance(error, (ProviderError, OSError, ExceptionGroup)):
            category, message = (
                "execution",
                "provider evidence or execution operation is unavailable",
            )
        elif isinstance(
            error,
            (PreparationError, ConfigurationError, PreflightError, ValueError),
        ):
            category, message = (
                "validation",
                "configuration, source, or recovery inputs are invalid or incompatible",
            )
        else:
            category, message = "internal", "lifecycle operation could not be completed"
        raise LifecycleError(
            category, message, run_id=run_id, store=str(store) if store else None
        ) from None


def _mock_adapter(
    provider: str,
    endpoint: str,
    store: Path,
    options: MockExecutionOptions | None,
    *,
    resume: bool,
) -> MockAdapter:
    # This exact dispatch is deliberate: unknown/real providers must never use
    # synthetic execution, regardless of supplied mock settings.
    if (provider, endpoint) != ("mock", "synthetic"):
        raise LifecycleError(
            "unsupported_capability",
            "this release executes only provider mock with endpoint synthetic",
        )
    configured = (
        MockExecutionOptions.model_validate(dict(options))
        if options is not None
        else MockExecutionOptions()
    )
    ledger = (configured.ledger_path or store / "mock-service.sqlite3").resolve()
    if resume and not ledger.is_file():
        raise LifecycleError(
            "execution", "original mock acceptance ledger is unavailable"
        )
    fixture = _MockFixture()
    if configured.fixture_path is not None:
        fixture = _MockFixture.model_validate(
            parse_json(configured.fixture_path.read_text(encoding="utf-8"))
        )
    adapter = MockAdapter(
        ledger,
        scenario=fixture.scenario,
        scenarios=fixture.scenarios,
        retrieval_available=configured.retrieval_available,
        reconciliation_available=configured.reconciliation_available,
    )
    return adapter


def _require_presentation(spec: RunSpecification) -> None:
    """Reject unavailable v2 mechanisms before creating a runtime store."""
    if (issue := bulk_execution_issue(spec)) is not None:
        raise LifecycleError("unsupported_capability", issue.message)
    if isinstance(spec, RunSpecV4):
        if (spec.provider, spec.endpoint) == GEMINI_DECISIONS_ROUTE:
            from judgmentllm.providers.gemini_decisions import decisions_context

            decisions_context(spec)
            return
        if (spec.provider, spec.endpoint) == TYPESAFE_ROUTE:
            from judgmentllm.providers.typesafe_decisions import decisions_context

            decisions_context(spec)
            return
        if (spec.provider, spec.endpoint) == ("openai", "decisions"):
            from judgmentllm.providers.openai_decisions import decisions_context

            decisions_context(spec)
            return
        if (spec.provider, spec.endpoint) != ("mock", "synthetic"):
            raise LifecycleError(
                "unsupported_capability",
                "production Decisions adapters are assigned to PRs C-E",
            )
        return
    if spec.provider == "gemini" and spec.execution.mode == "batch_native":
        from judgmentllm.gemini_batch_transport import require_gemini_batch

        require_gemini_batch(spec, ordinary=True)
        return
    if isinstance(spec, RunSpecV3) and spec.execution.mode == "batch_native":
        if spec.provider == "anthropic":
            from judgmentllm.anthropic_batch_transport import require_anthropic_batch

            require_anthropic_batch(spec)
            return
        if spec.provider == "openai":
            from judgmentllm.openai_batch_transport import require_openai_batch

            require_openai_batch(spec)
            return
    if isinstance(spec, RunSpecV3) and spec.provider in {
        "openai",
        "anthropic",
        "gemini",
        "vertex",
    }:
        _production_context(spec)
        return
    if isinstance(spec, RunSpecV3):
        raise LifecycleError(
            "unsupported_capability",
            "native-capable execution requires a private offline fixture adapter; real adapters remain unavailable",
        )
    if isinstance(spec, RunSpecV2):
        try:
            resolve_schema_selection(spec)
        except PreflightError as error:
            # Selection diagnostics contain only fixed configuration/capability text.
            raise LifecycleError("unsupported_capability", str(error)) from None


def _profile(
    spec: RunSpecification,
    capabilities: CapabilityProfile | None,
    *,
    allow_invalid: bool = False,
) -> CapabilityProfile | None:
    if spec.provider == "gemini" and spec.execution.mode == "batch_native":
        from judgmentllm.gemini_batch_transport import require_gemini_batch

        require_gemini_batch(spec, ordinary=True)
        if capabilities is not None:
            raise ValueError(
                "Gemini Batch preparation cannot acquire serving capabilities"
            )
        return None
    if isinstance(spec, RunSpecV4):
        if (spec.provider, spec.endpoint) == GEMINI_DECISIONS_ROUTE:
            from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter

            if not allow_invalid:
                _require_presentation(spec)
            return bulk_capabilities(
                spec,
                GeminiDecisionsAdapter.capabilities_for(
                    spec.provider, spec.endpoint, spec.model
                ),
            )
        if (spec.provider, spec.endpoint) == TYPESAFE_ROUTE:
            from judgmentllm.providers.typesafe_decisions import (
                TypeSafeDecisionsAdapter,
            )

            if not allow_invalid:
                _require_presentation(spec)
            return bulk_capabilities(
                spec,
                TypeSafeDecisionsAdapter.capabilities_for(
                    spec.provider, spec.endpoint, spec.model
                ),
            )
        _require_presentation(spec)
        if (spec.provider, spec.endpoint) == ("openai", "decisions"):
            from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter

            return bulk_capabilities(
                spec,
                OpenAIDecisionsAdapter.capabilities_for(
                    spec.provider, spec.endpoint, spec.model
                ),
            )
        from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

        return capabilities or bulk_capabilities(
            spec,
            MockDecisionsAdapter.capabilities_for(
                spec.provider, spec.endpoint, spec.model
            ),
        )
    profile = (
        CapabilityProfile.model_validate(dict(capabilities))
        if capabilities is not None
        else None
    )
    if (spec.provider, spec.endpoint) == ("mock", "synthetic"):
        profile = profile or bulk_capabilities(
            spec, MockAdapter.capabilities_for(spec.provider, spec.endpoint, spec.model)
        )
        if (
            isinstance(spec, RunSpecV2)
            and not validate_run(spec, capabilities=profile).valid
        ):
            return profile
        try:
            MockAdapter.validate_configuration(spec, capabilities=profile)
        except ProviderError:
            raise LifecycleError(
                "unsupported_capability", "synthetic provider settings are unsupported"
            ) from None
    if spec.provider == "vertex" and isinstance(spec, RunSpecV3):
        _production_context(spec)
        from judgmentllm.providers.vertex import (
            VertexAdapter,
            VertexConfigurationError,
        )

        profile = bulk_capabilities(
            spec,
            VertexAdapter.capabilities_for(
                spec.provider,
                spec.endpoint,
                spec.model,
                mechanism=spec.prompt.native_mechanism,
            ),
        )
        if allow_invalid and not validate_run(spec, capabilities=profile).valid:
            return profile
        try:
            VertexAdapter(
                spec.endpoint, spec.model, concurrency=spec.execution.concurrency
            ).validate(spec)
        except VertexConfigurationError as error:
            raise LifecycleError("unsupported_capability", str(error)) from None
    if spec.provider == "gemini" and isinstance(spec, RunSpecV3):
        _production_context(spec)
        from judgmentllm.providers.gemini import (
            GeminiAdapter,
            GeminiConfigurationError,
        )

        adapter = GeminiAdapter(
            spec.endpoint, spec.model, concurrency=spec.execution.concurrency
        )
        profile = adapter.capabilities(spec)
        if allow_invalid and not validate_run(spec, capabilities=profile).valid:
            return profile
        try:
            validate = (
                adapter.validate_new_run
                if spec.execution.original_only
                else adapter.validate
            )
            validate(spec)
        except GeminiConfigurationError as error:
            raise LifecycleError("unsupported_capability", str(error)) from None
    if spec.provider == "anthropic" and isinstance(spec, RunSpecV3):
        if spec.execution.mode == "batch_native":
            from judgmentllm.anthropic_batch_transport import (
                batch_capabilities,
                require_anthropic_batch,
                require_sdk,
            )

            require_anthropic_batch(spec)
            require_sdk()
            return batch_capabilities(spec)
        _production_context(spec)
        from judgmentllm.providers.anthropic import (
            AnthropicAdapter,
            AnthropicConfigurationError,
        )

        adapter = AnthropicAdapter(
            spec.endpoint, spec.model, concurrency=spec.execution.concurrency
        )
        profile = adapter.capabilities(spec)
        if allow_invalid and not validate_run(spec, capabilities=profile).valid:
            return profile
        try:
            validate = (
                adapter.validate_new_run
                if spec.execution.original_only
                else adapter.validate
            )
            validate(spec)
        except AnthropicConfigurationError as error:
            raise LifecycleError("unsupported_capability", str(error)) from None
    if spec.provider == "openai" and isinstance(spec, RunSpecV3):
        if spec.execution.mode == "batch_native":
            from judgmentllm.openai_batch_transport import batch_context
            from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

            adapter = OpenAIBatchAdapter(batch_context(spec))
            adapter.validate(spec)
            return adapter.capabilities(spec)
        _production_context(spec)
        from judgmentllm.providers.openai import OpenAIAdapter

        adapter = OpenAIAdapter(
            spec.endpoint, spec.model, concurrency=spec.execution.concurrency
        )
        profile = adapter.capabilities(spec)
        if allow_invalid and not validate_run(spec, capabilities=profile).valid:
            return profile
        from judgmentllm.providers.openai import OpenAIConfigurationError

        try:
            validate = (
                adapter.validate_new_run
                if spec.execution.original_only
                else adapter.validate
            )
            validate(spec)
        except OpenAIConfigurationError as error:
            raise LifecycleError("unsupported_capability", str(error)) from None
    return profile


def _gemini_validation_scratch(
    validation: ExitStack,
    configuration: RunSpecification | str | Path,
    spec: RunSpecV3,
) -> Path:
    """Select a writable qualified location for the disposable offline compiler."""
    candidates = [
        discover_store(None, spec).parent,
        spec.input.path.parent,
        Path.cwd(),
        Path.home(),
    ]
    if isinstance(configuration, (str, Path)):
        candidates.insert(0, Path(configuration).parent)
    try:
        candidates.insert(0, Path(tempfile.gettempdir()))
    except OSError:
        pass

    checked: set[Path] = set()
    for candidate in candidates:
        try:
            parent = candidate.resolve(strict=True)
            if parent in checked:
                continue
            checked.add(parent)
            qualify_volume(parent)
            temporary = validation.enter_context(
                tempfile.TemporaryDirectory(
                    prefix="judgmentllm-validation-", dir=parent
                )
            )
        except (AuthorityVolumeError, OSError, RuntimeError):
            continue
        return Path(temporary) / "store"

    raise AuthorityVolumeError(
        "Gemini Batch validation needs private writable scratch on a supported "
        "local filesystem. Run validation from a trusted local directory or set "
        "the system temporary directory to one on ext4 with barriers, APFS, or "
        "fixed NTFS as appropriate for your platform."
    )


def validate_inputs(
    spec_or_path: RunSpecification | str | Path,
    *,
    capabilities: CapabilityProfile | None = None,
    exhaustive_rendering: bool = False,
) -> InputValidationReport:
    """Validate all inputs offline; return at most 100 safe issues, with totals."""
    from judgmentllm.cache_advisory import cache_advisory_report
    from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
    from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS

    issues: tuple[ValidationIssue, ...] = ()
    try:
        with _errors():
            spec = _checked_spec(spec_or_path)
            if (issue := bulk_execution_issue(spec)) is not None:
                return InputValidationReport(
                    valid=False, issues=(issue,), total_issues=1
                )
            profile = _profile(spec, capabilities, allow_invalid=True)
            structural = validate_run(spec, capabilities=profile)
            issues = structural.issues
            if not structural.valid:
                return InputValidationReport(
                    valid=False,
                    issues=issues[:100],
                    total_issues=len(issues),
                    truncated=len(issues) > 100,
                )
            with ExitStack() as validation:
                managed_scope = None
                gemini_capacity = None
                if (
                    isinstance(spec, RunSpecV3)
                    and spec.provider == "gemini"
                    and spec.execution.mode == "batch_native"
                    and spec.prompt.structured_output == "native"
                    and (
                        spec.cache_policy_version == 3
                        or spec.model not in GEMINI_BATCH_NATIVE_MODELS
                        or spec.execution.batch_capacity is not None
                    )
                ):
                    # Run the configured compiler in disposable storage, without
                    # minting a seal in the user's actual run directory.
                    try:
                        root = _gemini_validation_scratch(
                            validation, spec_or_path, spec
                        )
                        ManagedCatalog(root).bootstrap()
                    except (AuthorityRuntimeError, AuthorityVolumeError) as error:
                        issues += (
                            ValidationIssue(
                                code="unsupported_capability",
                                field="storage",
                                message=str(error),
                                severity="error",
                            ),
                        )
                        return InputValidationReport(
                            valid=False,
                            issues=issues[:100],
                            total_issues=len(issues),
                            truncated=len(issues) > 100,
                        )
                    managed_scope = validation.enter_context(ExitStack())
                    gemini_capacity = GeminiBatchStudyCapacityV1(backend="developer")
                else:
                    temporary = validation.enter_context(
                        tempfile.TemporaryDirectory(prefix="judgmentllm-validation-")
                    )
                    root = Path(temporary).resolve() / "store"
                prepared = validation.enter_context(
                    prepare_run(
                        spec_or_path,
                        store=root,
                        run_id="validation",
                        capabilities=profile,
                        exhaustive_rendering=exhaustive_rendering,
                        transport_context=_offline_context(spec),
                        _batch_adapter=_offline_batch_adapter(spec),
                        _gemini_execution=gemini_capacity is not None,
                        _gemini_study_capacity=gemini_capacity,
                        _managed_scope=managed_scope,
                    )
                )
                sources = prepared.manifest.sources
                return InputValidationReport(
                    valid=True,
                    response_count=sum(
                        s.record_count for s in sources if s.role == "response"
                    ),
                    pair_count=sum(s.record_count for s in sources if s.role == "pair"),
                    source_count=len(sources),
                    issues=issues[:100],
                    total_issues=len(issues),
                    truncated=len(issues) > 100,
                    cache_advisory=cache_advisory_report(prepared),
                    decisions=DecisionsPreparationV1(
                        logical_tasks=prepared.manifest.logical_task_count,
                        physical_requests=prepared.manifest.initial_transport_count,
                        presentations=prepared.manifest.presentation_count,
                    )
                    if isinstance(prepared.manifest, ExecutableRunManifestV8)
                    else None,
                    output_selection=resolve_schema_selection(spec, profile)
                    if isinstance(spec, RunSpecV2)
                    else None,
                )
    except LifecycleError as error:
        if error.category not in {"validation", "unsupported_capability"}:
            raise
        issues += (
            ValidationIssue(
                code="unsupported_capability"
                if error.category == "unsupported_capability"
                else "invalid_inputs",
                field="input",
                message="source/configuration validation failed",
                severity="error",
            ),
        )
        return InputValidationReport(
            valid=False,
            issues=issues[:100],
            total_issues=len(issues),
            truncated=len(issues) > 100,
        )


def estimate_run(
    spec_or_path: RunSpecification | str | Path,
    *,
    capabilities: CapabilityProfile | None = None,
    include_preparation_binding: bool = False,
    store: str | Path | None = None,
) -> ExecutionPlan | DecisionsExecutionPlanV1:
    """Prepare once privately and derive exact counts without a task product."""
    from judgmentllm.cache_advisory import cache_advisory_report
    from judgmentllm.storage import estimate_manifest_storage

    with _errors():
        spec = _checked_spec(spec_or_path)
        if include_preparation_binding and (
            not isinstance(spec_or_path, (str, Path)) or not isinstance(spec, RunSpecV4)
        ):
            raise LifecycleError(
                "validation", "a preparation binding requires a RunSpec V4 file"
            )
        _require_presentation(spec)
        profile = _profile(spec, capabilities)
        with (
            tempfile.TemporaryDirectory(prefix="judgmentllm-plan-") as temporary,
            prepare_run(
                spec_or_path,
                store=Path(temporary) / "store",
                run_id="plan",
                capabilities=profile,
                transport_context=_offline_context(spec),
                _batch_adapter=_offline_batch_adapter(spec),
            ) as prepared,
        ):
            manifest = prepared.manifest
            binding = None
            if include_preparation_binding:
                configuration = next(
                    (s for s in manifest.sources if s.role == "configuration"), None
                )
                if (
                    not isinstance(manifest, ExecutableRunManifestV8)
                    or configuration is None
                ):
                    raise LifecycleError(
                        "validation", "a preparation binding requires a RunSpec V4 file"
                    )
                binding = DecisionsPreparationBindingV1(
                    provider=prepared.spec.provider,
                    endpoint=prepared.spec.endpoint,
                    config_sha256=configuration.raw_sha256,
                )
            responses = sum(
                s.record_count for s in manifest.sources if s.role == "response"
            )
            pairs = sum(s.record_count for s in manifest.sources if s.role == "pair")
            tasks = (
                responses * len(manifest.traits)
                if spec.task_kind == "rubric"
                else pairs
            )
            requests = (
                responses * len(manifest.trait_groups)
                if spec.task_kind == "rubric"
                else pairs
            )
            if isinstance(manifest, ExecutableRunManifestV8):
                tasks, requests = (
                    manifest.logical_task_count,
                    manifest.initial_transport_count,
                )
            elif isinstance(manifest, ExecutableRunManifestV15):
                requests = manifest.batch_member_count
            storage_estimate = estimate_manifest_storage(
                discover_store(store, spec),
                manifest,
                requests=requests,
                tasks=tasks,
                before_preparation=True,
            )
            if isinstance(manifest, ExecutableRunManifestV8):
                if isinstance(manifest, ExecutableRunManifestV11):
                    from judgmentllm.decisions.transport import DecisionsCommitmentV4
                    from judgmentllm.persistence.transport_receipts import (
                        iter_transport_commitments,
                    )

                    return GeminiDecisionsExecutionPlanV3(
                        storage_estimate=storage_estimate,
                        preparation_binding=binding,
                        task_kind=manifest.task_kind,
                        response_count=responses,
                        pair_count=pairs,
                        source_count=len(manifest.sources),
                        logical_tasks=manifest.logical_task_count,
                        requests=manifest.initial_transport_count,
                        presentations=manifest.presentation_count,
                        limits=manifest.limits,
                        max_serialized_body_bytes=max(
                            (
                                receipt.payload_byte_length
                                for receipt in iter_transport_commitments(
                                    prepared.store
                                )
                                if isinstance(receipt, DecisionsCommitmentV4)
                            ),
                            default=0,
                        ),
                    )
                if isinstance(manifest, ExecutableRunManifestV10):
                    return TypeSafeDecisionsExecutionPlanV2(
                        storage_estimate=storage_estimate,
                        preparation_binding=binding,
                        task_kind=manifest.task_kind,
                        response_count=responses,
                        pair_count=pairs,
                        source_count=len(manifest.sources),
                        logical_tasks=manifest.logical_task_count,
                        requests=manifest.initial_transport_count,
                        presentations=manifest.presentation_count,
                        limits=manifest.limits,
                    )
                return DecisionsExecutionPlanV1(
                    storage_estimate=storage_estimate,
                    preparation_binding=binding,
                    task_kind=manifest.task_kind,
                    response_count=responses,
                    pair_count=pairs,
                    source_count=len(manifest.sources),
                    logical_tasks=manifest.logical_task_count,
                    requests=manifest.initial_transport_count,
                    presentations=manifest.presentation_count,
                )
            mock = (spec.provider, spec.endpoint) == ("mock", "synthetic")
            selected: (
                dict[
                    Literal[
                        "text",
                        "openai.responses.text.format",
                        "openai.chat.response_format",
                        "anthropic.messages.output_config.format",
                        "vertex.generate_content.response_schema",
                        "vertex.generate_content.response_json_schema",
                        "gemini.generate_content.response_schema",
                        "gemini.generate_content.response_json_schema",
                    ],
                    int,
                ]
                | None
            ) = None
            if manifest.schema_version in (4, 5, 6, 7):
                from judgmentllm.anthropic_transport import TransportCommitmentV3
                from judgmentllm.persistence.transport_receipts import (
                    iter_transport_commitments,
                )
                from judgmentllm.production_transport import TransportCommitmentV2

                selected = {}
                for receipt in iter_transport_commitments(prepared.store):
                    if not isinstance(
                        receipt,
                        (
                            TransportCommitmentV2,
                            TransportCommitmentV3,
                            vertex_types.TransportCommitmentV5,
                            gemini_types.TransportCommitmentV4,
                        ),
                    ):
                        raise ValueError("production plan contains a synthetic receipt")
                    selected[receipt.mechanism] = selected.get(receipt.mechanism, 0) + 1
            return ExecutionPlan(
                storage_estimate=storage_estimate,
                task_kind=spec.task_kind,
                response_count=responses,
                pair_count=pairs,
                source_count=len(manifest.sources),
                logical_tasks=responses * len(manifest.traits)
                if spec.task_kind == "rubric"
                else pairs,
                requests=manifest.batch_member_count
                if isinstance(manifest, ExecutableRunManifestV15)
                else responses * len(manifest.trait_groups)
                if spec.task_kind == "rubric"
                else pairs,
                trait_groups=manifest.trait_groups,
                capabilities=profile,
                cache_policy=spec.execution.cache_policy or "off",
                cache_report="uncached" if mock else "unknown",
                cache_advisory=cache_advisory_report(prepared),
                pricing="not_applicable" if mock else "unknown",
                transport_protocol="vertex-production-v1"
                if manifest.schema_version == 7
                else "gemini-production-v1"
                if manifest.schema_version == 6
                else "anthropic-production-v1"
                if manifest.schema_version == 5
                else "openai-production-v1"
                if manifest.schema_version == 4
                else None,
                selected_transports=selected,
                output_selection=resolve_schema_selection(spec, profile)
                if isinstance(spec, RunSpecV2)
                else None,
            )


def _progress(
    callback: Progress | None,
    stage: Literal["started", "prepared", "finished"],
    run_id: str,
    store: Path,
) -> None:
    if callback is not None:
        callback(ProgressEvent(stage=stage, run_id=run_id, store=str(store)))


def _summary(
    run_id: str,
    store: Path,
    *,
    retry_operation_id: str | None = None,
    peak_physical_concurrency: int | None = None,
) -> RunSummary:
    status = get_run(run_id, store=store)
    outcome: Literal["ok", "partial", "error"] = (
        "ok"
        if status.run_status == "completed" and not status.unresolved_submissions
        else "partial"
        if status.results or status.run_status in {"partial", "cancelled"}
        else "error"
    )
    usage = _generative_usage_summary(run_id, store, status)
    return RunSummary(
        **status.model_dump(exclude={"usage"}),
        usage=usage,
        outcome=outcome,
        retry_operation_id=retry_operation_id,
        peak_physical_concurrency=peak_physical_concurrency,
    )


def _generative_usage_summary(
    run_id: str, store: Path, status: RunStatus
) -> UsageSummary:
    from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]

    if (status.provider, status.endpoint) not in (
        ("openai", "responses"),
        ("openai", "chat.completions"),
        ("anthropic", "messages"),
        ("gemini", "models.generate_content"),
    ):
        return status.usage
    with status_repository(store) as repository:
        if repository.get_run(run_id).manifest_sha256 is None:
            return status.usage
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if manifest.execution.mode not in ("live", "bulk_live"):
            return status.usage
        connection = repository.connection
        own_snapshot = not connection.in_transaction
        if own_snapshot:
            connection.execute("BEGIN")
        try:
            high = repository.usage_high_water_mark(run_id)
            physical = input_reported = output_reported = input_tokens = (
                output_tokens
            ) = 0
            for (submission,) in connection.execute(
                "SELECT submission_id FROM submissions AS submission WHERE run_id=? "
                "AND (certainty IN ('accepted','unknown') OR (? AND EXISTS "
                "(SELECT 1 FROM submission_failures AS failure "
                "WHERE failure.run_id=submission.run_id AND failure.submission_id=submission.submission_id)))",
                (run_id, manifest.managed_live_retry is not None),
            ):
                physical += 1
                usage = repository.authoritative_usage(
                    run_id, submission, high_water_mark=high
                )
                if usage is None:
                    continue
                if usage.input_tokens is not None:
                    input_reported += 1
                    input_tokens += usage.input_tokens
                if usage.output_tokens is not None:
                    output_reported += 1
                    output_tokens += usage.output_tokens
        finally:
            if own_snapshot:
                connection.execute("ROLLBACK")
    return UsageSummary(
        physical_submissions=physical,
        input_tokens_reported=input_reported,
        output_tokens_reported=output_reported,
        input_tokens=input_tokens if physical and input_reported == physical else None,
        output_tokens=output_tokens
        if physical and output_reported == physical
        else None,
    )


async def _arun(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    mode: Literal["live", "bulk_live"] | None,
    on_mode: Callable[[Literal["live", "bulk_live"]], None] | None = None,
    live_progress: LiveProgressReporter | None = None,
    grouped_progress_only: bool = False,
    run_id: str | None = None,
    decisions_reporter: DecisionsProgressReporter | None = None,
) -> RunSummary:
    """Execute in this process until drained; cancellation preserves durable work."""
    with _errors():
        spec = _checked_spec(spec_or_path)
        if isinstance(spec, RunSpecV3) and spec.execution.original_only:
            raise LifecycleError(
                "validation",
                "Prepare original-only live execution and start with its saved seal.",
            )
        if run_id is not None:
            if not isinstance(spec, RunSpecV4):
                raise LifecycleError(
                    "validation", "a caller-selected run ID requires Decisions V4"
                )
            run_id = TypeAdapter(ID).validate_python(run_id)
        selected_mode = spec.execution.mode
        if selected_mode == "batch_native" or (
            mode is not None and selected_mode != mode
        ):
            raise LifecycleError(
                "unsupported_capability",
                "execution.mode is unsupported by this entry point",
            )
        if on_mode is not None:
            on_mode(selected_mode)
        if not (
            isinstance(spec, RunSpecV4)
            and (spec.provider, spec.endpoint, spec.task_kind)
            == ("openai", "decisions", "rubric")
            and (
                spec.execution.request_grouping.mode == "auto"
                or (selected_mode == "live" and not grouped_progress_only)
            )
        ):
            live_progress = None
        bulk = selected_mode == "bulk_live"
        if spec.provider in {"openai", "anthropic", "gemini", "vertex"}:
            _production_context(spec)
        _require_presentation(spec)
        root = discover_store(store, spec)
        managed = directory_uses_authority(root)
        if managed and not (
            isinstance(spec, RunSpecV4)
            and (spec.provider, spec.endpoint)
            in {("openai", "decisions"), TYPESAFE_ROUTE, GEMINI_DECISIONS_ROUTE}
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Use the managed controls for this execution route",
            )
        adapter = _execution_adapter(
            spec.provider,
            spec.endpoint,
            spec.model,
            root,
            mock,
            resume=False,
            concurrency=spec.execution.concurrency,
            decisions=isinstance(spec, RunSpecV4),
        )
        try:
            if isinstance(spec, RunSpecV4) and spec.provider == "openai":
                from judgmentllm.providers.openai_decisions import (
                    OpenAIDecisionsAdapter,
                    decisions_context,
                )

                assert isinstance(adapter, OpenAIDecisionsAdapter)
                adapter.transport_context = decisions_context(spec)
            elif (
                isinstance(spec, RunSpecV4)
                and (spec.provider, spec.endpoint) == TYPESAFE_ROUTE
            ):
                from judgmentllm.providers.typesafe_decisions import (
                    TypeSafeDecisionsAdapter,
                )
                from judgmentllm.providers.typesafe_decisions import (
                    decisions_context as typesafe_context,
                )

                assert isinstance(adapter, TypeSafeDecisionsAdapter)
                adapter.transport_context = typesafe_context(spec)
            elif (
                isinstance(spec, RunSpecV4)
                and (spec.provider, spec.endpoint) == GEMINI_DECISIONS_ROUTE
            ):
                from judgmentllm.providers.gemini_decisions import (
                    GeminiDecisionsAdapter,
                )
                from judgmentllm.providers.gemini_decisions import (
                    decisions_context as gemini_context,
                )

                assert isinstance(adapter, GeminiDecisionsAdapter)
                adapter.transport_context = gemini_context(spec)
            getattr(adapter, "validate_new_run", adapter.validate)(spec)
            readiness = getattr(adapter, "validate_credentials", None)
            if (
                not bulk
                and readiness is not None
                and (spec.provider, spec.endpoint)
                not in {
                    TYPESAFE_ROUTE,
                    GEMINI_DECISIONS_ROUTE,
                }
            ):
                readiness()
        except ProviderError as error:
            safe = _safe_provider_diagnostic(error)
            if safe is not None:
                raise LifecycleError(safe[0], safe[1]) from None
            raise LifecycleError(
                "unsupported_capability", "provider settings are unsupported"
            ) from None
    run_id = run_id if run_id is not None else uuid.uuid4().hex
    executor_closes = False
    try:
        with _errors(run_id, root):
            if decisions_reporter is not None and isinstance(spec, RunSpecV4):
                decisions_reporter.begin(
                    selected_mode,
                    lambda: get_run(run_id, store=root).decisions_progress,
                )
            _progress(progress, "started", run_id, root)
            if live_progress is not None:
                live_progress.emit("preparing")
            # Source preparation stays on its own thread. Shield cancellation until
            # its durable writes and ownership release finish; never orphan a writer.
            preparation = asyncio.create_task(
                asyncio.to_thread(
                    _prepare,
                    spec_or_path,
                    root,
                    run_id,
                    adapter.capabilities(spec),
                    _production_context(spec),
                    getattr(adapter, "transport_context", None)
                    if isinstance(spec, RunSpecV4)
                    else None,
                )
            )
            try:
                manifest_sha256 = await asyncio.shield(preparation)
            except asyncio.CancelledError:
                while not preparation.done():
                    try:
                        await asyncio.shield(preparation)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not preparation.cancelled():
                    preparation.exception()
                raise
            _progress(progress, "prepared", run_id, root)
            if decisions_reporter is not None:
                decisions_reporter.emit("prepared", await decisions_reporter.read())
                decisions_reporter.emit("executing")
            if live_progress is not None and (managed or not bulk):
                live_progress.emit("executing")
            if managed:
                from judgmentllm.execution.managed_decisions import (
                    execute_managed_decisions,
                )

                assert manifest_sha256 is not None
                await execute_managed_decisions(
                    root, run_id, adapter, expected_seal=manifest_sha256, spec=spec
                )
            else:
                executor_closes = bulk
                await execute_run(
                    run_id,
                    store=root,
                    adapter=adapter,
                    spec=spec,
                    bulk_progress=live_progress if bulk else None,
                    expected_manifest_sha256=manifest_sha256,
                    resumable_interrupt=isinstance(spec, RunSpecV4),
                )
            result = _summary(run_id, root)
            _progress(progress, "finished", run_id, root)
            return result
    finally:
        if not executor_closes:
            await _close_adapter(adapter)


def _prepare(
    spec_or_path: RunSpecification | str | Path,
    root: Path,
    run_id: str,
    profile: CapabilityProfile,
    context: ProductionContext
    | AnthropicProductionContext
    | vertex_types.VertexProductionContext
    | gemini_types.GeminiProductionContext
    | None = None,
    decisions_context: object = None,
) -> str | None:
    if decisions_context is not None:
        from judgmentllm.decisions.records import OpenAIDecisionsContextV1
        from judgmentllm.decisions.transport import DecisionsContextV1
        from judgmentllm.preparation.decisions import (
            prepare_decisions_run,
            prepare_managed_decisions_run,
        )

        assert isinstance(
            decisions_context,
            (
                DecisionsContextV1,
                OpenAIDecisionsContextV1,
                TypeSafeDecisionsContextV1,
                GeminiDecisionsContextV1,
            ),
        )
        if directory_uses_authority(root):
            with prepare_managed_decisions_run(
                cast(RunSpecV4 | str | Path, spec_or_path),
                store=root,
                run_id=run_id,
                context=decisions_context,
            ) as prepared:
                return prepared.manifest_sha256
        with prepare_decisions_run(
            cast(RunSpecV4 | str | Path, spec_or_path),
            store=root,
            run_id=run_id,
            capabilities=profile,
            context=decisions_context,
        ) as prepared:
            return prepared.manifest_sha256
    with prepare_run(
        spec_or_path,
        store=root,
        run_id=run_id,
        capabilities=profile,
        transport_context=context,
    ):
        pass
    return None


def _no_event_loop(operation: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise LifecycleError(
        "usage",
        f"{operation} cannot run inside an active event loop; use a{operation} instead",
    )


async def arun_live(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    run_id: str | None = None,
) -> RunSummary:
    """Execute a live run until drained."""
    return await _arun(
        spec_or_path,
        store=store,
        progress=progress,
        mock=mock,
        mode="live",
        run_id=run_id,
    )


async def arun_bulk_live(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    run_id: str | None = None,
) -> RunSummary:
    """Execute a managed bulk-live run with durable per-send reservations."""
    return await _arun(
        spec_or_path,
        store=store,
        progress=progress,
        mock=mock,
        mode="bulk_live",
        run_id=run_id,
    )


def run_live(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    run_id: str | None = None,
) -> RunSummary:
    """Synchronous counterpart; use arun_live from an active event loop."""
    _no_event_loop("run_live")
    return asyncio.run(
        arun_live(
            spec_or_path, store=store, progress=progress, mock=mock, run_id=run_id
        )
    )


def run_bulk_live(
    spec_or_path: RunSpecification | str | Path,
    *,
    store: str | Path | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    run_id: str | None = None,
) -> RunSummary:
    """Synchronous counterpart to arun_bulk_live."""
    _no_event_loop("run_bulk_live")
    return asyncio.run(
        arun_bulk_live(
            spec_or_path, store=store, progress=progress, mock=mock, run_id=run_id
        )
    )


def _run_config(  # pyright: ignore[reportUnusedFunction]
    config: Path,
    *,
    store: str | Path | None,
    progress: Progress,
    mock: MockExecutionOptions | None,
    on_mode: Callable[[Literal["live", "bulk_live"]], None] | None = None,
    progress_jsonl: LiveProgress | None = None,
    grouped_progress_only: bool = False,
    run_id: str | None = None,
    decisions_progress: DecisionsProgress | None = None,
) -> RunSummary:
    return _run_with_live_progress(
        lambda reporter, decisions_reporter: _arun(
            config,
            store=store,
            progress=progress,
            mock=mock,
            mode=None,
            on_mode=on_mode,
            live_progress=reporter,
            grouped_progress_only=grouped_progress_only,
            run_id=run_id,
            decisions_reporter=decisions_reporter,
        ),
        progress_jsonl,
        decisions_progress,
    )


def _run_with_live_progress(
    operation: Callable[
        [LiveProgressReporter | None, DecisionsProgressReporter | None],
        Coroutine[None, None, RunSummary],
    ],
    progress_jsonl: LiveProgress | None,
    decisions_progress: DecisionsProgress | None = None,
) -> RunSummary:
    reporter = LiveProgressReporter(progress_jsonl) if progress_jsonl else None
    common = (
        DecisionsProgressReporter(decisions_progress) if decisions_progress else None
    )

    async def execute() -> RunSummary:
        heartbeats = [
            asyncio.create_task(active.heartbeat())
            for active in (reporter, common)
            if active is not None
        ]
        try:
            result = await operation(reporter, common)
        except asyncio.CancelledError:
            if common is not None:
                common.emit("interrupted")
            raise
        except Exception:
            if common is not None:
                common.emit("failed")
            raise
        else:
            if common is not None:
                match result.outcome:
                    case "ok":
                        common.emit("settled", result.decisions_progress)
                    case "partial":
                        common.emit("partial", result.decisions_progress)
                    case "error":
                        common.emit("failed", result.decisions_progress)
            return result
        finally:
            for heartbeat in heartbeats:
                heartbeat.cancel()
            await asyncio.gather(*heartbeats, return_exceptions=True)

    try:
        result = asyncio.run(execute())
    except KeyboardInterrupt:
        if reporter is not None:
            reporter.emit("interrupted")
        raise
    except Exception:
        if reporter is not None:
            reporter.emit("failed")
        raise
    if reporter is not None:
        reporter.complete(result)
    return result


def grouped_decisions_preparation_identity(
    run_id: str, *, store: str | Path
) -> DecisionsPreparationIdentityV1:
    """Issue a public identity before one prepare call, initializing the store if needed."""
    from judgmentllm.preparation import _preflight_prepare_destination  # pyright: ignore[reportPrivateUsage]

    root = Path(store).resolve()
    with _errors(run_id, root):
        TypeAdapter(ID).validate_python(run_id)
        managed = directory_uses_authority(root)
        if not managed:
            if (root / "registry.sqlite3").is_symlink():
                raise LifecycleError(
                    "validation", "preparation requires a local registry"
                )
            _preflight_prepare_destination(root, run_id, only_gemini_batch=False)
        with status_repository(root) if managed else Repository(root) as repository:
            repository.require_decisions_storage()
            try:
                repository.get_run(run_id)
            except NotFoundError:
                identity = new_preparation_identity(root, run_id)
            else:
                raise LifecycleError(
                    "validation", "preparation requires an unused run ID"
                )
        return DecisionsPreparationIdentityV1(
            run_id=run_id,
            preparation_identity=identity,
            artifacts=ArtifactPaths(store=str(root)),
        )


class PreparationProjectionV1(VersionedModel):
    preparation_projection_version: Literal[1] = 1
    run_id: str
    source_manifest_sha256: SHA256
    artifacts: dict[Literal["manifest"], str]


def prepare_original_live(
    config: str | Path, *, run_id: str, store: str | Path
) -> RunStatus:
    """Seal an original-only V3 live run without touching provider credentials."""
    from judgmentllm.project_runs import reject_other_preparation_for_batch

    root = Path(store).resolve()
    with _errors(run_id, root):
        reject_other_preparation_for_batch(root)
        identifier = TypeAdapter(ID).validate_python(run_id)
        spec = _checked_spec(config)
        if (
            not isinstance(spec, RunSpecV3)
            or not spec.execution.original_only
            or directory_uses_authority(root)
        ):
            raise LifecycleError(
                "validation",
                "Original-only live preparation requires an explicit V3 store and run specification.",
            )
        _require_presentation(spec)
        require_original_live_store_path(root, identifier)
        with prepare_run(
            config,
            store=root,
            run_id=identifier,
            capabilities=_profile(spec, None),
            transport_context=_production_context(spec),
        ) as prepared:
            seal = prepared.manifest_sha256
        status = get_run(identifier, store=root)
        if (
            status.generative_run is None
            or status.generative_run.source_manifest_sha256 != seal
        ):
            raise IntegrityError(
                "prepared original live run differs from its committed seal"
            )
        return status


def prepare_managed_generative_live(
    config: Path, *, run_id: str, store: Path, automatic_retry: bool = False
) -> RunStatus:
    """Seal ordinary generative inputs in the existing managed catalog."""
    from judgmentllm.project_runs import reject_other_preparation_for_batch

    root = store.resolve()
    with _errors(run_id, root):
        reject_other_preparation_for_batch(root)
        spec = _checked_spec(config)
        if (
            not isinstance(spec, RunSpecV3)
            or (spec.provider, spec.endpoint) not in ORIGINAL_LIVE_ROUTES
            or spec.execution.mode == "batch_native"
            or spec.execution.original_only
        ):
            raise LifecycleError(
                "validation",
                "Choose a supported managed generative live configuration.",
            )
        _require_presentation(spec)
        adapter = _managed_live_adapter(spec, automatic_retry=automatic_retry)
        if not directory_uses_authority(root):
            root.parent.mkdir(parents=True, exist_ok=True)
            ManagedCatalog(root).bootstrap()
        with (
            ExitStack() as scope,
            prepare_run(
                config,
                store=root,
                run_id=run_id,
                capabilities=adapter.capabilities(spec),
                transport_context=adapter.transport_context,
                _managed_scope=scope,
                _managed_live_auto=automatic_retry,
            ) as prepared,
        ):
            seal = prepared.manifest_sha256
        status = get_run(run_id, store=root)
        if (
            status.generative_run is None
            or status.generative_run.source_manifest_sha256 != seal
        ):
            raise IntegrityError("Managed live preparation could not be reopened.")
        return status


def _managed_live_adapter(
    spec: RunSpecV3,
    *,
    automatic_retry: bool = False,
    original_context_sha256: str | None = None,
):
    from judgmentllm.execution.managed_live import LiveAdapter
    from judgmentllm.providers.anthropic import AnthropicAdapter
    from judgmentllm.providers.gemini import GeminiAdapter
    from judgmentllm.providers.openai import OpenAIAdapter

    kind = {
        ("openai", "responses"): OpenAIAdapter,
        ("anthropic", "messages"): AnthropicAdapter,
        ("gemini", "models.generate_content"): GeminiAdapter,
    }.get((spec.provider, spec.endpoint))
    if kind is None:
        raise LifecycleError(
            "unsupported_capability", "Managed live retry is unavailable on this route."
        )
    if kind is OpenAIAdapter:
        from judgmentllm.production_transport import production_context_for_identity

        adapter = OpenAIAdapter(
            spec.endpoint,
            spec.model,
            concurrency=spec.execution.concurrency,
            context=production_context_for_identity(
                spec.provider,
                spec.endpoint,
                spec.model,
                managed_live_automatic_retry=automatic_retry,
            ),
        )
        adapter.validate_new_run(spec, original_context_sha256=original_context_sha256)
        return adapter
    other: LiveAdapter = kind(
        spec.endpoint, spec.model, concurrency=spec.execution.concurrency
    )
    other.validate_new_run(spec)
    return other


def _managed_live_spec(
    root: Path, run_id: str
) -> tuple[RunSpecV3, str, bool, str | None]:
    from judgmentllm.preparation import _load_manifest, _restore_context  # pyright: ignore[reportPrivateUsage]

    with status_repository(root) as repository:
        manifest = _load_manifest(repository, run_id, unsealed=False)
        policy = manifest.managed_live_retry
        if policy is None:
            raise LifecycleError(
                "unsupported_capability",
                "This saved run supports original continuation only.",
            )
        spec, _ = _restore_context(repository, manifest, None, read_only=True)
        if not isinstance(spec, RunSpecV3):
            raise IntegrityError(
                "Managed generative live lacks its original specification."
            )
        return (
            spec,
            repository.get_manifest(run_id).artifact.sha256,
            policy.automatic_retry,
            manifest.transport_context_sha256
            if isinstance(manifest, ExecutableRunManifestV4)
            else None,
        )


def export_managed_preparation(run_id: str, *, store: Path) -> PreparationProjectionV1:
    """Emit the original sealed executable manifest as a read-only evidence projection."""
    root = discover_store(store)
    from judgmentllm.persistence.native_batch import BATCH_METADATA_MAX_BYTES

    with _errors(run_id, root), status_repository(root) as repository:
        if not repository.managed_authority:
            raise LifecycleError(
                "validation", "Manifest projection requires managed storage"
            )
        identity = repository.get_manifest(run_id).artifact
        directory = repository.run_directory(run_id)
        raw = repository.receipt_store(run_id).read(
            identity, max_bytes=BATCH_METADATA_MAX_BYTES
        )
    with (
        _errors(run_id, root),
        storage_write("publishing the preparation manifest", directory),
    ):
        output = ArtifactStore(directory, bounded_reads=True)
        projected = output.put_expected_stream(
            (raw,), identity, phase="publishing the preparation manifest"
        )
        path = output.publish_manifest(projected)
    return PreparationProjectionV1(
        run_id=run_id,
        source_manifest_sha256=identity.sha256,
        artifacts={"manifest": str(path)},
    )


def prepare_grouped_decisions(
    config: str | Path,
    *,
    run_id: str,
    store: str | Path,
    preparation_identity: str | None = None,
    expected_binding: DecisionsPreparationBindingV1 | None = None,
) -> RunStatus:
    """Seal an eligible V4 Decisions rubric or comparative run locally."""
    from judgmentllm.preparation.decisions import (
        PreparationBindingMismatch,
        prepare_decisions_run,
        prepare_managed_decisions_run,
    )
    from judgmentllm.project_runs import reject_other_preparation_for_batch

    root = Path(store).resolve()
    with _errors(run_id, root):
        reject_other_preparation_for_batch(root)
        try:
            prepare = (
                prepare_managed_decisions_run
                if directory_uses_authority(root)
                else prepare_decisions_run
            )
            prepared = prepare(
                config,
                store=root,
                run_id=run_id,
                bound_start=True,
                preparation_identity=preparation_identity,
                expected_binding=expected_binding,
            )
        except PreparationBindingMismatch as error:
            raise LifecycleError(
                "validation", f"{error} from the expected preparation binding"
            ) from None
        with prepared as result:
            seal = result.manifest_sha256
        if directory_uses_authority(root):
            export_managed_preparation(run_id, store=root)
        status = get_run(run_id, store=root)
        if (
            status.preparation is None
            or status.preparation.source_manifest_sha256 != seal
        ):
            raise LifecycleError(
                "execution", "prepared run changed before reporting its seal"
            )
        return status


def prove_grouped_decisions_preparation(
    run_id: str, *, store: str | Path, preparation_identity: str
) -> DecisionsPreparationProofV1:
    """Verify the saved identity against the exact committed local seal."""
    from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]

    root = Path(store).resolve()

    def verify_registry(opened: os.stat_result) -> None:
        require_preparation_identity(
            root, run_id, preparation_identity, opened_registry=opened
        )

    with _errors(run_id, root):
        managed = directory_uses_authority(root)
        if not managed:
            require_store(root)
        require_preparation_identity(root, run_id, preparation_identity)
        with (
            status_repository(root)
            if managed
            else ReadOnlyRepository(
                root, preserve_files=True, verify_registry=verify_registry
            )
        ) as repository:
            run = repository.get_run(run_id)
            if run.manifest_sha256 is None:
                raise LifecycleError("validation", "preparation has no committed seal")
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if (
                not isinstance(manifest, ExecutableRunManifestV8)
                or manifest.preparation_identity != preparation_identity
            ):
                raise LifecycleError(
                    "validation", "seal does not commit the saved preparation identity"
                )
            path = str(repository.run_directory(run_id) / "manifest.json")
        require_preparation_identity(root, run_id, preparation_identity)
        return DecisionsPreparationProofV1(
            run_id=run_id,
            preparation_identity=preparation_identity,
            source_manifest_sha256=run.manifest_sha256,
            artifacts=ArtifactPaths(store=str(root), manifest=path),
        )


def start_grouped_decisions(
    run_id: str,
    *,
    store: str | Path,
    preparation_seal: str | None = None,
    progress: Progress | None = None,
    progress_jsonl: LiveProgress | None = None,
    decisions_progress: DecisionsProgress | None = None,
) -> RunSummary:
    """Start or recover with the original seal. OpenAI rubric can use the registry seal."""
    _no_event_loop("start_grouped_decisions")
    return _run_with_live_progress(
        lambda reporter, decisions_reporter: aresume_run(
            run_id,
            store=store,
            progress=progress,
            _preparation_seal=preparation_seal,
            _start_prepared=True,
            _bound_progress=reporter,
            _decisions_reporter=decisions_reporter,
        ),
        progress_jsonl,
        decisions_progress,
    )


async def aresume_run(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    spec: RunSpecification | None = None,
    use_frozen_snapshot: bool = False,
    retry: RetrySelection | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    expected_manifest_sha256: str | None = None,
    max_new_requests: int | None = None,
    _preparation_seal: str | None = None,
    _start_prepared: bool = False,
    _bound_progress: LiveProgressReporter | None = None,
    _decisions_reporter: DecisionsProgressReporter | None = None,
) -> RunSummary:
    """Recover original work and optionally authorize one exact retry subset."""
    start_prepared = _start_prepared or _preparation_seal is not None
    managed_root = discover_store(store, spec)
    if not (start_prepared and store is None) and directory_uses_authority(
        managed_root
    ):
        from judgmentllm.execution.managed_decisions import (
            execute_managed_decisions,
            settle_managed_decisions,
        )

        identifier = str(run_id)
        with _errors(identifier, managed_root):
            reference = get_run(identifier, store=managed_root).generative_run
            if reference is not None and reference.managed_live_retry:
                from judgmentllm.execution.live_retry_selection import (
                    latest_live_operation,
                    live_operation_open,
                )
                from judgmentllm.execution.managed_live import (
                    advance_managed_live_originals,
                    advance_managed_live_retry,
                )
                from judgmentllm.persistence.authority_repository import (
                    AuthorityRepository,
                )

                if (
                    retry is not None
                    or use_frozen_snapshot
                    or spec is not None
                    or mock is not None
                ):
                    raise LifecycleError(
                        "validation",
                        "Managed generative advance uses its exact saved preparation.",
                    )
                saved, seal, automatic, original_context_sha256 = _managed_live_spec(
                    managed_root, identifier
                )
                if any(
                    expected is not None and expected != seal
                    for expected in (expected_manifest_sha256, _preparation_seal)
                ):
                    raise LifecycleError(
                        "validation", "Saved managed live seal differs."
                    )
                adapter = _managed_live_adapter(
                    saved,
                    automatic_retry=automatic,
                    original_context_sha256=original_context_sha256,
                )
                try:
                    if _bound_progress is not None:
                        _bound_progress.mode = reference.mode
                        _bound_progress.emit("executing")
                    active_pending = False
                    if max_new_requests is None:
                        with status_repository(managed_root) as repository:
                            if not isinstance(repository, AuthorityRepository):
                                raise IntegrityError("The managed live store changed.")
                            active = latest_live_operation(repository, identifier)
                            active_pending = active is not None and live_operation_open(
                                repository, identifier, active
                            )
                        if active_pending:
                            await advance_managed_live_retry(
                                managed_root,
                                identifier,
                                adapter,
                                seal=seal,
                                action="resume",
                            )
                    try:
                        await advance_managed_live_originals(
                            managed_root,
                            identifier,
                            adapter,
                            seal=seal,
                            max_new_requests=max_new_requests,
                            progress=_bound_progress,
                        )
                    except LifecycleError as error:
                        if (
                            not active_pending
                            or error.reason != "saved_request_reconstruction_failed"
                        ):
                            raise
                        # A separately authorized operation may already have
                        # advanced in this same command.
                        raise LifecycleError(
                            "execution",
                            "The saved requests could not be reconstructed. Check the saved submission status.",
                            run_id=identifier,
                            store=str(managed_root),
                        ) from None
                    if automatic and max_new_requests is None:
                        await advance_managed_live_retry(
                            managed_root,
                            identifier,
                            adapter,
                            seal=seal,
                            automatic=True,
                        )
                finally:
                    await _close_adapter(adapter)
                return _summary(identifier, managed_root)
            if max_new_requests is not None:
                raise LifecycleError(
                    "validation",
                    "The new-request limit requires original-only generative live execution.",
                )
            if retry is not None or mock is not None or use_frozen_snapshot:
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed local recovery uses the original store and saved evidence.",
                )
            if _decisions_reporter is not None:
                status = get_run(identifier, store=managed_root)
                if status.saved_run is not None:
                    _decisions_reporter.begin(
                        status.saved_run.mode,
                        lambda: (
                            get_run(identifier, store=managed_root).decisions_progress
                        ),
                        stage="recovering",
                        local=status.decisions_progress,
                    )
            _progress(progress, "started", identifier, managed_root)
            pending = await asyncio.to_thread(
                settle_managed_decisions,
                managed_root,
                identifier,
                spec=spec,
                expected_manifest_sha256=expected_manifest_sha256,
                preparation_seal=_preparation_seal,
                start_prepared=start_prepared,
            )
            if pending is not None:
                manifest, run = pending
                assert run.manifest_sha256 is not None
                adapter = _execution_adapter(
                    run.provider,
                    run.endpoint,
                    run.model,
                    managed_root,
                    None,
                    resume=True,
                    concurrency=manifest.execution.concurrency,
                    decisions=True,
                )
                try:
                    if _decisions_reporter is not None:
                        _decisions_reporter.emit("executing")
                    await execute_managed_decisions(
                        managed_root,
                        identifier,
                        adapter,
                        expected_seal=run.manifest_sha256,
                        spec=spec,
                    )
                finally:
                    await _close_adapter(adapter)
            result = _summary(identifier, managed_root)
            _progress(progress, "finished", identifier, managed_root)
            return result
    with _errors():
        if start_prepared:
            if store is None:
                raise LifecycleError(
                    "validation", "bound start requires the original store"
                )
            identifier, root, preserve = str(run_id), Path(store).resolve(), True
            require_store(root)
        else:
            identifier, root, preserve = resolve_control_run(run_id, store, spec)
    with _errors(identifier, root):
        # Inspect immutable identity without requiring original source files. The
        # execution/retry services perform complete source and context checks.
        with ReadOnlyRepository(
            root, preserve_files=preserve, allow_wal_appends=preserve
        ) as repository:
            run = repository.get_run(identifier)
            from judgmentllm.preparation import (
                _load_manifest,  # pyright: ignore[reportPrivateUsage]
                preflight_run_write,  # pyright: ignore[reportPrivateUsage]
            )

            preflight_run_write(repository, identifier, gemini_execution=True)
            sealed = (
                _load_manifest(repository, identifier, unsealed=False)
                if run.manifest_sha256 is not None
                else None
            )
            decisions = (
                repository.decisions_version(identifier) == 4
                if sealed is None
                else isinstance(sealed, ExecutableRunManifestV8)
            )
        original_live = (
            sealed is not None and sealed.original_live_store_sha256 is not None
        )
        if original_live:
            assert sealed is not None
            if (
                store is None
                or expected_manifest_sha256 is None
                or run.manifest_sha256 != expected_manifest_sha256
                or use_frozen_snapshot
                or sealed.original_live_store_sha256
                != original_live_store_digest(
                    root,
                    identifier,
                    version=sealed.original_live_store_identity_version,
                )
            ):
                raise LifecycleError(
                    "validation",
                    "Original live continuation requires its original V3 store and saved seal.",
                )
            require_original_live_store_path(root, identifier)
            if retry is not None:
                require_additional_attempts(False)
        elif expected_manifest_sha256 is not None and (
            not isinstance(sealed, ExecutableRunManifestV8)
            or run.manifest_sha256 != expected_manifest_sha256
        ):
            raise LifecycleError("validation", "saved Decisions run seal differs")
        if max_new_requests is not None and (
            not original_live
            or type(max_new_requests) is not int
            or max_new_requests < 1
        ):
            raise LifecycleError(
                "validation",
                "The new-request limit requires original-only generative live execution.",
            )
        if start_prepared and (
            not isinstance(sealed, ExecutableRunManifestV8)
            or sealed.bound_start_identity_sha256 is None
            or (
                _preparation_seal is not None
                and _preparation_seal != run.manifest_sha256
            )
        ):
            raise LifecycleError(
                "validation", "preparation seal does not match the original run"
            )
        if isinstance(sealed, ExecutableRunManifestV8):
            if (
                sealed.bound_start_identity_sha256 is not None
                and _preparation_seal is None
            ):
                if retry is not None and sealed.requires_bound_seal:
                    require_explicit_retry_account(sealed)
                if not sealed.public_bound_rubric_start:
                    raise LifecycleError(
                        "validation",
                        "use runs start with the original preparation seal",
                    )
                # The executor rechecks this exact seal and the original store and
                # sources under ownership before any eligible attempt can dispatch.
                _preparation_seal = run.manifest_sha256
        decisions_manifest = None
        if sealed is not None and sealed.schema_version in (12, 13, 14, 16, 17, 18, 19):
            from judgmentllm.batch_models import BatchMockOptions
            from judgmentllm.native_batch import aresume_batch

            batch = await aresume_batch(
                identifier,
                store=root,
                spec=spec,
                retry=retry,
                use_frozen_snapshot=use_frozen_snapshot,
                mock=BatchMockOptions(**mock.model_dump())
                if mock is not None
                else None,
            )
            return RunSummary(
                **get_run(identifier, store=root).model_dump(), outcome=batch.outcome
            )
        if decisions and run.provider in {"openai", "typesafe", "gemini"}:
            with ReadOnlyRepository(root) as repository:
                manifest = _load_manifest(
                    repository, identifier, unsealed=run.manifest_sha256 is None
                )
                expected = (
                    ExecutableRunManifestV11
                    if run.provider == "gemini"
                    else ExecutableRunManifestV10
                    if run.provider == "typesafe"
                    else ExecutableRunManifestV9
                )
                if type(manifest) is not expected:
                    raise LifecycleError(
                        "execution", "Production Decisions manifest differs"
                    )
                assert isinstance(manifest, ExecutableRunManifestV9)
                decisions_manifest = manifest
                if (
                    manifest.bound_start_identity_sha256 is not None
                    and _preparation_seal is None
                ):
                    raise LifecycleError(
                        "validation",
                        "bound Decisions preparation has no committed seal"
                        if run.manifest_sha256 is None
                        else "use runs start with the original preparation seal",
                    )
        if retry is not None and decisions_manifest is not None:
            require_explicit_retry_account(decisions_manifest)
        adapter = _execution_adapter(
            run.provider,
            run.endpoint,
            run.model,
            root,
            mock,
            resume=True,
            concurrency=decisions_manifest.execution.concurrency
            if decisions_manifest is not None
            else sealed.execution.concurrency
            if original_live and sealed is not None
            else 4,
            decisions=decisions,
        )
        if isinstance(decisions_manifest, ExecutableRunManifestV11):
            from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter

            assert isinstance(adapter, GeminiDecisionsAdapter)
            adapter.transport_context = decisions_manifest.production_context
        elif isinstance(decisions_manifest, ExecutableRunManifestV10):
            from judgmentllm.providers.typesafe_decisions import (
                TypeSafeDecisionsAdapter,
            )

            assert isinstance(adapter, TypeSafeDecisionsAdapter)
            adapter.transport_context = decisions_manifest.production_context
        elif decisions_manifest is not None:
            from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter

            assert isinstance(adapter, OpenAIDecisionsAdapter)
            adapter.transport_context = decisions_manifest.production_context
        executor_closes = False
        try:
            if _decisions_reporter is not None and isinstance(
                sealed, ExecutableRunManifestV8
            ):
                _decisions_reporter.begin(
                    sealed.execution.mode,
                    lambda: get_run(identifier, store=root).decisions_progress,
                    stage="recovering",
                )
            _progress(progress, "started", identifier, root)
            if retry is not None:
                selection = RetrySelection.model_validate(dict(retry))
                authorization = asyncio.create_task(
                    asyncio.to_thread(
                        authorize_subset_retry,
                        identifier,
                        store=root,
                        adapter=adapter,
                        task_ids=selection.task_ids,
                        operation_id=selection.operation_id,
                        spec=spec,
                        allow_completed=selection.allow_completed,
                        use_frozen_snapshot=use_frozen_snapshot,
                    )
                )
                try:
                    await asyncio.shield(authorization)
                except asyncio.CancelledError:
                    while not authorization.done():
                        try:
                            await asyncio.shield(authorization)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if not authorization.cancelled():
                        authorization.exception()
                    raise
            executor_closes = (
                sealed is not None and sealed.execution.mode == "bulk_live"
            )
            live_progress = (
                _bound_progress
                if original_live
                or (
                    isinstance(sealed, ExecutableRunManifestV8)
                    and sealed.public_bound_rubric_start
                    and sealed.execution.request_grouping.mode == "auto"
                )
                else None
            )
            if live_progress is not None:
                if original_live and executor_closes:
                    live_progress.mode = "bulk_live"
                live_progress.emit("preparing")
                if not executor_closes:
                    live_progress.emit("executing")
            report = await recover_run(
                identifier,
                store=root,
                adapter=adapter,
                spec=spec,
                use_frozen_snapshot=use_frozen_snapshot,
                preparation_seal=_preparation_seal,
                bulk_progress=live_progress if executor_closes else None,
                expected_manifest_sha256=expected_manifest_sha256,
                resumable_interrupt=decisions,
                max_new_requests=max_new_requests,
            )
            result = _summary(
                identifier,
                root,
                retry_operation_id=retry.operation_id if retry is not None else None,
                peak_physical_concurrency=report.peak_physical_concurrency
                if original_live
                else None,
            )
            _progress(progress, "finished", identifier, root)
            return result
        finally:
            if not executor_closes:
                await _close_adapter(adapter)


def resume_run(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    spec: RunSpecification | None = None,
    use_frozen_snapshot: bool = False,
    retry: RetrySelection | None = None,
    progress: Progress | None = None,
    mock: MockExecutionOptions | None = None,
    expected_manifest_sha256: str | None = None,
    max_new_requests: int | None = None,
    decisions_progress: DecisionsProgress | None = None,
    progress_jsonl: LiveProgress | None = None,
) -> RunSummary:
    """Synchronous counterpart; use aresume_run from an active event loop."""
    _no_event_loop("resume_run")
    return _run_with_live_progress(
        lambda reporter, decisions_reporter: aresume_run(
            run_id,
            store=store,
            spec=spec,
            use_frozen_snapshot=use_frozen_snapshot,
            retry=retry,
            progress=progress,
            mock=mock,
            expected_manifest_sha256=expected_manifest_sha256,
            max_new_requests=max_new_requests,
            _bound_progress=reporter,
            _decisions_reporter=decisions_reporter,
        ),
        progress_jsonl,
        decisions_progress,
    )


def export_run_provenance(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    include_occurrences: bool = False,
    live_view: Literal["original", "cumulative"] | None = None,
    bundle_id: str | None = None,
) -> (
    DecisionsProvenanceReportV1
    | BulkProvenanceReport
    | BatchAuditReportV1
    | BatchAuditReportV2
    | BatchAuditReportV4
    | BatchAuditReportV5
):
    """Publish the immutable companion selected by a run's sealed manifest."""
    from judgmentllm.preparation import _load_manifest, preflight_run_write  # pyright: ignore[reportPrivateUsage]

    with _errors():
        selected = discover_store(store)
        managed = directory_uses_authority(selected)
        if bundle_id is not None and not managed:
            # Historical named Batch cuts have their own read-only resolver,
            # including archives whose producer paths cannot be opened here.
            from judgmentllm.native_batch import export_batch_provenance

            return export_batch_provenance(run_id, store=store, bundle_id=bundle_id)
        identifier, root = (
            (str(run_id), selected) if managed else resolve_run(run_id, store)
        )
    with _errors(identifier, root):
        with (
            status_repository(root)
            if managed
            else ReadOnlyRepository(root) as repository
        ):
            if not managed:
                preflight_run_write(repository, identifier, gemini_execution=True)
            manifest = _load_manifest(repository, identifier, unsealed=False)
        if manifest.managed_live_retry is not None:
            from judgmentllm.execution.bulk_provenance import (
                export_managed_live_provenance,
            )

            return export_managed_live_provenance(
                identifier,
                root=root,
                view=live_view or "cumulative",
                bundle_id=bundle_id,
            )
        if bundle_id is not None:
            from judgmentllm.native_batch import export_batch_provenance

            return export_batch_provenance(identifier, store=root, bundle_id=bundle_id)
        if live_view == "cumulative" and manifest.original_live_store_sha256 is None:
            raise LifecycleError(
                "validation", "This run has no generative live result view."
            )
        if include_occurrences and not isinstance(manifest, ExecutableRunManifestV8):
            raise ValueError(
                "explicit occurrence export requires a frozen V4 Decisions run"
            )
        if manifest.schema_version in (12, 13, 14, 16, 17, 18, 19, 20, 21):
            from judgmentllm.native_batch import export_batch_provenance

            return export_batch_provenance(identifier, store=root)
        if isinstance(manifest, ExecutableRunManifestV8):
            return export_decisions_provenance(
                identifier, store=root, include_occurrences=include_occurrences
            )
        return export_bulk_provenance(identifier, root=root)


def publish_decisions_results(
    run_id: str,
    *,
    store: Path,
    destination: Path | None = None,
    source_quiescent: bool = False,
    snapshot: bool = False,
    cut_id: str | None = None,
    scope: Literal["original", "cumulative"] | None = None,
    recover: bool = False,
) -> DecisionsHandoffReport:
    """Publish a comparative V5 cut or a settled Decisions rubric cut."""
    with _errors(run_id, store):
        if directory_uses_authority(store):
            if (
                destination is None
                or source_quiescent
                or sum((snapshot, cut_id is not None, scope is not None, recover)) != 1
            ):
                raise LifecycleError(
                    "validation",
                    "Managed Decisions publication requires --destination and "
                    "--snapshot, --scope, --recover, or a saved --cut-id.",
                )
            return publish_managed_decisions_handoff(
                ManagedCatalog(store),
                run_id,
                destination,
                cut_id=cut_id,
                original=scope == "original",
                recover=recover,
            )
        if cut_id is not None or scope is not None or recover:
            raise LifecycleError(
                "validation",
                "--cut-id, --scope or --recover requires a managed run store.",
            )
        return publish_decisions_handoff(
            run_id,
            store=store,
            destination=destination,
            source_quiescent=source_quiescent,
            snapshot=snapshot,
        )


def get_managed_storage(*, store: Path) -> AuthorityStorageReport:
    """Inspect storage use and outstanding reserves in the original managed store."""
    with _errors(store=store):
        return inspect_authority_storage(ManagedCatalog(store))


def initialize_managed_store(*, store: Path) -> AuthorityStorageReport:
    """Initialize a new local store without opening historical execution authority."""
    from judgmentllm.project_storage import claim_standalone_managed_store, private_path

    standalone = not private_path(store.resolve())
    if standalone:
        with _errors(store=store):
            require_authority_runtime()
            qualify_volume(store.resolve().parent)
        store = claim_standalone_managed_store(store)
    with _errors(store=store):
        catalog = ManagedCatalog(store)
        try:
            catalog.bootstrap(standalone=standalone)
        except AuthorityIdentityError:
            raise
        except AuthorityNotReady as error:
            raise LifecycleError("validation", str(error)) from None
        return inspect_authority_storage(catalog)


_SCORING_RECEIPT_NAMES = frozenset(
    (
        "scoring.json",
        "run-handle.json",
        "preparation-proof.json",
        "rubricllm-managed-result.json",
    )
)


class ScoringReceiptsSyncedV1(VersionedModel):
    scoring_receipts_synced_version: Literal[1] = 1
    files: tuple[str, ...]


def sync_managed_scoring_receipts(
    *, store: Path, files: tuple[str, ...]
) -> ScoringReceiptsSyncedV1:
    """Synchronize known R metadata inside the checked original catalog root."""
    if (
        not files
        or len(files) != len(set(files))
        or not set(files) <= _SCORING_RECEIPT_NAMES
    ):
        raise LifecycleError("validation", "Provide only known scoring receipt names.")
    with _errors(store=store):
        catalog = ManagedCatalog(store, wait_for_scope=True)
        with catalog.snapshot(), ExitStack() as stack:
            identities: list[tuple[Path, FileIdentity]] = []
            for name in files:
                path = catalog.root / name
                original = named_identity(path)
                descriptor = stack.enter_context(verified_descriptor(path, original))
                sync_file(descriptor)
                identities.append((path, original))
            sync_directory_path(catalog.root)
            if any(named_identity(path) != original for path, original in identities):
                raise IntegrityError("Scoring receipt changed during synchronization.")
    return ScoringReceiptsSyncedV1(files=files)


def backup_managed_store(*, store: Path, destination: Path) -> AuthorityBackupReport:
    """Seal a verified detached copy of the original managed catalog."""
    with _errors(store=store):
        return create_verified_backup(ManagedCatalog(store), destination)


def verify_managed_backup(
    *, destination: Path, receipt_sha256: str
) -> AuthorityBackupReport:
    """Verify detached custody with no active-store handle."""
    with _errors():
        return verify_detached_backup(destination, receipt_sha256)


def open_decisions_results(
    run_id: str,
    *,
    store: Path | None,
    handoff_sha256: str,
    destination: Path | None = None,
) -> DecisionsHandoffReport:
    """Verify an exact Decisions publication without querying current run state."""
    with _errors(run_id, store):
        if store is None:
            if destination is None:
                raise LifecycleError(
                    "validation",
                    "Provide --destination for a portable Decisions export.",
                )
            return open_portable_decisions_handoff(run_id, destination, handoff_sha256)
        return open_decisions_handoff(
            run_id, store=store, handoff_sha256=handoff_sha256, destination=destination
        )


def read_decisions_results(
    run_id: str,
    *,
    store: Path | None,
    handoff_sha256: str,
    kind: DecisionsDeliveryKind = "results",
    max_bytes: int = 16 * 1024 * 1024,
    destination: Path | None = None,
) -> DecisionsDeliveryV1:
    """Deliver verified immutable Decisions data without consulting mutable results."""
    with _errors():
        if store is None and destination is not None:
            return read_portable_decisions_delivery(
                run_id, destination, handoff_sha256, kind=kind, max_bytes=max_bytes
            )
        if store is None or destination is not None:
            raise LifecycleError(
                "validation",
                "Provide --store for an original run or --destination for a portable export.",
            )
        return read_decisions_delivery(
            run_id,
            store=store,
            handoff_sha256=handoff_sha256,
            kind=kind,
            max_bytes=max_bytes,
        )


def decisions_retry_eligibility(
    run_id: str,
    *,
    store: Path,
    handoff_sha256: str,
    after: str = "",
    limit: int = 100,
) -> DecisionsEligibilityV1:
    """Inspect a pinned Decisions cut locally, without registering new work."""
    with _errors():
        return inspect_decisions_eligibility(
            run_id,
            store=store,
            handoff_sha256=handoff_sha256,
            after=after,
            limit=limit,
        )


def managed_decisions_retry(
    run_id: str,
    *,
    store: Path,
    action: Literal["retry", "new", "resume", "outcome"] = "retry",
    inspect: bool = False,
    selection: Iterable[LiveResearchID] | None = None,
    page_size: int = 256,
    cursor: str | None = None,
    operation_id: str | None = None,
    deadline_seconds: float | None = None,
    mock: MockExecutionOptions | None = None,
    decisions_progress: DecisionsProgress | None = None,
) -> dict[str, object]:
    """Inspect or advance the native selection without involving original recovery."""
    deadline = monotonic() + deadline_seconds if deadline_seconds is not None else None

    from judgmentllm.decisions.managed_cuts import (
        decisions_original_cut,
        freeze_decisions_cut,
    )
    from judgmentllm.execution.live_retry_selection import (
        LiveRetryOperation,
        inspect_live_retry,
        latest_live_operation,
        saved_live_retry_outcome,
    )
    from judgmentllm.execution.managed_decisions import execute_managed_decisions
    from judgmentllm.persistence.authority_repository import AuthorityRepository

    root = store.resolve()

    def check_budget() -> None:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError

    def deadline_error() -> LifecycleError:
        return LifecycleError(
            "execution",
            "Decisions retry deadline elapsed. Inspect the saved operation.",
        )

    def check_read_budget() -> None:
        try:
            check_budget()
        except TimeoutError:
            raise deadline_error() from None

    check_read_budget()
    with _errors(run_id, root), status_repository(root) as repository:
        check_read_budget()
        if not isinstance(repository, AuthorityRepository):
            raise LifecycleError(
                "unsupported_capability", "Use an original managed Decisions store."
            )
        if inspect:
            outcome = inspect_live_retry(
                repository,
                run_id,
                selection,
                page_size=page_size,
                cursor=cursor,
                decisions=True,
                check_budget=check_read_budget,
            )
            check_read_budget()
            return outcome
        if action == "outcome":
            outcome = saved_live_retry_outcome(
                repository, run_id, operation_id=operation_id, decisions=True
            )
            check_read_budget()
            return outcome
        run = repository.get_run(run_id)
        if (run.provider, run.endpoint) != ("mock", "synthetic"):
            raise LifecycleError(
                "unsupported_capability",
                "Production Decisions retry is closed pending verified endpoint-specific failure evidence.",
            )
        if action == "resume" and latest_live_operation(repository, run_id) is None:
            check_read_budget()
            return {"run_id": run_id, "operation": None}
        existing_cut = decisions_original_cut(repository, run_id)
        seal = repository.get_manifest(run_id).artifact.sha256

    operation: LiveRetryOperation | None = None

    def counts() -> DecisionsProgressCountsV1 | None:
        return get_run(run_id, store=root).decisions_progress

    async def advance(
        _: LiveProgressReporter | None, reporter: DecisionsProgressReporter | None
    ) -> RunSummary:
        nonlocal operation
        async with asyncio.timeout(
            None if deadline is None else max(0, deadline - monotonic())
        ):
            check_budget()
            if reporter is not None:
                status = await asyncio.to_thread(get_run, run_id, store=root)
                if status.saved_run is not None:
                    reporter.begin(
                        status.saved_run.mode,
                        counts,
                        stage="retrying",
                        local=status.decisions_progress,
                    )
            cut_id = (
                (
                    await asyncio.to_thread(
                        freeze_decisions_cut, ManagedCatalog(root), run_id
                    )
                ).selection.cut_id
                if action != "resume" and existing_cut is None
                else None
            )
            check_budget()
            adapter = _execution_adapter(
                run.provider,
                run.endpoint,
                run.model,
                root,
                mock,
                resume=True,
                decisions=True,
            )
            try:
                operation = await execute_managed_decisions(
                    root,
                    run_id,
                    adapter,
                    expected_seal=seal,
                    spec=None,
                    retry_action=action,
                    retry_selection=selection,
                    original_cut_id=cut_id,
                    check_budget=check_budget if deadline is not None else None,
                )
            finally:
                await _close_adapter(adapter)
        return _summary(run_id, root)

    with _errors(run_id, root):
        try:
            _run_with_live_progress(advance, None, decisions_progress)
        except TimeoutError:
            raise deadline_error() from None
        check_read_budget()
        with status_repository(root) as repository:
            assert isinstance(repository, AuthorityRepository)
            outcome = saved_live_retry_outcome(
                repository, run_id, operation, decisions=True
            )
            check_read_budget()
            return outcome


def retry_decisions(
    run_id: str,
    *,
    store: Path,
    operation_id: str,
    handoff_sha256: str | None = None,
    all_eligible: bool = False,
    task_ids: tuple[str, ...] = (),
    spec: RunSpecification | None = None,
    register_only: bool = False,
    mock: MockExecutionOptions | None = None,
    decisions_progress: DecisionsProgress | None = None,
) -> DecisionsRetrySelectionV1 | RunSummary:
    """Register or execute exactly one verified, durably saved selection."""
    from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

    root = store.resolve()
    with _errors(run_id, root):
        _no_event_loop("retry_decisions")
        status = get_run(run_id, store=root)
        if status.saved_run is None or (status.provider, status.endpoint) != (
            "mock",
            "synthetic",
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Production Decisions retry requires exact-route failure and original-account evidence.",
            )
        bound_seal = (
            status.saved_run.source_manifest_sha256
            if status.saved_run.continuation == "start"
            else None
        )
        if bound_seal is not None and spec is not None:
            raise LifecycleError(
                "validation",
                "bound Decisions retry uses its original prepared configuration",
            )
        adapter = _execution_adapter(
            status.provider,
            status.endpoint,
            status.model,
            root,
            mock,
            resume=True,
            decisions=True,
        )
        assert isinstance(adapter, MockDecisionsAdapter)
        selection = register_decisions_retry(
            run_id,
            store=root,
            operation_id=operation_id,
            adapter=adapter,
            handoff_sha256=handoff_sha256,
            all_eligible=all_eligible,
            task_ids=task_ids,
            spec=spec,
        )
        if register_only:
            return selection
        mode = status.saved_run.mode

        def with_selection(
            counts: DecisionsProgressCountsV1 | None,
        ) -> DecisionsProgressCountsV1 | None:
            return (
                counts.model_copy(
                    update={"selected_retry_assessments": len(selection.members)}
                )
                if counts is not None
                else None
            )

        def retry_counts() -> DecisionsProgressCountsV1 | None:
            return with_selection(get_run(run_id, store=root).decisions_progress)

        async def execute_selection(
            _: LiveProgressReporter | None,
            reporter: DecisionsProgressReporter | None,
        ) -> RunSummary:
            if reporter is not None:
                reporter.begin(
                    mode,
                    retry_counts,
                    stage="retrying",
                    local=await asyncio.to_thread(retry_counts),
                )
            await execute_run(
                run_id,
                store=root,
                adapter=adapter,
                spec=spec,
                expected_manifest_sha256=selection.source_manifest_sha256,
                preparation_seal=bound_seal,
                resumable_interrupt=True,
                selected_retry_ids=selection.attempt_authorizations(),
            )
            result = _summary(run_id, root, retry_operation_id=operation_id)
            return result.model_copy(
                update={"decisions_progress": with_selection(result.decisions_progress)}
            )

        return _run_with_live_progress(execute_selection, None, decisions_progress)


def cancel_run(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    expected_seal: str | None = None,
) -> RunStatus:
    """Stop local scheduling. An exact managed seal also permits active stop."""
    from judgmentllm.execution.cancellation import cancel_run as cancel_idle
    from judgmentllm.preparation import _load_manifest, preflight_run_write  # pyright: ignore[reportPrivateUsage]

    selected = discover_store(store)
    if directory_uses_authority(selected):
        from judgmentllm.execution.managed_decisions import cancel_managed_decisions

        identifier = str(run_id)
        with _errors(identifier, selected):
            if expected_seal is not None:
                from judgmentllm.persistence.authority_execution import (
                    stop_managed_scheduling,
                )

                stop_managed_scheduling(selected, identifier, expected_seal)
                return get_run(identifier, store=selected)
            status = get_run(identifier, store=selected)
            if status.batch is not None:
                from judgmentllm.native_batch import stop_batch

                stop_batch(identifier, store=selected)
            elif (
                status.generative_run is not None
                and status.generative_run.managed_live_retry
            ):
                from judgmentllm.execution.managed_live import cancel_managed_live

                cancel_managed_live(selected, identifier)
            else:
                cancel_managed_decisions(selected, identifier)
            return get_run(identifier, store=selected)
    if expected_seal is not None:
        raise LifecycleError(
            "unsupported_capability", "Sealed active stop requires a managed store."
        )
    with _errors():
        identifier, root = resolve_run(run_id, store)
    with _errors(identifier, root):
        with ReadOnlyRepository(root) as repository:
            preflight_run_write(repository, identifier, gemini_execution=True)
            batch = (
                _load_manifest(repository, identifier, unsealed=False).schema_version
                in (12, 13, 14, 16, 19)
                if repository.get_run(identifier).manifest_sha256 is not None
                else False
            )
        if batch:
            from judgmentllm.native_batch import stop_batch

            stop_batch(identifier, store=root)
            return get_run(identifier, store=root)
        cancel_idle(identifier, store=root)
        return get_run(identifier, store=root)


def get_run(run_id: str | Path, *, store: str | Path | None = None) -> RunStatus:
    """Inspect persisted state without submitting, retrieving, or reading sources."""
    return _get_run_status(run_id, store=store, control_preflight=False)


def _get_run_status(
    run_id: str | Path, *, store: str | Path | None, control_preflight: bool
) -> RunStatus:
    with _errors():
        selected = discover_store(store)
        if directory_uses_authority(selected):
            identifier, root, preserve = str(run_id), selected, False
        elif control_preflight:
            identifier, root, preserve = resolve_control_run(
                run_id, store, allow_v12_posix_read=True
            )
        else:
            identifier, root = resolve_run(run_id, store, allow_v12_posix_read=True)
            preserve = False
    with (
        _errors(identifier, root),
        status_repository(root, preserve=preserve) as repository,
    ):
        status = inspect_run(repository, identifier, allow_v12_posix_read=True)
        if not control_preflight and (status.provider, status.endpoint) == (
            "gemini",
            "models.generate_content",
        ):
            cache = gemini_cache_usage(repository, identifier)
            if cache is not None:
                return status.model_copy(
                    update={
                        "gemini_cache_usage": cache,
                        "recovery_required": status.recovery_required
                        or cache.unresolved_creates > 0,
                    }
                )
        return status


def list_runs(
    *, store: str | Path | None = None, limit: int = 100, cursor: str | None = None
) -> RunPage:
    """List at most 1,000 runs, using stable newest-first keyset pagination."""
    with _errors():
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise LifecycleError("usage", "limit must be an integer between 1 and 1000")
        root = discover_store(store)
        boundary = decode_cursor(cursor, root) if cursor is not None else None
        if not directory_uses_authority(root):
            if not (root / "registry.sqlite3").exists():
                return RunPage(runs=(), next_cursor=None)
            require_store(root)
        with status_repository(root) as repository:
            rows = repository.connection.execute(
                "SELECT run_id,created_at FROM runs "
                + ("WHERE (created_at,run_id)<(?,?) " if boundary else "")
                + "ORDER BY created_at DESC,run_id DESC LIMIT ?",
                (*boundary, limit + 1) if boundary else (limit + 1,),
            ).fetchall()
            selected = rows[:limit]
            runs = tuple(
                inspect_run(repository, str(row["run_id"])) for row in selected
            )
            next_cursor = (
                encode_cursor(
                    root, str(selected[-1]["created_at"]), str(selected[-1]["run_id"])
                )
                if len(rows) > limit
                else None
            )
            return RunPage(runs=runs, next_cursor=next_cursor)


def export_run_results(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    format: Literal["jsonl", "csv"] = "jsonl",
    view: Literal["canonical", "r"] = "canonical",
    na_string: str = "NA",
    high_water_mark: int | None = None,
) -> ResultManifest:
    """Publish all recorded attempts via existing immutable export serializers."""
    with _errors():
        selected = discover_store(store)
        if directory_uses_authority(selected):
            identifier, root = str(run_id), selected
        else:
            identifier, root = resolve_run(run_id, store)
    with _errors(identifier, root):
        report = export_run(
            identifier,
            store=root,
            format=format,
            view=view,
            na_string=na_string,
            high_water_mark=high_water_mark,
        )
        status = get_run(identifier, store=root)
        slot = (
            "results_jsonl"
            if report.format == "jsonl"
            else ("results_r_csv" if report.view == "r" else "results_csv")
        )
        artifacts = status.artifacts.model_copy(
            update={"export": report.artifact_path, slot: report.artifact_path}
        )
        return ResultManifest(
            run_id=identifier,
            run_status=report.run_state,
            export_id=report.export_id,
            format=report.format,
            view=report.view,
            row_count=report.row_count,
            result_high_water_mark=report.result_high_water_mark,
            incomplete_source=not report.run_complete
            or bool(status.batch and status.batch.recovery_required),
            files=(
                ExportFile(
                    path=report.artifact_path,
                    sha256=report.artifact.sha256,
                    byte_length=report.artifact.byte_length,
                ),
            ),
            artifacts=artifacts,
        )


def _offline_batch_adapter(spec: RunSpecification):
    if (
        isinstance(spec, RunSpecV3)
        and spec.provider == "anthropic"
        and spec.execution.mode == "batch_native"
    ):
        from judgmentllm.anthropic_batch_transport import batch_context
        from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter

        return AnthropicBatchAdapter(batch_context(spec))
    if (
        isinstance(spec, RunSpecV3)
        and spec.provider == "openai"
        and spec.execution.mode == "batch_native"
    ):
        from judgmentllm.openai_batch_transport import batch_context
        from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

        return OpenAIBatchAdapter(batch_context(spec))
    return None
