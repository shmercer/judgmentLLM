"""Provider-independent assessment contracts, normalization, and offline prompts."""

from importlib import import_module
from typing import TYPE_CHECKING

__version__ = "0.1.0a4"

if TYPE_CHECKING:
    from judgmentllm.auth import CredentialStatus, CredentialStatusV2, credential_status
    from judgmentllm.batch_job_plan import (
        BatchJobPlanV1,
        BatchJobPlanV2,
        BatchJobSizeV1,
        plan_batch_jobs,
    )
    from judgmentllm.batch_models import (
        AnthropicBatchCreateIdentityV1,
        AnthropicBatchCreateProofV1,
        BatchControlOptionsV1,
        BatchLimitsV1,
        BatchMockOptions,
        BatchOccurrenceCrosswalkV1,
        BatchOriginalAuditV1,
        BatchRunStatusV1,
        BatchSettledCutV1,
        BatchSubmitLimitsV1,
    )
    from judgmentllm.config import (
        AutoRequestGroupingV1,
        GenerationSpec,
        PromptSpecV2,
        PromptSpecV3,
        RequestGroupingSpecV1,
        RunSpec,
        RunSpecification,
        RunSpecV2,
        RunSpecV3,
        RunSpecV4,
        SingleRequestGroupingV1,
        load_rubric,
        load_run_spec,
        validate_run_spec,
        validate_run_spec_json,
    )
    from judgmentllm.decisions import (
        PairPresentationInputV1,
        PreparedPairPresentationV1,
        prepare_pair_presentations,
    )
    from judgmentllm.decisions.provenance import export_decisions_provenance
    from judgmentllm.execution.batch_crosswalk import (
        BatchCrosswalkFileV1,
        BatchResultCutV1,
    )
    from judgmentllm.execution.batch_rubric_schedule import (
        BatchRubricScheduleV1,
        BatchRubricScheduleV2,
        BatchRubricTaskV1,
    )
    from judgmentllm.execution.batch_terminal_outcomes import (
        BatchTerminalOutcomesV1,
        BatchTerminalOutcomeV1,
    )
    from judgmentllm.generation import (
        GenerationCapabilities,
        GenerationParameterCapability,
    )
    from judgmentllm.lifecycle import (
        aresume_run,
        arun_bulk_live,
        arun_live,
        estimate_run,
        export_run_provenance,
        export_run_results,
        get_run,
        list_runs,
        resume_run,
        run_bulk_live,
        run_live,
        validate_inputs,
    )
    from judgmentllm.lifecycle_models import (
        ArtifactPaths,
        BatchProgressCountsV1,
        BatchProgressEventV1,
        ExecutionPlan,
        InputValidationReport,
        LifecycleError,
        MockExecutionOptions,
        ProgressEvent,
        ResultManifest,
        RetrySelection,
        RunPage,
        RunStatus,
        RunSummary,
    )
    from judgmentllm.models import (
        Exemplar,
        Level,
        PairTask,
        PairwiseCriterion,
        ResponseItem,
        Rubric,
        Trait,
    )
    from judgmentllm.native_batch import (
        acancel_batch,
        acollect_batch,
        apoll_batch,
        aresume_batch,
        aretry_anthropic_batch,
        aretry_gemini_batch,
        asubmit_batch,
        cancel_batch,
        collect_batch,
        export_batch_crosswalk,
        export_batch_provenance,
        export_batch_rubric_schedule,
        export_batch_terminal_outcomes,
        get_batch_create_proof,
        get_batch_crosswalk,
        get_batch_result_cut,
        get_batch_status,
        inspect_anthropic_batch_retry,
        inspect_gemini_batch_retry,
        poll_batch,
        prepare_batch,
        resume_batch,
        retry_anthropic_batch,
        retry_gemini_batch,
        stop_batch,
        submit_batch,
    )
    from judgmentllm.openai_diagnostics import (
        AuthVerification,
        ModelDiscovery,
    )
    from judgmentllm.planning import (
        CapabilityProfile,
        iter_requests,
        iter_tasks,
        plan_run,
        prepare_pairs,
        validate_run,
    )
    from judgmentllm.preview import preview_prompt
    from judgmentllm.prompts import (
        RenderedPrompt,
        RenderedPromptV2,
        RenderLimits,
        render_prompt,
    )
    from judgmentllm.provider_diagnostics import (
        adiscover_models,
        averify_authentication,
        discover_models,
        verify_authentication,
    )
    from judgmentllm.r_exports import export_pairwise_r_csv, export_rubric_r_csv
    from judgmentllm.reasoning import ReasoningCapabilities, ReasoningSpec
    from judgmentllm.results import (
        NormalizationOptions,
        PairwiseResult,
        RubricResult,
        normalize_pairwise_result,
        normalize_rubric_result,
        validate_categorical_output,
        validate_pairwise_output,
    )


# Public scientific APIs stay importable without loading the CLI or provider
# clients during a version or installed-environment query.
_PUBLIC_MODULES = {
    "auth": "CredentialStatus CredentialStatusV2 credential_status",
    "config": (
        "AutoRequestGroupingV1 GenerationSpec PromptSpecV2 PromptSpecV3 "
        "RequestGroupingSpecV1 RunSpec RunSpecification RunSpecV2 RunSpecV3 RunSpecV4 "
        "SingleRequestGroupingV1 load_rubric load_run_spec validate_run_spec "
        "validate_run_spec_json"
    ),
    "decisions": (
        "PairPresentationInputV1 PreparedPairPresentationV1 prepare_pair_presentations"
    ),
    "generation": "GenerationCapabilities GenerationParameterCapability",
    "models": "Exemplar Level PairTask PairwiseCriterion ResponseItem Rubric Trait",
    "openai_diagnostics": "AuthVerification ModelDiscovery",
    "planning": (
        "CapabilityProfile iter_requests iter_tasks plan_run prepare_pairs validate_run"
    ),
    "preview": "preview_prompt",
    "prompts": "RenderedPrompt RenderedPromptV2 RenderLimits render_prompt",
    "provider_diagnostics": (
        "adiscover_models averify_authentication discover_models verify_authentication"
    ),
    "r_exports": "export_pairwise_r_csv export_rubric_r_csv",
    "reasoning": "ReasoningCapabilities ReasoningSpec",
    "results": (
        "NormalizationOptions PairwiseResult RubricResult normalize_pairwise_result "
        "normalize_rubric_result validate_categorical_output validate_pairwise_output"
    ),
    "lifecycle": (
        "aresume_run arun_bulk_live arun_live estimate_run export_run_provenance "
        "export_run_results get_run list_runs resume_run run_bulk_live run_live "
        "validate_inputs"
    ),
    "lifecycle_models": (
        "ArtifactPaths BatchProgressCountsV1 BatchProgressEventV1 ExecutionPlan "
        "InputValidationReport LifecycleError MockExecutionOptions ProgressEvent "
        "ResultManifest RetrySelection RunPage RunStatus RunSummary"
    ),
    "batch_job_plan": "BatchJobPlanV1 BatchJobPlanV2 BatchJobSizeV1 plan_batch_jobs",
    "batch_models": (
        "AnthropicBatchCreateIdentityV1 AnthropicBatchCreateProofV1 "
        "BatchControlOptionsV1 BatchLimitsV1 BatchMockOptions "
        "BatchOccurrenceCrosswalkV1 BatchOriginalAuditV1 BatchRunStatusV1 "
        "BatchSettledCutV1 BatchSubmitLimitsV1"
    ),
    "execution.batch_crosswalk": "BatchCrosswalkFileV1 BatchResultCutV1",
    "execution.batch_rubric_schedule": "BatchRubricScheduleV1 BatchRubricScheduleV2 BatchRubricTaskV1",
    "execution.batch_terminal_outcomes": "BatchTerminalOutcomesV1 BatchTerminalOutcomeV1",
    "native_batch": (
        "acancel_batch acollect_batch apoll_batch aresume_batch "
        "aretry_anthropic_batch aretry_gemini_batch asubmit_batch cancel_batch "
        "collect_batch export_batch_crosswalk export_batch_provenance "
        "export_batch_rubric_schedule export_batch_terminal_outcomes "
        "get_batch_create_proof get_batch_crosswalk get_batch_result_cut "
        "get_batch_status inspect_anthropic_batch_retry inspect_gemini_batch_retry "
        "poll_batch prepare_batch resume_batch retry_anthropic_batch "
        "retry_gemini_batch stop_batch submit_batch"
    ),
    "decisions.provenance": "export_decisions_provenance",
}
_PUBLIC_EXPORTS = {
    name: module
    for module, symbols in _PUBLIC_MODULES.items()
    for name in symbols.split()
}

__all__ = [
    "__version__",
    "AuthVerification",
    "ModelDiscovery",
    "adiscover_models",
    "averify_authentication",
    "discover_models",
    "verify_authentication",
    "CredentialStatus",
    "CredentialStatusV2",
    "credential_status",
    "ResponseItem",
    "Level",
    "Trait",
    "Rubric",
    "Exemplar",
    "PairTask",
    "PairwiseCriterion",
    "RunSpec",
    "RunSpecV2",
    "RunSpecV3",
    "RunSpecification",
    "PromptSpecV2",
    "PromptSpecV3",
    "RenderedPrompt",
    "RenderedPromptV2",
    "validate_run_spec",
    "validate_run_spec_json",
    "GenerationSpec",
    "GenerationCapabilities",
    "GenerationParameterCapability",
    "ReasoningSpec",
    "ReasoningCapabilities",
    "RubricResult",
    "PairwiseResult",
    "NormalizationOptions",
    "CapabilityProfile",
    "RenderLimits",
    "load_rubric",
    "load_run_spec",
    "normalize_rubric_result",
    "normalize_pairwise_result",
    "validate_categorical_output",
    "validate_pairwise_output",
    "validate_run",
    "plan_run",
    "iter_tasks",
    "iter_requests",
    "prepare_pairs",
    "render_prompt",
    "preview_prompt",
    "export_pairwise_r_csv",
    "export_rubric_r_csv",
    "validate_inputs",
    "estimate_run",
    "run_live",
    "arun_live",
    "run_bulk_live",
    "arun_bulk_live",
    "resume_run",
    "aresume_run",
    "list_runs",
    "get_run",
    "export_run_results",
    "export_run_provenance",
    "ArtifactPaths",
    "ExecutionPlan",
    "InputValidationReport",
    "LifecycleError",
    "MockExecutionOptions",
    "ProgressEvent",
    "BatchProgressCountsV1",
    "BatchProgressEventV1",
    "ResultManifest",
    "RetrySelection",
    "RunPage",
    "RunStatus",
    "RunSummary",
    "AnthropicBatchCreateIdentityV1",
    "AnthropicBatchCreateProofV1",
    "BatchControlOptionsV1",
    "BatchJobPlanV1",
    "BatchJobPlanV2",
    "BatchJobSizeV1",
    "BatchLimitsV1",
    "BatchMockOptions",
    "BatchOccurrenceCrosswalkV1",
    "BatchCrosswalkFileV1",
    "BatchResultCutV1",
    "BatchOriginalAuditV1",
    "BatchRunStatusV1",
    "BatchSettledCutV1",
    "BatchSubmitLimitsV1",
    "prepare_batch",
    "inspect_anthropic_batch_retry",
    "inspect_gemini_batch_retry",
    "retry_gemini_batch",
    "aretry_gemini_batch",
    "retry_anthropic_batch",
    "aretry_anthropic_batch",
    "plan_batch_jobs",
    "submit_batch",
    "asubmit_batch",
    "get_batch_status",
    "get_batch_create_proof",
    "get_batch_crosswalk",
    "get_batch_result_cut",
    "export_batch_terminal_outcomes",
    "BatchTerminalOutcomeV1",
    "BatchTerminalOutcomesV1",
    "export_batch_crosswalk",
    "export_batch_rubric_schedule",
    "BatchRubricScheduleV1",
    "BatchRubricScheduleV2",
    "BatchRubricTaskV1",
    "poll_batch",
    "apoll_batch",
    "collect_batch",
    "acollect_batch",
    "resume_batch",
    "aresume_batch",
    "cancel_batch",
    "stop_batch",
    "acancel_batch",
    "export_batch_provenance",
    "RunSpecV4",
    "RequestGroupingSpecV1",
    "AutoRequestGroupingV1",
    "SingleRequestGroupingV1",
    "PairPresentationInputV1",
    "PreparedPairPresentationV1",
    "prepare_pair_presentations",
    "export_decisions_provenance",
]


def __getattr__(name: str) -> object:
    module = _PUBLIC_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _PUBLIC_EXPORTS.keys())
