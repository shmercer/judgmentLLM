"""Provider-independent assessment contracts, normalization, and offline prompts."""

__version__ = "0.1.0a3"

from judgmentllm.auth import CredentialStatus, CredentialStatusV2, credential_status

# Independently versioned native preparation and safe provenance companions.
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
from judgmentllm.generation import GenerationCapabilities, GenerationParameterCapability
from judgmentllm.models import (
    Exemplar,
    Level,
    PairTask,
    PairwiseCriterion,
    ResponseItem,
    Rubric,
    Trait,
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
]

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

__all__ += [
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
]

from judgmentllm.batch_job_plan import (  # noqa: E402
    BatchJobPlanV1,
    BatchJobPlanV2,
    BatchJobSizeV1,
    plan_batch_jobs,
)
from judgmentllm.batch_models import (  # noqa: E402
    AnthropicBatchCreateIdentityV1,
    AnthropicBatchCreateProofV1,
    BatchControlOptionsV1,
    BatchLimitsV1,
    BatchMockOptions,
    BatchOccurrenceCrosswalkV1,
    BatchRunStatusV1,
    BatchSettledCutV1,
    BatchSubmitLimitsV1,
)
from judgmentllm.execution.batch_crosswalk import (  # noqa: E402
    BatchCrosswalkFileV1,
    BatchResultCutV1,
)
from judgmentllm.execution.batch_rubric_schedule import (  # noqa: E402
    BatchRubricScheduleV1,
    BatchRubricTaskV1,
)
from judgmentllm.native_batch import (  # noqa: E402
    acancel_batch,
    acollect_batch,
    apoll_batch,
    aresume_batch,
    asubmit_batch,
    cancel_batch,
    collect_batch,
    export_batch_crosswalk,
    export_batch_provenance,
    export_batch_rubric_schedule,
    get_batch_create_proof,
    get_batch_crosswalk,
    get_batch_result_cut,
    get_batch_status,
    poll_batch,
    prepare_batch,
    resume_batch,
    stop_batch,
    submit_batch,
)

__all__ += [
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
    "BatchRunStatusV1",
    "BatchSettledCutV1",
    "BatchSubmitLimitsV1",
    "prepare_batch",
    "plan_batch_jobs",
    "submit_batch",
    "asubmit_batch",
    "get_batch_status",
    "get_batch_create_proof",
    "get_batch_crosswalk",
    "get_batch_result_cut",
    "export_batch_crosswalk",
    "export_batch_rubric_schedule",
    "BatchRubricScheduleV1",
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
]

__all__ += [
    "RunSpecV4",
    "RequestGroupingSpecV1",
    "AutoRequestGroupingV1",
    "SingleRequestGroupingV1",
    "PairPresentationInputV1",
    "PreparedPairPresentationV1",
    "prepare_pair_presentations",
    "export_decisions_provenance",
]

from judgmentllm.decisions.provenance import export_decisions_provenance  # noqa: E402
