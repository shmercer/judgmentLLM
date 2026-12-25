"""Executable preparation commitments, distinct from generation-only fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self, cast

from pydantic import (
    Field,
    ModelWrapValidatorHandler,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from judgmentllm.cache_policy import (
    OPENAI_RESPONSES_BATCH_NATIVE_MODELS,
    CachePolicyVersion,
)
from judgmentllm.config import (
    ORIGINAL_LIVE_ROUTES,
    DecisionsExecutionSpecV1,
    ExecutionSpec,
    InputSpec,
    RunSpecification,
)
from judgmentllm.decisions.records import (
    GEMINI_DECISIONS_PROTOCOL,
    TYPESAFE_PROTOCOL,
    DecisionsLimitsV1,
    DecisionsLimitsV2,
    GeminiDecisionsContextV1,
    GeminiDecisionsLimitsV4,
    OpenAIDecisionsContextV1,
    TypeSafeDecisionsContextV1,
    TypeSafeDecisionsLimitsV3,
)
from judgmentllm.google_sdk import GoogleWireRuntime
from judgmentllm.models import ID
from judgmentllm.output_commitments import SchemaSelectionV2
from judgmentllm.persistence.generation import GenerationCommitment
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, ExecutionModel
from judgmentllm.planning import CapabilityProfile
from judgmentllm.preparation.freezing import (
    FileSignature,
)
from judgmentllm.preparation.index import ParsingContext
from judgmentllm.preparation.store_identity import (
    PreparationIdentity,
    require_bound_start_identity,
    require_preparation_identity,
)
from judgmentllm.presentation import PresentationVersion
from judgmentllm.service_tiers import ServicePolicyV2

SourceFormat = Literal["yaml", "yml", "json", "csv", "jsonl", "text", "txt"]


class SourceCommitment(ExecutionModel):
    """Original file provenance, separately committed parsing/index context."""

    source_id: ID
    role: Literal[
        "configuration",
        "rubric",
        "criteria",
        "exemplars",
        "template",
        "response",
        "pair",
    ]
    ordinal: int = Field(ge=0)
    original_location: str
    raw_sha256: SHA256
    byte_length: int = Field(ge=0)
    canonical_sha256: SHA256 | None = None
    generation: FileSignature
    format: SourceFormat
    snapshot: ArtifactIdentity | None = None
    parsing: ParsingContext | None = None
    record_count: int = Field(default=0, ge=0)
    index_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def check_snapshot(self) -> SourceCommitment:
        if self.snapshot is not None and (
            self.snapshot.sha256 != self.raw_sha256
            or self.snapshot.byte_length != self.byte_length
            or self.snapshot.relative_path is None
        ):
            raise ValueError("snapshot must retain the exact original bytes")
        return self


class PresentationSourceCommitmentV1(SourceCommitment):
    """V4-only source authority; historical source/manifest readers stay strict."""

    presentation_source_commitment_version: Literal[1] = 1
    role: Literal["pair_presentations"] = "pair_presentations"  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("presentation_source_commitment_version", mode="before")
    @classmethod
    def native_version(cls, value: object) -> object:
        if type(value) is not int or value != 1:
            raise ValueError("presentation source version must be integer 1")
        return value


class CategoryCommitment(ExecutionModel):
    """Ordered category identities/coding without retaining assessment text."""

    label_sha256: SHA256
    numeric_value: float


class TraitCommitment(ExecutionModel):
    trait_id: ID
    sha256: SHA256
    coding_kind: Literal["explicit", "numeric", "indices"] | None = None
    categories: tuple[CategoryCommitment, ...] = ()


class ExemplarCommitment(ExecutionModel):
    exemplar_id: ID
    sha256: SHA256


class TemplateCommitment(ExecutionModel):
    sha256: SHA256
    preset: str | None
    advanced: bool
    limits_sha256: SHA256
    renderer_version: Literal[1] = 1
    presentation_version: PresentationVersion = Field(
        default=1, exclude_if=lambda value: value == 1
    )


class ManagedLiveRetryPolicy(ExecutionModel):
    """Versioned generative live retry capability under a single original catalog."""

    schema_version: Literal[1] = 1
    catalog_generation_sha256: SHA256
    automatic_retry: bool = False


class ExecutableRunManifest(ExecutionModel):
    """Complete executable *input* foundation; contains no provider payloads."""

    kind: Literal["executable_run_manifest"] = "executable_run_manifest"
    cache_policy_version: CachePolicyVersion = Field(
        default=1, exclude_if=lambda value: value == 1
    )
    run_id: ID
    task_kind: Literal["rubric", "pairwise"]
    capture: Literal["full", "minimal"]
    configuration_origin: Literal["file", "python"]
    configuration_location: str | None
    configuration_sha256: SHA256
    assessment_sha256: SHA256
    specification: ArtifactIdentity
    sources: tuple[SourceCommitment, ...]
    input: InputSpec
    pairs: InputSpec | None
    traits: tuple[TraitCommitment, ...]
    exemplars: tuple[ExemplarCommitment, ...]
    template: TemplateCommitment
    execution: ExecutionSpec
    trait_groups: tuple[tuple[str, ...], ...]
    seed: int | None
    allow_ties: bool
    strict_capabilities: bool
    generation: GenerationCommitment
    capabilities: CapabilityProfile | None
    recovery_policy: Literal["explicit_verified_snapshot", "unchanged_originals"]
    package_version: str
    assessment_schema_version: Literal[1] = 1
    canonicalization_version: Literal[1] = 1
    serializer_version: Literal[1] = 1
    index_version: Literal[1] = 1
    request_identity_version: Literal[1] = 1
    original_live_store_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    original_live_store_identity_version: Literal[2] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    managed_live_retry: ManagedLiveRetryPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def complete(self) -> ExecutableRunManifest:
        if (
            bool(getattr(self.execution, "original_only", False))
            != (self.original_live_store_sha256 is not None)
            or (
                self.original_live_store_identity_version is not None
                and self.original_live_store_sha256 is None
            )
            or (
                self.original_live_store_sha256 is not None
                and (
                    not isinstance(
                        self,
                        (
                            ExecutableRunManifestV4,
                            ExecutableRunManifestV5,
                            ExecutableRunManifestV6,
                        ),
                    )
                    or self.execution.mode == "batch_native"
                )
            )
        ):
            raise ValueError(
                "original live store binding differs from the execution scope"
            )
        if self.managed_live_retry is not None and (
            not isinstance(
                self,
                (
                    ExecutableRunManifestV4,
                    ExecutableRunManifestV5,
                    ExecutableRunManifestV6,
                ),
            )
            or self.execution.mode == "batch_native"
            or self.execution.original_only
            or (self.generation.provider, self.generation.endpoint)
            not in ORIGINAL_LIVE_ROUTES
        ):
            raise ValueError("Managed live retry exceeds the sealed route.")
        if self.original_live_store_identity_version != 2 and any(
            source.generation.apfs_volume_id is not None for source in self.sources
        ):
            raise ValueError("APFS source binding requires an original APFS live store")
        if self.cache_policy_version == 3 and (
            self.execution.cache_policy != "explicit"
            or not (
                isinstance(self, (ExecutableRunManifestV4, ExecutableRunManifestV5))
                and self.execution.mode in {"live", "bulk_live"}
                or isinstance(self, ExecutableRunManifestV6)
                and self.generation.provider == "gemini"
                and self.execution.mode in {"live", "bulk_live"}
                and (
                    self.original_live_store_sha256 is not None
                    or self.managed_live_retry is not None
                )
                or isinstance(
                    self, (ExecutableRunManifestV13, ExecutableRunManifestV14)
                )
                and self.execution.mode == "batch_native"
                or isinstance(self, ExecutableRunManifestV20)
                and self.gemini_cache_binding_version == 1
                and self.execution.mode == "batch_native"
            )
        ):
            raise ValueError("explicit cache manifest scope differs")
        if (self.configuration_origin == "file") != (
            self.configuration_location is not None
        ):
            raise ValueError("configuration origin is inconsistent")
        if self.capture == "full":
            if self.specification.relative_path is None or any(
                source.snapshot is None for source in self.sources
            ):
                raise ValueError("full capture requires all retained snapshots")
            if self.recovery_policy != "explicit_verified_snapshot":
                raise ValueError("capture/recovery policy mismatch")
        elif (
            self.specification.relative_path is not None
            or any(source.snapshot is not None for source in self.sources)
            or self.recovery_policy != "unchanged_originals"
        ):
            raise ValueError("minimal capture must not retain assessment snapshots")
        if len({s.source_id for s in self.sources}) != len(self.sources):
            raise ValueError("duplicate source identity")
        if sum(s.role == "response" for s in self.sources) != 1:
            raise ValueError("complete manifest requires response input")
        if sum(s.role == "pair" for s in self.sources) != (
            1 if self.task_kind == "pairwise" else 0
        ):
            raise ValueError("complete manifest has inconsistent pair input")
        if not self.traits or not self.trait_groups:
            raise ValueError(
                "complete manifest requires assessment/grouping commitments"
            )
        return self


class SourceDiscrepancy(ExecutionModel):
    source_id: ID
    reason: Literal["missing_or_unreadable", "generation_or_content_changed"]
    expected_sha256: SHA256


class FrozenSnapshotAuthorization(ExecutionModel):
    """Explicit, operation-scoped decision; retained evidence never grants reuse."""

    kind: Literal["frozen_snapshot_authorization"] = "frozen_snapshot_authorization"
    operation_id: ID
    run_id: ID
    manifest_sha256: SHA256
    explicit_caller_decision: Literal[True] = True
    scope: Literal["this_prepared_run_session"] = "this_prepared_run_session"
    discrepancies: tuple[SourceDiscrepancy, ...]
    occurred_at: str


def configuration_digest(spec: RunSpecification) -> str:
    return semantic_digest("run-configuration", spec)


def assessment_digest(spec: RunSpecification) -> str:
    return semantic_digest(
        "assessment-context",
        {
            "rubric": spec.rubric.model_dump(mode="json") if spec.rubric else None,
            "criteria": [c.model_dump(mode="json") for c in spec.criteria],
            "exemplars": [e.model_dump(mode="json") for e in spec.exemplars],
        },
    )


class TemplateCommitmentV2(TemplateCommitment):
    """Explicit v2 renderer identity; historical templates retain version 1."""

    renderer_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("renderer_version", mode="before")
    @classmethod
    def strict_renderer_version(cls, value: object) -> object:
        if type(value) is not int or value != 2:
            raise ValueError("renderer_version must be integer 2")
        return value


class ExecutableRunManifestV2(ExecutableRunManifest):
    """V2 run commitments, using the unchanged registry and source contracts."""

    schema_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[2] = 2
    output_contract_version: Literal[2] = 2
    request_identity_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV2  # pyright: ignore[reportIncompatibleVariableOverride]
    output_selection: SchemaSelectionV2

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "request_identity_version",
        mode="before",
    )
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 2:
            raise ValueError("schema_version must be the supported integer 2")
        return value


class TemplateCommitmentV3(TemplateCommitment):
    """Native-capable renderer; independent of neutral output contract version."""

    renderer_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("renderer_version", mode="before")
    @classmethod
    def strict_renderer_version(cls, value: object) -> object:
        if type(value) is not int or value != 3:
            raise ValueError("renderer_version must be integer 3")
        return value


class ExecutableRunManifestV3(ExecutableRunManifest):
    """Additive native transport boundary; no historical run-level selection."""

    schema_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[3] = 3
    transport_commitment_version: Literal[1] = 1
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_context_sha256: SHA256
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256

    @model_validator(mode="wrap")
    @classmethod
    def safe_manifest(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
        info: ValidationInfo,
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]

        try:
            if info.mode == "json" and isinstance(value, dict):
                import json

                values = cast(dict[str, object], value)
                value = {
                    key: TypeAdapter(
                        cls.model_fields[key].annotation or Any
                    ).validate_json(json.dumps(item), strict=True)
                    if key in cls.model_fields and not key.endswith("_version")
                    else item
                    for key, item in values.items()
                }
            return handler(value)
        except Exception:
            raise _invalid_evidence() from None

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **kwargs: Any
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.output_contracts import decode_assessment_output

        try:
            if type(json_data) is bytearray:
                raw: str | bytes = bytes(json_data)
            elif type(json_data) in (str, bytes):
                raw = cast(str | bytes, json_data)
            else:
                raise ValueError("invalid JSON input")
            decode_assessment_output(raw)
            return super().model_validate_json(raw, **kwargs)
        except Exception:
            raise _invalid_evidence() from None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 3:
            raise ValueError("schema_version must be the supported integer 3")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "transport_commitment_version",
        "request_identity_version",
        "assessment_schema_version",
        "canonicalization_version",
        "serializer_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def strict_version_tokens(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("manifest versions must be integers")
        return value


class ExecutableRunManifestV4(ExecutableRunManifest):
    """Production OpenAI boundary; never a synthetic V3 manifest."""

    schema_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["openai-production-v1"] = "openai-production-v1"
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[4] = 4
    transport_commitment_version: Literal[2] = 2
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    service_policy: ServicePolicyV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    transport_context_sha256: SHA256
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256

    @model_validator(mode="wrap")
    @classmethod
    def safe_manifest(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
        info: ValidationInfo,
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]

        try:
            if info.mode == "json" and isinstance(value, dict):
                import json

                values = cast(dict[str, object], value)
                value = {
                    key: TypeAdapter(
                        cls.model_fields[key].annotation or Any
                    ).validate_json(json.dumps(item), strict=True)
                    if key in cls.model_fields and not key.endswith("_version")
                    else item
                    for key, item in values.items()
                }
            return handler(value)
        except Exception:
            raise _invalid_evidence() from None

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **kwargs: Any
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.output_contracts import decode_assessment_output

        try:
            if type(json_data) is bytearray:
                raw: str | bytes = bytes(json_data)
            elif type(json_data) in (str, bytes):
                raw = cast(str | bytes, json_data)
            else:
                raise ValueError("invalid JSON input")
            decode_assessment_output(raw)
            return super().model_validate_json(raw, **kwargs)
        except Exception:
            raise _invalid_evidence() from None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 4:
            raise ValueError("schema_version must be the supported integer 4")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "transport_commitment_version",
        "request_identity_version",
        "assessment_schema_version",
        "canonicalization_version",
        "serializer_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def strict_version_tokens(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("manifest versions must be integers")
        return value


class ExecutableRunManifestV5(ExecutableRunManifest):
    """Production Anthropic boundary; never a synthetic V3 manifest."""

    schema_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["anthropic-production-v1"] = "anthropic-production-v1"
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[5] = 5
    transport_commitment_version: Literal[3] = 3
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    service_policy: ServicePolicyV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    transport_context_sha256: SHA256
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256

    @model_validator(mode="wrap")
    @classmethod
    def safe_manifest(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
        info: ValidationInfo,
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]

        try:
            if info.mode == "json" and isinstance(value, dict):
                import json

                values = cast(dict[str, object], value)
                value = {
                    key: TypeAdapter(
                        cls.model_fields[key].annotation or Any
                    ).validate_json(json.dumps(item), strict=True)
                    if key in cls.model_fields and not key.endswith("_version")
                    else item
                    for key, item in values.items()
                }
            return handler(value)
        except Exception:
            raise _invalid_evidence() from None

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **kwargs: Any
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.output_contracts import decode_assessment_output

        try:
            if type(json_data) is bytearray:
                raw: str | bytes = bytes(json_data)
            elif type(json_data) in (str, bytes):
                raw = cast(str | bytes, json_data)
            else:
                raise ValueError("invalid JSON input")
            decode_assessment_output(raw)
            return super().model_validate_json(raw, **kwargs)
        except Exception:
            raise _invalid_evidence() from None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 5:
            raise ValueError("schema_version must be the supported integer 5")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "transport_commitment_version",
        "request_identity_version",
        "assessment_schema_version",
        "canonicalization_version",
        "serializer_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def strict_version_tokens(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("manifest versions must be integers")
        return value


class ExecutableRunManifestV6(ExecutableRunManifest):
    """Production Gemini Developer boundary; never a synthetic V3 manifest."""

    schema_version: Literal[6] = 6  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["gemini-production-v1"] = "gemini-production-v1"
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[6] = 6
    transport_commitment_version: Literal[4] = 4
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    service_policy: ServicePolicyV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    transport_context_sha256: SHA256
    google_wire_runtime: GoogleWireRuntime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256

    @model_validator(mode="wrap")
    @classmethod
    def safe_manifest(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
        info: ValidationInfo,
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]

        try:
            if info.mode == "json" and isinstance(value, dict):
                import json

                values = cast(dict[str, object], value)
                value = {
                    key: TypeAdapter(
                        cls.model_fields[key].annotation or Any
                    ).validate_json(json.dumps(item), strict=True)
                    if key in cls.model_fields and not key.endswith("_version")
                    else item
                    for key, item in values.items()
                }
            return handler(value)
        except Exception:
            raise _invalid_evidence() from None

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **kwargs: Any
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.output_contracts import decode_assessment_output

        try:
            if type(json_data) is bytearray:
                raw: str | bytes = bytes(json_data)
            elif type(json_data) in (str, bytes):
                raw = cast(str | bytes, json_data)
            else:
                raise ValueError("invalid JSON input")
            decode_assessment_output(raw)
            return super().model_validate_json(raw, **kwargs)
        except Exception:
            raise _invalid_evidence() from None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 6:
            raise ValueError("schema_version must be the supported integer 6")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "transport_commitment_version",
        "request_identity_version",
        "assessment_schema_version",
        "canonicalization_version",
        "serializer_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def strict_version_tokens(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("manifest versions must be integers")
        return value


class ExecutableRunManifestV7(ExecutableRunManifest):
    """Production Vertex AI boundary; never a synthetic V3 manifest."""

    schema_version: Literal[7] = 7  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["vertex-production-v1"] = "vertex-production-v1"
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[7] = 7
    transport_commitment_version: Literal[5] = 5
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_context_sha256: SHA256
    google_wire_runtime: GoogleWireRuntime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256

    @model_validator(mode="wrap")
    @classmethod
    def safe_manifest(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
        info: ValidationInfo,
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]

        try:
            if info.mode == "json" and isinstance(value, dict):
                import json

                values = cast(dict[str, object], value)
                value = {
                    key: TypeAdapter(
                        cls.model_fields[key].annotation or Any
                    ).validate_json(json.dumps(item), strict=True)
                    if key in cls.model_fields and not key.endswith("_version")
                    else item
                    for key, item in values.items()
                }
            return handler(value)
        except Exception:
            raise _invalid_evidence() from None

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **kwargs: Any
    ) -> Self:
        from judgmentllm.evidence._base import _invalid_evidence  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.output_contracts import decode_assessment_output

        try:
            if type(json_data) is bytearray:
                raw: str | bytes = bytes(json_data)
            elif type(json_data) in (str, bytes):
                raw = cast(str | bytes, json_data)
            else:
                raise ValueError("invalid JSON input")
            decode_assessment_output(raw)
            return super().model_validate_json(raw, **kwargs)
        except Exception:
            raise _invalid_evidence() from None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 7:
            raise ValueError("schema_version must be the supported integer 7")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "transport_commitment_version",
        "request_identity_version",
        "assessment_schema_version",
        "canonicalization_version",
        "serializer_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def strict_version_tokens(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("manifest versions must be integers")
        return value


def bound_mock_pairs(
    execution: DecisionsExecutionSpecV1, pairs: InputSpec | None
) -> bool:
    """Scope bound mock comparisons to an independently scheduled live run."""
    return (
        pairs is not None
        and execution.mode == "live"
        and execution.request_grouping.mode == "single"
    )


class ExecutableRunManifestV8(ExecutableRunManifest):
    """Synthetic Decisions only; no production SDK or serving authority."""

    schema_version: Literal[8] = 8  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[4] = 4
    transport_protocol: Literal["judgmentllm-decisions-offline-v1"] = (
        "judgmentllm-decisions-offline-v1"
    )
    execution: DecisionsExecutionSpecV1  # pyright: ignore[reportIncompatibleVariableOverride]
    sources: tuple[SourceCommitment | PresentationSourceCommitmentV1, ...]  # pyright: ignore[reportIncompatibleVariableOverride]
    pair_presentations: InputSpec | None
    service_identity: ID
    limits: DecisionsLimitsV1
    question_renderer_version: Literal[1, 2] = 1
    transport_context_sha256: SHA256
    initial_transport_count: int = Field(ge=0)
    initial_transport_sha256: SHA256
    logical_task_count: int = Field(ge=0)
    presentation_count: int | None = Field(ge=0)
    bound_start_identity_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    preparation_identity: PreparationIdentity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    managed_decisions_retry_version: Literal[1] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("managed_decisions_retry_version", mode="before")
    @classmethod
    def _retry_version(cls, value: object) -> object:
        if value is not None and (type(value) is not int or value != 1):
            raise ValueError("managed Decisions retry version must be integer 1")
        return value

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 8:
            raise ValueError("schema_version must be integer 8")
        return value

    @field_validator("run_spec_version", "question_renderer_version", mode="before")
    @classmethod
    def native_versions(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("native manifest versions must be strict integers")
        return value

    @model_validator(mode="after")
    def complete(self) -> ExecutableRunManifestV8:
        if (self.configuration_origin == "file") != (
            self.configuration_location is not None
        ):
            raise ValueError("configuration origin is inconsistent")
        if self.capture == "full":
            if (
                self.specification.relative_path is None
                or any(s.snapshot is None for s in self.sources)
                or self.recovery_policy != "explicit_verified_snapshot"
            ):
                raise ValueError("full capture requires retained source snapshots")
        elif (
            self.specification.relative_path is not None
            or any(s.snapshot is not None for s in self.sources)
            or self.recovery_policy != "unchanged_originals"
        ):
            raise ValueError("minimal capture cannot retain source text")
        roles = [s.role for s in self.sources]
        if roles.count("response") != 1 or len(
            {s.source_id for s in self.sources}
        ) != len(self.sources):
            raise ValueError("source identities are inconsistent")
        if roles.count("pair_presentations") != int(
            self.pair_presentations is not None
        ) or roles.count("pair") != int(self.pairs is not None):
            raise ValueError("pair source differs from manifest")
        if self.bound_start_identity_sha256 is not None:
            if self.configuration_origin != "file":
                raise ValueError("bound preparation requires a configuration file")
            single = self.execution.request_grouping.mode == "single"
            if self.task_kind == "rubric":
                if single and not (
                    self.public_bound_rubric_start or self.requires_bound_rubric_seal
                ):
                    raise ValueError(
                        "bound rubric preparation requires supported grouping"
                    )
                if self.preparation_identity is None:
                    raise ValueError(
                        "bound rubric preparation requires a saved identity"
                    )
            else:
                mock_pairs = type(self) is ExecutableRunManifestV8 and bound_mock_pairs(
                    self.execution, self.pairs
                )
                gemini = type(self) is ExecutableRunManifestV11
                jev = self.bound_jev_choice
                luna = self.bound_luna_choice
                independent_production = gemini or jev or luna
                if not mock_pairs and (
                    (single and not independent_production)
                    or (
                        not single
                        and not (gemini or jev or type(self) is ExecutableRunManifestV9)
                    )
                    or self.pair_presentations is None
                    or (
                        self.execution.mode != "live"
                        and not (single and independent_production)
                    )
                ):
                    raise ValueError(
                        "bound comparative start requires explicit pair presentations and "
                        "a supported Decisions grouping and execution mode"
                    )
                if luna and self.initial_transport_count != self.logical_task_count:
                    raise ValueError(
                        "bound independent Choice requires one transport per task"
                    )
                if self.requires_bound_seal and self.preparation_identity is None:
                    raise ValueError(
                        "bound comparative preparation requires a saved identity"
                    )
        elif self.preparation_identity is not None:
            raise ValueError(
                "preparation identity requires a bound Decisions preparation"
            )
        return self

    @property
    def public_bound_rubric_start(self) -> bool:
        return (
            self.bound_start_identity_sha256 is not None
            and self.task_kind == "rubric"
            and type(self) is ExecutableRunManifestV9
        )

    @property
    def requires_bound_rubric_seal(self) -> bool:
        return self.task_kind == "rubric" and self.requires_bound_seal

    @property
    def bound_jev_choice(self) -> bool:
        return (
            type(self) is ExecutableRunManifestV10
            and self.task_kind == "pairwise"
            and self.requires_bound_seal
        )

    @property
    def bound_luna_choice(self) -> bool:
        return (
            type(self) is ExecutableRunManifestV9
            and self.bound_start_identity_sha256 is not None
            and self.task_kind == "pairwise"
            and self.execution.request_grouping.mode == "single"
        )

    @property
    def requires_bound_seal(self) -> bool:
        return self.bound_start_identity_sha256 is not None and (
            self.bound_luna_choice
            or type(self) in (ExecutableRunManifestV10, ExecutableRunManifestV11)
            or (type(self) is ExecutableRunManifestV8 and self.task_kind == "pairwise")
        )

    def verify_bound_start_identity(self, store: Path, run_created_at: str) -> None:
        require_bound_start_identity(
            store, run_created_at, self.bound_start_identity_sha256
        )
        if self.preparation_identity is not None:
            require_preparation_identity(store, self.run_id, self.preparation_identity)


class ExecutableRunManifestV9(ExecutableRunManifestV8):
    """Official OpenAI Decisions, independent of the historical synthetic protocol."""

    schema_version: Literal[9] = 9  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["openai-decisions-production-v1"] = (  # pyright: ignore[reportIncompatibleVariableOverride]
        "openai-decisions-production-v1"  # pyright: ignore[reportIncompatibleVariableOverride]
    )
    limits: DecisionsLimitsV2  # pyright: ignore[reportIncompatibleVariableOverride]
    production_context: OpenAIDecisionsContextV1

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 9:
            raise ValueError("schema_version must be integer 9")
        return value

    @model_validator(mode="after")
    def production_binding(self) -> ExecutableRunManifestV9:
        if (
            (self.generation.provider, self.generation.endpoint)
            != (self.production_context.provider, self.production_context.endpoint)
            or self.limits != self.production_context.limits
            or self.service_identity != self.production_context.service_identity
            or self.transport_context_sha256
            != semantic_digest("decisions-context-v1", self.production_context)
        ):
            raise ValueError("production Decisions context differs from manifest")
        return self


class ExecutableRunManifestV10(ExecutableRunManifestV9):
    """Pinned TypeSafe System One with independent admission and wire authority."""

    schema_version: Literal[10] = 10  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["typesafe-systemone-production-v1"] = TYPESAFE_PROTOCOL  # pyright: ignore[reportIncompatibleVariableOverride]
    limits: TypeSafeDecisionsLimitsV3  # pyright: ignore[reportIncompatibleVariableOverride]
    production_context: TypeSafeDecisionsContextV1  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 10:
            raise ValueError("schema_version must be integer 10")
        return value

    @model_validator(mode="after")
    def exact_typesafe_scope(self) -> ExecutableRunManifestV10:
        if (
            self.generation.model != self.production_context.model
            or self.strict_capabilities
        ):
            raise ValueError("TypeSafe Decisions manifest exceeds approved scope")
        return self


class ExecutableRunManifestV11(ExecutableRunManifestV9):
    """Native Gemini Decisions with a separately bound admission policy."""

    schema_version: Literal[11] = 11  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["gemini-decisions-production-v1"] = (  # pyright: ignore[reportIncompatibleVariableOverride]
        GEMINI_DECISIONS_PROTOCOL
    )
    limits: GeminiDecisionsLimitsV4  # pyright: ignore[reportIncompatibleVariableOverride]
    production_context: GeminiDecisionsContextV1  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 11:
            raise ValueError("schema_version must be integer 11")
        return value

    @model_validator(mode="after")
    def exact_gemini_scope(self) -> ExecutableRunManifestV11:
        if (
            self.generation.model != self.production_context.model
            or self.strict_capabilities
        ):
            raise ValueError("Gemini Decisions manifest exceeds approved scope")
        return self


class ExecutableRunManifestV12(ExecutableRunManifestV2):
    """Native batch preparation; no live manifest is upgraded or reinterpreted."""

    schema_version: Literal[12] = 12  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: BatchContextV1
    batch_shard_count: int = Field(ge=0)
    batch_member_count: int = Field(ge=0)
    batch_index_sha256: SHA256

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "request_identity_version",
        mode="before",
    )
    @classmethod
    def _version(cls, value: object, info: ValidationInfo) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]
        expected = 12 if info.field_name == "schema_version" else 2
        if type(value) is not int or value != expected:
            raise ValueError("unsupported batch manifest version")
        return value


from judgmentllm.batch_models import BatchContextV1  # noqa: E402

ExecutableRunManifestV12.model_rebuild()


class ExecutableRunManifestV13(ExecutableRunManifest):
    """OpenAI generative Batch; never a live or synthetic execution seal."""

    schema_version: Literal[13] = 13  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[4] = 4
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: OpenAIBatchContextV1
    batch_shard_count: int = Field(ge=0)
    batch_member_count: int = Field(ge=0)
    batch_index_sha256: SHA256
    native_comparative: bool = Field(default=False, exclude_if=lambda value: not value)
    staged_partition: bool = Field(default=False, exclude_if=lambda value: not value)
    ordinary_partition: OpenAIOrdinaryPartitionV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 13:
            raise ValueError("schema_version must be integer 13")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "request_identity_version",
        mode="before",
    )
    @classmethod
    def native_versions(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("batch versions must be integers")
        return value

    @model_validator(mode="after")
    def batch_scope(self) -> Self:
        if (
            self.generation.provider != "openai"
            or self.generation.endpoint != self.batch_context.endpoint
            or self.generation.model != self.batch_context.model
            or self.execution.mode != "batch_native"
            or self.execution.cache_policy
            != ("explicit" if self.cache_policy_version == 3 else "off")
            or self.execution.tier is not None
            or (
                self.ordinary_partition is not None
                and (
                    self.staged_partition
                    or self.batch_context.limits != BatchLimitsV1()
                    or not (
                        (
                            2
                            if self.ordinary_partition.max_result_source_bytes is None
                            else 1
                        )
                        <= self.batch_shard_count
                        <= self.batch_member_count
                    )
                    or (
                        self.ordinary_partition.envelope_version < 3
                        and self.batch_shard_count > OPENAI_ORDINARY_MAX_JOBS
                    )
                    or self.batch_context.endpoint != "responses"
                    or self.capture != "full"
                    or (
                        self.cache_policy_version == 3
                        and self.ordinary_partition.envelope_version != 3
                    )
                    or (self.task_kind == "pairwise" and not self.native_comparative)
                )
            )
            or (
                self.staged_partition
                and (
                    self.task_kind != "rubric"
                    or self.batch_context.endpoint != "responses"
                    or self.capture != "full"
                    or self.execution.cache_policy != "off"
                )
            )
            or (
                self.native_comparative
                and (
                    self.task_kind != "pairwise"
                    or self.batch_context.endpoint != "responses"
                    or self.batch_context.model
                    not in OPENAI_RESPONSES_BATCH_NATIVE_MODELS
                    or self.cache_policy_version not in (2, 3)
                    or self.allow_ties
                    or self.execution.explanations
                    or self.execution.grouping != "independent"
                )
            )
            or (
                self.cache_policy_version == 3
                and (
                    self.template.advanced or self.batch_context.endpoint != "responses"
                )
            )
        ):
            raise ValueError("OpenAI Batch seal has incompatible scope")
        return self


from judgmentllm.batch_models import (  # noqa: E402
    OPENAI_ORDINARY_MAX_JOBS,
    AnthropicBatchContextV1,
    AnthropicOrdinaryPartitionV1,
    BatchLimitsV1,
    OpenAIBatchContextV1,
    OpenAIOrdinaryPartitionV1,
)

ExecutableRunManifestV13.model_rebuild()


class ExecutableRunManifestV14(ExecutableRunManifest):
    """Anthropic Messages Batch with its own offline route seal."""

    schema_version: Literal[14] = 14  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[5] = 5
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: AnthropicBatchContextV1
    batch_shard_count: int = Field(ge=0)
    batch_member_count: int = Field(ge=0)
    batch_index_sha256: SHA256
    native_comparative: bool = Field(default=False, exclude_if=lambda value: not value)
    ordinary_partition: AnthropicOrdinaryPartitionV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 14:
            raise ValueError("schema_version must be integer 14")
        return value

    @field_validator(
        "schema_version",
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "request_identity_version",
        mode="before",
    )
    @classmethod
    def native_versions(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("batch versions must be integers")
        return value

    @model_validator(mode="after")
    def batch_scope(self) -> Self:
        from judgmentllm.anthropic_batch_transport import (
            ORDINARY_MAX_INPUT_BYTES,
            ORDINARY_MAX_JOBS,
            ORDINARY_RESULT_RECORD_BYTES,
            PRACTICAL_MAX_INPUT_BYTES,
            PRACTICAL_MAX_REQUESTS,
            PRACTICAL_MAX_RESULT_BYTES,
            STUDY_MAX_INPUT_BYTES,
            STUDY_MAX_REQUESTS,
            pilot_member_limit,
        )

        partition = self.ordinary_partition
        if partition is not None:
            source_bytes = partition.max_result_source_bytes
            if (
                (self.capture != "full" and partition.envelope_version == 1)
                or self.batch_shard_count < 1
                or (
                    partition.max_in_flight_jobs != 1
                    and (
                        partition.envelope_version != 2
                        or self.cache_policy_version == 3
                        or partition.max_in_flight_jobs != self.execution.concurrency
                    )
                )
                or (
                    partition.envelope_version == 1
                    and self.batch_shard_count > ORDINARY_MAX_JOBS
                )
                or (
                    partition.original_admission is not None
                    and (
                        partition.envelope_version != 2
                        or partition.max_in_flight_jobs != 1
                    )
                )
                or (
                    partition.processing_job_limit is not None
                    and (
                        partition.original_admission is None
                        or partition.processing_job_limit != self.execution.concurrency
                    )
                )
                or not self.batch_shard_count
                <= self.batch_member_count
                <= self.batch_shard_count * partition.max_requests
                or (self.task_kind != "rubric" and not self.native_comparative)
            ):
                raise ValueError(
                    "Anthropic Batch seal has incompatible original partitions"
                )
            if partition.envelope_version == 2:
                if (
                    partition.max_requests > STUDY_MAX_REQUESTS
                    or partition.max_input_bytes > STUDY_MAX_INPUT_BYTES
                    or source_bytes
                    != partition.max_requests * ORDINARY_RESULT_RECORD_BYTES
                ):
                    raise ValueError("Anthropic Batch job exceeds its study envelope")
            elif source_bytes is None:
                if (
                    self.batch_shard_count < 2
                    or partition.max_input_bytes > ORDINARY_MAX_INPUT_BYTES
                    or partition.max_requests
                    > pilot_member_limit(native_comparative=self.native_comparative)
                ):
                    raise ValueError("Historical Anthropic Batch job limits differ")
            elif (
                partition.max_requests > PRACTICAL_MAX_REQUESTS
                or partition.max_input_bytes > PRACTICAL_MAX_INPUT_BYTES
                or not partition.max_requests * ORDINARY_RESULT_RECORD_BYTES
                <= source_bytes
                <= PRACTICAL_MAX_RESULT_BYTES
            ):
                raise ValueError("Anthropic Batch job exceeds its practical envelope")
        if (
            (self.generation.provider, self.generation.endpoint, self.generation.model)
            != ("anthropic", self.batch_context.endpoint, self.batch_context.model)
            or self.execution.mode != "batch_native"
            or self.execution.cache_policy
            != ("explicit" if self.cache_policy_version == 3 else "off")
            or self.cache_policy_version == 3
            and (
                self.template.advanced
                or (
                    self.ordinary_partition is not None
                    and self.ordinary_partition.envelope_version != 2
                )
            )
            or self.execution.tier is not None
            or self.strict_capabilities
            or self.native_comparative
            and (
                self.task_kind != "pairwise"
                or self.allow_ties
                or self.execution.explanations
                or self.execution.grouping != "independent"
            )
        ):
            raise ValueError("Anthropic Batch seal has incompatible scope")
        return self


class ExecutableRunManifestV15(ExecutableRunManifest):
    """Gemini Developer Batch local preparation with no execution authority."""

    schema_version: Literal[15] = 15  # pyright: ignore[reportIncompatibleVariableOverride]
    run_spec_version: Literal[3] = 3
    output_contract_version: Literal[2] = 2
    output_commitment_version: Literal[6] = 6
    request_identity_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    template: TemplateCommitmentV3  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: GeminiBatchContextV1
    batch_shard_count: int = Field(ge=0)
    batch_member_count: int = Field(ge=0)
    batch_index_sha256: SHA256
    native_comparative: bool = Field(default=False, exclude_if=lambda value: not value)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 15:
            raise ValueError("schema_version must be the supported integer 15")
        return value

    @field_validator(
        "run_spec_version",
        "output_contract_version",
        "output_commitment_version",
        "request_identity_version",
        mode="before",
    )
    @classmethod
    def native_versions(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("batch versions must be integers")
        return value

    @model_validator(mode="after")
    def batch_scope(self) -> Self:
        from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS

        if (
            self.generation.provider != "gemini"
            or self.generation.endpoint != self.batch_context.endpoint
            or self.generation.model != self.batch_context.model
            or self.execution.mode != "batch_native"
            or self.execution.cache_policy
            != ("explicit" if self.cache_policy_version == 3 else "off")
            or self.execution.tier is not None
            or self.capabilities is not None
            or self.strict_capabilities
            or self.native_comparative
            and (
                self.task_kind != "pairwise"
                or self.batch_context.model not in GEMINI_BATCH_NATIVE_MODELS
                and not isinstance(self, ExecutableRunManifestV20)
                or self.allow_ties
                or self.execution.explanations
                or self.execution.grouping != "independent"
            )
        ):
            raise ValueError("Gemini Batch seal has incompatible preparation scope")
        return self


from judgmentllm.batch_models import (  # noqa: E402
    GeminiBatchContextV1,
    GeminiBatchExecutionContextV1,
    GeminiStudyExecutionContextV1,
    VertexStudyExecutionContextV1,
)

ExecutableRunManifestV15.model_rebuild()


class ExecutableRunManifestV16(ExecutableRunManifestV15):
    """Developer Batch execution intent, with transport admission separate."""

    schema_version: Literal[16] = 16  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: GeminiBatchExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    def expanded_file_route(
        self,
    ) -> Literal["developer_wire_fixture", "developer_configured_v1"] | None:
        return None

    @property
    def gemini_file_version(self) -> Literal[1, 2, 3]:
        if isinstance(self, ExecutableRunManifestV19):
            return 3
        return 2 if self.expanded_file_route is not None else 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 16:
            raise ValueError("schema_version must be the supported integer 16")
        return value


class ExecutableRunManifestV17(ExecutableRunManifestV16):
    """The Developer-wire fixture envelope for one direct rubric Batch job."""

    schema_version: Literal[17] = 17  # pyright: ignore[reportIncompatibleVariableOverride]
    max_result_file_bytes: Literal[131_072]

    @property
    def expanded_file_route(self) -> Literal["developer_wire_fixture"]:
        return "developer_wire_fixture"

    @field_validator("max_result_file_bytes", mode="before")
    @classmethod
    def _direct_integer(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("Gemini direct envelope fields must be exact integers")
        return value

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 17:
            raise ValueError("schema_version must be the supported integer 17")
        return value

    @model_validator(mode="after")
    def direct_result_envelope(self) -> Self:
        if (
            self.task_kind != "rubric"
            or self.native_comparative
            or self.batch_shard_count > 1
        ):
            raise ValueError("Gemini direct envelope requires at most one rubric shard")
        return self


class ExecutableRunManifestV18(ExecutableRunManifestV16):
    """Expanded result File envelope for one configured native Gemini job."""

    schema_version: Literal[18] = 18  # pyright: ignore[reportIncompatibleVariableOverride]
    max_result_file_bytes: Literal[131_072]

    @property
    def expanded_file_route(self) -> Literal["developer_configured_v1"]:
        from judgmentllm.gemini_batch_models import CONFIGURED_DEVELOPER_ROUTE

        return CONFIGURED_DEVELOPER_ROUTE

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 18:
            raise ValueError("schema_version must be the supported integer 18")
        return value

    @field_validator("max_result_file_bytes", mode="before")
    @classmethod
    def _file_bytes(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError(
                "Gemini configured envelope requires an integer File ceiling"
            )
        return value

    @model_validator(mode="after")
    def configured_result_envelope(self) -> Self:
        from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS

        if (
            self.batch_context.model not in GEMINI_BATCH_NATIVE_MODELS
            or self.task_kind == "pairwise"
            and not self.native_comparative
            or self.batch_shard_count > 1
        ):
            raise ValueError(
                "Gemini configured envelope requires at most one native job"
            )
        return self


class ExecutableRunManifestV19(ExecutableRunManifestV18):
    """Streamed result File envelope for one configured native Gemini job."""

    schema_version: Literal[19] = 19  # pyright: ignore[reportIncompatibleVariableOverride]
    max_result_file_bytes: Literal[8_388_608]  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 19:
            raise ValueError("schema_version must be the supported integer 19")
        return value


class ExecutableRunManifestV20(ExecutableRunManifestV16):
    """Configured Gemini Developer study partitions."""

    schema_version: Literal[20] = 20  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: GeminiStudyExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]
    original_admission: Literal["provider_capacity"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gemini_cache_binding_version: Literal[1] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def exact_named_cache_scope(self) -> Self:
        if (self.gemini_cache_binding_version == 1) != (self.cache_policy_version == 3):
            raise ValueError("Gemini Batch named-cache seal differs from its scope")
        return self

    native_batch_retry_version: Literal[1] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def with_provider_capacity(self) -> Self:
        from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS

        return self.model_copy(
            update={
                "original_admission": "provider_capacity",
                "native_batch_retry_version": (
                    1 if self.generation.model in GEMINI_BATCH_NATIVE_MODELS else None
                ),
            }
        )

    @property
    def expanded_file_route(self) -> Literal["developer_configured_v1"]:
        from judgmentllm.gemini_batch_models import CONFIGURED_DEVELOPER_ROUTE

        return CONFIGURED_DEVELOPER_ROUTE

    @property
    def gemini_file_version(self) -> Literal[3]:
        return 3

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 20:
            raise ValueError("schema_version must be the supported integer 20")
        return value


def ordinary_gemini_batch(manifest: ExecutableRunManifest) -> bool:
    """Recognize the original configured capacity scheduler from its saved seal."""
    return (
        isinstance(manifest, ExecutableRunManifestV20)
        and manifest.original_admission == "provider_capacity"
    )


class ExecutableRunManifestV21(ExecutableRunManifestV15):
    """Gemini Batch on Vertex with a regional BigQuery input and output route."""

    schema_version: Literal[21] = 21  # pyright: ignore[reportIncompatibleVariableOverride]
    output_commitment_version: Literal[7] = 7  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_context: VertexStudyExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 21:
            raise ValueError("schema_version must be the supported integer 21")
        return value

    @model_validator(mode="after")
    def batch_scope(self) -> Self:
        if (
            (self.generation.provider, self.generation.endpoint, self.generation.model)
            != ("vertex", self.batch_context.endpoint, self.batch_context.model)
            or self.execution.mode != "batch_native"
            or self.execution.cache_policy != "off"
            or self.execution.tier is not None
            or self.capabilities is not None
            or self.strict_capabilities
            or self.native_comparative != (self.task_kind == "pairwise")
            or self.native_comparative
            and (
                self.allow_ties
                or self.execution.explanations
                or self.execution.grouping != "independent"
            )
        ):
            raise ValueError(
                "Vertex Gemini Batch seal has incompatible preparation scope"
            )
        return self


NativeBatchManifest = (
    ExecutableRunManifestV12
    | ExecutableRunManifestV13
    | ExecutableRunManifestV14
    | ExecutableRunManifestV16
    | ExecutableRunManifestV17
    | ExecutableRunManifestV18
    | ExecutableRunManifestV19
    | ExecutableRunManifestV20
    | ExecutableRunManifestV21
)

ExecutableManifest = (
    ExecutableRunManifest
    | ExecutableRunManifestV2
    | ExecutableRunManifestV3
    | ExecutableRunManifestV4
    | ExecutableRunManifestV5
    | ExecutableRunManifestV6
    | ExecutableRunManifestV7
    | ExecutableRunManifestV8
    | ExecutableRunManifestV9
    | ExecutableRunManifestV10
    | ExecutableRunManifestV11
    | ExecutableRunManifestV12
    | ExecutableRunManifestV13
    | ExecutableRunManifestV14
    | ExecutableRunManifestV15
    | ExecutableRunManifestV16
    | ExecutableRunManifestV17
    | ExecutableRunManifestV18
    | ExecutableRunManifestV19
    | ExecutableRunManifestV20
    | ExecutableRunManifestV21
)


def parse_executable_manifest(raw: bytes) -> ExecutableManifest:
    from judgmentllm.output_contracts import decode_assessment_output

    # Inspect original pairs before dispatch so a duplicate discriminator cannot
    # route native commitments into a historical parser. Valid old bytes retain
    # their established typed records and exact round-trip rules.
    value: object = decode_assessment_output(raw)
    version = (
        cast(dict[str, object], value).get("schema_version", 1)
        if isinstance(value, dict)
        else None
    )
    if type(version) is int and version == 21:
        return ExecutableRunManifestV21.model_validate_json(raw)
    if type(version) is int and version == 20:
        return ExecutableRunManifestV20.model_validate_json(raw)
    if type(version) is int and version == 19:
        return ExecutableRunManifestV19.model_validate_json(raw)
    if type(version) is int and version == 18:
        return ExecutableRunManifestV18.model_validate_json(raw)
    if type(version) is int and version == 17:
        return ExecutableRunManifestV17.model_validate_json(raw)
    if type(version) is int and version == 16:
        return ExecutableRunManifestV16.model_validate_json(raw)
    if type(version) is int and version == 15:
        return ExecutableRunManifestV15.model_validate_json(raw)
    if type(version) is int and version == 14:
        return ExecutableRunManifestV14.model_validate_json(raw)
    if type(version) is int and version == 13:
        return ExecutableRunManifestV13.model_validate_json(raw)
    if type(version) is int and version == 12:
        return ExecutableRunManifestV12.model_validate_json(raw)
    if type(version) is int and version == 11:
        return ExecutableRunManifestV11.model_validate_json(raw)
    if type(version) is int and version == 10:
        return ExecutableRunManifestV10.model_validate_json(raw)
    if type(version) is int and version == 9:
        return ExecutableRunManifestV9.model_validate_json(raw)
    if type(version) is int and version == 8:
        return ExecutableRunManifestV8.model_validate_json(raw)
    if type(version) is int and version == 7:
        return ExecutableRunManifestV7.model_validate_json(raw)
    if type(version) is int and version == 6:
        return ExecutableRunManifestV6.model_validate_json(raw)
    if type(version) is int and version == 5:
        return ExecutableRunManifestV5.model_validate_json(raw)
    if type(version) is int and version == 4:
        return ExecutableRunManifestV4.model_validate_json(raw)
    if type(version) is int and version == 3:
        return ExecutableRunManifestV3.model_validate_json(raw)
    if type(version) is int and version == 2:
        return ExecutableRunManifestV2.model_validate_json(raw)
    return ExecutableRunManifest.model_validate_json(raw)
