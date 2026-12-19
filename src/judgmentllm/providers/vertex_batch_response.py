"""Screen one keyed Vertex Batch result using the Vertex GenerateContent contract."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from judgmentllm._gemini_batch_wire import has_escaped_batch_value
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.gemini_batch_models import RPCCode
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import SHA256
from judgmentllm.providers.evidence import ProviderEvidence, ProviderObservationContext
from judgmentllm.providers.protocol import ParsedResponse, ProviderResponse
from judgmentllm.providers.vertex_response import (
    _extract_assessment_component,
    _generate_content_output,
    _usage,
)
from judgmentllm.vertex_batch_evidence import (
    VertexBatchEvidenceError,
    VertexBatchResultRow,
)

_ENDPOINT = "models.generate_content"
_RESOURCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")


class VertexBatchScreenedRowV1(EvidenceModel):
    record_type: Literal["vertex_batch_screened_row_v1"] = (
        "vertex_batch_screened_row_v1"
    )
    key: SHA256
    kind: Literal["response", "refusal", "provider_error"]
    assessment: str | None = Field(repr=False)
    usage: ReportedUsageInput
    context: ProviderObservationContext
    terminal_rpc_code: RPCCode | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def _resource_id(value: object) -> str | None:
    return value if isinstance(value, str) and _RESOURCE_ID.fullmatch(value) else None


def screen_vertex_member(
    row: VertexBatchResultRow,
    *,
    private_values: tuple[bytes, ...],
    record_limit: int,
    legacy_sdk_metadata: bool = False,
) -> ProviderResponse:
    """Keep reported usage and assessment text. Discard raw status and thinking."""
    body = dict(row.response or {})
    if len(raw := canonical_bytes(body)) > record_limit or has_escaped_batch_value(
        raw, private_values
    ):
        raise VertexBatchEvidenceError(
            "Vertex Batch row contains unverifiable result evidence"
        )
    if row.failed:
        kind, text, outcome = "provider_error", None, "provider_failure"
        usage = ReportedUsageInput()
    else:
        try:
            kind, text, outcome = _generate_content_output(body)
            component = _extract_assessment_component(body, _ENDPOINT)
        except (ValueError, TypeError, KeyError):
            kind, text, outcome = "provider_error", None, "unsupported_output"
        else:
            if kind == "response" and component.extraction_status != "extracted":
                kind, text, outcome = "provider_error", None, "unsupported_output"
        try:
            usage = _usage(_ENDPOINT, body.get("usageMetadata")) or ReportedUsageInput()
        except (ValueError, TypeError):
            usage = ReportedUsageInput()
    context = ProviderObservationContext.model_validate(
        dict(
            sdk_version="3.5.0" if legacy_sdk_metadata else None,
            invocation_kind="native_batch",
            provider_outcome=outcome,
            reported_model=_resource_id(body.get("modelVersion")),
            remote_response_id=_resource_id(body.get("responseId")),
        )
    )
    saved = VertexBatchScreenedRowV1.model_validate(
        dict(
            key=row.key,
            kind=kind,
            assessment=text,
            usage=usage,
            context=context,
            terminal_rpc_code=row.terminal_rpc_code if row.failed else None,
        )
    )
    encoded = canonical_bytes(saved)
    if len(encoded) > record_limit or has_escaped_batch_value(encoded, private_values):
        raise VertexBatchEvidenceError(
            "Vertex Batch row contains unverifiable result evidence"
        )
    return restore_vertex_member(encoded)


def restore_vertex_member(raw: bytes) -> ProviderResponse:
    saved = VertexBatchScreenedRowV1.model_validate_json(raw)
    if canonical_bytes(saved) != raw:
        raise VertexBatchEvidenceError("Vertex Batch screened member is not canonical")
    return ProviderResponse(
        observation_key=_observation_key(saved),
        kind=saved.kind,
        raw=raw,
        evidence=ProviderEvidence(
            provenance="provider_documented",
            safe_response=raw,
            usage=saved.usage,
            observation_context=saved.context,
        ),
    )


def parse_vertex_member(response: ProviderResponse) -> ParsedResponse:
    saved = VertexBatchScreenedRowV1.model_validate_json(response.raw)
    if (
        saved.kind != response.kind
        or canonical_bytes(saved) != response.raw
        or _observation_key(saved) != response.observation_key
    ):
        raise VertexBatchEvidenceError(
            "Vertex Batch screened member differs from its receipt"
        )
    output = None
    if saved.kind == "response" and saved.assessment is not None:
        try:
            output = decode_assessment_output(saved.assessment)
        except ValueError:
            pass
    return ParsedResponse.model_validate(dict(kind=saved.kind, output=output))


def _observation_key(row: VertexBatchScreenedRowV1) -> str:
    return semantic_digest(
        "batch-observation-v1",
        [row.key, "output" if row.kind == "response" else "error"],
    )
