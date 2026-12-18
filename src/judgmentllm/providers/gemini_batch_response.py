"""Screen and interpret keyed synthetic Gemini Batch results before persistence."""

import re
from collections.abc import Mapping, Set
from typing import Any, Literal

from pydantic import Field

from judgmentllm._gemini_batch_wire import (
    MEDIA_LIMIT,
    BatchWireError,
    has_private_batch_value,
    project_result_row,
    rpc_code,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.gemini_batch_models import RPCCode, ScreenedBatchRow
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256
from judgmentllm.providers.evidence import ProviderEvidence, ProviderObservationContext
from judgmentllm.providers.gemini_response import (
    _extract_assessment_component,
    _generate_content_output,
    _mapping,
    _parts,
    _safe_original_envelope,
    _usage,
)
from judgmentllm.providers.protocol import ParsedResponse, ProviderResponse

_ENDPOINT = "models.generate_content"
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
_ERROR = "Gemini Batch result row is invalid or unsafe"
_INTERNAL_ERROR_MESSAGE = "Internal error encountered."


class _ScreenedRow(EvidenceModel):
    record_type: Literal["screened_gemini_batch_row_v1"] = (
        "screened_gemini_batch_row_v1"
    )
    key: SHA256
    kind: Literal["response", "refusal", "provider_error"]
    assessment: str | None = Field(repr=False)
    usage: ReportedUsageInput
    context: ProviderObservationContext
    status_code: RPCCode | None = None


def terminal_rpc_code(screened: bytes) -> int | None:
    """Read only a code already screened from a keyed structured status."""
    row = _ScreenedRow.model_validate_json(screened)
    if row.kind != "provider_error" or row.assessment is not None:
        return None
    return row.status_code


def _safe_token(value: object) -> str | None:
    if type(value) is str and _TOKEN.fullmatch(value):
        return value
    return None


def _assessment(
    body: dict[str, Any], *, native_comparative: bool
) -> tuple[str, str | None, str]:
    try:
        kind, text, outcome = _generate_content_output(body)
        component = _extract_assessment_component(body, _ENDPOINT)
    except (ValueError, TypeError):
        if not native_comparative:
            raise
        return "provider_error", None, "unsupported_output"
    if native_comparative and kind == "response":
        candidate, _ = _parts(body)
        feedback = body.get("promptFeedback")
        # Successful comparative fixtures use this reviewed response shape.
        # Unrecognized fields cannot override the completion or output format.
        # modelStatus is output-only metadata. The exact-capture allowlist
        # excludes it, so these rows retain only the screened result.
        if (
            component.extraction_status != "extracted"
            or set(body)
            - {
                "candidates",
                "promptFeedback",
                "usageMetadata",
                "modelVersion",
                "modelStatus",
                "responseId",
            }
            or candidate is None
            or set(candidate) - {"index", "content", "finishReason", "safetyRatings"}
            or feedback is not None
            and set(_mapping(feedback)) - {"blockReason", "safetyRatings"}
        ):
            return "provider_error", None, "unsupported_output"
    return kind, text, outcome


def screen_row(
    raw: bytes,
    keys: Set[str],
    *,
    credential: str | None,
    replay: bool = False,
    live: bool = False,
    native_comparative: bool = False,
    committed_rows: Mapping[str, str] | None = None,
    record_limit: int = MEDIA_LIMIT,
) -> ScreenedBatchRow:
    if not raw or len(raw) > record_limit or b"\r" in raw or b"\n" in raw:
        raise BatchWireError(_ERROR)
    if has_private_batch_value(raw, credential, developer=live):
        raise BatchWireError(_ERROR)
    try:
        row = _mapping(decode_assessment_output(raw))
        key = row.get("key")
        if type(key) is not str or key not in keys:
            raise BatchWireError(_ERROR)
        exact = False
        if replay and row.get("record_type") == "screened_gemini_batch_row_v1":
            saved = _ScreenedRow.model_validate_json(raw)
            if canonical_bytes(saved) != raw:
                raise BatchWireError(_ERROR)
        elif set(row) == {"key", "status"}:
            saved = _ScreenedRow(
                key=key,
                kind="provider_error",
                assessment=None,
                usage=ReportedUsageInput(),
                status_code=rpc_code(row["status"]),
                context=ProviderObservationContext(
                    provider_outcome="provider_failure",
                    sdk_version="3.5.0",
                    invocation_kind="native_batch",
                ),
            )
        else:
            _, body = project_result_row(
                raw, expected_keys=keys, record_limit=record_limit
            )
            kind, text, outcome = _assessment(
                body, native_comparative=native_comparative
            )
            model = _safe_token(body.get("modelVersion"))
            response_id = _safe_token(body.get("responseId"))
            try:
                usage = _usage(_ENDPOINT, body.get("usageMetadata"))
                # Comparative failures replay their screened classification,
                # including when a contradictory row carried a parseable winner.
                exact = (
                    (not native_comparative or kind == "response")
                    and _safe_original_envelope(body, _ENDPOINT)
                    and (body.get("modelVersion"), body.get("responseId"))
                    == (model, response_id)
                )
            except ValueError:
                usage = None
            saved = _ScreenedRow.model_validate(
                dict(
                    key=key,
                    kind=kind,
                    assessment=text,
                    usage=usage or ReportedUsageInput(),
                    context=ProviderObservationContext.model_validate(
                        dict(
                            sdk_version="3.5.0",
                            invocation_kind="native_batch",
                            provider_outcome=outcome,
                            reported_model=model,
                            remote_response_id=response_id,
                        )
                    ),
                )
            )
            if (
                native_comparative
                and kind == "response"
                and "modelStatus" in body
                and committed_rows is not None
                and (committed := committed_rows.get(key)) is not None
            ):
                # Older readers classified this envelope as unsupported. Use
                # that classification only if it reproduces the committed row.
                historical = saved.model_copy(
                    update={
                        "kind": "provider_error",
                        "assessment": None,
                        "context": saved.context.model_copy(
                            update={"provider_outcome": "unsupported_output"}
                        ),
                    }
                )
                if bytes_digest(canonical_bytes(historical)) == committed:
                    saved = historical
        if saved.assessment is not None and has_private_batch_value(
            saved.assessment.encode(), credential, developer=live
        ):
            raise BatchWireError(_ERROR)
        normalized = canonical_bytes(saved)
        safe = canonical_bytes(row) if exact else normalized
        if len(safe) > record_limit or any(
            has_private_batch_value(body, credential, developer=live)
            for body in (normalized, safe)
        ):
            raise BatchWireError(_ERROR)
        response = ProviderResponse(
            observation_key=semantic_digest(
                "batch-observation-v1",
                [key, "output" if saved.kind == "response" else "error"],
            ),
            kind=saved.kind,
            raw=normalized,
            evidence=ProviderEvidence(
                provenance="provider_documented" if live else "synthetic_fixture",
                safe_response=safe,
                original_body_safe=exact,
                usage=saved.usage,
                observation_context=saved.context,
            ),
        )
        return key, response, saved.usage, safe, exact
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise BatchWireError(_ERROR) from None


def screened_error_diagnostic(raw: bytes, key: str, *, credential: str) -> bytes | None:
    """Derive a private diagnostic from an already screened provider error row."""
    row = _mapping(decode_assessment_output(raw))
    if set(row) != {"key", "status"} or row["key"] != key:
        return None
    status = _mapping(row["status"])
    if rpc_code(status) != 13 or status.get("message") != _INTERNAL_ERROR_MESSAGE:
        return None
    diagnostic = canonical_bytes(
        {"key": key, "status": {"code": 13, "message": _INTERNAL_ERROR_MESSAGE}}
    )
    return None if has_private_batch_value(diagnostic, credential) else diagnostic


def parse(response: ProviderResponse) -> ParsedResponse:
    saved = _ScreenedRow.model_validate_json(response.raw)
    if saved.kind != response.kind:
        raise BatchWireError(_ERROR)
    try:
        output = (
            decode_assessment_output(saved.assessment)
            if saved.kind == "response" and saved.assessment is not None
            else None
        )
        return ParsedResponse.model_validate(dict(kind=saved.kind, output=output))
    except ValueError:
        return ParsedResponse(kind=saved.kind)
