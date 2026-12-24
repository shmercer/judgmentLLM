"""Screen synchronous generative failure evidence at the checked SDK boundary."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal, cast

from judgmentllm.evidence.live_retry import (
    MAX_LIVE_RETRY_DELAY_SECONDS,
    LiveRejection,
    LiveRejectionReason,
    LiveTerminalFailure,
)
from judgmentllm.output_contracts import decode_assessment_output

_DELAY = re.compile(
    r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII
)
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9_-]{1,192}", re.ASCII)


def _object(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _checked_fields(value: Mapping[str, object], allowed: set[str]) -> bool:
    return all(field in allowed or fact is None for field, fact in value.items())


def _details_match(value: object, code: str) -> bool:
    if value is None:
        return True
    return isinstance(value, dict) and all(
        fact is None or field in {"error_code", "reason", "code"} and fact == code
        for field, fact in cast(dict[str, object], value).items()
    )


def openai_terminal_failure(
    body: Mapping[str, object], response_id: str
) -> LiveTerminalFailure | None:
    error = _object(body.get("error"))
    code = error.get("code")
    if (
        body.get("object") != "response"
        or body.get("id") != response_id
        or not response_id.startswith("resp_")
        or body.get("status") != "failed"
        or body.get("output") != []
        or body.get("incomplete_details") is not None
        or body.get("background") not in (None, False)
        or not isinstance(error.get("message"), str)
        or not error["message"]
        or code not in ("server_error", "rate_limit_exceeded")
        or error.get("type") not in (None, code)
        or not _checked_fields(error, {"code", "message", "type", "details"})
        or not _details_match(error.get("details"), str(code))
        or any(
            body.get(name) is not None
            for name in (
                "refusal",
                "tool_calls",
                "responseId",
                "error_code",
                "error_type",
                "error_details",
                "reason",
                "type",
                "quota",
            )
        )
    ):
        return None
    reason = "server_error" if code == "server_error" else "rate_limit_exceeded"
    return LiveTerminalFailure(
        classifier_version=2,
        reason=reason,
        evidence_sha256=LiveTerminalFailure.digest(
            response_id, reason, classifier_version=2
        ),
    )


def _retry_after(value: str, *, milliseconds: bool = False) -> float | None:
    if len(value) > 64:
        return None
    value = value.strip()
    if _DELAY.fullmatch(value):
        return float(value) / (1000 if milliseconds else 1)
    if milliseconds:
        return None
    try:
        instant = parsedate_to_datetime(value)
        if instant.tzinfo is not None:
            return max(0.0, (instant - datetime.now(UTC)).total_seconds())
    except (ValueError, OverflowError):
        pass
    return None


def _pacing_delay(headers: Mapping[str, str]) -> tuple[float | None, bool]:
    """Hold malformed, conflicting or excessive provider delay evidence."""
    delays: list[float] = []
    for name in ("retry-after-ms", "retry-after"):
        if (raw := headers.get(name)) is not None:
            delay = _retry_after(raw, milliseconds=name == "retry-after-ms")
            if (
                delay is None
                or not math.isfinite(delay)
                or delay > MAX_LIVE_RETRY_DELAY_SECONDS
            ):
                return None, True
            delays.append(delay)
    if len(delays) == 2 and delays[0] != delays[1]:
        return None, True
    return delays[0] if delays else None, False


def _correlation(
    supplied: tuple[object, ...], credential: str
) -> tuple[str | None, bool]:
    values = [value for value in supplied if value is not None]
    if not values:
        return None, True
    request_id = values[0]
    if (
        not isinstance(request_id, str)
        or not _REQUEST_ID.fullmatch(request_id)
        or credential
        and credential in request_id
        or any(value != request_id for value in values[1:])
    ):
        return None, False
    return request_id, True


def live_rejection(
    route: Literal["responses", "messages", "models.generate_content"],
    status: int,
    raw: bytes,
    headers: Mapping[str, str],
    *,
    credential: str = "",
) -> LiveRejection | None:
    """Use the complete transport body, before SDK error projections discard fields."""
    if status != 429:
        return None
    try:
        body = _object(decode_assessment_output(raw))
    except (ValueError, TypeError, RecursionError):
        return None
    error = _object(body.get("error"))
    if not error or not isinstance(error.get("message"), str) or not error["message"]:
        return None

    reason: LiveRejectionReason
    cause: Literal["rate_limit_exceeded", "slow_down", "ramp_limit_exceeded"] | None
    request_id = None
    if route == "responses":
        code, kind = error.get("code"), error.get("type")
        if code == "rate_limit_exceeded" and kind in (
            None,
            "rate_limit_error",
            "requests",
            "tokens",
        ):
            cause = "rate_limit_exceeded"
        elif code == "slow_down" and kind == "rate_limit_error":
            cause = "slow_down"
        else:
            return None
        if (
            not _checked_fields(body, {"error", "request_id"})
            or not _checked_fields(error, {"code", "type", "message", "details"})
            or not _details_match(error.get("details"), cause)
        ):
            return None
        request_id, matched = _correlation(
            (body.get("request_id"), headers.get("x-request-id")), credential
        )
        if not matched:
            return None
        reason = "openai_pacing"
    elif route == "messages":
        details = _object(error.get("details"))
        cause = "ramp_limit_exceeded"
        request_id, matched = _correlation(
            (
                body.get("request_id"),
                headers.get("request-id"),
                headers.get("x-request-id"),
            ),
            credential,
        )
        if (
            body.get("type") != "error"
            or not _checked_fields(body, {"error", "type", "request_id"})
            or error.get("type") != "rate_limit_error"
            or not _checked_fields(error, {"type", "message", "details"})
            or details.get("error_code") != cause
            or not _details_match(details, cause)
            or not matched
            or not isinstance(body.get("request_id"), str)
        ):
            return None
        reason = "anthropic_ramp_limit"
    else:
        if (
            type(error.get("code")) is not int
            or error.get("code") != 429
            or error.get("status") != "RESOURCE_EXHAUSTED"
            or any(
                key in body
                for key in ("id", "responseId", "output", "candidates", "usage")
            )
        ):
            return None
        reason = "gemini_quota_unverified"
        cause = None
    delay, held = _pacing_delay(headers)
    retry_hint = headers.get("x-should-retry")
    return LiveRejection(
        classifier_version=2,
        reason=reason,
        cause_code=cause,
        provider_request_id=request_id,
        retry_after_seconds=delay,
        retry_forbidden=(
            reason == "gemini_quota_unverified"
            or (retry_hint is not None and retry_hint.strip().lower() != "true")
            or held
        ),
    )
