"""Screen synchronous generative failure evidence at the checked SDK boundary."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal, cast

from judgmentllm.evidence.live_retry import (
    LiveRejection,
    LiveRejectionReason,
    LiveTerminalFailure,
)
from judgmentllm.output_contracts import decode_assessment_output

# Retry-After is a delay constraint, never evidence of a transient cause.
_DELAY = re.compile(r"[0-9]{1,10}", re.ASCII)


def openai_terminal_failure(
    body: Mapping[str, object], response_id: str
) -> LiveTerminalFailure | None:
    error = _object(body.get("error"))
    reason = error.get("code")
    if (
        body.get("object") != "response"
        or body.get("id") != response_id
        or not response_id.startswith("resp_")
        or body.get("status") != "failed"
        or body.get("output") != []
        or body.get("incomplete_details") is not None
        or body.get("background") not in (None, False)
        or not isinstance(error.get("message"), str)
        or error.get("misalignment") is not None
        or (reason != "server_error" and reason != "rate_limit_exceeded")
    ):
        return None
    return LiveTerminalFailure(
        reason="server_error" if reason == "server_error" else "rate_limit_exceeded",
        evidence_sha256=LiveTerminalFailure.digest(response_id, str(reason)),
    )


def _object(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    if _DELAY.fullmatch(value):
        return float(value)
    if len(value) > 64:
        return None
    try:
        instant = parsedate_to_datetime(value)
        if instant.tzinfo is not None:
            seconds = (instant - datetime.now(UTC)).total_seconds()
            if math.isfinite(seconds):
                return max(0.0, seconds)
    except (ValueError, OverflowError):
        pass
    return None


def live_rejection(
    route: Literal["responses", "messages", "models.generate_content"],
    status: int,
    raw: bytes,
    headers: Mapping[str, str],
) -> LiveRejection | None:
    """Use the complete transport body, before SDK error projections discard fields."""
    if status != 429:
        return None
    try:
        body = _object(decode_assessment_output(raw))
    except (ValueError, TypeError, RecursionError):
        return None
    error = _object(body.get("error"))
    if (
        not error
        or not isinstance(error.get("message"), str)
        or not error["message"]
        or any(
            key in body for key in ("id", "responseId", "output", "candidates", "usage")
        )
    ):
        return None
    reason: LiveRejectionReason
    if route == "responses":
        code, kind = error.get("code"), error.get("type")
        if (
            code == "rate_limit_exceeded"
            and kind in (None, "rate_limit_error", "requests", "tokens")
        ) or (code == "slow_down" and kind == "rate_limit_error"):
            reason = "openai_pacing"
        else:
            return None
    elif route == "messages":
        request_id = body.get("request_id")
        if (
            body.get("type") != "error"
            or error.get("type") != "rate_limit_error"
            or _object(error.get("details")).get("error_code") != "ramp_limit_exceeded"
            or not isinstance(request_id, str)
            or not request_id.strip()
        ):
            return None
        reason = "anthropic_ramp_limit"
    else:
        if (
            type(error.get("code")) is not int
            or error.get("code") != 429
            or error.get("status") != "RESOURCE_EXHAUSTED"
        ):
            return None
        # Developer quota detail identifiers are not qualified. A delay,
        # QuotaFailure details or SDK ClientError cannot open this route.
        reason = "gemini_quota_unverified"
    supplied_delay = headers.get("retry-after")
    delay = _retry_after(supplied_delay)
    return LiveRejection(
        reason=reason,
        retry_after_seconds=delay,
        retry_forbidden=(
            reason == "gemini_quota_unverified"
            or str(headers.get("x-should-retry")).lower() == "false"
            or (supplied_delay is not None and delay is None)
        ),
    )
