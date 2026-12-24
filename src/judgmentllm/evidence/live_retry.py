"""Screened evidence kinds for managed generative live retries."""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import Field, model_validator

from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import ExecutionModel

MAX_LIVE_RETRY_DELAY_SECONDS = 120

LiveRejectionReason: TypeAlias = Literal[
    "openai_pacing", "anthropic_ramp_limit", "gemini_quota_unverified"
]


class LiveRejection(ExecutionModel):
    """Screened facts from one fully received, committed SDK exchange."""

    classifier_version: Literal[2] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reason: LiveRejectionReason
    status: Literal[429] = 429
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retry_forbidden: bool = False
    cause_code: (
        Literal["rate_limit_exceeded", "slow_down", "ramp_limit_exceeded"] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    provider_request_id: str | None = Field(
        default=None,
        pattern=r"^req_[A-Za-z0-9_-]{1,192}$",
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def consistent(self) -> LiveRejection:
        if self.reason == "gemini_quota_unverified" and not self.retry_forbidden:
            raise ValueError("Gemini Developer live quota evidence is unverified")
        if self.classifier_version == 2:
            causes = {
                "openai_pacing": {"rate_limit_exceeded", "slow_down"},
                "anthropic_ramp_limit": {"ramp_limit_exceeded"},
                "gemini_quota_unverified": {None},
            }
            if (
                self.cause_code not in causes[self.reason]
                or self.reason == "anthropic_ramp_limit"
                and self.provider_request_id is None
                or self.retry_after_seconds is not None
                and self.retry_after_seconds > MAX_LIVE_RETRY_DELAY_SECONDS
            ):
                raise ValueError("Live rejection facts differ from the screened route")
        return self

    @property
    def pacing_supported(self) -> bool:
        return (
            self.classifier_version == 2
            and not self.retry_forbidden
            and self.reason
            in {
                "openai_pacing",
                "anthropic_ramp_limit",
            }
        )


class LiveTerminalFailure(ExecutionModel):
    """Screened evidence of an accepted Responses attempt ending without output."""

    classifier_version: Literal[2] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reason: Literal["server_error", "rate_limit_exceeded"]
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @staticmethod
    def digest(response_id: str, reason: str, *, classifier_version: int = 1) -> str:
        """Bind the screened terminal fields without hashing provider error prose."""
        return semantic_digest(
            f"openai-live-terminal-failure-v{classifier_version}", [response_id, reason]
        )
