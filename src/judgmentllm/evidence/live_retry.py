"""Screened evidence kinds for managed generative live retries."""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import Field, model_validator

from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import ExecutionModel

LiveRejectionReason: TypeAlias = Literal[
    "openai_pacing", "anthropic_ramp_limit", "gemini_quota_unverified"
]


class LiveRejection(ExecutionModel):
    """Screened facts from one fully received, committed SDK exchange."""

    schema_version: Literal[1] = 1
    reason: LiveRejectionReason
    status: Literal[429] = 429
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retry_forbidden: bool = False

    @model_validator(mode="after")
    def consistent(self) -> LiveRejection:
        if self.reason == "gemini_quota_unverified" and not self.retry_forbidden:
            raise ValueError("Gemini Developer live quota evidence is unverified")
        return self

    @property
    def pacing_supported(self) -> bool:
        return not self.retry_forbidden and self.reason in {
            "openai_pacing",
            "anthropic_ramp_limit",
        }


class LiveTerminalFailure(ExecutionModel):
    """Screened evidence of an accepted Responses attempt ending without output."""

    schema_version: Literal[1] = 1
    reason: Literal["server_error", "rate_limit_exceeded"]
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @staticmethod
    def digest(response_id: str, reason: str) -> str:
        """Bind the screened terminal fields without hashing provider error prose."""
        return semantic_digest("openai-live-terminal-failure-v1", [response_id, reason])
