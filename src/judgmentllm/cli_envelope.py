"""Machine contracts shared by backend discovery and execution commands."""

from typing import Literal

from pydantic import ConfigDict, JsonValue

from judgmentllm.lifecycle_errors import ErrorCategory
from judgmentllm.models import StrictModel, VersionedModel
from judgmentllm.persistence.models import RunState

CommandOutcome = Literal["ok", "partial", "error"]


class ControlError(StrictModel):
    """Safe command failure information, independent of durable run status."""

    model_config = ConfigDict(frozen=True)

    category: ErrorCategory
    message: str
    retryable: bool


class ControlEnvelope(VersionedModel):
    """One version-1 object on lifecycle JSON-mode stdout."""

    model_config = ConfigDict(frozen=True)

    command: str
    status: CommandOutcome
    run_id: str | None = None
    run_status: RunState | None = None
    artifacts: dict[str, str | None]
    data: dict[str, JsonValue]
    error: ControlError | None = None


class Diagnostic(VersionedModel):
    """Content-free JSONL stderr record; no arbitrary exception serialization."""

    model_config = ConfigDict(frozen=True)

    event: Literal["diagnostic", "progress"]
    category: str
    message: str
    run_id: str | None = None
