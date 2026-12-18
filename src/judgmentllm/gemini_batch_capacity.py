"""Per-partition study bounds for the two Gemini native Batch backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm.evidence._base import EvidenceModel

if TYPE_CHECKING:
    from judgmentllm.batch_models import BatchLimitsV1

DEFAULT_STUDY_REQUESTS = 5_000
DEFAULT_STUDY_BYTES = 32 * 1024**2
MAX_STUDY_REQUESTS = 25_000
MAX_STUDY_BYTES = 128 * 1024**2
STUDY_RESULT_RECORD_BYTES = 512 * 1024


class GeminiBatchStudyCapacityV1(EvidenceModel):
    """Requested job size, before backend admission and live project headroom."""

    backend: Literal["developer", "vertex"]
    max_requests: int = Field(
        default=DEFAULT_STUDY_REQUESTS, gt=0, le=MAX_STUDY_REQUESTS
    )
    max_input_bytes: int = Field(default=DEFAULT_STUDY_BYTES, gt=0, le=MAX_STUDY_BYTES)

    @property
    def limits(self) -> BatchLimitsV1:
        from judgmentllm.batch_models import BatchLimitsV1

        return BatchLimitsV1(
            max_members=self.max_requests,
            max_input_bytes=self.max_input_bytes,
            max_record_bytes=STUDY_RESULT_RECORD_BYTES,
        )
