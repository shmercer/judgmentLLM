"""Compare durable run status while checking each current storage sample."""

from __future__ import annotations

from typing import TYPE_CHECKING

from judgmentllm.lifecycle_models import DecisionsProgressCountsV1
from judgmentllm.storage import StorageEstimateV1

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue


def _with_stable_storage(
    status: dict[str, JsonValue], store: Path
) -> dict[str, JsonValue]:
    sample = status["storage_estimate"]
    assert isinstance(sample, dict)
    estimate = StorageEstimateV1.model_validate(sample, strict=True)
    assert sample.keys() == estimate.model_dump().keys()
    assert type(sample["storage_estimate_version"]) is int
    assert estimate.scope == "run"
    assert estimate.location == str(store.resolve())
    assert estimate.physical_requests == status["planned_requests"]
    assert estimate.logical_tasks == status["planned_tasks"]
    progress = DecisionsProgressCountsV1.model_validate(
        status["decisions_progress"], strict=True
    )
    assert progress.untouched_requests is not None
    assert progress.unresolved_requests is not None
    assert estimate.pending_requests == min(
        estimate.physical_requests,
        progress.untouched_requests + progress.unresolved_requests,
    )
    assert estimate.prepared_input_bytes is None or estimate.prepared_input_bytes >= 0
    retained = estimate.estimated_retained_growth_bytes
    peak = estimate.estimated_peak_additional_bytes
    assert 0 <= retained <= peak
    free = estimate.available_bytes
    assert free is None or free >= 0
    assert estimate.forecast_shortage is (None if free is None else peak > free)
    return {
        **status,
        "storage_estimate": estimate.model_dump(
            mode="json", exclude={"available_bytes", "forecast_shortage"}
        ),
    }


def assert_same_decisions_status(
    observed: dict[str, JsonValue], expected: dict[str, JsonValue], *, store: Path
) -> None:
    assert _with_stable_storage(observed, store) == _with_stable_storage(
        expected, store
    )
