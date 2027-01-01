"""Disjoint, complete managed-R witness families and aggregate receipts."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROVIDERS = ("openai", "anthropic", "gemini")
SHARDS = ("base", *PROVIDERS, "generative")


def witness_plan(
    package: str,
    capabilities: list[str],
    *,
    require_batch_scheduling: bool,
    require_public_generative: bool,
) -> list[tuple[str, str]]:
    """Return the original full ordered family plan with each family's shard."""
    plan = [("decisions", "base"), ("messages", "base")]
    if require_batch_scheduling:
        plan.extend((f"scheduling-{p}", p) for p in PROVIDERS)
    if "managed-execution-controls-v1" in capabilities:
        plan.extend((f"controls-{p}", p) for p in PROVIDERS)
    if (
        package == "pairwiseLLM"
        and "bound-openai-independent-choice-v1" in capabilities
    ):
        plan.append(("luna-choice", "base"))
    if "managed-native-batch-retry-v1" in capabilities:
        plan.extend((f"retry-{p}", p) for p in PROVIDERS)
        plan.append(("retry-gemini-automatic", "gemini"))
    if "generative-original-live-v1" in capabilities:
        plan.append(("generative", "generative"))
    elif require_public_generative:
        raise RuntimeError(
            "The installed common backend lacks public generative saved-run execution."
        )
    return plan


def scheduling_cases(
    provider_filter: str | None, execution_controls: bool
) -> list[tuple[str, bool, str | None]]:
    """Keep each provider's complete scheduling and control episodes together."""
    chosen = [provider for provider in PROVIDERS if provider_filter in (None, provider)]
    if not chosen:
        raise ValueError(f"Unknown Batch provider filter: {provider_filter}")
    if execution_controls:
        controls: list[tuple[str, bool, str | None]] = [
            (provider, False, control)
            for provider in chosen
            for control in ("local-stop", "provider-cancel")
        ]
        controls.extend(
            (provider, False, "uncertain-stop")
            for provider in ("openai", "anthropic")
            if provider in chosen
        )
        return controls
    cases: list[tuple[str, bool, str | None]] = [
        (provider, False, None) for provider in chosen
    ]
    if "anthropic" in chosen:
        cases.append(("anthropic", True, None))
    return cases


def selected(plan: list[tuple[str, str]], shard: str) -> list[str]:
    if shard != "all" and shard not in SHARDS:
        raise ValueError(f"Unknown managed R witness shard: {shard}")
    result = [name for name, lane in plan if shard == "all" or lane == shard]
    if not result:
        raise ValueError(f"Empty managed R witness shard: {shard}")
    return result


def verify_receipts(
    directory: Path, expected_head: str, package: str, expected_backend: str
) -> None:
    """Require exactly one complete receipt for every shard of the same plan."""
    receipts: list[dict[str, Any]] = [
        json.loads(path.read_text()) for path in directory.rglob("witness-receipt.json")
    ]
    if Counter(r["shard"] for r in receipts) != Counter(SHARDS):
        raise ValueError("Missing, duplicate or unknown managed R shard receipt")
    first = receipts[0]
    if not first["backend_commit"] or not first["capabilities"]:
        raise ValueError("Missing backend identity or capabilities")
    plan = witness_plan(
        package,
        first["capabilities"],
        require_batch_scheduling=True,
        require_public_generative=True,
    )
    for r in receipts:
        if (
            r["package"] != package
            or r["r_commit"] != expected_head
            or r["backend_commit"] != expected_backend
            or r["capabilities"] != first["capabilities"]
            or r["completed"] != selected(plan, r["shard"])
        ):
            raise ValueError(
                f"Inconsistent or incomplete managed R receipt: {r['shard']}"
            )
    if Counter(name for r in receipts for name in r["completed"]) != Counter(
        name for name, _ in plan
    ):
        raise ValueError("Managed R shard union differs from full plan")
    print(
        f"Verified all {len(receipts)} managed R shards at {expected_head}: {len(plan)} witness families"
    )


if __name__ == "__main__":
    verify_receipts(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
