"""The managed R action must cover the full offline witness partition."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

PLAN = runpy.run_path(str(Path(__file__).parents[1] / "ci/managed-r/shards.py"))
CAPABILITIES = [
    "managed-execution-controls-v1",
    "managed-native-batch-retry-v1",
    "bound-openai-independent-choice-v1",
    "generative-original-live-v1",
]


@pytest.mark.parametrize("package", ["rubricLLM", "pairwiseLLM"])
def test_partition_covers_original_families(package: str) -> None:
    plan: list[tuple[str, str]] = PLAN["witness_plan"](
        package,
        CAPABILITIES,
        require_batch_scheduling=True,
        require_public_generative=True,
    )
    expected = [
        "decisions",
        "messages",
        "scheduling-openai",
        "scheduling-anthropic",
        "scheduling-gemini",
        "controls-openai",
        "controls-anthropic",
        "controls-gemini",
    ]
    if package == "pairwiseLLM":
        expected.append("luna-choice")
    expected += [
        "retry-openai",
        "retry-anthropic",
        "retry-gemini",
        "retry-gemini-automatic",
        "generative",
    ]
    assert [name for name, _ in plan] == expected
    assert PLAN["selected"](plan, "all") == expected
    actual: list[str] = []
    for shard in PLAN["SHARDS"]:
        actual.extend(PLAN["selected"](plan, shard))
    assert sorted(actual) == sorted(expected)
    with pytest.raises(ValueError):
        PLAN["selected"](plan, "not-a-shard")


def test_historical_plan_preserves_base_witnesses() -> None:
    assert PLAN["witness_plan"](
        "rubricLLM", [], require_batch_scheduling=False, require_public_generative=False
    ) == [("decisions", "base"), ("messages", "base")]
    with pytest.raises(RuntimeError):
        PLAN["witness_plan"](
            "rubricLLM",
            [],
            require_batch_scheduling=False,
            require_public_generative=True,
        )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "duplicate",
        "wrong-head",
        "wrong-backend",
        "wrong-capabilities",
        "incomplete",
        "unexpected",
    ],
)
def test_receipts_fail_closed(tmp_path: Path, fault: str | None) -> None:
    package = "pairwiseLLM"
    plan = PLAN["witness_plan"](
        package,
        CAPABILITIES,
        require_batch_scheduling=True,
        require_public_generative=True,
    )
    for shard in PLAN["SHARDS"]:
        if fault == "missing" and shard == "base":
            continue
        receipt: dict[str, Any] = {
            "package": package,
            "r_commit": "a" * 40,
            "backend_commit": "b" * 40,
            "capabilities": CAPABILITIES,
            "shard": shard,
            "completed": PLAN["selected"](plan, shard),
        }
        if shard == "base":
            if fault == "duplicate":
                receipt["shard"] = "openai"
            elif fault == "wrong-head":
                receipt["r_commit"] = "c" * 40
            elif fault == "wrong-backend":
                receipt["backend_commit"] = "c" * 40
            elif fault == "wrong-capabilities":
                receipt["capabilities"] = ["generative-original-live-v1"]
            elif fault == "incomplete":
                receipt["completed"] = ["decisions"]
            elif fault == "unexpected":
                receipt["completed"].append("unknown")
        dest = tmp_path / shard
        dest.mkdir()
        (dest / "witness-receipt.json").write_text(json.dumps(receipt))
    if fault is None:
        PLAN["verify_receipts"](tmp_path, "a" * 40, package, "b" * 40)
    else:
        with pytest.raises(ValueError):
            PLAN["verify_receipts"](tmp_path, "a" * 40, package, "b" * 40)


@pytest.mark.parametrize("controls", [False, True])
def test_provider_partition_preserves_all_scheduling_episodes(controls: bool) -> None:
    providers = ("openai", "anthropic", "gemini")
    if controls:
        expected = [
            (provider, False, control)
            for provider in providers
            for control in ("local-stop", "provider-cancel")
        ]
        expected += [
            ("openai", False, "uncertain-stop"),
            ("anthropic", False, "uncertain-stop"),
        ]
    else:
        expected = [(provider, False, None) for provider in providers] + [
            ("anthropic", True, None)
        ]
    assert PLAN["scheduling_cases"](None, controls) == expected
    actual = [
        case
        for provider in providers
        for case in PLAN["scheduling_cases"](provider, controls)
    ]
    assert set(actual) == set(expected) and len(actual) == len(expected)
