"""Public console acceptance through the installed SDK environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from test_anthropic_lifecycle import production_spec as anthropic_spec
from test_managed_live_preparation import home_store as home_store
from test_openai_lifecycle import production_spec

from judgmentllm.config import RunSpecV3
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.reasoning import ReasoningSpec


def case_console(
    home_store: Path, spec: RunSpecV3, *, case: str = ""
) -> tuple[Callable[..., dict[str, Any]], Path, Path]:

    config = home_store / "config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    ledger = home_store / "forwarded.jsonl"
    tests = Path(__file__).resolve().parent
    console = Path(sys.executable).parent / (
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    environment = {
        key: value
        for key in ("PATH", "LANG", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR")
        if (value := os.environ.get(key)) is not None
    }
    environment.update(
        HOME=str(home_store),
        USERPROFILE=str(home_store),
        PYTHONPATH=os.pathsep.join(
            (str(tests / "fixtures/managed_live_retry"), str(tests))
        ),
        G4_SYNTHETIC_CONFIG=str(config),
        G4_SYNTHETIC_LEDGER=str(ledger),
        G4_SYNTHETIC_CASE=case,
        GOOGLE_GENAI_HTTP_CLIENT="httpx",
    )

    def run(
        *args: str, provider: bool = False, codes: tuple[int, ...] = (0,)
    ) -> dict[str, Any]:
        env = dict(environment)
        if provider:
            key = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gemini": "GOOGLE_API_KEY",
            }[spec.provider]
            env[key] = "G4_SYNTHETIC_KEY"
        result = subprocess.run(
            [
                str(console),
                *args,
                "--run",
                "fixture",
                "--store",
                str(home_store / "catalog"),
                "--json",
            ],
            cwd=home_store,
            text=True,
            capture_output=True,
            env=env,
            timeout=30,
            check=False,
        )
        assert "Error in sitecustomize" not in result.stderr
        assert result.returncode in codes, (result.stdout, result.stderr)
        assert "G4_SYNTHETIC_KEY" not in result.stdout + result.stderr
        return json.loads(result.stdout)

    return run, config, ledger


def test_saved_preview_with_reasoning_needs_no_provider_key(home_store: Path) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, explanations=True)
    spec = spec.model_copy(
        update={
            "generation": spec.generation.model_copy(
                update={"reasoning": ReasoningSpec(effort="low")}
            )
        }
    )
    run, config, ledger = case_console(home_store, spec)
    run("runs", "prepare", "--config", str(config))
    preview = run("runs", "preview", "--item-id", "001")["data"]
    assert preview["availability"] == "exact"
    assert preview["requests"][0]["body"]["reasoning"]["effort"] == "low"
    assert not ledger.exists()


@pytest.mark.parametrize("comparative", [False, True])
def test_managed_live_console_saved_retry_and_result_views(
    home_store: Path, comparative: bool
) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, pairwise=comparative, explanations=False)
    run, config, ledger = case_console(home_store, spec)
    prepared = run("runs", "prepare", "--config", str(config))["data"]
    reference = prepared["generative_run"]
    assert reference["managed_live_retry"] is True
    identity = ("--pair-uid", "pair-0001") if comparative else ("--item-id", "001")
    seal = reference["source_manifest_sha256"]
    preview = run("runs", "preview", *identity, "--expected-seal", seal)["data"]
    assert preview["availability"] == "exact"
    assert preview["preparation_run_id"] == "fixture"
    (initial_request,) = preview["requests"]
    assert (
        bytes_digest(initial_request["prompt_text"].encode())
        == initial_request["prompt"]["sha256"]
    )
    bad_preview = run(
        "runs", "preview", *identity, "--expected-seal", "0" * 64, codes=(2,)
    )
    assert bad_preview["error"]["category"] == "validation"
    assert run("runs", "status")["data"]["generative_run"] == reference
    assert not ledger.exists()
    run("runs", "start", "--max-new-requests", "1", provider=True, codes=(0, 3))
    before = run("results", "provenance", "--view", "original")["data"]["manifest"]
    inspected = run("runs", "live-retry", "--inspect")["data"]
    assert inspected["counts"]["eligible_pacing"]["physical"] == 1
    selection: list[str] = []
    if not comparative:
        members = inspected["requests"][0]["members"]
        for member in members:
            selection.extend(("--assessment", member["item_id"], member["trait"]))
        split = [
            flag
            for member in members
            for flag in ("--item-id", member["item_id"], "--trait", member["trait"])
        ]
        assert (
            run("runs", "live-retry", "--inspect", *selection)["data"]
            == run("runs", "live-retry", "--inspect", *split)["data"]
        )
    run("runs", "live-retry", *selection, provider=True)
    status = run("runs", "status")
    assert status["run_status"] == "completed"
    assert status["data"]["successful_results"] == status["data"]["planned_tasks"]
    run("runs", "live-retry", "--action", "outcome")
    run("runs", "live-retry", *selection)
    records = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2 and records[0] == records[1]
    assert (
        bytes_digest(records[0]["body"].encode())
        == initial_request["payload"]["sha256"]
    )
    after = run("results", "provenance", "--view", "original")["data"]["manifest"]
    combined = run("results", "provenance", "--view", "cumulative")["data"]["manifest"]
    for field in ("files", "result_high_water_mark", "usage_high_water_mark"):
        assert before[field] == after[field]
    reopened = run("results", "provenance", "--view", "original")["data"]["manifest"]
    selected = run("results", "provenance", "--bundle-id", before["bundle_id"])
    assert selected["data"]["manifest"] == before
    assert selected["data"]["manifest"] != combined
    assert reopened == after
    assert combined["result_high_water_mark"] > before["result_high_water_mark"]


def test_saved_live_outcomes_can_read_earlier_disjoint_operations(
    home_store: Path,
) -> None:
    inputs = home_store / "input"
    spec = production_spec(inputs, explanations=False)
    with (inputs / "responses.jsonl").open("a", encoding="utf-8") as responses:
        responses.write('{"item_id":"002","text":"Second synthetic assessment."}\n')
    run, config, ledger = case_console(home_store, spec, case="pacing_each_request")
    run("runs", "prepare", "--config", str(config))
    run("runs", "start", provider=True, codes=(0, 3))

    first = run("runs", "live-retry", "--inspect", "--page-size", "1")["data"]
    assert first["counts"]["eligible_pacing"] == {"physical": 2, "scientific": 4}
    second = run(
        "runs",
        "live-retry",
        "--inspect",
        "--page-size",
        "1",
        "--cursor",
        first["cursor"],
    )["data"]
    assert len(first["requests"]) == len(second["requests"]) == 1
    assert first["counts"] == second["counts"] and second["cursor"] is None
    outcomes: list[dict[str, Any]] = []
    for action, page in zip(("retry", "new"), (first, second), strict=True):
        selector = home_store / f"{action}.jsonl"
        members = page["requests"][0]["members"]
        selector.write_text(
            "".join(
                json.dumps({field: member[field] for field in ("item_id", "trait")})
                + "\n"
                for member in members
            ),
            encoding="utf-8",
        )
        outcome = run(
            "runs",
            "live-retry",
            "--action",
            action,
            "--selection-file",
            str(selector),
            provider=True,
        )["data"]["operation"]
        assert not outcome["active"]
        assert outcome["attempt_states"] == {"normalized": 1}
        outcomes.append(outcome)
    before_reads = ledger.read_bytes()
    assert len(before_reads.splitlines()) == 4
    earlier, latest = outcomes
    assert earlier["operation_id"] != latest["operation_id"]
    assert (
        run("runs", "live-retry", "--action", "outcome")["data"]["operation"] == latest
    )
    assert (
        run(
            "runs",
            "live-retry",
            "--action",
            "outcome",
            "--operation-id",
            earlier["operation_id"],
        )["data"]["operation"]
        == earlier
    )
    missing = run(
        "runs",
        "live-retry",
        "--action",
        "outcome",
        "--operation-id",
        "../unknown",
        codes=(1, 2),
    )
    assert missing["error"]["category"] == "not_found"
    invalid = run(
        "runs", "live-retry", "--inspect", "--action", "outcome", codes=(1, 2)
    )
    assert invalid["error"]["category"] == "usage"
    assert ledger.read_bytes() == before_reads


@pytest.mark.parametrize(
    "case", ["terminal_conflict", "openai_conflict", "anthropic_conflict"]
)
def test_conflicting_provider_facts_never_open_retry(
    home_store: Path, case: str
) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = (
        anthropic_spec(inputs, explanations=False)
        if case == "anthropic_conflict"
        else production_spec(inputs, explanations=False)
    )
    run, config, ledger = case_console(home_store, spec, case=case)
    run("runs", "prepare", "--config", str(config), "--automatic-retry")
    run("runs", "start", "--max-new-requests", "1", provider=True, codes=(0, 3))
    inspected = run("runs", "live-retry", "--inspect")["data"]
    assert inspected["automatic_retry"] is True
    assert inspected["counts"]["failure_ineligible"]["physical"] == 1
    run("runs", "resume", provider=True, codes=(0, 3))
    explicit = run("runs", "live-retry", provider=True)["data"]["operation"]
    assert explicit["physical_count"] == 0
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


def test_provider_millisecond_delay_survives_reopen_and_cancel(
    home_store: Path,
) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, explanations=False)
    run, config, ledger = case_console(home_store, spec, case="milliseconds")
    prepared = run("runs", "prepare", "--config", str(config), "--automatic-retry")
    seal = prepared["data"]["generative_run"]["source_manifest_sha256"]
    run("runs", "start", "--max-new-requests", "1", provider=True, codes=(0, 3))
    basis = run("runs", "live-retry", "--inspect")["data"]["requests"][0]["disposition"]
    assert basis["reason"] == "eligible_pacing"
    assert basis["next_eligible_at"] is not None
    expired = run(
        "runs", "live-retry", "--deadline-seconds", "3", provider=True, codes=(1,)
    )
    assert "deadline elapsed" in expired["error"]["message"]
    waiting = run("runs", "live-retry", "--action", "outcome")["data"]["operation"]
    assert waiting["active"] and waiting["registered_unsent"] == 1
    run(
        "runs",
        "live-retry",
        "--action",
        "resume",
        "--deadline-seconds",
        "1",
        provider=True,
        codes=(1,),
    )
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1

    assert run("runs", "cancel")["run_status"] == "cancelled"
    assert run("runs", "cancel")["run_status"] == "cancelled"
    run("runs", "start", "--preparation-seal", seal, codes=(3,))
    run("runs", "resume", "--expected-seal", seal, codes=(3,))
    resumed = run("runs", "live-retry", "--action", "resume")["data"]["operation"]
    assert not resumed["active"] and resumed["registered_unsent"] == 0
    assert resumed["attempt_states"]["cancelled"] == 1
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("case", ["fresh", "uncertain"])
def test_managed_cancel_preserves_forwarded_certainty(
    home_store: Path, case: str
) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, explanations=False)
    run, config, ledger = case_console(home_store, spec, case=case)
    run("runs", "prepare", "--config", str(config), "--automatic-retry")
    if case == "uncertain":
        run("runs", "start", provider=True, codes=(0, 3))
    cancelled = run("runs", "cancel")
    assert cancelled["run_status"] == "cancelled"
    certainty = cancelled["data"]["submission_certainty"]
    assert certainty["unknown"] == (1 if case == "uncertain" else 0)
    resumed = run("runs", "resume", codes=(3,))
    assert resumed["data"]["submission_certainty"] == certainty
    assert ledger.is_file() == (case == "uncertain")
    if ledger.is_file():
        assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize(
    "case,cap,expected_creates,expected_results",
    [
        ("cache_successor", 2, 2, 2),
        ("cache_insufficient", 3, 2, 0),
        ("cache_limit", 1, 1, 0),
    ],
)
def test_installed_managed_gemini_prebind_successor(
    home_store: Path, case: str, cap: int, expected_creates: int, expected_results: int
) -> None:
    from durable_evidence_fixture import specification

    from judgmentllm.config import load_run_spec

    source = specification(home_store / "input", capture="full", explanations=False)
    document = json.loads(source.read_text(encoding="utf-8"))
    document.update(
        schema_version=3,
        provider="gemini",
        endpoint="models.generate_content",
        model="gemini-3.5-flash-lite",
    )
    document["execution"].update(
        mode="bulk_live", cache_policy="explicit", concurrency=1
    )
    document["prompt"].update(
        structured_output="native",
        native_mechanism="gemini.generate_content.response_json_schema",
        cache_breakpoints=[{"after": "assessment"}],
        gemini_cache_ttl_seconds=1800,
        gemini_cache_max_creates=cap,
    )
    with Path(document["input"]).open("a", encoding="utf-8") as responses:
        responses.write('{"item_id":"009","text":"Another invented response."}\n')
    source.write_text(json.dumps(document), encoding="utf-8")
    spec = load_run_spec(source)
    assert isinstance(spec, RunSpecV3)
    run, config, ledger = case_console(home_store, spec, case=case)
    run("runs", "prepare", "--config", str(config), "--automatic-retry")
    first = run("runs", "start", provider=True, codes=(1,))
    assert "lifetime" in first["error"]["message"]
    resume_codes = (0,) if expected_results else (1,)
    run("runs", "resume", provider=True, codes=resume_codes)
    resumed = run("runs", "resume", provider=True, codes=resume_codes)
    if case == "cache_insufficient":
        assert "successor" in resumed["error"]["message"]
    elif case == "cache_limit":
        assert "creation limit" in resumed["error"]["message"]
    status = run("runs", "status")["data"]
    assert status["gemini_cache_usage"]["create_intents"] == expected_creates
    assert status["gemini_cache_usage"]["confirmed_resources"] == expected_creates
    assert status["successful_results"] == (
        status["planned_tasks"] if expected_results else 0
    )
    forwards = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    creates = [row for row in forwards if row["path"] == "/v1beta/cachedContents"]
    generations = [row for row in forwards if row["path"].endswith(":generateContent")]
    assert len(creates) == expected_creates
    assert len(generations) == expected_results
    assert all(row["body"] == creates[0]["body"] for row in creates)
    assert all(
        json.loads(row["body"])["cachedContent"] == "cachedContents/g4-synthetic-2"
        for row in generations
    )
    eligibility = run("runs", "live-retry", "--inspect")["data"]
    assert not {"eligible_pacing", "eligible_terminal"} & set(eligibility["counts"])


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize("order", ["before", "after"])
def test_other_console_stops_managed_comparative_sends(
    home_store: Path, mode: Literal["live", "bulk_live"], order: str
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic, sleep

    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, pairwise=True, explanations=False)
    spec = spec.model_copy(
        update={
            "execution": spec.execution.model_copy(
                update={"mode": mode, "concurrency": 1}
            )
        }
    )
    run, config, ledger = case_console(home_store, spec, case="stop-" + order)
    prepared = run("runs", "prepare", "--config", str(config))["data"]
    seal = prepared["generative_run"]["source_manifest_sha256"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run,
            "runs",
            "start",
            "--preparation-seal",
            seal,
            provider=True,
            codes=(0, 3),
        )
        deadline = monotonic() + 15
        try:
            while not (home_store / "stop-ready").is_file():
                assert not future.done(), future.result()
                assert monotonic() < deadline
                sleep(0.02)
            rejected = run("runs", "cancel", "--expected-seal", "0" * 64, codes=(2,))
            assert rejected["error"]["category"] == "validation"
            stopped = run("runs", "cancel", "--expected-seal", seal)
            assert stopped["run_status"] == "cancelled"
            assert stopped["data"]["executor_active"] is True
        finally:
            (home_store / "stop-recorded").touch()
        future.result(timeout=25)
    final = run("runs", "status")["data"]
    assert final["unresolved_submissions"] == 0
    assert final["successful_results"] == int(order == "after")
    run("runs", "resume", "--expected-seal", seal, codes=(3,))
    lines = ledger.read_text().splitlines() if ledger.is_file() else []
    assert len(lines) == int(order == "after")
