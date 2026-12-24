"""Public console acceptance through the installed SDK environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_managed_live_preparation import home_store as home_store
from test_openai_lifecycle import production_spec


@pytest.mark.parametrize("comparative", [False, True])
def test_managed_live_console_saved_retry_and_result_views(
    home_store: Path, comparative: bool
) -> None:
    inputs = home_store / "input"
    inputs.mkdir()
    spec = production_spec(inputs, pairwise=comparative, explanations=False)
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
    )

    def run(
        *args: str, provider: bool = False, codes: tuple[int, ...] = (0,)
    ) -> dict[str, Any]:
        env = dict(environment)
        if provider:
            env["OPENAI_API_KEY"] = "G4_SYNTHETIC_KEY"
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

    prepared = run("runs", "prepare", "--config", str(config))["data"]
    assert prepared["generative_run"]["managed_live_retry"] is True
    assert not ledger.exists()
    run("runs", "start", "--max-new-requests", "1", provider=True, codes=(0, 3))
    before = run("results", "provenance", "--view", "original")["data"]["manifest"]
    inspected = run("runs", "live-retry", "--inspect")["data"]
    assert inspected["counts"]["eligible_pacing"]["physical"] == 1
    run("runs", "live-retry", provider=True)
    status = run("runs", "status")
    assert status["run_status"] == "completed"
    assert status["data"]["successful_results"] == status["data"]["planned_tasks"]
    run("runs", "live-retry", "--action", "outcome")
    run("runs", "live-retry")
    records = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2 and records[0] == records[1]
    after = run("results", "provenance", "--view", "original")["data"]["manifest"]
    combined = run("results", "provenance", "--view", "cumulative")["data"]["manifest"]
    for field in ("files", "result_high_water_mark", "usage_high_water_mark"):
        assert before[field] == after[field]
    reopened = run("results", "provenance", "--view", "original")["data"]["manifest"]
    assert reopened == after
    assert combined["result_high_water_mark"] > before["result_high_water_mark"]
