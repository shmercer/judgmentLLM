"""Run the installed Batch lesson with the existing isolated managed-R fixture."""

from __future__ import annotations

import csv
import json
import os
import runpy
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[2]


def main() -> None:
    case, directory = sys.argv[1:]
    assert case in {"combined", "terminal", "uncertain", "comparative-terminal"}
    # Run with an inherited IP socket deny rule. The fixture also intercepts
    # all SDK requests and supplies only invented states and accounting.
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family):
                raise AssertionError("Batch lesson requires inherited IP socket isolation")
        except PermissionError:
            pass

    root = Path(directory).resolve()
    root.mkdir(mode=0o700)
    provider = "gemini" if case.endswith("terminal") else "openai"
    (root / "scheduled-provider").write_text(provider, encoding="ascii")
    console = root / "judgmentllm"
    real_console = Path(sys.executable).with_name("judgmentllm")
    assert real_console.is_file()
    command = shlex.join(
        [
            sys.executable, "-IB", str(SOURCE / "ci/managed-r/fixture.py"),
            str(real_console), str(SOURCE), str(root), "batch-scheduling",
        ]
    )
    console.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    console.chmod(0o700)
    fixture = runpy.run_path(str(SOURCE / "scripts" / f"{provider}_batch_fixture.py"))
    service: Any = fixture["Service"](root if provider == "gemini" else root / "service.sqlite")
    if provider == "gemini":
        for name, value in {
            "study_prepare": True,
            "study_pure_success": True,
            "configured_media_chunks": True,
            "shards": 2,
            "model": "models/gemini-3.5-flash-lite",
            "pairwise": case == "comparative-terminal",
            "study_terminal_state": "BATCH_STATE_FAILED",
        }.items():
            service.set(name, value)
        events = service.calls
        key = {"GOOGLE_API_KEY": "synthetic-gemini-developer-original"}
    else:
        service.set("initial_status", "expired")
        service.set("scheduling_output", json.dumps({"scores": [
            {"trait_id": "reason", "category_label": "Specific", "explanation": "Synthetic reason."}
        ]}))
        if case == "combined":
            (root / "native-batch-retry").touch()
        else:
            (root / "lose-first-create").touch()
        events = service.events
        key = {"OPENAI_API_KEY": "synthetic-batch-key"}

    env = {
        "HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath,
        "R_LIBS": os.environ["R_LIBS"], "MANAGED_R_CONSOLE": str(console),
    }

    def phase(name: str, *, simulated_provider: bool = False) -> None:
        subprocess.run(
            [
                "Rscript", "--vanilla", str(SOURCE / "scripts/r-release/verify-batch-lesson.R"),
                case, name,
            ],
            cwd=root,
            env=dict(env, **key) if simulated_provider else env,
            check=True,
            timeout=240,
        )

    phase("prepare")
    assert not events()
    phase("submit", simulated_provider=True)
    phase("collect", simulated_provider=case != "uncertain")
    if case == "combined":
        phase("retry", simulated_provider=True)
    before = events()
    if case.endswith("terminal"):
        study = "footbridge-comparison-study" if case == "comparative-terminal" else "footbridge-rubric-study"
        with (root / study / "prepared-runs.csv").open(newline="", encoding="utf-8") as stream:
            (entry,) = csv.DictReader(stream)
        named = subprocess.check_output(
            [
                str(console), "results", "provenance", "--run", entry["run_id"],
                "--store", entry["reference"], "--json",
            ],
            cwd=root,
            env=env,
            text=True,
            timeout=90,
        )
        bundle = json.loads(named)["data"]["manifest"]["bundle_id"]
        (root / "terminal-cut.txt").write_text(bundle + "\n", encoding="ascii")
        phase("select-terminal")
    phase("reopen")
    assert events() == before, "Exact reopening contacted the simulated provider"
    print("PASS verified Batch lesson", case, flush=True)


if __name__ == "__main__":
    main()
