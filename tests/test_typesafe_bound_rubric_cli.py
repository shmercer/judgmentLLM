"""Exercise bound Jev rubric work and verified cuts through the installed console."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_decisions_installed_parity import (
    _check_study_wire,  # pyright: ignore[reportPrivateUsage]
    _original_study,  # pyright: ignore[reportPrivateUsage]
    _rows,  # pyright: ignore[reportPrivateUsage]
)
from test_gemini_bound_rubric_cli import (
    _execution_rows,  # pyright: ignore[reportPrivateUsage]
    handoff_files,
)
from test_typesafe_decisions_processes import HOOK, cli, config_path, control

from judgmentllm.config import RunSpecV4
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.repository import ReadOnlyRepository

RUN = ("--run", "001")
KEY = "synthetic-jev-key"
LINUX = pytest.mark.skipif(
    sys.platform != "linux", reason="Decisions handoff requires Linux"
)


def _prepare(
    root: Path,
    mode: str,
    grouped: bool,
    *,
    lose_reply: bool = False,
    capture: str = "full",
) -> tuple[RunSpecV4, dict[str, str], str, tuple[str, ...], str]:
    root.mkdir(exist_ok=True)
    base, essay, context, _ = _original_study(
        root, "typesafe", "systemone", "jev-1.14.0"
    )
    spec = RunSpecV4.model_validate(
        base.model_dump(mode="json", exclude_unset=True)
        | {
            "account_scope": "synthetic-study",
            "capture": capture,
            "execution": {
                "concurrency": 1,
                "mode": mode,
                "request_grouping": {"mode": "auto", "max_questions_per_request": 12}
                if grouped
                else {"mode": "single"},
            },
        }
    )
    identity = control(
        cli(root, "runs", "prepare-identity", *RUN, deny_credentials=True)
    )
    saved = ("--preparation-identity", identity["data"]["preparation_identity"])
    prepared = cli(
        root,
        "runs",
        "prepare",
        *RUN,
        *saved,
        "--config",
        config_path(root, spec),
        fault="after_preparation_seal" if lose_reply else "",
        deny_credentials=True,
    )
    if lose_reply:
        assert prepared.returncode == 79 and prepared.stdout == ""
        prepared = cli(root, "runs", "status", *RUN, deny_credentials=True)
    status = control(prepared)
    proof = control(
        cli(root, "runs", "preparation-proof", *RUN, *saved, deny_credentials=True)
    )
    seal = proof["data"]["source_manifest_sha256"]
    assert status["run_id"] == proof["run_id"] == "001"
    assert proof["data"]["preparation_identity"] == saved[-1]
    assert status["data"]["preparation"]["source_manifest_sha256"] == seal
    manifest = Path(proof["artifacts"]["manifest"]).read_bytes()
    assert bytes_digest(manifest) == seal
    binding = json.loads(manifest)["production_context"]
    assert binding["credential_source"] == "TYPESAFE_API_KEY"
    assert binding["account_scope"] == "synthetic-study"
    assert status["run_status"] == "submitted"
    assert status["data"]["planned_tasks"] == 12
    assert status["data"]["planned_requests"] == (1 if grouped else 12)
    assert status["data"]["decisions"]["known_invocations"] == 0
    assert not (root / "forwards").exists()
    return spec, essay, context, (*RUN, "--preparation-seal", seal), saved[-1]


def _refused(
    proc: subprocess.CompletedProcess[str], *, error: str | None = None
) -> None:
    reply = json.loads(proc.stdout)
    assert proc.returncode in {1, 2} and reply["status"] == "error", reply
    if reply["command"].startswith("results "):
        assert reply["artifacts"] == {}
    if error is not None:
        assert reply["error"]["category"] == error


def _publish(root: Path, seal: str) -> tuple[dict[str, Any], dict[str, Path]]:
    store = root / "store"
    before = _execution_rows(store)
    reply = control(
        cli(root, "results", "publish-decisions", *RUN, deny_credentials=True)
    )
    assert _execution_rows(store) == before
    receipt, files = handoff_files(reply, handoff_version=4, physical_version=3)
    assert receipt["source_manifest_sha256"] == seal
    before_open = snapshot(store)
    reopened = control(
        cli(
            root,
            "results",
            "open-decisions",
            *RUN,
            "--handoff-sha256",
            reply["data"]["handoff_sha256"],
            deny_credentials=True,
        )
    )
    assert reopened == reply | {"command": "results open-decisions"}
    assert snapshot(store) == before_open
    return reply, files


@LINUX
@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_jev_study_scores(tmp_path: Path, mode: str, grouped: bool) -> None:
    spec, essay, context, start, _ = _prepare(tmp_path, mode, grouped)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as registry:
        initial_ids = {attempt.attempt_id for attempt in registry.iter_attempts("001")}
    scored = control(
        cli(
            tmp_path, "runs", "start", *start, key=KEY, response="bound_score_precision"
        )
    )
    assert (
        scored["run_status"] == "completed"
        and scored["data"]["successful_results"] == 12
    )
    count = 1 if grouped else 12
    wire = _rows(tmp_path / "wire.jsonl")
    traits = _check_study_wire(
        wire, spec, essay["text"], context, [12] if grouped else [1] * 12
    )
    rounded_keys = {row["keys"][0] for row in wire}
    repeated = control(cli(tmp_path, "runs", "start", *start, deny_credentials=True))
    assert repeated["data"]["attempts"] == count
    assert len(_rows(tmp_path / "wire.jsonl")) == count
    assert (tmp_path / "forwards").read_text().splitlines() == ["systemone"] * count
    _, files = _publish(tmp_path, start[-1])
    results, questions, physical = (
        _rows(files[name]) for name in ("results", "questions.jsonl", "physical.jsonl")
    )
    assert len(results) == len(questions) == 12 and len(physical) == count
    assert {row["identity"]["attempt_id"] for row in physical} == initial_ids
    by_task = {row["question"]["task_id"]: row for row in questions}
    by_attempt = {row["identity"]["attempt_id"]: row for row in physical}
    for result in results:
        row = by_task[result["task_id"]]
        question, identity = row["question"], row["identity"]
        assert result["schema_version"] == row["question_provenance_version"] == 1
        assert result["item_id"] == row["source_record_id"] == "essay_demo_001"
        assert result["trait_id"] == question["trait_id"] == traits[question["key"]]
        assert (
            result["resolved_levels"]
            == question["scale_mapping"]
            == [{"label": str(i), "numeric_value": i} for i in range(3)]
        )
        assert all(
            result[key] == identity[key]
            for key in ("run_id", "request_uid", "attempt_id")
        )
        assert by_attempt[identity["attempt_id"]]["identity"] == identity
        assert row["whole_response_valid"] is True
        assert (
            row["answer"]["key"] == question["key"]
            and row["answer"]["answer_type"] == "score"
        )
        rounded = question["key"] in rounded_keys
        assert result["provider_expected_index"] == (1.95 if rounded else 1.55)
        assert (
            result["expected_value"]
            == result["primary_score"]
            == pytest.approx(1.96 if rounded else 1.55)
        )
        assert result["primary_score_kind"] == "expected"
        assert (
            result["modal_category_label"] == "2"
            and result["modal_numeric_category_value"] == 2
        )
        assert [
            (p["level_label"], p["probability"]) for p in result["probabilities"]
        ] == list(
            zip(
                "012", [0.01, 0.02, 0.97] if rounded else [0.1, 0.25, 0.65], strict=True
            )
        )
        assert result["confidence"] == 0.8
        assert (
            result["category_label"]
            is result["input_tokens"]
            is result["output_tokens"]
            is None
        )
    observation_ids: set[str] = set()
    for row in physical:
        usage, identity = row["selected_usage"], row["identity"]
        assert row["physical_provenance_version"] == 3 and row["state"] == "resolved"
        assert row["complete_response_evidence"]["acceptance_evidence_version"] == 3
        assert (
            row["validation"]["original_sha256"]
            == row["complete_response_evidence"]["response_sha256"]
        )
        assert usage["observation_id"] == row["observation_id"]
        observation_ids.add(row["observation_id"])
        assert all(
            usage[key] == identity[key]
            for key in ("run_id", "request_uid", "attempt_id", "submission_id")
        )
        assert usage["input_tokens"] == 120
        assert (
            usage["output_tokens"]
            is usage["reported_cost"]
            is usage["estimated_cost"]
            is None
        )
        assert (row.get("reservation") is not None) == (mode == "bulk_live")
    assert len(observation_ids) == count
    with ReadOnlyRepository(store) as registry:
        assert registry.usage_high_water_mark("001") == count


@LINUX
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_jev_recovers_untouched_work_after_lost_reply(
    tmp_path: Path, mode: str
) -> None:
    _, _, _, start, identity = _prepare(tmp_path, mode, False, lose_reply=True)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as registry:
        initial_ids = [a.attempt_id for a in registry.iter_attempts("001")]
    dead = cli(tmp_path, "runs", "start", *start, key=KEY, fault="forward")
    assert dead.returncode == 79 and dead.stdout == ""
    recovered = control(cli(tmp_path, "runs", "start", *start, key=KEY))
    assert recovered["data"]["successful_results"] == 11
    assert recovered["data"]["unresolved_submissions"] == 1
    assert recovered["data"]["attempts"] == 12
    proof = control(
        cli(
            tmp_path,
            "runs",
            "preparation-proof",
            *RUN,
            "--preparation-identity",
            identity,
            deny_credentials=True,
        )
    )
    assert proof["data"]["source_manifest_sha256"] == start[-1]
    repeated = control(cli(tmp_path, "runs", "start", *start, deny_credentials=True))
    assert repeated["data"]["unresolved_submissions"] == 1
    with ReadOnlyRepository(store) as registry:
        attempts = list(registry.iter_attempts("001"))
        assert [a.attempt_id for a in attempts] == initial_ids
        assert [a.state for a in attempts] == ["uncertain"] + ["normalized"] * 11
        assert registry.usage_high_water_mark("001") == 11
    _refused(cli(tmp_path, "results", "publish-decisions", *RUN, deny_credentials=True))
    assert len((tmp_path / "forwards").read_text().splitlines()) == 12


@LINUX
@pytest.mark.parametrize(
    "response", ["rejection", "conflicting_rejection", "overloaded"]
)
def test_bound_jev_rejections_require_definitive_route_evidence(
    tmp_path: Path, response: str
) -> None:
    _, _, _, start, _ = _prepare(tmp_path, "bulk_live", True)
    scored = control(cli(tmp_path, "runs", "start", *start, key=KEY, response=response))
    repeated = control(cli(tmp_path, "runs", "start", *start, deny_credentials=True))
    assert scored["data"]["attempts"] == repeated["data"]["attempts"] == 1
    assert (tmp_path / "forwards").read_text().splitlines() == ["systemone"]
    if response != "rejection":
        assert repeated["data"]["unresolved_submissions"] == 1
        _refused(
            cli(tmp_path, "results", "publish-decisions", *RUN, deny_credentials=True)
        )
        return
    _, files = _publish(tmp_path, start[-1])
    (physical,) = _rows(files["physical.jsonl"])
    rejection = physical["rejection"]
    assert (rejection["http_status"], rejection["reason"]) == (
        400,
        "max_tokens_exceeded",
    )
    assert physical["observation_id"] is physical["complete_response_evidence"] is None
    assert physical["selected_usage"]["input_tokens"] is None
    assert all(
        row["error_kind"] == "transport_not_submitted"
        for row in _rows(files["results"])
    )
    assert all(row["answer"] is None for row in _rows(files["questions.jsonl"]))


@LINUX
def test_bound_jev_checks_identity_and_keeps_partial_receipt(tmp_path: Path) -> None:
    _, _, _, start, identity = _prepare(tmp_path, "live", True)
    store = tmp_path / "store"
    copied = tmp_path / "copied"
    shutil.copytree(store, copied)
    before = snapshot(store)
    _refused(
        cli(
            tmp_path,
            "runs",
            "preparation-proof",
            *RUN,
            "--preparation-identity",
            identity.rsplit(".", 1)[0] + "." + "0" * 64,
            deny_credentials=True,
        )
    )
    _refused(
        cli(tmp_path, "runs", "start", *RUN, deny_credentials=True), error="validation"
    )
    _refused(cli(tmp_path, "resume", *RUN, deny_credentials=True), error="validation")
    _refused(
        cli(tmp_path, "runs", "start", *start[:-1], "0" * 64, deny_credentials=True),
        error="validation",
    )
    _refused(
        cli(tmp_path, "runs", "start", *start, store=copied, deny_credentials=True)
    )
    assert snapshot(store) == before
    prompt = tmp_path / "question.txt"
    original = prompt.read_bytes()
    prompt.write_bytes(original + b"Changed")
    _refused(cli(tmp_path, "runs", "start", *start, deny_credentials=True))
    # Use a fresh preparation for recovery with unchanged originals.
    assert not (tmp_path / "forwards").exists()

    root = tmp_path / "partial"
    _, _, _, start, _ = _prepare(root, "live", True)
    crash = cli(
        root,
        "runs",
        "start",
        *start,
        key=KEY,
        fault="after_evidence_receipt",
        response="bound_filtered_score_precision",
    )
    assert crash.returncode == 79 and crash.stdout == ""
    recovered = control(cli(root, "runs", "start", *start, deny_credentials=True))
    assert recovered["data"]["successful_results"] == 11
    _refused(
        cli(
            root,
            "resume",
            *RUN,
            "--retry-task",
            "any",
            "--retry-id",
            "retry-001",
            deny_credentials=True,
        ),
        error="retry_account_unverified",
    )
    reply, files = _publish(root, start[-1])
    failed = [row for row in _rows(files["results"]) if row["status"] != "complete"]
    assert len(failed) == 1 and failed[0]["status"] == "invalid"
    assert (
        failed[0]["confidence"]
        is failed[0]["probabilities"]
        is failed[0]["provider_expected_index"]
        is None
    )
    assert (root / "forwards").read_text().splitlines() == ["systemone"]
    pin = reply["data"]["handoff_sha256"]
    opened = ("results", "open-decisions", *RUN, "--handoff-sha256")
    _refused(cli(root, *opened, "0" * 64, deny_credentials=True))
    copied_cut = tmp_path / "copied-cut"
    shutil.copytree(root / "store", copied_cut)
    _refused(cli(root, *opened, pin, store=copied_cut, deny_credentials=True))
    physical = files["physical.jsonl"]
    physical.write_bytes(physical.read_bytes()[:-1])
    _refused(cli(root, *opened, pin, deny_credentials=True))


@LINUX
@pytest.mark.r_interop
@pytest.mark.serial
def test_bound_jev_handoffs_in_actual_r(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required for strict local Jev R acceptance"
    cases: list[dict[str, Any]] = []
    for mode in ("live", "bulk_live"):
        for grouped in (True, False):
            root = tmp_path / f"{mode}-{grouped}"
            partial = grouped and mode == "live"
            _, _, _, start, _ = _prepare(root, mode, grouped, capture="minimal")
            control(
                cli(
                    root,
                    "runs",
                    "start",
                    *start,
                    key=KEY,
                    response="filtered_score_precision"
                    if partial
                    else "score_precision",
                )
            )
            report, _ = _publish(root, start[-1])
            cases.append(
                dict(
                    store=str(root / "store"),
                    fixture_root=str(root),
                    seal=start[-1],
                    pin=report["data"]["handoff_sha256"],
                    mode=mode,
                    grouped=grouped,
                    complete=11 if partial else 12,
                )
            )
    spec = tmp_path / "cases.json"
    spec.write_text(json.dumps(cases), encoding="utf-8")
    before = snapshot(tmp_path)
    checked = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(HOOK / "bound_interop.R"),
            str(spec),
            str(Path(sys.executable).with_name("judgmentllm")),
        ],
        env={
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": str(HOOK),
            "PYTHONDONTWRITEBYTECODE": "1",
            "JUDGMENTLLM_R_STRICT": "1",
            "JLLM_TYPESAFE_FIXTURE_FAULT": "",
            "JLLM_TYPESAFE_FIXTURE_RESPONSE": "clean",
            "JLLM_TYPESAFE_FIXTURE_DENY_CREDENTIALS": "1",
            **{
                key: os.environ[key]
                for key in ("PATH", "R_LIBS_USER")
                if key in os.environ
            },
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
    assert "Bound Jev Decisions interoperability passed" in checked.stdout
    assert snapshot(tmp_path) == before
