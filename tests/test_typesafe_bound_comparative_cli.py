"""Exercise independent bound Jev Choice through the installed CLI."""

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
from test_decisions_contracts import pair_spec
from test_gemini_bound_rubric_cli import (
    _execution_rows,  # pyright: ignore[reportPrivateUsage]
    handoff_files,
)
from test_typesafe_bound_rubric_cli import KEY, RUN
from test_typesafe_decisions import jev_spec
from test_typesafe_decisions_processes import HOOK, cli, config_path, control

from judgmentllm.persistence.hashing import bytes_digest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Decisions handoff requires Linux"
)


def _offline(root: Path, *args: str) -> dict[str, Any]:
    proc = cli(root, *args, deny_credentials=True)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    return control(proc)


def _refusal(root: Path, *args: str) -> None:
    proc = cli(root, *args, deny_credentials=True)
    assert proc.returncode in {1, 2}, (proc.stdout, proc.stderr)
    reply = json.loads(proc.stdout)
    assert reply["status"] == "error"
    if args[0] == "results":
        assert reply["artifacts"] == {}


def _choice_config(root: Path, capture: str) -> Path:
    base = pair_spec(root / "input", seed=42)
    assert base.pair_presentations is not None
    source = base.pair_presentations.path
    schedule = json.loads(source.read_bytes())
    schedule["schedule"]["repetitions"] = 1
    source.write_text(json.dumps(schedule) + "\n")
    return Path(
        config_path(
            root,
            jev_spec(
                base,
                capture=capture,
                execution={
                    "mode": "live",
                    "request_grouping": {"mode": "single"},
                    "concurrency": 1,
                },
            ),
        )
    )


def _prepare(root: Path, capture: str) -> tuple[str, list[dict[str, Any]]]:
    path = _choice_config(root, capture)
    config = str(path)
    plan = _offline(root, "plan", "--config", config, "--preparation-binding")
    binding = plan["data"]["preparation_binding"]
    assert binding == {
        "binding_version": 1,
        "provider": "typesafe",
        "endpoint": "systemone",
        "config_sha256": bytes_digest(path.read_bytes()),
    }
    prepare = (
        "runs",
        "prepare",
        *RUN,
        "--config",
        config,
        "--expect-provider",
        "typesafe",
        "--expect-endpoint",
        "systemone",
        "--expect-config-sha256",
        binding["config_sha256"],
    )
    _refusal(root, *prepare)
    issued = _offline(root, "runs", "prepare-identity", *RUN)
    saved = ("--preparation-identity", issued["data"]["preparation_identity"])
    prepared = _offline(root, *prepare, *saved)
    proof = _offline(root, "runs", "preparation-proof", *RUN, *saved)
    seal = proof["data"]["source_manifest_sha256"]
    raw = Path(proof["artifacts"]["manifest"]).read_bytes()
    manifest = json.loads(raw)
    assert (
        bytes_digest(raw)
        == prepared["data"]["preparation"]["source_manifest_sha256"]
        == seal
    )
    assert (manifest["schema_version"], manifest["generation"]["model"]) == (
        10,
        "jev-1.14.0",
    )
    assert manifest["preparation_identity"] == saved[-1]
    assert manifest["production_context"]["credential_source"] == "TYPESAFE_API_KEY"
    assert (
        prepared["data"]["planned_tasks"] == prepared["data"]["planned_requests"] == 6
    )
    report = _offline(root, "results", "provenance", *RUN, "--include-occurrences")
    assert report["data"]["manifest"]["source_manifest_sha256"] == seal
    run_dir = Path(proof["artifacts"]["manifest"]).parent
    occurrence_file = report["data"]["manifest"]["files"][-1]["artifact"]
    planned = _rows(run_dir / occurrence_file["relative_path"])
    assert len({row["identity"]["attempt_id"] for row in planned}) == 6
    assert [row["pair"]["presented_order"] for row in planned] == [
        ["001", "002"]
    ] * 3 + [["002", "001"]] * 3
    assert not (root / "forwards").exists()
    return seal, planned


def test_bound_jev_choice_scope_refuses_before_reserving_run(tmp_path: Path) -> None:
    config = _choice_config(tmp_path, "minimal")
    original = config.read_bytes()
    issued = _offline(tmp_path, "runs", "prepare-identity", *RUN)
    prepare = (
        "runs",
        "prepare",
        *RUN,
        "--config",
        str(config),
        "--preparation-identity",
        issued["data"]["preparation_identity"],
    )
    for grouping, mode in ((None, "live"), ("auto", "live"), ("single", "bulk_live")):
        spec = json.loads(original)
        spec["execution"]["mode"] = mode
        if grouping is None:
            del spec["execution"]["request_grouping"]
        else:
            spec["execution"]["request_grouping"]["mode"] = grouping
        config.write_text(json.dumps(spec))
        _refusal(tmp_path, *prepare)
        assert not (tmp_path / "store" / "runs").exists()
        assert not (tmp_path / "forwards").exists()

    for field, value in (("model", "jev-1.14.1"), ("strict_capabilities", True)):
        config.write_text(json.dumps(json.loads(original) | {field: value}))
        _refusal(tmp_path, *prepare)
        assert not (tmp_path / "store" / "runs").exists()


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _settle(
    root: Path, capture: str
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    seal, planned = _prepare(root, capture)
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    publish = ("results", "publish-decisions", *RUN)
    before = snapshot(root / "store")
    _refusal(root, "runs", "start", *RUN)
    _refusal(root, *start[:-1], "0" * 64)
    _refusal(root, "resume", *RUN)
    assert snapshot(root / "store") == before
    state = _execution_rows(root / "store")
    _refusal(root, *publish)
    assert _execution_rows(root / "store") == state
    scenario = "bound_choice_confidence"
    lost = cli(root, *start, response=scenario, key=KEY, fault="before_final_status")
    assert lost.returncode == 79 and lost.stdout == ""
    _refusal(root, *publish)
    scored = cli(root, *start, deny_credentials=True)
    assert scored.returncode == 3, (scored.stdout, scored.stderr)
    data = control(scored)["data"]
    assert data["results"] == data["attempts"] == 6
    assert data["successful_results"] == 2 and data["unresolved_submissions"] == 0
    assert data["decisions"]["known_invocations"] == 6
    assert data["decisions"]["input_tokens"] == 732
    assert control(cli(root, *start, deny_credentials=True))["data"]["attempts"] == 6
    assert (root / "forwards").read_text().splitlines() == ["systemone"] * 6
    wire = _rows(root / "wire.jsonl")
    assert [r["keys"] for r in wire] == [[r["question_key"]] for r in planned]
    assert all(r["body"]["model"] == "jev-1.14.0" for r in wire)
    state = _execution_rows(root / "store")
    publication = _offline(root, *publish)
    assert _execution_rows(root / "store") == state
    return seal, planned, publication


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_bound_jev_choice_public_cut(tmp_path: Path, capture: str) -> None:
    seal, planned, published = _settle(tmp_path, capture)
    pin = published["data"]["handoff_sha256"]
    receipt, files = handoff_files(
        published, handoff_version=2, physical_version=3, provenance_version=5
    )
    assert receipt["source_manifest_sha256"] == seal
    assert receipt["result_rows"] == receipt["usage_high_water_mark"] == 6
    assert _rows(files["occurrences.jsonl"]) == planned
    results = {r["task_id"]: r for r in _rows(files["results"])}
    for occurrence, question, call in zip(
        planned,
        _rows(files["questions.jsonl"]),
        _rows(files["physical.jsonl"]),
        strict=True,
    ):
        identity = occurrence["identity"]
        result = results[occurrence["task_id"]]
        assert identity == question["identity"] == call["identity"]
        assert all(
            result[k] == identity[k] for k in ("run_id", "request_uid", "attempt_id")
        )
        assert all(result[k] == v for k, v in occurrence["pair"].items())
        assert result["original_order"] == ["001", "002"]
        assert result["input_tokens"] is result["output_tokens"] is None
        usage = call["selected_usage"]
        assert usage["submission_id"] == identity["submission_id"]
        assert (
            usage["observation_id"]
            == call["observation_id"]
            == question["observation_id"]
        )
        assert usage["input_tokens"] == 120 + int(result["trait_id"])
        assert usage["reported_cost"] is None
        first, second = result["presented_order"]
        answer = question["answer"]
        assert answer["key"] == occurrence["question_key"]
        if result["trait_id"] == "03":
            assert result["status"] == "complete" and result["error_kind"] is None
            assert result["confidence"] == 0 and result["winner_id"] == second
            assert (result["p_left"], result["p_right"]) == (
                (0.8, 0.2) if first == "001" else (0.2, 0.8)
            )
            assert answer["answer_type"] == "choice" and usage["output_tokens"] == 0
        else:
            assert (result["status"], result["error_kind"]) == (
                "invalid",
                "invalid_output",
            )
            assert (
                result["winner_id"]
                is result["confidence"]
                is result["p_left"]
                is result["p_right"]
                is None
            )
            omitted = result["trait_id"] == "01"
            assert answer["choice_evidence"] == {
                "schema_version": 1,
                "choice_evidence_version": 1,
                "winner_id": second if omitted else first,
                "probabilities": [0.8, 0.2] if omitted else [0.3, 0.7],
                "confidence": None,
                "confidence_state": "omitted" if omitted else "null",
            }
            assert usage["output_tokens"] is None
        expected_capture = (
            "original" if result["status"] == "complete" else "filtered_replay"
        )
        assert call["retained_kind"] == expected_capture
        assert (call["retained_response"]["relative_path"] is not None) == (
            capture == "full"
        )
        assert call["original_response"]["relative_path"] is None
        assert (
            call["original_response"]["sha256"] == call["retained_response"]["sha256"]
        ) == (expected_capture == "original")
    store = tmp_path / "store"
    before = snapshot(store)
    opened = ("results", "open-decisions", *RUN, "--handoff-sha256", pin)
    assert _offline(tmp_path, *opened) == published | {
        "command": "results open-decisions"
    }
    assert snapshot(store) == before
    assert all(
        KEY.encode() not in path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    )
    files["physical.jsonl"].write_bytes(files["physical.jsonl"].read_bytes()[:-1])
    _refusal(tmp_path, *opened)


def test_bound_jev_choice_uncertain_send_blocks_settled_cut(tmp_path: Path) -> None:
    seal, _ = _prepare(tmp_path, "minimal")
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    lost = cli(tmp_path, *start, key=KEY, fault="forward")
    assert lost.returncode == 79 and lost.stdout == ""
    recovered = control(cli(tmp_path, *start, key=KEY, response="clean"))["data"]
    assert recovered["attempts"] == 6 and recovered["successful_results"] == 5
    assert recovered["submission_certainty"]["unknown"] == 1
    _refusal(tmp_path, "results", "publish-decisions", *RUN)
    assert _offline(tmp_path, "runs", "status", *RUN)["data"]["recovery_required"]
    assert (tmp_path / "forwards").read_text().splitlines() == ["systemone"] * 6


def test_bound_jev_choice_definitive_rejections_settle(tmp_path: Path) -> None:
    seal, _ = _prepare(tmp_path, "minimal")
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    rejected = control(cli(tmp_path, *start, key=KEY, response="rejection"))["data"]
    assert rejected["results"] == 6 and rejected["unresolved_submissions"] == 0
    publication = _offline(tmp_path, "results", "publish-decisions", *RUN)
    _, files = handoff_files(
        publication, handoff_version=2, physical_version=3, provenance_version=5
    )
    assert all(
        row["status"] == "errored" and row["error_kind"] == "transport_not_submitted"
        for row in _rows(files["results"])
    )
    assert all(row["answer"] is None for row in _rows(files["questions.jsonl"]))
    assert all(
        row["selected_usage"]["input_tokens"] is None
        and row["rejection"]["reason"] == "max_tokens_exceeded"
        for row in _rows(files["physical.jsonl"])
    )


@pytest.mark.r_interop
@pytest.mark.serial
def test_bound_jev_choice_fresh_r_open(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required for strict local Jev R acceptance"
    seal, _, publication = _settle(tmp_path, "minimal")
    before = snapshot(tmp_path)
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(HOOK / "choice_interop.R"),
            str(Path(sys.executable).with_name("judgmentllm")),
            str(tmp_path),
            seal,
            publication["data"]["handoff_sha256"],
        ],
        env={
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": str(HOOK),
            "PYTHONDONTWRITEBYTECODE": "1",
            "JLLM_TYPESAFE_FIXTURE_ROOT": str(tmp_path),
            "JLLM_TYPESAFE_FIXTURE_RESPONSE": "clean",
            "JLLM_TYPESAFE_FIXTURE_FAULT": "",
            "JLLM_TYPESAFE_FIXTURE_DENY_CREDENTIALS": "1",
            **{k: os.environ[k] for k in ("PATH", "R_LIBS_USER") if k in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Bound Jev Choice interoperability passed" in result.stdout
    assert snapshot(tmp_path) == before
