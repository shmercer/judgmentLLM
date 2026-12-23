"""Exercise bound Gemini Choice preparation and recovery in installed processes."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from run_status_assertions import assert_same_decisions_status
from test_bound_decisions_cli import config_for, occurrences, refusal
from test_decisions_contracts import pair_spec
from test_gemini_bound_rubric_cli import RUN, handoff_files, prepare_bound
from test_gemini_decisions import gemini_spec
from test_gemini_decisions_processes import cli, config_path, control

from judgmentllm import get_run
from judgmentllm.config import RunSpecV4
from judgmentllm.decisions.outcomes import read_outcomes
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.evidence import read_evidence_receipt
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.receipts import read_acknowledgment
from judgmentllm.persistence.repository import ReadOnlyRepository


def comparative_spec(root: Path) -> RunSpecV4:
    base = pair_spec(root / "input")
    return gemini_spec(base, execution=base.execution.model_dump() | {"concurrency": 1})


def occurrence_bundle(root: Path) -> dict[str, Any]:
    return control(
        cli(
            root,
            "results",
            "provenance",
            *RUN,
            "--include-occurrences",
            credentials=False,
        )
    )


def test_verified_prepare_rejects_mismatch_and_stale_bytes(tmp_path: Path) -> None:
    gemini = Path(config_path(tmp_path, comparative_spec(tmp_path)))
    openai = config_for(tmp_path / "openai-input")
    store = tmp_path / "store"

    def plan(config: Path, provider: str) -> str:
        reply = control(
            cli(
                tmp_path,
                "plan",
                "--config",
                str(config),
                "--preparation-binding",
                credentials=False,
            )
        )
        digest = bytes_digest(config.read_bytes())
        assert reply["command"] == "plan" and reply["run_id"] is None
        assert reply["data"]["preparation_binding"] == {
            "binding_version": 1,
            "provider": provider,
            "endpoint": "decisions",
            "config_sha256": digest,
        }
        return digest

    openai_digest = plan(openai, "openai")
    original = plan(gemini, "gemini")
    legacy = control(cli(tmp_path, "plan", "--config", str(gemini), credentials=False))
    assert "preparation_binding" not in legacy["data"] and not store.exists()

    def prepare(
        config: Path, endpoint: str, digest: str, *identity: str
    ) -> subprocess.CompletedProcess[str]:
        return cli(
            tmp_path,
            "runs",
            "prepare",
            *RUN,
            "--config",
            str(config),
            *identity,
            "--expect-provider",
            "gemini",
            "--expect-endpoint",
            endpoint,
            "--expect-config-sha256",
            digest,
            credentials=False,
        )

    # A valid OpenAI config and its exact digest still cannot satisfy Gemini admission.
    refusal(prepare(openai, "decisions", openai_digest), "validation")
    assert not store.exists()
    selected = control(
        cli(tmp_path, "runs", "prepare-identity", *RUN, credentials=False)
    )
    identity = ("--preparation-identity", selected["data"]["preparation_identity"])
    before = snapshot(store)

    refusal(prepare(gemini, "responses", original, *identity), "validation")
    refusal(prepare(gemini, "decisions", "bad digest", *identity), "validation")
    refusal(
        cli(
            tmp_path,
            "runs",
            "prepare",
            *RUN,
            *identity,
            "--config",
            str(gemini),
            "--expect-provider",
            "gemini",
            credentials=False,
        ),
        "validation",
    )
    # Even a byte-only edit to the same valid route invalidates a saved plan.
    gemini.write_bytes(gemini.read_bytes() + b"\n")
    stale = prepare(gemini, "decisions", original, *identity)
    refusal(stale, "validation")
    assert json.loads(stale.stdout)["data"] == {}
    assert snapshot(store) == before and not (store / "runs").exists()
    assert not (tmp_path / "forwards").exists()

    current = plan(gemini, "gemini")
    assert current != original
    prepared = control(prepare(gemini, "decisions", current, *identity))
    proof = control(
        cli(tmp_path, "runs", "preparation-proof", *RUN, *identity, credentials=False)
    )
    assert prepared["run_id"] == proof["run_id"] == "001"
    assert prepared["run_status"] == "submitted"
    assert prepared["data"]["decisions"]["known_invocations"] == 0
    assert (
        prepared["data"]["preparation"]["source_manifest_sha256"]
        == proof["data"]["source_manifest_sha256"]
    )
    manifest = json.loads(Path(proof["artifacts"]["manifest"]).read_bytes())
    assert (
        next(s for s in manifest["sources"] if s["role"] == "configuration")[
            "raw_sha256"
        ]
        == current
    )
    assert not (tmp_path / "forwards").exists()


def test_bound_prepare_source_change_leaves_an_unsealed_run(tmp_path: Path) -> None:
    config = Path(config_path(tmp_path, comparative_spec(tmp_path)))
    original = config.read_bytes()
    selected = control(
        cli(tmp_path, "runs", "prepare-identity", *RUN, credentials=False)
    )
    identity = ("--preparation-identity", selected["data"]["preparation_identity"])
    prepare = (
        "runs",
        "prepare",
        *RUN,
        *identity,
        "--config",
        str(config),
        "--expect-provider",
        "gemini",
        "--expect-endpoint",
        "decisions",
        "--expect-config-sha256",
    )

    refusal(
        cli(
            tmp_path,
            *prepare,
            bytes_digest(original),
            credentials=False,
            fault="change_config_during_freeze",
        ),
        "execution",
    )
    assert config.read_bytes() == original + b"\n"

    status = control(cli(tmp_path, "runs", "status", *RUN, credentials=False))
    assert status["run_id"] == "001" and status["run_status"] == "created"
    assert "preparation" not in status["data"]
    proof = cli(
        tmp_path, "runs", "preparation-proof", *RUN, *identity, credentials=False
    )
    refusal(proof, "validation")
    assert (
        json.loads(proof.stdout)["error"]["message"]
        == "preparation has no committed seal"
    )

    refusal(
        cli(tmp_path, *prepare, bytes_digest(config.read_bytes()), credentials=False),
        "execution",
    )
    assert control(cli(tmp_path, "runs", "status", *RUN, credentials=False)) == status
    assert not (tmp_path / "forwards").exists()


def test_comparative_recovers_the_original_grouped_workset(tmp_path: Path) -> None:
    spec = comparative_spec(tmp_path)
    selected, proof = prepare_bound(tmp_path, spec, lose_reply=True)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    store = tmp_path / "store"
    before = occurrence_bundle(tmp_path)
    assert before["data"]["manifest"]["source_manifest_sha256"] == seal
    planned = occurrences(before)
    assert len(planned) == len({row["task_id"] for row in planned}) == 12
    groups = [planned[i : i + 3] for i in range(0, len(planned), 3)]
    identities = [group[0]["identity"] for group in groups]
    assert len({identity["attempt_id"] for identity in identities}) == len(groups) == 4
    assert len({row["presentation_id"] for row in planned}) == 4
    for group, order, repetition in zip(
        groups, (["002", "001"], ["001", "002"]) * 2, (0, 0, 1, 1), strict=True
    ):
        assert [row["pair"]["trait_id"] for row in group] == ["01", "02", "03"]
        for row in group:
            assert row["identity"] == group[0]["identity"]
            assert row["pair"]["presented_order"] == order
            assert row["pair"]["repetition_index"] == repetition
            assert [row["pair"]["left_item_id"], row["pair"]["right_item_id"]] == [
                "001",
                "002",
            ]

    def interrupt(fault: str) -> None:
        lost = cli(
            tmp_path,
            *start,
            scenario="bound-comparative",
            fault=fault,
            credentials=True,
        )
        assert lost.returncode == 79 and not lost.stdout, (lost.stdout, lost.stderr)

    def receipts(index: int) -> tuple[Any, Any]:
        with ReadOnlyRepository(store) as repo:
            artifacts = ArtifactStore(repo.run_directory("001"), create=False)
            submission = identities[index]["submission_id"]
            return read_acknowledgment(artifacts, submission), read_evidence_receipt(
                artifacts, submission
            )

    interrupt("forward")
    assert receipts(0) == (None, None)
    status = control(cli(tmp_path, "runs", "status", *RUN, credentials=False))
    assert status["data"]["successful_results"] == 0
    assert status["data"]["submission_certainty"]["unknown"] == 1
    assert status["data"]["recovery_required"] is True
    saved = ("--preparation-identity", selected["data"]["preparation_identity"])
    files = snapshot(store)
    assert (
        control(
            cli(tmp_path, "runs", "preparation-proof", *RUN, *saved, credentials=False)
        )
        == proof
    )
    assert snapshot(store) == files

    interrupt("before_final_status")
    originals = [receipts(i) for i in (1, 2, 3)]
    assert all(ack and evidence for ack, evidence in originals)
    recovered = control(cli(tmp_path, *start, credentials=False))
    assert recovered["run_id"] == "001" and recovered["run_status"] == "partial"
    report = recovered["data"]
    assert report["preparation"] == status["data"]["preparation"]
    assert report["results"] == 9 and report["successful_results"] == 7
    assert report["submission_certainty"]["unknown"] == 1
    assert report["decisions"]["known_invocations"] == 3
    assert report["decisions"]["usage_evidence"] == "partial"
    assert report["decisions"]["input_tokens"] is None
    assert [receipts(i) for i in (1, 2, 3)] == originals

    with ReadOnlyRepository(store) as repo:
        attempts = list(repo.iter_attempts("001"))
        assert [a.attempt_id for a in attempts] == [
            identity["attempt_id"] for identity in identities
        ]
        assert [a.state for a in attempts] == [
            "uncertain",
            "normalized",
            "normalized",
            "normalized",
        ]
        assert repo.usage_high_water_mark("001") == 3
        assert sorted(
            (
                row.identity.submission_id,
                row.usage.input_tokens,
                row.usage.output_tokens,
            )
            for row in repo.iter_evidence("001")
        ) == sorted((identity["submission_id"], 120, 0) for identity in identities[1:])
    ledger = tmp_path / "bound-forwards.jsonl"
    assert [json.loads(line) for line in ledger.read_text().splitlines()] == [
        {
            key: identity[key]
            for key in (
                "run_id",
                "request_uid",
                "attempt_id",
                "submission_id",
                "correlation_id",
            )
        }
        for identity in identities
    ]
    forwards = ledger.read_bytes()
    resumed = control(cli(tmp_path, *start, credentials=False))
    assert resumed["data"]["retry_operations"] == 0
    assert resumed["data"]["submission_certainty"] == report["submission_certainty"]
    assert occurrences(occurrence_bundle(tmp_path)) == planned
    assert ledger.read_bytes() == forwards


def test_comparative_recovers_the_original_filtered_receipt(tmp_path: Path) -> None:
    spec = comparative_spec(tmp_path)
    assert spec.pair_presentations is not None
    schedule = spec.pair_presentations.path
    source = json.loads(schedule.read_bytes())
    source["schedule"].update(repetitions=1, include_reversals=False)
    schedule.write_text(json.dumps(source) + "\n", encoding="utf-8")
    _, proof = prepare_bound(tmp_path, spec)
    start = (
        "runs",
        "start",
        *RUN,
        "--preparation-seal",
        proof["data"]["source_manifest_sha256"],
    )
    lost = cli(
        tmp_path,
        *start,
        scenario="bound-comparative-filtered",
        fault="after_evidence_receipt",
        credentials=True,
    )
    assert lost.returncode == 79 and not lost.stdout
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        (submission,) = repo.iter_submissions("001")
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        original = read_evidence_receipt(artifacts, submission.submission_id)
        assert original is not None and original.response_receipt is not None
        assert list(repo.iter_results("001")) == []
    recovered = control(cli(tmp_path, *start, credentials=False))
    assert recovered["data"]["successful_results"] == 2
    assert recovered["data"]["unresolved_submissions"] == 0
    with ReadOnlyRepository(store) as repo:
        assert repo.usage_high_water_mark("001") == 1
        assert list(repo.iter_evidence("001")) == [original]
        outcomes = read_outcomes(artifacts, submission.submission_id)
        assert outcomes is not None
        invalid = next(
            row for row in repo.iter_results("001") if row.status == "invalid"
        )
        audit = outcomes.answers[2].choice_evidence
        assert audit is not None and audit.winner_id == "002"
        assert (
            audit.probabilities == (0.72, 0.28) and audit.confidence_state == "omitted"
        )
        assert invalid.confidence is None
    retry = cli(
        tmp_path,
        "resume",
        *RUN,
        "--retry-task",
        invalid.task_id,
        "--retry-id",
        "001",
        credentials=False,
    )
    assert json.loads(retry.stdout)["error"]["category"] == "retry_account_unverified"
    assert (tmp_path / "forwards").read_text().splitlines() == ["decisions"]


def test_comparative_checks_the_exact_seal_and_original_sources(tmp_path: Path) -> None:
    spec = comparative_spec(tmp_path)
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN)
    sealed = (*start, "--preparation-seal", seal)
    for args in (start, (*start, "--preparation-seal", "0" * 64), ("resume", *RUN)):
        refused = cli(tmp_path, *args, credentials=False)
        assert json.loads(refused.stdout)["error"]["category"] == "validation"
    copy = tmp_path / "copy"
    shutil.copytree(tmp_path / "store", copy)
    assert (
        json.loads(cli(tmp_path, *sealed, store=copy, credentials=False).stdout)[
            "status"
        ]
        == "error"
    )
    assert spec.pair_presentations is not None
    for path in (spec.pair_presentations.path, tmp_path / "run.json"):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        assert (
            json.loads(cli(tmp_path, *sealed, credentials=False).stdout)["status"]
            == "error"
        )
        path.write_bytes(original)
    assert not (tmp_path / "forwards").exists()


@pytest.mark.parametrize(
    "unsupported", ["implicit-single", "grouped-bulk-live", "pairs", "no-identity"]
)
def test_comparative_scope_is_checked_before_run_reservation(
    tmp_path: Path, unsupported: str
) -> None:
    selected = control(
        cli(tmp_path, "runs", "prepare-identity", *RUN, credentials=False)
    )
    identity = ("--preparation-identity", selected["data"]["preparation_identity"])
    spec = comparative_spec(tmp_path)
    config = Path(config_path(tmp_path, spec))
    document = json.loads(config.read_bytes())
    if unsupported == "implicit-single":
        del document["execution"]["request_grouping"]
    elif unsupported == "grouped-bulk-live":
        document["execution"]["mode"] = "bulk_live"
    elif unsupported == "pairs":
        document["pairs"] = document.pop("pair_presentations")
    else:
        identity = ()
    config.write_text(json.dumps(document), encoding="utf-8")
    rejected = cli(
        tmp_path,
        "runs",
        "prepare",
        *RUN,
        *identity,
        "--config",
        str(config),
        credentials=False,
    )
    assert json.loads(rejected.stdout)["status"] == "error"
    assert (
        control(cli(tmp_path, "runs", "list", credentials=False))["data"]["runs"] == []
    )
    assert not (tmp_path / "forwards").exists()


def recover_independent_comparative(
    root: Path, mode: str
) -> tuple[str, list[dict[str, Any]]]:
    base = pair_spec(root / "input", criteria=1)
    spec = gemini_spec(
        base,
        execution={
            "mode": mode,
            "concurrency": 1,
            "request_grouping": {"mode": "single"},
        },
    )
    _, proof = prepare_bound(root, spec, lose_reply=True)
    seal = proof["data"]["source_manifest_sha256"]
    before = occurrence_bundle(root)
    assert before["data"]["manifest"]["source_manifest_sha256"] == seal
    planned = occurrences(before)
    assert [row["pair"]["presented_order"] for row in planned] == [
        ["002", "001"],
        ["001", "002"],
        ["002", "001"],
        ["001", "002"],
    ]
    assert [row["pair"]["repetition_index"] for row in planned] == [0, 0, 1, 1]
    for field in ("task_id", "presentation_id"):
        assert len({row[field] for row in planned}) == 4
    identities = [row["identity"] for row in planned]
    assert len({identity["attempt_id"] for identity in identities}) == 4
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    scenario = "bound-comparative-single"
    # Interrupt receipt processing on the last request, after earlier results can settle.
    for fault in ("forward", f"after_evidence_receipt:{identities[-1]['request_uid']}"):
        lost = cli(root, *start, scenario=scenario, fault=fault, credentials=True)
        assert lost.returncode == 79 and not lost.stdout, (lost.stdout, lost.stderr)
    with ReadOnlyRepository(root / "store") as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        pending = identities[-1]["submission_id"]
        retained = read_evidence_receipt(artifacts, pending)
        assert retained is not None
        assert {row.task_id for row in repo.iter_results("001")} == {
            row["task_id"] for row in planned[1:-1]
        }
        assert read_evidence_receipt(artifacts, identities[0]["submission_id"]) is None
    status = control(cli(root, "runs", "status", *RUN, credentials=False))
    assert status["data"]["recovery_required"] is True

    recovered = control(cli(root, *start, credentials=False))
    assert recovered["run_id"] == "001" and recovered["run_status"] == "partial"
    data = recovered["data"]
    store = root / "store"
    assert data["updated_at"] == get_run("001", store=store).updated_at
    assert data["preparation"] == status["data"]["preparation"]
    assert data["attempts"] == 4 and data["results"] == 3
    assert data["successful_results"] == 2 and data["retry_operations"] == 0
    assert data["submission_certainty"]["unknown"] == 1
    assert data["decisions"]["known_invocations"] == 3
    assert data["decisions"]["usage_evidence"] == "partial"
    assert data["decisions"]["input_tokens"] is None
    with ReadOnlyRepository(root / "store") as repo:
        assert [a.attempt_id for a in repo.iter_attempts("001")] == [
            identity["attempt_id"] for identity in identities
        ]
        assert read_evidence_receipt(artifacts, pending) == retained
        assert repo.usage_high_water_mark("001") == 3
    ledger = root / "bound-forwards.jsonl"
    forwards = ledger.read_bytes()
    assert [json.loads(line) for line in forwards.splitlines()] == [
        {
            key: value
            for key, value in identity.items()
            if key
            in {
                "run_id",
                "request_uid",
                "attempt_id",
                "submission_id",
                "correlation_id",
            }
        }
        for identity in identities
    ]
    replayed = control(cli(root, *start, credentials=False))["data"]
    # Explicit replay can update the run timestamp; each reply must match the
    # corresponding persisted timestamp. The rest of the saved state is stable.
    assert replayed["updated_at"] == get_run("001", store=store).updated_at
    assert_same_decisions_status(
        replayed | {"updated_at": data["updated_at"]}, data, store=store
    )
    assert ledger.read_bytes() == forwards
    assert occurrences(occurrence_bundle(root)) == planned
    return seal, planned


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_independent_comparative_recovers_original_workset(
    tmp_path: Path, mode: str
) -> None:
    seal, planned = recover_independent_comparative(tmp_path, mode)
    report = occurrence_bundle(tmp_path)
    with ReadOnlyRepository(tmp_path / "store") as repo:
        results = {
            row.task_id: row.model_dump(mode="json") for row in repo.iter_results("001")
        }
        directory = repo.run_directory("001")
    physical_file = next(
        file["artifact"]
        for file in report["data"]["manifest"]["files"]
        if file["name"] == "physical.jsonl"
    )
    physical = {
        row["identity"]["attempt_id"]: row
        for row in map(
            json.loads,
            (directory / physical_file["relative_path"]).read_bytes().splitlines(),
        )
    }
    for index, occurrence in enumerate(planned):
        identity = occurrence["identity"]
        call = physical.pop(identity["attempt_id"])
        assert call["identity"] == identity
        assert (call.get("reservation") is not None) == (mode == "bulk_live")
        task_id = occurrence["task_id"]
        if index == 0:
            assert call["invocation_evidence"] == "unknown"
            assert call["selected_usage"] is None and task_id not in results
            continue
        usage = call["selected_usage"]
        assert usage["submission_id"] == identity["submission_id"]
        assert usage["input_tokens"] == 120 and usage["output_tokens"] == 0
        row = results.pop(task_id)
        assert all(
            row[key] == identity[key] for key in ("run_id", "request_uid", "attempt_id")
        )
        assert all(row[key] == value for key, value in occurrence["pair"].items())
        assert row["original_order"] == ["001", "002"]
        assert row["manifest_sha256"] == seal and row["mode"] == mode
        assert row["input_tokens"] is row["output_tokens"] is None
        if index == 3:
            assert (row["status"], row["error_kind"]) == ("invalid", "invalid_output")
            assert (
                row["winner_id"]
                is row["p_left"]
                is row["p_right"]
                is row["confidence"]
                is None
            )
            continue
        assert row["status"] == "complete"
        first, second = row["presented_order"]
        assert row["winner_id"] == second and row["confidence"] == 0.5000001
        assert (row["p_left"], row["p_right"]) == (
            (0.5000004, 0.4999996) if first == "001" else (0.4999996, 0.5000004)
        )
    assert not results and not physical

    if sys.platform == "linux":
        published = control(
            cli(tmp_path, "results", "publish-decisions", *RUN, credentials=False)
        )
        receipt, files = handoff_files(
            published, handoff_version=2, provenance_version=5
        )
        assert receipt["source_manifest_sha256"] == seal
        assert receipt["result_rows"] == receipt["usage_high_water_mark"] == 3
        assert (
            list(map(json.loads, files["occurrences.jsonl"].read_bytes().splitlines()))
            == planned
        )
