"""Exercise the sealed Gemini rubric lifecycle through the installed CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from test_decisions_lifecycle import native_spec
from test_gemini_decisions import gemini_spec
from test_gemini_decisions_processes import cli, config_path, control

from judgmentllm.config import RunSpecV4
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.receipts import read_acknowledgment, read_receipt
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.transport import physical_identity

RUN = ("--run", "001")


def rubric_spec(root: Path, *, grouped: bool, mode: str, traits: int = 12) -> RunSpecV4:
    base = native_spec(root / "input", traits=traits)
    return gemini_spec(
        base,
        execution={
            **base.execution.model_dump(),
            "mode": mode,
            "request_grouping": (
                base.execution.request_grouping.model_dump()
                if grouped
                else {"mode": "single"}
            ),
        },
    )


def prepare_bound(
    root: Path, spec: RunSpecV4, *, lose_reply: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = control(cli(root, "runs", "prepare-identity", *RUN, credentials=False))
    saved = selected["data"]["preparation_identity"]
    identity = ("--preparation-identity", saved)
    prepared = cli(
        root,
        "runs",
        "prepare",
        *RUN,
        *identity,
        "--config",
        config_path(root, spec),
        credentials=False,
        fault="after_preparation_seal" if lose_reply else "",
    )
    if lose_reply:
        assert prepared.returncode == 79 and prepared.stdout == ""
    status = (
        control(cli(root, "runs", "status", *RUN, credentials=False))
        if lose_reply
        else control(prepared)
    )
    proof = control(
        cli(root, "runs", "preparation-proof", *RUN, *identity, credentials=False)
    )
    seal = proof["data"]["source_manifest_sha256"]
    assert proof["run_id"] == status["run_id"] == selected["run_id"] == "001"
    assert (
        proof["artifacts"]["store"]
        == selected["artifacts"]["store"]
        == str(root / "store")
    )
    assert proof["data"]["preparation_identity"] == saved
    assert proof["data"]["preparation_proof_version"] == 1
    assert seal == bytes_digest(Path(proof["artifacts"]["manifest"]).read_bytes())
    assert status["data"]["preparation"] == {
        "preparation_version": 1,
        "source_manifest_sha256": seal,
    }
    assert status["run_status"] == "submitted"
    assert (
        status["data"]["decisions"]["known_invocations"]
        == status["data"]["results"]
        == 0
    )
    assert not (root / "forwards").exists()
    return selected, proof


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_rubric_preserves_prepared_identities_and_physical_usage(
    tmp_path: Path,
    grouped: bool,
    mode: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=grouped, mode=mode)
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    count = 1 if grouped else 12
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        original = list(repo.iter_attempts("001"))
        assert len(original) == count and all(a.state == "prepared" for a in original)
        assert list(repo.iter_submissions("001")) == []

    done = control(cli(tmp_path, *start, credentials=True))
    assert done["run_status"] == "completed" and done["run_id"] == "001"
    data = done["data"]
    assert data["preparation"]["source_manifest_sha256"] == seal
    assert data["planned_requests"] == data["attempts"] == count
    assert data["successful_results"] == 12 and data["retry_operations"] == 0
    assert data["decisions"]["known_invocations"] == count
    assert data["decisions"]["input_tokens"] == count * 120
    assert data["decisions"]["output_tokens"] == 0
    wire = (tmp_path / "bound-forwards.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in wire] == [
        physical_identity("001", a.request_uid, a.attempt_id).model_dump(
            exclude={"identity_version", "schema_version"}
        )
        for a in original
    ]
    with ReadOnlyRepository(store) as repo:
        rows = list(repo.iter_results("001"))
        assert {r.attempt_id for r in rows} == {a.attempt_id for a in original}
        assert [r.task_id for r in rows] == [
            task
            for a in original
            for task in repo.attempt_task_ids("001", a.attempt_id)
        ]
        assert all(r.manifest_sha256 == seal and r.mode == mode for r in rows)
        assert repo.usage_high_water_mark("001") == count
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        for submission in repo.iter_submissions("001"):
            acknowledgment = read_acknowledgment(artifacts, submission.submission_id)
            receipt = read_receipt(artifacts, submission.submission_id)
            assert acknowledgment is not None and receipt is not None
            acknowledgment.verify_submission(submission)
            receipt.verify_submission(submission)
    reopened = control(cli(tmp_path, *start, credentials=False))
    assert reopened["data"]["decisions"] == data["decisions"]
    assert (tmp_path / "bound-forwards.jsonl").read_text().splitlines() == wire


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_bound_rubric_recovers_never_sent_work_after_lost_ack(
    tmp_path: Path,
    mode: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=False, mode=mode, traits=3)
    selected, proof = prepare_bound(tmp_path, spec, lose_reply=True)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        original = list(repo.iter_attempts("001"))
    lost = cli(tmp_path, *start, fault="forward", credentials=True)
    assert lost.returncode == 79 and lost.stdout == ""
    before = control(cli(tmp_path, "runs", "status", *RUN, credentials=False))
    assert before["data"]["submission_certainty"]["unknown"] == 1
    assert before["data"]["recovery_required"] is True
    after = control(cli(tmp_path, *start, credentials=True))
    assert after["run_id"] == "001" and after["run_status"] == "partial"
    assert after["data"]["preparation"] == before["data"]["preparation"]
    assert after["data"]["submission_certainty"]["unknown"] == 1
    assert after["data"]["successful_results"] == 2
    decisions = after["data"]["decisions"]
    assert decisions["known_invocations"] == 2 and decisions["invocation_unknown"] == 1
    assert (
        decisions["usage_evidence"] == "partial" and decisions["input_tokens"] is None
    )
    saved = ("--preparation-identity", selected["data"]["preparation_identity"])
    confirmed = control(
        cli(tmp_path, "runs", "preparation-proof", *RUN, *saved, credentials=False)
    )
    assert confirmed == proof
    replay = control(cli(tmp_path, *start, credentials=False))
    assert (
        replay["data"]["submission_certainty"] == after["data"]["submission_certainty"]
    )
    assert replay["data"]["retry_operations"] == 0
    with ReadOnlyRepository(store) as repo:
        assert [(a.attempt_id, a.state) for a in repo.iter_attempts("001")] == [
            (a.attempt_id, state)
            for a, state in zip(
                original,
                ("uncertain", "normalized", "normalized"),
                strict=True,
            )
        ]
        assert repo.usage_high_water_mark("001") == 2
        assert [
            (record.usage.input_tokens, record.usage.output_tokens)
            for record in repo.iter_evidence("001")
            if record.identity.observation_id is not None
        ] == [(120, 0), (120, 0)]
    assert [
        json.loads(line)["attempt_id"]
        for line in (tmp_path / "bound-forwards.jsonl").read_text().splitlines()
    ] == [a.attempt_id for a in original]


def test_bound_rubric_refuses_to_dispatch_without_matching_proof(
    tmp_path: Path,
) -> None:
    spec = rubric_spec(tmp_path, grouped=True, mode="live")
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN)
    for args in (
        start,
        (*start, "--preparation-seal", "0" * 64),
        ("runs", "resume", *RUN),
    ):
        process = cli(tmp_path, *args, credentials=False)
        assert json.loads(process.stdout)["error"]["category"] == "validation"
    copied = tmp_path / "copied"
    shutil.copytree(tmp_path / "store", copied)
    process = cli(
        tmp_path, *start, "--preparation-seal", seal, credentials=False, store=copied
    )
    assert json.loads(process.stdout)["status"] == "error"
    config = tmp_path / "run.json"
    document = json.loads(config.read_text())
    document["execution"]["request_grouping"] = {"mode": "single"}
    config.write_text(json.dumps(document), encoding="utf-8")
    changed = cli(tmp_path, *start, "--preparation-seal", seal, credentials=False)
    assert json.loads(changed.stdout)["status"] == "error"
    assert not (tmp_path / "forwards").exists()


def test_bound_grouped_rubric_recovers_a_saved_response_without_retry(
    tmp_path: Path,
) -> None:
    spec = rubric_spec(tmp_path, grouped=True, mode="bulk_live")
    _, proof = prepare_bound(tmp_path, spec)
    seal = proof["data"]["source_manifest_sha256"]
    start = ("runs", "start", *RUN, "--preparation-seal", seal)
    interrupted = cli(
        tmp_path,
        *start,
        credentials=True,
        scenario="filtered",
        fault="after_evidence_receipt",
    )
    assert interrupted.returncode == 79 and interrupted.stdout == ""

    recovered = control(cli(tmp_path, *start, credentials=False))
    assert recovered["run_status"] == "partial"
    assert recovered["data"]["successful_results"] == 11
    assert recovered["data"]["results"] == 12
    assert recovered["data"]["unresolved_submissions"] == 0
    assert recovered["data"]["decisions"]["known_invocations"] == 1
    assert recovered["data"]["decisions"]["input_tokens"] == 120
    with ReadOnlyRepository(tmp_path / "store") as repo:
        failed = next(
            row for row in repo.iter_results("001") if row.status == "invalid"
        )
    refused = cli(
        tmp_path,
        "resume",
        *RUN,
        "--retry-task",
        failed.task_id,
        "--retry-id",
        "retry-001",
        credentials=False,
    )
    assert json.loads(refused.stdout)["error"]["category"] == "retry_account_unverified"
    assert (
        control(cli(tmp_path, *start, credentials=False))["data"]["retry_operations"]
        == 0
    )
    assert (tmp_path / "forwards").read_text().splitlines() == ["decisions"]


@pytest.mark.parametrize(
    "unsupported", ["implicit-single", "no-identity", "wrong-model", "token-limit"]
)
def test_unsupported_bound_preparation_fails_before_reserving_run(
    tmp_path: Path,
    unsupported: str,
) -> None:
    spec = rubric_spec(tmp_path, grouped=False, mode="bulk_live")
    config = Path(config_path(tmp_path, spec))
    selected = control(
        cli(tmp_path, "runs", "prepare-identity", *RUN, credentials=False)
    )
    identity = ("--preparation-identity", selected["data"]["preparation_identity"])
    document = json.loads(config.read_text())
    if unsupported == "implicit-single":
        del document["execution"]["request_grouping"]
    elif unsupported == "no-identity":
        identity = ()
    elif unsupported == "wrong-model":
        document["model"] = "gemini-2.5-flash"
    else:
        document["execution"]["bulk_limits"] = {"tokens_per_minute": 100}
    config.write_text(json.dumps(document), encoding="utf-8")
    command = ("runs", "prepare", *RUN, *identity, "--config", str(config))
    refused = cli(tmp_path, *command, credentials=False)
    assert json.loads(refused.stdout)["status"] == "error"
    assert (
        control(cli(tmp_path, "runs", "list", credentials=False))["data"]["runs"] == []
    )
    assert not (tmp_path / "forwards").exists()
