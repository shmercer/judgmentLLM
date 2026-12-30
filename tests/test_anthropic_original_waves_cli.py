"""Installed ordinary Messages Batch original jobs with a synthetic SDK service."""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any

import pytest
from pydantic import ValidationError
from test_anthropic_batch_controls import direct_config
from test_anthropic_comparative_batch_cli import CJ, MECHANISM, study_spec
from test_anthropic_direct_collection_envelope import explanation, prepare_grouped
from test_anthropic_ordinary_comparative_batch import comparative_case, verify_cut
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_study_batch_cli import BATCH, HAIKU, SONNET, cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_original_waves_cli import corrupt_synthetic_registry
from test_openai_responses_batch_study import companion, records

from judgmentllm import BatchProgressEventV1, plan_batch_jobs
from judgmentllm.batch_models import (
    AnthropicBatchHTTPDiagnosticV1,
    OpenAIBatchCollectionV1,
)
from judgmentllm.persistence.repository import ReadOnlyRepository
from scripts.anthropic_batch_fixture import Service, write_case


def prepare(
    root: Path, comparative: bool, *, jobs: int = 2
) -> tuple[Service, tuple[str, ...], str]:
    service = Service(root / "service.sqlite")
    service.set("original_wave_requests", 2)
    service.set("original_wave_legacy", not comparative)
    if comparative:
        service, scope, manifest, _ = comparative_case(
            root, HAIKU, repeats=2 * jobs - 2
        )
    else:
        spec = json.loads(write_case(root, capture="full", count=2 * jobs).read_bytes())
        spec.update(
            model=HAIKU,
            generation={"max_output_tokens": 2048},
            prompt={"structured_output": "native", "native_mechanism": MECHANISM},
        )
        service, scope, manifest = prepare_case(root, spec)
    parsed = json.loads(manifest.read_bytes())
    assert parsed["ordinary_partition"]["max_requests"] == 2
    assert parsed["batch_shard_count"] == jobs
    assert parsed["batch_member_count"] == 2 * jobs
    return service, scope, hashlib.sha256(manifest.read_bytes()).hexdigest()


def _posts(service: Service) -> list[tuple[str, str]]:
    return [event for event in service.events() if event[0] == "POST"]


@pytest.mark.parametrize(
    ("model", "mode"), [(HAIKU, "disabled"), (SONNET, "between_tools")]
)
def test_study_comparative_lowest_controls_forward_and_reopen(
    tmp_path: Path, model: str, mode: str
) -> None:
    Service(tmp_path / "service.sqlite").set("original_wave_requests", 2)
    service, scope, _, _ = comparative_case(
        tmp_path, model, "low", repeats=0, reasoning_mode=mode
    )
    ordinary(tmp_path, "batch", "submit", *scope)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    assert _posts(service) == [("POST", BATCH)]
    requests = json.loads(service.body())["requests"]
    assert len(requests) == 2
    for member in requests:
        params = member["params"]
        assert params["thinking"] == {"type": mode}
        assert params["output_config"]["effort"] == "low"
        assert params["output_config"]["format"]["schema"]["required"] == ["winner_id"]
    report = _audit(tmp_path, scope)
    assert (
        _audit(tmp_path, scope, "--bundle-id", report["manifest"]["bundle_id"])
        == report
    )
    members = records(companion(report, "members.jsonl"))
    assert len(members) == 2 and all(member["evidence"]["usage"] for member in members)


@pytest.mark.parametrize(
    ("layout", "keys"),
    [
        ("scores_first", ["scores", "explanations"]),
        ("explanations_first", ["explanations", "scores"]),
    ],
)
def test_study_haiku_default_reasoning_forwards_order(
    tmp_path: Path, layout: str, keys: list[str]
) -> None:
    Service(tmp_path / "service.sqlite").set("original_wave_requests", 1)
    config = direct_config(tmp_path, HAIKU, layout)
    authored = tmp_path / "responses.jsonl"
    authored.write_text(
        '{"item_id":"01","text":"A first synthetic essay."}\n'
        '{"item_id":"02","text":"A second synthetic essay."}\n',
        encoding="utf-8",
    )
    config["input"] = {"path": str(authored), "format": "jsonl"}
    service, scope, manifest = prepare_case(tmp_path, config)
    assert json.loads(manifest.read_bytes())["batch_shard_count"] == 2
    traits = [trait["trait_id"] for trait in config["rubric"]["traits"]]
    scores = [{"trait_id": trait, "category_label": "1"} for trait in traits]
    explanations = [
        {"trait_id": trait, "text": f"Synthetic evidence for {trait}."}
        for trait in traits
    ]
    answer = {"scores": scores, "explanations": explanations}
    service.set("message_override", json.dumps({key: answer[key] for key in keys}))
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    assert _posts(service) == [("POST", BATCH)]
    [request] = json.loads(service.body())["requests"]
    params = request["params"]
    assert "thinking" not in params and "effort" not in params["output_config"]
    schema = params["output_config"]["format"]["schema"]
    assert list(schema["properties"]) == schema["required"] == keys
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
    )
    assert _posts(service) == [("POST", BATCH)] * 2
    report = _audit(tmp_path, scope)
    saved = _audit(tmp_path, scope, "--bundle-id", report["manifest"]["bundle_id"])
    assert saved["manifest"] == report["manifest"]
    results = records(companion(saved, "results.jsonl"))
    assert len(results) == 2 * len(traits)
    assert {row["trait_id"] for row in results} == set(traits)
    assert {row["status"] for row in results} == {"complete"}
    members = records(companion(saved, "members.jsonl"))
    assert len(members) == 2 and all(member["evidence"]["usage"] for member in members)


def _audit(root: Path, scope: tuple[str, ...], *args: str) -> dict[str, Any]:
    return cli(root, "results", "provenance", *scope, *args, mode="closed")["data"]


def _status(root: Path, scope: tuple[str, ...]) -> dict[str, Any]:
    return cli(root, "batch", "status", *scope, mode="closed")["data"]


def _proof(
    root: Path, scope: tuple[str, ...], seal: str, job: dict[str, Any], *args: str
) -> dict[str, Any]:
    return cli(
        root,
        "batch",
        "create-proof",
        *scope,
        "--manifest-sha256",
        seal,
        "--shard-id",
        job["shard_id"],
        *args,
        mode="closed",
        fault="forbid_ordinary_auth",
    )["data"]


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_original_waves(tmp_path: Path, comparative: bool) -> None:
    service, scope, seal = prepare(tmp_path, comparative)
    planned = _status(tmp_path, scope)["original_jobs"]
    assert [j["state"] for j in planned] == ["ready", "capacity_waiting"]
    assert _proof(tmp_path, scope, seal, planned[0])["state"] == "unresolved"

    service.set("first_result", "errored")
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        fault="after_ordinary_create_binding",
        code=77,
    )
    assert _posts(service) == [("POST", BATCH)]
    first = _proof(tmp_path, scope, seal, planned[0])
    assert first["state"] == "accepted"
    assert first["acceptance"]["create_receipt"]["remote_id"] == "msgbatch_1"
    assert _proof(tmp_path, scope, seal, planned[1])["state"] == "unresolved"

    # Reopen after the saved acknowledgment and again after one durable row.
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        fault="after_batch_cursor",
        code=77,
    )
    interrupted = _audit(tmp_path, scope)
    assert (
        sum(
            m["evidence"] is not None
            for m in records(companion(interrupted, "members.jsonl"))
        )
        == 1
    )
    ordinary(tmp_path, "batch", "collect", *scope, code=3)
    collect = ordinary(
        tmp_path, "batch", "collect", *scope, "--wait", "--wait-seconds", "10", code=3
    )["data"]
    assert collect["batch"]["accepted_jobs"] == 1
    assert collect["batch"]["missing_members"] == 2
    assert _posts(service) == [("POST", BATCH)]
    partial = _audit(tmp_path, scope)
    cli(tmp_path, "batch", "resume", *scope, mode="ordinary-replaced", code=2)
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "10",
        fault="elapsed_preflight",
        code=3,
    )
    assert _posts(service) == [("POST", BATCH)]
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    assert _posts(service) == [("POST", BATCH)]

    # A fresh opt-in wait picks up the checkpoint and settles the remaining job.
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
    assert _posts(service) == [("POST", BATCH)] * 2
    final_status = _status(tmp_path, scope)
    assert final_status["batch"]["accepted_jobs"] == 2
    assert final_status["batch"]["missing_members"] == 0
    assert not final_status["batch"]["recovery_required"]
    accepted = final_status["original_jobs"]
    for index, job in enumerate(accepted, 1):
        proof = _proof(
            tmp_path,
            scope,
            seal,
            job,
            "--expected-create-proof-sha256",
            job["create_proof_sha256"],
        )
        assert proof["acceptance"] == job["acceptance"]
        assert proof["acceptance"]["create_receipt"]["remote_id"] == f"msgbatch_{index}"
        assert proof["acceptance"]["shard_id"] == planned[index - 1]["shard_id"]
    assert (
        _proof(
            tmp_path,
            scope,
            seal,
            accepted[1],
            "--expected-create-proof-sha256",
            first["create_proof_sha256"],
        )["state"]
        == "mismatch"
    )
    final = _audit(tmp_path, scope)
    assert (
        _audit(tmp_path, scope, "--bundle-id", partial["manifest"]["bundle_id"])[
            "manifest"
        ]
        == partial["manifest"]
    )
    rows = records(companion(final, "members.jsonl"))
    assert [row["evidence"]["provider_result"] for row in rows] == [
        "errored",
        "succeeded",
        "succeeded",
        "succeeded",
    ]
    for index, job in enumerate(accepted, 1):
        submitted = [
            r["custom_id"] for r in json.loads(service.body(index))["requests"]
        ]
        observed = [
            r
            for r in rows
            if r["evidence"]["identity"]["submission_id"]
            == job["acceptance"]["submission_id"]
        ]
        assert [r["preparation"]["member_key"] for r in observed] == submitted
        assert [r["evidence"]["source_position"] for r in observed] == [1, 0]
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        assert records(verify_cut(tmp_path, scope, final, reader, seal)) == records(
            verify_cut(tmp_path, scope, partial, reader, seal)
        )
    (tmp_path / "wave-cuts.json").write_text(
        json.dumps(
            {
                "partial": partial["manifest_path"],
                "final": final["manifest_path"],
            }
        ),
        encoding="utf-8",
    )
    ordinary(tmp_path, "batch", "resume", *scope)
    assert _posts(service) == [("POST", BATCH)] * 2
    replayed = _audit(tmp_path, scope)
    assert records(companion(replayed, "members.jsonl")) == rows
    physical_usage = [
        r["evidence"]["usage"]
        for r in rows
        if r["evidence"]["provider_result"] == "succeeded"
    ]
    assert len({u["remote_response_id"] for u in physical_usage}) == 3
    assert sum(u["input_tokens"] for u in physical_usage) == 21
    assert sum(u["output_tokens"] for u in physical_usage) == 9


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_missing_member_holds_the_next_original_job(
    tmp_path: Path, comparative: bool
) -> None:
    service, scope, _ = prepare(tmp_path, comparative)
    service.set("missing", True)
    if not comparative:
        ordinary(tmp_path, "batch", "submit", *scope, code=3)
    wait = ordinary(
        tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves", code=3
    )["data"]
    assert "original_wave_release_unverified" in wait["collection"]["codes"]
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    assert _posts(service) == [("POST", BATCH)]
    report = _audit(tmp_path, scope)
    (tmp_path / "wave-cuts.json").write_text(
        json.dumps({"missing": report["manifest_path"]}), encoding="utf-8"
    )
    rows = records(companion(report, "members.jsonl"))
    assert [m["evidence"] is not None for m in rows] == [False, True, False, False]
    assert _status(tmp_path, scope)["batch"]["missing_members"] == 3
    cli(
        tmp_path,
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        report["manifest"]["bundle_id"],
        "--inspect",
        mode="closed",
        fault="forbid_ordinary_auth",
        code=2,
    )


def test_uncertain_second_create_is_never_reissued(tmp_path: Path) -> None:
    service, scope, _ = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    advance = ("batch", "collect", *scope, "--wait", "--advance-waves")
    ordinary(tmp_path, *advance, fault="after_batch_forward", code=77)
    assert _posts(service) == [("POST", BATCH)] * 2
    for action in ("submit", "resume"):
        ordinary(tmp_path, "batch", action, *scope, code=3)
    before = service.events()
    ordinary(tmp_path, *advance, code=3)
    assert service.events() == before
    assert _posts(service) == [("POST", BATCH)] * 2
    status = _status(tmp_path, scope)
    assert [j["state"] for j in status["original_jobs"]] == [
        "accepted",
        "acceptance_uncertain",
    ]
    assert status["batch"]["unresolved_operations"] == 1


def test_original_wave_create_is_held_at_the_deadline(tmp_path: Path) -> None:
    service, scope, _ = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    advance = (
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "10",
    )
    before = service.events()
    status = ordinary(tmp_path, *advance, fault="expire_at_create_boundary", code=3)[
        "data"
    ]
    assert service.events() == [*before, ("DEADLINE", "create")]
    assert [job["state"] for job in status["original_jobs"]] == [
        "accepted",
        "acceptance_uncertain",
    ]
    ordinary(tmp_path, *advance, code=3)
    assert _posts(service) == [("POST", BATCH)]


def test_fresh_wait_advances_originals_after_running_job_deadline(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare(tmp_path, False, jobs=3)
    service.set("status", "in_progress")
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    advance = ("batch", "collect", *scope, "--wait", "--advance-waves")
    events: list[BatchProgressEventV1] = []
    partial = ordinary(
        tmp_path,
        *advance,
        "--wait-seconds",
        "2",
        "--progress-jsonl",
        fault="advance_wait_clock",
        code=3,
        progress=events,
    )["data"]
    assert _posts(service) == [("POST", BATCH)]
    assert service.events()[-2:] == [("GET", BATCH + "/msgbatch_1"), ("WAIT", "2")]
    assert events[0].stage == "started"
    assert events[-1].stage == "deadline_expired"
    assert partial["batch"]["accepted_jobs"] == 1
    service.set("status", "ended")
    final = ordinary(tmp_path, *advance, "--wait-seconds", "20")["data"]
    assert final["batch"]["accepted_jobs"] == 3
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][0] == partial["original_jobs"][0]
    assert _posts(service) == [("POST", BATCH)] * 3


def test_original_wave_wait_stops_on_unfit_source_budget(tmp_path: Path) -> None:
    service, scope, _ = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    first = ordinary(
        tmp_path, "batch", "collect", *scope, "--wait", "--max-result-rows", "1", code=3
    )["data"]
    assert first["batch"]["missing_members"] == 3
    before = len(service.events())
    status = ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--max-io-steps",
        "40",
        code=3,
    )["data"]
    assert "collection_budget_unfit" in status["collection"]["codes"]
    assert status["collection"]["selection_pending"]
    assert status["batch"]["accepted_jobs"] == 1
    assert status["batch"]["missing_members"] == 3
    assert _posts(service) == [("POST", BATCH)]
    assert service.events()[before:] == [("GET", BATCH + "/msgbatch_1")]


@pytest.mark.parametrize("evidence", ["member", "create-binding", "operation-receipt"])
def test_original_wave_rechecks_earliest_release_at_forward(
    tmp_path: Path, evidence: str
) -> None:
    service, scope, _ = prepare(tmp_path, False, jobs=3)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    status = cli(tmp_path, "batch", "status", *scope, mode="closed")
    original = status["data"]
    job = original["original_jobs"][0]
    if evidence == "member":
        first, *_ = records(companion(_audit(tmp_path, scope), "members.jsonl"))
        reference = f"batch/members/{first['preparation']['member_key']}.json"
    elif evidence == "create-binding":
        reference = f"batch/anthropic-original-create/{job['shard_id']}.json"
    else:
        reference = f"batch/operations/{job['acceptance']['submission_id']}.json"
    path = Path(status["artifacts"]["run_directory"]) / reference
    saved = path.read_bytes()
    service.set("remove_wave_reference", reference)
    advance = ("batch", "collect", *scope, "--wait", "--advance-waves")
    before = service.events()
    ordinary(tmp_path, *advance, fault="lose_earlier_wave_evidence", code=1)
    assert not path.exists()
    assert service.events() == before

    # Restoring the exact earlier evidence leaves the third intent unresolved.
    path.write_bytes(saved)
    reopened = ordinary(tmp_path, *advance, code=3)["data"]
    assert reopened["original_jobs"][:2] == original["original_jobs"][:2]
    assert reopened["original_jobs"][2]["state"] == "acceptance_uncertain"
    assert reopened["batch"]["unresolved_operations"] == 1
    assert service.events() == before


def test_exhausted_cursor_cannot_replace_a_missing_committed_receipt(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    before = service.events()
    with corrupt_synthetic_registry(
        tmp_path / "store" / "registry.sqlite3",
        "batch_member_receipts_immutable_delete",
    ) as registry:
        registry.execute(
            "DELETE FROM batch_member_receipts WHERE rowid=(SELECT min(rowid) FROM batch_member_receipts)"
        )
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves", code=3)
    assert service.events() == before


def test_repeat_message_id_from_prior_job_gets_no_second_observation(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    second = json.loads(service.body(2))["requests"]
    first_row = service.result_rows(2, second, False)[0]
    first_row["result"]["message"]["id"] = "msg_1"
    service.set("wire_overrides", {"0": json.dumps(first_row)})
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=1)
    rows = records(companion(_audit(tmp_path, scope), "members.jsonl"))
    assert [row["evidence"] is not None for row in rows] == [True, True, False, False]
    assert _posts(service) == [("POST", BATCH)] * 2


@pytest.mark.parametrize("transition", ["advance", "complete"])
def test_missing_first_wave_receipt_blocks_later_transition(
    tmp_path: Path, transition: str
) -> None:
    service, scope, _ = prepare(tmp_path, False, jobs=3)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    if transition == "complete":
        ordinary(tmp_path, "batch", "resume", *scope, code=3)
        ordinary(
            tmp_path,
            "batch",
            "collect",
            *scope,
            "--wait",
            fault="before_wave_finish",
            code=77,
        )
    accepted = 2 if transition == "advance" else 3
    assert _posts(service) == [("POST", BATCH)] * accepted
    status = cli(tmp_path, "batch", "status", *scope, mode="closed")
    batch = status["data"]["batch"]
    assert status["run_status"] != "completed"
    assert batch["accepted_jobs"] == accepted
    assert batch["missing_members"] == 2 * (3 - accepted)
    assert batch["recovery_required"] == (transition == "advance")

    # Leave the registry bridge, normalized rows and owned EOF in place.
    # Aggregate counts cannot see that the first job lost its named receipt.
    cut = _audit(tmp_path, scope)
    first, *_ = records(companion(cut, "members.jsonl"))
    assert (
        first["evidence"]["identity"]["submission_id"]
        == (status["data"]["original_jobs"][0]["acceptance"]["submission_id"])
    )
    key = first["preparation"]["member_key"]
    (
        Path(status["artifacts"]["run_directory"]) / "batch" / "members" / f"{key}.json"
    ).unlink()
    assert _status(tmp_path, scope)["batch"] == batch

    before = service.events()
    commands: list[tuple[str, ...]] = [
        ("resume",),
        ("collect", "--wait", "--advance-waves"),
    ]
    if transition == "complete":
        commands.append(("collect", "--wait"))
    for action, *options in commands:
        try:
            ordinary(tmp_path, "batch", action, *scope, *options, code=1)
        finally:
            assert service.events() == before

    reopened = cli(tmp_path, "batch", "status", *scope, mode="closed")
    assert reopened["data"]["batch"] == batch
    assert reopened["run_status"] == status["run_status"]


def test_comparative_practical_request_boundary(tmp_path: Path) -> None:
    count = 640
    service, scope, manifest, schedule = comparative_case(
        tmp_path, HAIKU, repeats=count - 1
    )
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    plan = plan_batch_jobs("001", store=tmp_path / "store")
    assert plan.targets.max_requests == 5000
    assert plan.effective_limits.max_requests == count
    assert [len(job.members) for job in plan.jobs] == [count, 1]
    assert all(job.input_bytes < 4 * 1024**2 for job in plan.jobs)
    assert plan.queue is not None and plan.queue.available is None
    assert plan.queue.demand == len(schedule)

    first_job = _status(tmp_path, scope)["original_jobs"][0]
    first = _submit_practical_original(tmp_path, service, scope, seal, first_job)
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        fault="after_batch_cursor",
        code=77,
    )
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--max-result-rows",
        "129",
        code=3,
    )
    partial = _status(tmp_path, scope)
    assert partial["batch"]["missing_members"] == count - 129
    assert _proof(tmp_path, scope, seal, partial["original_jobs"][0]) == first
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    assert _posts(service) == [("POST", BATCH)]
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
    final = _status(tmp_path, scope)
    assert _proof(tmp_path, scope, seal, final["original_jobs"][0]) == first
    assert final["batch"]["accepted_jobs"] == 2
    assert final["batch"]["missing_members"] == 0
    assert _posts(service) == [("POST", BATCH)] * 2
    report = _audit(tmp_path, scope)
    evidence = records(companion(report, "members.jsonl"))
    usage = [row["evidence"]["usage"] for row in evidence]
    assert len({row["observation_id"] for row in usage}) == len(usage) == count + 1
    assert sum(row["input_tokens"] for row in usage) == 7 * (count + 1)
    assert sum(row["output_tokens"] for row in usage) == 3 * (count + 1)
    for index, job in enumerate(plan.jobs, 1):
        body = service.body(index)
        assert len(body) == job.input_bytes
        assert [row["custom_id"] for row in json.loads(body)["requests"]] == [
            member.member_key for member in job.members
        ]
    reader = (
        cli(tmp_path, "installed-identity", mode="closed")["data"]
        if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
        else None
    )
    links = records(verify_cut(tmp_path, scope, report, reader, seal))
    rows = records(companion(report, "results.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in rows}
    by_member = {row["preparation"]["member_key"]: row["evidence"] for row in evidence}
    assert len(rows) == len(by_attempt) == len(links) == len(schedule)
    assert {link["pair_uid"] for link in links} == {
        pair["pair_uid"] for pair in schedule
    }
    assert len({row["winner_id"] for row in rows}) == 2
    for link in links:
        row = by_attempt[link["attempt_id"]]
        assert row["status"] == "complete"
        for field in ("pair_uid", "request_uid", "original_order", "presented_order"):
            assert row[field] == link[field]
        assert row["winner_id"] == link["presented_order"][0]
        assert row["p_left"] is row["p_right"] is None
        identity = by_member[link["member_key"]]["identity"]
        assert (identity["attempt_id"], identity["request_uid"]) == (
            row["attempt_id"],
            row["request_uid"],
        )
    traffic = service.events()
    retry = ("batch", "retry", *scope, "--bundle-id", report["manifest"]["bundle_id"])
    selection = cli(tmp_path, *retry, "--inspect", mode="closed")["data"]
    rejected = ordinary(
        tmp_path,
        *retry,
        "--retry-id",
        "retry-outside-envelope",
        "--expected-create-proof-sha256",
        selection["create_proof_sha256"],
        fault="forbid_ordinary_auth",
        code=2,
    )
    assert "at most 512 requests in each original job" in rejected["error"]["message"]
    ordinary(tmp_path, "batch", "resume", *scope)
    assert service.events() == traffic


def _submit_practical_original(
    root: Path, service: Service, scope: tuple[str, ...], seal: str, job: dict[str, Any]
) -> dict[str, Any]:
    # Keep local create preflight time out of the practical Batch checks.
    started = monotonic()
    submit = ordinary(
        root, "batch", "submit", *scope, fault="fixed_submit_clock", code=3
    )
    elapsed = monotonic() - started
    proof = _proof(root, scope, seal, job)
    posts = _posts(service)
    batch = submit["data"]["batch"]
    acceptance = proof.get("acceptance")
    receipt_matches = bool(
        acceptance and acceptance["create_receipt"]["remote_id"] == "msgbatch_1"
    )
    if (
        batch["accepted_jobs"] == 1
        and posts == [("POST", BATCH)]
        and proof["state"] == "accepted"
        and receipt_matches
    ):
        return proof

    # Report only typed diagnostic codes, independently of any retained body.
    with ReadOnlyRepository(root / "store", preserve_files=True) as repository:
        rows = repository.connection.execute(
            "SELECT record_json FROM batch_facts "
            "WHERE kind='status' AND entity_id LIKE 'anthropic-http:%' "
            "AND json_extract(record_json, '$.stage') = 'create' "
            "AND json_extract(record_json, '$.phase') = 'completion' "
            "ORDER BY fact_seq DESC LIMIT 4"
        )
        create_codes: set[str] = set()
        for (record,) in rows:
            diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate_json(record)
            create_codes.update(
                code
                for code in (diagnostic.error_type, diagnostic.interruption)
                if code is not None
            )
    collection_data = submit["data"].get("collection")
    collection_code_count: int | str = "unavailable"
    if collection_data is not None:
        try:
            collection = OpenAIBatchCollectionV1.model_validate_json(
                json.dumps(collection_data)
            )
        except ValidationError:
            pass
        else:
            collection_code_count = len(collection.codes)
    pytest.fail(
        "Expected one accepted original create from the synthetic submit. "
        f"submit_status={submit['status']}, elapsed_seconds={elapsed:.3f}, "
        f"synthetic_posts={len(posts)}, accepted_jobs={batch['accepted_jobs']}, "
        f"unresolved_operations={batch['unresolved_operations']}, "
        f"create_proof_state={proof['state']}, receipt_matches={receipt_matches}, "
        f"create_codes={sorted(create_codes)}, collection_code_count={collection_code_count}",
        pytrace=False,
    )


def test_practical_grouped_results_replay_above_legacy_source_bound(
    tmp_path: Path,
) -> None:
    count = 640
    service, scope, manifest = prepare_grouped(tmp_path, count)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    planned = _status(tmp_path, scope)["original_jobs"]
    assert len(planned) == 1
    plan = plan_batch_jobs("001", store=tmp_path / "store")
    assert len(plan.jobs[0].members) == count
    assert plan.jobs[0].input_bytes < 32 * 1024**2
    proof = _submit_practical_original(tmp_path, service, scope, seal, planned[0])
    explanations = {trait: explanation("001", trait) for trait in ("01", "02")}
    service.set(
        "message_override",
        json.dumps(
            {
                "scores": [
                    {
                        "trait_id": trait,
                        "category_label": "middle",
                        "explanation": value,
                    }
                    for trait, value in explanations.items()
                ]
            }
        ),
    )
    requests = json.loads(service.body())["requests"]
    frames = [
        len(json.dumps(row, separators=(",", ":")).encode()) + 1
        for row in service.result_rows(1, requests, False)
    ]
    assert len(frames) == count
    framed_bytes = 54 * 1024
    assert max(frames) < framed_bytes < 64 * 1024
    assert 32 * 1024**2 < count * framed_bytes < 40 * 1024**2
    service.set("frame_size", [framed_bytes] * count)
    service.set("fragment_bytes", 16_381)
    service.set("declared_length", count * framed_bytes)

    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        fault="after_batch_cursor",
        code=77,
    )
    checkpoint = _status(tmp_path, scope)
    assert checkpoint["batch"]["missing_members"] == count - 1

    # Resume through fresh, row-bounded passes under the normal deadline.
    # Each pass verifies the saved prefix before importing more rows.
    rows_per_pass = 100
    for imported in range(1 + rows_per_pass, count, rows_per_pass):
        partial = ordinary(
            tmp_path,
            "batch",
            "resume",
            *scope,
            "--max-result-rows",
            str(rows_per_pass),
            code=3,
        )["data"]
        assert partial["batch"]["missing_members"] == count - imported
        assert partial["batch"]["recovery_required"]
        assert partial["collection"]["codes"] == []

    settled = ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    assert settled["run_status"] == "completed"
    final = _status(tmp_path, scope)
    assert final["batch"]["missing_members"] == 0
    assert not final["batch"]["recovery_required"]
    assert _proof(tmp_path, scope, seal, planned[0]) == proof
    cut = _audit(tmp_path, scope)
    members = records(companion(cut, "members.jsonl"))
    usage = [row["evidence"]["usage"] for row in members]
    assert len(members) == len({row["observation_id"] for row in usage}) == count
    assert sum(row["input_tokens"] for row in usage) == count * 7
    assert sum(row["output_tokens"] for row in usage) == count * 3
    rows = records(companion(cut, "results.jsonl"))
    assert len(rows) == count * 2
    assert {row["item_id"] for row in rows} == {f"{i:03}" for i in range(1, count + 1)}
    assert all(row["explanation"] == explanations[row["trait_id"]] for row in rows)
    by_attempt = {row["evidence"]["identity"]["attempt_id"]: row for row in members}
    for row in rows:
        member = by_attempt[row["attempt_id"]]["evidence"]
        assert row["request_uid"] == member["identity"]["request_uid"]
        assert row["raw_response_path"] == member["retained"]["relative_path"]
    traffic = service.events()
    assert _posts(service) == [("POST", BATCH)]
    ordinary(tmp_path, "batch", "resume", *scope)
    assert service.events() == traffic


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_practical_byte_split_uses_encoded_messages_post(
    tmp_path: Path, comparative: bool
) -> None:
    count = 30
    responses = tmp_path / "responses.jsonl"
    if comparative:
        spec = study_spec(HAIKU)
        spec.update(input=str(responses), capture="full")
        first = records(CJ / "pairs_demo.jsonl")[0]
        reverse = records(CJ / "pairs_reversal_demo.jsonl")[0]
        pairs = tmp_path / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in (
                    first,
                    reverse,
                    *(
                        first
                        | {
                            "pair_uid": f"{index:04}",
                            "source_pair_uid": first["pair_uid"],
                            "repetition_index": index,
                        }
                        for index in range(1, count - 1)
                    ),
                )
            ),
            encoding="utf-8",
        )
        spec["pairs"]["path"] = str(pairs)
        item_ids = (first["left_item_id"], first["right_item_id"])
    else:
        spec = json.loads(
            write_case(tmp_path, capture="full", count=count).read_bytes()
        )
        spec.update(
            model=HAIKU,
            generation={"max_output_tokens": 2048},
            prompt={"structured_output": "native", "native_mechanism": MECHANISM},
        )
        item_ids = tuple(f"{i:03}" for i in range(1, count + 1))
    text = 'Water was measured near the lower bank. 雪 "sample" retained.\n'
    text *= 10_000 if comparative else 20_000
    responses.write_text(
        "".join(
            json.dumps({"item_id": item_id, "text": text}, ensure_ascii=False) + "\n"
            for item_id in item_ids
        ),
        encoding="utf-8",
    )
    service, scope, manifest = prepare_case(tmp_path, spec)
    service.set("pairwise", comparative)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    planned = _status(tmp_path, scope)["original_jobs"]
    plan = plan_batch_jobs("001", store=tmp_path / "store")
    limit = plan.effective_limits.max_input_bytes
    assert limit == 32 * 1024**2
    assert plan.effective_limits.max_requests == 640
    assert plan.route_limits is not None
    assert plan.route_limits.max_result_record_bytes == 64 * 1024
    assert plan.route_limits.max_result_source_bytes == 40 * 1024**2
    first, second = plan.jobs
    assert len(planned) == 2 and not service.events()
    assert len(first.members) + len(second.members) == count
    assert (
        first.input_bytes <= limit < first.input_bytes + 1 + second.members[0].row_bytes
    )
    assert second.input_bytes > 100_000

    if not comparative:
        service.set("expire_original_positions", list(range(18)))
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_ordinary_create_binding",
        code=77,
    )
    proof = _proof(tmp_path, scope, seal, planned[0])
    assert proof["acceptance"]["create_receipt"]["remote_id"] == "msgbatch_1"
    traffic = service.events()
    cli(
        tmp_path, "batch", "collect", *scope, "--wait", mode="ordinary-replaced", code=2
    )
    assert service.events() == traffic
    ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        fault="after_batch_cursor",
        code=77,
    )
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    assert _posts(service) == [("POST", BATCH)]
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
    original = _audit(tmp_path, scope)
    original_jobs = records(companion(original, "jobs.jsonl"))
    for index, (job, recorded) in enumerate(
        zip(plan.jobs, original_jobs, strict=True), 1
    ):
        body = service.body(index)
        assert len(body) == job.input_bytes
        assert (
            hashlib.sha256(body).hexdigest()
            == recorded["preparation"]["input"]["sha256"]
        )
        assert [row["custom_id"] for row in json.loads(body)["requests"]] == [
            member.member_key for member in job.members
        ]
    complete = _status(tmp_path, scope)
    assert complete["batch"]["accepted_jobs"] == 2
    assert complete["batch"]["missing_members"] == 0
    assert _proof(tmp_path, scope, seal, planned[0]) == proof
    assert _posts(service) == [("POST", BATCH)] * 2
    original_members = records(companion(original, "members.jsonl"))
    members = original_members
    if not comparative:
        _retry_large_selection(
            tmp_path, service, scope, original["manifest"]["bundle_id"]
        )
        current = _audit(tmp_path, scope)
        members = records(companion(current, "members.jsonl"))
        assert members[:count] == original_members
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == len(usage)
    assert (
        sum(row["input_tokens"] or 0 for row in usage)
        == (count if comparative else count - 1) * 7
    )
    traffic = service.events()
    ordinary(tmp_path, "batch", "resume", *scope)
    assert service.events() == traffic


def _retry_large_selection(
    root: Path, service: Service, scope: tuple[str, ...], bundle: str
) -> None:
    retry = ("batch", "retry", *scope, "--bundle-id", bundle)
    selection = cli(root, *retry, "--inspect", mode="closed")["data"]
    eligible = [
        row for row in selection["requests"] if row["reason"] == "verified_expiration"
    ]
    assert len(eligible) == 18
    selected = eligible[1:]
    retry += (
        "--retry-id",
        "retry-large",
        "--expected-create-proof-sha256",
        selection["create_proof_sha256"],
        *(
            flag
            for row in reversed(selected)
            for flag in ("--request-uid", row["request_uid"])
        ),
    )
    ordinary(root, *retry, fault="after_anthropic_retry_attempts", code=77)
    traffic = service.events()
    ordinary(root, "batch", "collect", *scope, "--wait", code=3)
    assert service.events() == traffic
    ordinary(root, *retry, fault="after_ordinary_create_binding", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    original = {
        row["custom_id"]: row["params"]
        for row in json.loads(service.body(1))["requests"]
    }
    body = service.body(3)
    assert 16 * 1024**2 < len(body) <= 32 * 1024**2
    child = json.loads(body)["requests"]
    assert [row["params"] for row in child] == [
        original[row["member_key"]] for row in selected
    ]
    assert not {row["custom_id"] for row in child} & original.keys()
    ordinary(root, "batch", "collect", *scope, "--wait")
    traffic = service.events()
    settled = ordinary(root, *retry)["data"]
    assert settled["successful_requests"] == len(selected)
    assert settled["create_receipt"]["remote_id"] == "msgbatch_3"
    assert service.events() == traffic
