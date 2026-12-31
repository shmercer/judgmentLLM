"""Original public Responses waves through independent installed CLI processes."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
from collections.abc import Generator
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from batch_clock import batch_clock
from fixture_artifacts import snapshot
from openai_batch_fixture import Service, install, specification
from test_openai_batch_retry_selection import error_row
from test_openai_comparative_batch_cli import MODELS, study_config
from test_openai_responses_batch_study import MECHANISM, cli, companion, records

from judgmentllm import (
    BatchRubricScheduleV2,
    acollect_batch,
    export_batch_rubric_schedule,
    native_batch,
    plan_batch_jobs,
)
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationReceiptV1,
    BatchStopV1,
)
from judgmentllm.config import load_run_spec
from judgmentllm.execution import _openai_original_waves
from judgmentllm.lifecycle_models import BatchProgressEventV1
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.persistence.native_batch import fact, put
from judgmentllm.persistence.ownership import ExecutorOwnership, executor_is_active
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    Repository,
    run_directory_path,
)
from judgmentllm.planning import stable_id

POSTS = [("POST", "/v1/files"), ("POST", "/v1/batches")]
study_capacity_resource = pytest.mark.skipif(
    os.environ.get("JUDGMENTLLM_TEST_OPENAI_RESOURCE") != "1",
    reason="Run the installed study capacity campaign separately from routine CI",
)


def prepare(
    root: Path,
    *,
    comparative: bool = False,
    requests: int = 3,
    explanations: int = 0,
    input_padding: int = 0,
    job_options: tuple[str, ...] = (),
    expected_jobs: int | None = None,
    reduced_jobs: bool = True,
    legacy_envelope: bool = True,
    traits: int = 2,
    timeout_seconds: float = 35,
    explanation_sample: str | None = None,
    stream_uploads: bool = False,
    model: str | None = None,
    managed_catalog: bool = False,
):
    if comparative:
        config = study_config(MODELS[0])
        source = root / "items.jsonl"
        source.write_text(
            '{"item_id":"001","text":"First synthetic essay."}\n'
            '{"item_id":"002","text":"Second synthetic essay."}\n',
            encoding="utf-8",
        )
        pairs = root / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(
                    {
                        "pair_id": "01",
                        "pair_uid": f"{index:03d}",
                        "trait_id": "01",
                        "left_item_id": "001",
                        "right_item_id": "002",
                        "presented_order": ["002", "001"]
                        if index % 2
                        else ["001", "002"],
                    }
                )
                + "\n"
                for index in range(1, requests + 1)
            ),
            encoding="utf-8",
        )
        config["input"] = {"path": str(source), "format": "jsonl"}
        config["pairs"] = {"path": str(pairs), "format": "jsonl"}
        config["criteria"] = [
            {"trait_id": "01", "name": "Quality", "description": "Compare"}
        ]
    else:
        config = specification(
            root, responses=requests, traits=traits, explanations=bool(explanations)
        ).model_dump(mode="json")
        config["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
        config["generation"] = {"max_output_tokens": 32_768 if explanations else 1024}
        if input_padding:
            source = Path(config["input"]["path"])
            padded = source.with_suffix(".padded.jsonl")
            with (
                source.open(encoding="utf-8") as incoming,
                padded.open("w", encoding="utf-8") as outgoing,
            ):
                for line in incoming:
                    item = json.loads(line)
                    item["text"] += "é" * input_padding
                    outgoing.write(json.dumps(item, ensure_ascii=False) + "\n")
            padded.replace(source)
    if model is not None:
        config["model"] = model
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    store = root / "store"
    if managed_catalog:
        ManagedCatalog(store).bootstrap()
    selection = ("--run", "001", "--store", str(store))
    service = Service(root / "service.sqlite")
    if stream_uploads:
        service.set("stream_uploads", True)
    if legacy_envelope:
        service.set("legacy_original_envelope", True)
    if reduced_jobs:
        service.set("original_wave_members", 2)
    prepared = cli(
        root,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(path),
        *job_options,
        study=True,
        key="",
        timeout_seconds=timeout_seconds,
    )
    assert service.events() == []
    assert prepared["batch"]["jobs"] == (expected_jobs or (requests + 1) // 2)
    service.configure(
        store,
        load_run_spec(path),
        padding=explanations,
        explanation_sample=explanation_sample,
    )
    return selection, service, prepared


def posts(service: Any):
    return [event for event in service.events() if event[0] == "POST"]


def test_managed_original_only_wait_keeps_existing_identity(tmp_path: Path) -> None:
    selection, service, _ = prepare(
        tmp_path,
        requests=2,
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        managed_catalog=True,
        job_options=("--max-job-requests", "2"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    original_job = submitted["original_jobs"][0]["acceptance"]
    rejected = invoke(
        "collect",
        *selection,
        "--wait",
        "--original-only",
        "--advance-waves",
        full_envelope=True,
        exit_code=2,
    )
    assert rejected["status"] == "error" and posts(service) == POSTS
    result = invoke("collect", *selection, "--wait", "--original-only")
    assert result["original_jobs"][0]["acceptance"] == original_job
    assert result["batch"]["missing_members"] == 0
    assert posts(service) == POSTS


def named_audit(root: Path, selection: tuple[str, ...]):
    audit = cli(root, "results", "provenance", *selection)
    bundle = audit["manifest"]["bundle_id"]
    assert audit == cli(
        root, "results", "provenance", *selection, "--bundle-id", bundle
    )
    return audit


def wave_schedule(
    root: Path,
    selection: tuple[str, ...],
    audit: dict[str, Any],
    *flags: str,
    exit_code: int = 0,
    digest: str | None = None,
) -> dict[str, Any]:
    destination = root / "rubric-schedule"
    destination.mkdir(exist_ok=True)
    manifest = audit["manifest"]
    return cli(
        root,
        "batch",
        "rubric-schedule",
        *selection,
        "--source-manifest-sha256",
        manifest["cut"]["source_manifest_sha256"],
        "--bundle-id",
        manifest["bundle_id"],
        "--audit-manifest-sha256",
        digest or bytes_digest(Path(audit["manifest_path"]).read_bytes()),
        "--destination",
        str(destination),
        *flags,
        key="",
        full_envelope=True,
        exit_code=exit_code,
    )


def test_installed_rubric_wave_schedule_at_acceptance(tmp_path: Path) -> None:
    selection, service, prepared = prepare(tmp_path, explanations=1)
    before_acceptance = named_audit(tmp_path, selection)
    assert (
        wave_schedule(tmp_path, selection, before_acceptance, exit_code=1)["error"][
            "category"
        ]
        == "execution"
    )
    cli(tmp_path, "batch", "submit", *selection, study=True, exit_code=3)
    empty = named_audit(tmp_path, selection)

    # Screen an explicit zero and a blank requested explanation in real fixture responses.
    file_id = "file-output_1"
    wire_rows = [json.loads(line) for line in service.file(file_id)[0].splitlines()]
    zero, blank = (row["response"]["body"] for row in wire_rows)
    zero["usage"].update(
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        input_tokens_details={"cached_tokens": 0},
        output_tokens_details={"reasoning_tokens": 0},
    )
    text = blank["output"][0]["content"][0]
    output = json.loads(text["text"])
    output["scores"][0]["explanation"] = " "
    text["text"] = json.dumps(output)
    output_bytes = b"".join(json.dumps(row).encode() + b"\n" for row in wire_rows)
    service.file(file_id, body=output_bytes, declared=len(output_bytes))
    cli(tmp_path, "batch", "collect", *selection, "--wait", study=True, exit_code=3)
    partial = named_audit(tmp_path, selection)

    historical = wave_schedule(tmp_path, selection, empty)
    descriptor = historical["data"]
    assert descriptor["disposition"] == "partial"
    assert empty["manifest"]["cut"]["result_high_water_mark"] == 0
    assert descriptor["audit_manifest"] == empty["manifest"]
    plan = records(Path(historical["artifacts"]["rubric_schedule"]))
    assert len(plan) == 6 and all(row["explanation_requested"] for row in plan)
    assert {row["item_id"] for row in plan} == {"000", "001", "002"}
    assert (
        wave_schedule(tmp_path, selection, partial)["data"]["file"]
        == descriptor["file"]
    )
    results = records(companion(partial, "results.jsonl"))
    assert {row["item_id"] for row in plan} - {row["item_id"] for row in results} == {
        "002"
    }
    assert any(
        row["status"] == "invalid" and row["explanation"] is None for row in results
    )
    members = records(companion(partial, "members.jsonl"))
    assert sorted(
        row["evidence"]["usage"]["input_tokens"] for row in members if row["evidence"]
    ) == [0, 20]
    python_schedule = export_batch_rubric_schedule(
        "001",
        store=selection[-1],
        destination=tmp_path / "rubric-schedule",
        source_manifest_sha256=prepared["source_manifest_sha256"],
        bundle_id=empty["manifest"]["bundle_id"],
        audit_manifest_sha256=descriptor["audit"]["manifest_sha256"],
    )
    assert isinstance(python_schedule, BatchRubricScheduleV2)
    assert (
        python_schedule.model_dump(
            mode="json", exclude={"artifacts", "run_id", "schema_version"}
        )
        == descriptor
    )


@pytest.mark.parametrize("missing_marker", [False, True], ids=["withheld", "gap"])
def test_installed_rubric_wave_schedule_exhausted_withheld_position(
    tmp_path: Path, missing_marker: bool
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    file_id = "file-output_1"
    withheld, accepted = map(json.loads, service.file(file_id)[0].splitlines())
    withheld["response"]["request_id"] = "01234567-89ab-7cde-8fab-0123456789ab"
    body = b"".join(json.dumps(row).encode() + b"\n" for row in (withheld, accepted))
    service.file(file_id, body=body, declared=len(body))
    collected = invoke("collect", *selection, "--wait", exit_code=3)
    assert collected["batch"]["missing_members"] == 2
    invoke("collect", *selection, "--wait", exit_code=3)
    store = Path(selection[-1])
    if missing_marker:
        # Break only the position witness in this disposable store before audit publication.
        with corrupt_synthetic_registry(
            store / "registry.sqlite3", "batch_facts_immutable_delete"
        ) as db:
            assert (
                db.execute("DELETE FROM batch_facts WHERE kind='withheld'").rowcount
                == 1
            )
    audit = named_audit(tmp_path, selection)
    controls = records(companion(audit, "controls.jsonl"))
    exhausted = [row for row in controls if row["record"].get("exhausted")]
    assert sorted(row["record"]["position"] for row in exhausted) == [0, 2]
    assert sum(row["kind"] == "withheld" for row in controls) == (
        0 if missing_marker else 1
    )
    assert len(records(companion(audit, "results.jsonl"))) == 2
    before, traffic = snapshot(store), service.events()
    if missing_marker:
        reply = wave_schedule(tmp_path, selection, audit, exit_code=1)
        assert reply["error"]["category"] == "execution"
        assert not list((tmp_path / "rubric-schedule").iterdir())
    else:
        reply = wave_schedule(tmp_path, selection, audit)
        assert reply["data"]["disposition"] == "partial"
        assert reply["data"]["audit_manifest"] == audit["manifest"]
        plan = records(Path(reply["artifacts"]["rubric_schedule"]))
        assert len(plan) == 6 and len({row["task_id"] for row in plan}) == 6
        assert sum(row["member_key"] == withheld["custom_id"] for row in plan) == 2
        result_ids = {
            row["task_id"] for row in records(companion(audit, "results.jsonl"))
        }
        assert result_ids == {
            row["task_id"] for row in plan if row["member_key"] == accepted["custom_id"]
        }
        denied = wave_schedule(
            tmp_path, selection, audit, "--require-settled", exit_code=1
        )
        assert denied["error"]["category"] == "execution"
    assert snapshot(store) == before and service.events() == traffic


@pytest.mark.parametrize("missing_marker", [False, True], ids=["partial", "gap"])
def test_installed_rubric_wave_schedule_checks_error_eof_with_incomplete_output(
    tmp_path: Path, missing_marker: bool
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    # An error with an unknown member key advances the error cursor without a receipt.
    body = error_row("0" * 64, "batch_expired")
    service.file("file-error_1", body=body, declared=len(body))
    for _ in range(2):
        invoke("collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3)

    store = Path(selection[-1])
    if missing_marker:
        with corrupt_synthetic_registry(
            store / "registry.sqlite3", "batch_facts_immutable_delete"
        ) as db:
            assert (
                db.execute("DELETE FROM batch_facts WHERE kind='withheld'").rowcount
                == 1
            )
    audit = named_audit(tmp_path, selection)
    controls = records(companion(audit, "controls.jsonl"))
    sources = {
        row["record"]["role"]: row["record"]["source_id"]
        for row in controls
        if row["record"].get("record_type") == "openai_batch_ready_v1"
    }
    cursors = {
        row["entity_id"]: row["record"]
        for row in controls
        if row["kind"] == "cursor" and row["entity_id"] in sources.values()
    }
    assert cursors[sources["output"]]["position"] == 1
    assert not cursors[sources["output"]].get("exhausted")
    assert cursors[sources["error"]]["position"] == 1
    assert cursors[sources["error"]]["exhausted"]
    assert [row["entity_id"] for row in controls if row["kind"] == "withheld"] == (
        [] if missing_marker else [sources["error"] + ":0"]
    )
    assert len(records(companion(audit, "results.jsonl"))) == 2
    before, traffic = snapshot(store), service.events()
    if missing_marker:
        rejected = wave_schedule(tmp_path, selection, audit, exit_code=1)
        assert rejected["error"]["category"] == "execution"
        assert not list((tmp_path / "rubric-schedule").iterdir())
    else:
        reply = wave_schedule(tmp_path, selection, audit)
        assert reply["data"]["disposition"] == "partial"
        assert reply["data"]["audit_manifest"] == audit["manifest"]
        assert len(records(Path(reply["artifacts"]["rubric_schedule"]))) == 6
        denied = wave_schedule(
            tmp_path, selection, audit, "--require-settled", exit_code=1
        )
        assert denied["error"]["category"] == "execution"
    assert snapshot(store) == before and service.events() == traffic


@pytest.mark.parametrize("change", ["metadata", "prefix", "slow_prefix"])
def test_installed_rubric_wave_schedule_classifies_named_source_conflicts(
    tmp_path: Path, change: str
) -> None:
    expanded = change == "slow_prefix"
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1 if expanded else 2,
        reduced_jobs=not expanded,
        job_options=("--max-job-requests", "3") if expanded else (),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=0 if expanded else 3)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    file_id = "file-output_1"
    body = service.file(file_id)[0]
    invoke("collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3)
    earlier = named_audit(tmp_path, selection)
    assert len(records(companion(earlier, "results.jsonl"))) == 2
    if change == "metadata":
        service.file(file_id, declared=len(body) + 1)
    else:
        changed = body.replace(
            b"synthetic-reported-model", b"synthetic-observed-model", 1
        )
        assert changed != body and len(changed) == len(body)
        service.file(file_id, body=changed)
    bounds = ()
    if expanded:
        service.set("fragment_bytes", 64)
        service.set(
            "content_seconds_per_byte", 36 / len(body.splitlines(keepends=True)[0])
        )
        bounds = ("--wait-seconds", "90")
    failed = invoke("collect", *selection, "--wait", *bounds, exit_code=1)
    assert "source_conflict" in failed["collection"]["codes"]
    if expanded:
        assert posts(service) == POSTS
    later = named_audit(tmp_path, selection)
    assert (
        later["manifest"]["cut"]["fact_high_water_mark"]
        > earlier["manifest"]["cut"]["fact_high_water_mark"]
    )
    controls = records(companion(later, "controls.jsonl"))
    assert not any(row["kind"] == "conflict" for row in controls)
    assert any(
        row["kind"] == "cursor" and row["record"].get("code") == "source_conflict"
        for row in controls
    )
    for name in ("results.jsonl", "results.csv", "results_r.csv"):
        assert (
            companion(later, name).read_bytes() == companion(earlier, name).read_bytes()
        )
    store = Path(selection[-1])
    before, traffic = snapshot(store), service.events()
    original = wave_schedule(tmp_path, selection, earlier)
    assert original["data"]["disposition"] == "partial"
    conflicted = wave_schedule(tmp_path, selection, later)
    assert conflicted["data"]["disposition"] == "unknown"
    assert original["data"]["file"] == conflicted["data"]["file"]
    assert conflicted["data"]["audit_manifest"] == later["manifest"]
    denied = wave_schedule(tmp_path, selection, later, "--require-settled", exit_code=1)
    assert denied["error"]["category"] == "execution"
    assert wave_schedule(tmp_path, selection, earlier) == original
    assert snapshot(store) == before and service.events() == traffic


def exercise_original_waves(
    tmp_path: Path,
    comparative: bool,
    *,
    automatic: bool = False,
    legacy_envelope: bool = True,
):
    selection, service, prepared = prepare(
        tmp_path,
        comparative=comparative,
        legacy_envelope=legacy_envelope,
        reduced_jobs=legacy_envelope,
        job_options=("--max-job-requests", "25000", "--queue-input-tokens", "22000")
        if automatic
        else (),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    assert [j["state"] for j in prepared["original_jobs"]] == [
        "ready",
        "capacity_waiting",
    ]

    first = invoke("submit", *selection, exit_code=3)
    assert first["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert [j["state"] for j in first["original_jobs"]] == [
        "accepted",
        "capacity_waiting",
    ]
    assert posts(service) == POSTS

    partial_status = invoke("collect", *selection, "--wait", exit_code=3)
    assert partial_status["batch"]["missing_members"] == 1
    assert posts(service) == POSTS
    partial_audit = named_audit(tmp_path, selection)
    assert partial_audit["manifest"]["cut"]["member_receipt_count"] == 2
    inspected = invoke(
        "retry",
        *selection,
        "--bundle-id",
        partial_audit["manifest"]["bundle_id"],
        "--inspect",
        key="",
    )
    assert [row["reason"] for row in inspected["requests"]] == [
        "successful",
        "successful",
        "missing_member_evidence",
    ]
    traffic = list(service.events())
    invoke(
        "resume",
        *selection,
        key="synthetic-replacement-key",
        exit_code=2,
        error_message="OpenAI Batch waves require their original credential",
    )
    assert service.events() == [*traffic, ("LOOKUP", "openai")]

    if automatic:
        final = invoke(
            "collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "20"
        )
        second = final["original_jobs"][1]["acceptance"]
        assert second["create_receipt"]["remote_id"] == "batch_2"
    else:
        # Interrupt after Wave 2's create receipt is saved and before SQL projection.
        invoke("resume", *selection, cut="create-receipt", exit_code=77)
        assert posts(service) == POSTS * 2
        before = invoke("status", *selection, key="")
        second = before["original_jobs"][1]["acceptance"]
        assert second["create_receipt"]["remote_id"] == "batch_2"
        assert before["batch"]["accepted_jobs"] == 1

        recovered = invoke("collect", *selection, "--wait", exit_code=3)
        assert recovered["original_jobs"][1]["acceptance"] == second
        final = invoke("collect", *selection, "--wait")
    assert final["batch"]["accepted_jobs"] == 2
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][1]["acceptance"] == second
    assert posts(service) == POSTS * 2
    assert ("GET", "/v1/batches/batch_2") in service.events()
    assert ("GET", "/v1/files/file-output_2/content") in service.events()

    audit = named_audit(tmp_path, selection)
    jobs = records(companion(audit, "jobs.jsonl"))
    members = records(companion(audit, "members.jsonl"))
    assert [j["remote_id"] for j in jobs] == ["batch_1", "batch_2"]
    assert [len(m["result_ids"]) for m in members] == [1 if comparative else 2] * 3
    assert len({m["preparation"]["attempt_id"] for m in members}) == 3
    assert sum(m["evidence"]["usage"]["input_tokens"] for m in members) == 60
    assert sum(m["evidence"]["usage"]["output_tokens"] for m in members) == 30
    with service.connect() as db:
        uploads = db.execute(
            "SELECT body FROM files WHERE purpose='batch' ORDER BY id"
        ).fetchall()
    for job, (body,) in zip(jobs, uploads, strict=True):
        assert bytes_digest(body) == job["preparation"]["input"]["sha256"]
        assert [json.loads(row)["custom_id"] for row in body.splitlines()] == [
            m["preparation"]["member_key"]
            for m in members
            if m["preparation"]["shard_id"] == job["preparation"]["shard_id"]
        ]
    if comparative:
        links = invoke("crosswalk", *selection, "--file", key="", full_envelope=True)
        rows = records(Path(links["artifacts"]["crosswalk"]))
        assert [row["presented_order"] for row in rows] == [
            ["002", "001"],
            ["001", "002"],
            ["002", "001"],
        ]
        assert [row["original_order"] for row in rows] == [["001", "002"]] * 3
        assert [row["pair_uid"] for row in rows] == ["001", "002", "003"]
        assert [row["attempt_id"] for row in rows] == [
            member["preparation"]["attempt_id"] for member in members
        ]
    invoke("collect", *selection, "--wait")
    assert posts(service) == POSTS * 2
    assert (
        records(companion(named_audit(tmp_path, selection), "members.jsonl")) == members
    )
    bundle = partial_audit["manifest"]["bundle_id"]
    assert (
        cli(tmp_path, "results", "provenance", *selection, "--bundle-id", bundle)
        == partial_audit
    )
    return partial_audit, audit, final


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_original_waves(tmp_path: Path, comparative: bool) -> None:
    exercise_original_waves(tmp_path, comparative)


@pytest.mark.r_interop
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
@pytest.mark.parametrize("legacy_envelope", [True, False], ids=["legacy", "study"])
def test_r_reads_installed_original_wave_result_shape(
    tmp_path: Path, comparative: bool, legacy_envelope: bool
) -> None:
    partial_audit, final_audit, final_status = exercise_original_waves(
        tmp_path, comparative, automatic=True, legacy_envelope=legacy_envelope
    )
    status_path = tmp_path / "final-status.json"
    status_path.write_text(json.dumps(final_status), encoding="utf-8")
    rscript = shutil.which("Rscript")
    assert rscript is not None
    script = Path(__file__).parent / "fixtures/openai_original_waves.R"
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(script),
            str(status_path),
            str(companion(partial_audit, "results.jsonl")),
            str(companion(final_audit, "results.jsonl")),
            str(companion(final_audit, "results_r.csv")),
            str(companion(final_audit, "members.jsonl")),
            "comparative" if comparative else "rubric",
            "legacy" if legacy_envelope else "study",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lost_create_ack_keeps_capacity_held_without_replay(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, requests=5)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    invoke("collect", *selection, "--wait", exit_code=3)
    service.set("lose_create_ack", True)
    pending = invoke("resume", *selection, exit_code=3)
    assert [j["state"] for j in pending["original_jobs"]] == [
        "accepted",
        "acceptance_uncertain",
        "capacity_waiting",
    ]
    assert pending["batch"]["unresolved_operations"] == 1
    assert posts(service) == POSTS * 2
    service.set("lose_create_ack", False)
    for command in (("resume",), ("submit",), ("collect", "--wait", "--advance-waves")):
        reopened = invoke(*command, *selection, exit_code=3)
        assert reopened["original_jobs"] == pending["original_jobs"]
    assert posts(service) == POSTS * 2


@pytest.mark.parametrize("legacy_envelope", [True, False])
def test_restart_after_upload_receipt_uses_same_file(
    tmp_path: Path, legacy_envelope: bool
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        reduced_jobs=legacy_envelope,
        legacy_envelope=legacy_envelope,
        job_options=() if legacy_envelope else ("--max-job-requests", "2"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="after_batch_operation_receipt", exit_code=77)
    assert posts(service) == POSTS[:1]
    booked = invoke("status", *selection, key="")
    assert booked["original_jobs"][0]["state"] == "upload_accepted"
    invoke("submit", *selection, key="synthetic-replacement-key", exit_code=2)
    assert posts(service) == POSTS[:1]
    submitted = invoke("resume", *selection, exit_code=3)
    assert submitted["original_jobs"][0]["state"] == "accepted"
    assert posts(service) == POSTS


@pytest.mark.parametrize(
    ("boundary", "state", "resumed_posts"),
    [
        ("after_openai_original_wave", "ready", POSTS),
        ("after_batch_intent", "acceptance_uncertain", []),
    ],
)
def test_interruption_before_first_forward(
    tmp_path: Path, boundary: str, state: str, resumed_posts: list[tuple[str, str]]
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut=boundary, exit_code=77)
    assert posts(service) == []
    pending = invoke("status", *selection, key="")
    assert pending["original_jobs"][0]["state"] == state
    invoke("resume", *selection, exit_code=3)
    assert posts(service) == resumed_posts


@contextmanager
def corrupt_synthetic_registry(
    db_path: Path, *triggers: str
) -> Generator[sqlite3.Connection]:
    """Restore the immutable schema after injecting damage into a disposable fixture."""
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("BEGIN")
        definitions: list[str] = []
        for trigger in triggers:
            (definition,) = db.execute(
                "SELECT sql FROM sqlite_schema WHERE type='trigger' AND name=?",
                (trigger,),
            ).fetchone()
            assert isinstance(definition, str)
            definitions.append(definition)
            db.execute(f"DROP TRIGGER {trigger}")
        yield db
        for definition in definitions:
            db.execute(definition)


@pytest.mark.parametrize("residue", ["intent", "receipt", "submission-event"])
def test_incomplete_create_journal_holds_original_wave(
    tmp_path: Path, residue: str
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="after_batch_operation_receipt", exit_code=77)
    cut = "create_receipt" if residue == "receipt" else "after_batch_intent"
    invoke("resume", *selection, cut=cut, exit_code=77)
    before = posts(service)
    assert before == (POSTS if residue == "receipt" else POSTS[:1])

    store = tmp_path / "store"
    run = run_directory_path(store, "001")
    db_path = store / "registry.sqlite3"
    with corrupt_synthetic_registry(
        db_path,
        "batch_operations_immutable_delete",
        "submissions_no_delete",
        "events_no_delete",
        "artifacts_no_delete",
    ) as db:
        (instance, digest) = db.execute(
            "SELECT instance_id,intent_sha256 FROM batch_operations WHERE kind='create'"
        ).fetchone()
        db.execute("DELETE FROM batch_operations WHERE instance_id=?", (instance,))
        db.execute("DELETE FROM submissions WHERE submission_id=?", (instance,))
        if residue != "intent":
            db.execute(
                "DELETE FROM events WHERE entity_kind='artifact' AND entity_id=?",
                (digest,),
            )
            db.execute("DELETE FROM artifacts WHERE sha256=?", (digest,))
            (run / "objects" / digest[:2] / digest).unlink()
        if residue != "submission-event":
            db.execute(
                "DELETE FROM events WHERE entity_kind='submission' AND entity_id=?",
                (instance,),
            )

    try:
        invoke("resume", *selection, exit_code=1, error_category="execution")
    finally:
        assert posts(service) == before
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(
            "SELECT count(*) FROM batch_operations WHERE kind='create'"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM batches WHERE remote_id IS NOT NULL"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM batch_facts WHERE entity_id LIKE 'openai-original-wave:%'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("damage", ["missing-response", "different-result-observation"])
def test_unverified_retained_member_holds_followup_wave(
    tmp_path: Path, damage: str
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    # Exhaust the output and empty error sources without advancing the send wave.
    for _ in range(2):
        invoke("collect", *selection, "--wait", exit_code=3)
    audit = named_audit(tmp_path, selection)
    first, second, later = records(companion(audit, "members.jsonl"))
    assert first["evidence"] and second["evidence"] and later["evidence"] is None
    assert posts(service) == POSTS

    store = tmp_path / "store"
    db_path = store / "registry.sqlite3"
    if damage == "missing-response":
        retained = first["evidence"]["retained"]["relative_path"]
        (run_directory_path(store, "001") / retained).unlink()
    else:
        with corrupt_synthetic_registry(
            db_path, "results_no_update", "results_identity", "results_evidence"
        ) as db:
            assert (
                db.execute(
                    "UPDATE results SET observation_id=? WHERE result_seq=?",
                    (
                        second["evidence"]["identity"]["observation_id"],
                        first["result_ids"][0],
                    ),
                ).rowcount
                == 1
            )

    try:
        invoke("resume", *selection, exit_code=1, error_category="execution")
    finally:
        assert posts(service) == POSTS
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(
            "SELECT count(*) FROM batch_facts WHERE entity_id LIKE 'openai-original-wave:%'"
        ).fetchone() == (1,)


def test_study_wave_detects_retained_artifact_change_before_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        reduced_jobs=False,
        legacy_envelope=False,
        expected_jobs=2,
        job_options=("--max-job-requests", "2"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    for _ in range(2):
        invoke("collect", *selection, "--wait", exit_code=3)
    original = named_audit(tmp_path, selection)
    member = records(companion(original, "members.jsonl"))[0]["evidence"]
    store = tmp_path / "store"
    response = run_directory_path(store, "001") / member["retained"]["relative_path"]
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    def damage(stage: str, _identity: str | None) -> None:
        if stage == "after_openai_original_wave":
            response.write_bytes(b"changed retained synthetic result")

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)
    held = native_batch.resume_batch("001", store=store, _fault=damage)
    assert held.outcome == "partial"
    assert held.batch.accepted_jobs == 1 and held.batch.unresolved_operations == 1
    assert response.read_bytes() == b"changed retained synthetic result"
    assert posts(service) == POSTS


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_wait_advances_original_waves(
    tmp_path: Path, comparative: bool
) -> None:
    selection, service, prepared = prepare(
        tmp_path, comparative=comparative, requests=5
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    untouched = invoke(
        "collect", *selection, "--wait", "--wait-seconds", "1", exit_code=3
    )
    assert untouched["batch"]["accepted_jobs"] == 0
    assert service.events() == []

    final = invoke(
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "20",
        "--max-result-rows",
        "1",
    )
    assert final["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert final["batch"]["accepted_jobs"] == 3
    assert final["batch"]["missing_members"] == 0
    assert not final["batch"]["recovery_required"]
    assert posts(service) == POSTS * 3
    members = records(companion(named_audit(tmp_path, selection), "members.jsonl"))
    assert len({m["preparation"]["attempt_id"] for m in members}) == 5
    assert sum(m["evidence"]["usage"]["output_tokens"] for m in members) == 50


def test_wait_recovers_after_expiry_and_original_receipt_checkpoint(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(tmp_path)
    service.set("initial_status", "in_progress")
    invoke = partial(cli, tmp_path, "batch", study=True)
    wait = ("collect", *selection, "--wait", "--advance-waves")
    pending = invoke(
        *wait, "--wait-seconds", "2", cut="original_wait_clock", exit_code=3
    )
    assert pending["batch"]["accepted_jobs"] == 1
    original = pending["original_jobs"][0]["acceptance"]
    assert original["create_receipt"]["remote_id"] == "batch_1"
    assert posts(service) == POSTS
    events = service.events()
    assert ("GET", "/v1/batches/batch_1") in events
    assert sum(float(duration) for method, duration in events if method == "SLEEP") == 2

    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.status', 'completed') WHERE id='batch_1'"
        )
    service.set("initial_status", "completed")
    invoke(*wait, "--wait-seconds", "15", cut="create-receipt", exit_code=77)
    assert posts(service) == POSTS * 2
    final = invoke(*wait, "--wait-seconds", "15")
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][0]["acceptance"] == original
    assert (
        final["original_jobs"][1]["acceptance"]["create_receipt"]["remote_id"]
        == "batch_2"
    )
    assert posts(service) == POSTS * 2


def test_terminal_file_missing_member_holds_original_wait(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, explanations=4_096)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    file_id = "file-output_1"
    raw, _ = service.file(file_id)
    row = raw.splitlines(keepends=True)[0]
    service.file(file_id, body=row, declared=len(row))
    wait = ("collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "15")
    partial_status = invoke(*wait, exit_code=3)
    assert partial_status["batch"]["missing_members"] == 2
    assert partial_status["batch"]["accepted_jobs"] == 1
    assert posts(service) == POSTS
    audit = named_audit(tmp_path, selection)
    assert audit["manifest"]["cut"]["member_receipt_count"] == 1
    first = [m for m in records(companion(audit, "members.jsonl")) if m["evidence"]]
    assert len(first) == 1
    assert len(first[0]["result_ids"]) == 2
    assert (
        invoke(*wait, exit_code=3)["original_jobs"] == partial_status["original_jobs"]
    )
    assert posts(service) == POSTS


def test_preparation_splits_on_estimated_quota_and_collects_larger_frames(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        requests=3,
        explanations=40_000,
        expected_jobs=2,
        job_options=("--max-job-requests", "3", "--queue-input-tokens", "22000"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    body, size = service.file("file-output_1")
    assert len(body.splitlines()) == 2
    assert size == len(body) > 128 * 1024
    assert all(
        64 * 1024 < len(row) < 128 * 1024 for row in body.splitlines(keepends=True)
    )
    first = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3
    )
    assert first["batch"]["missing_members"] == 2
    final = invoke(
        "collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "20"
    )
    assert final["batch"]["missing_members"] == 0
    assert (
        final["original_jobs"][0]["acceptance"]
        == first["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS * 2


def test_installed_expanded_original_upload_and_stream_recovery(tmp_path: Path) -> None:
    # More than the former 48 members / 2 MiB input / 12 MiB output, on two
    # jobs well below the new ceilings. The SDK receives 16 KiB fragments.
    first_count, total = 53, 54
    selection, service, prepared = prepare(
        tmp_path,
        requests=total,
        input_padding=23_000,
        explanations=123_000,
        job_options=("--max-job-requests", str(first_count)),
        expected_jobs=2,
    )
    service.set("fragment_bytes", 16_384)
    plan = plan_batch_jobs("001", store=tmp_path / "store", schema_version=2)
    assert [len(job.members) for job in plan.jobs] == [first_count, 1]
    first = plan.jobs[0]
    assert first.input_bytes > 2 * 1024**2
    assert first.estimated_input_tokens == sum(
        member.estimated_input_tokens or 0 for member in first.members
    )
    assert first.estimated_input_tokens is not None
    assert first.estimated_input_tokens < 16_000_000

    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke(
        "submit",
        *selection,
        "--max-input-bytes",
        str(sum(job.input_bytes for job in plan.jobs) - 1),
        exit_code=2,
        error_message="OpenAI Responses Batch exceeds its run submission limits",
    )
    assert service.events() == []
    submitted = invoke("submit", *selection, exit_code=3)
    receipt = submitted["original_jobs"][0]["acceptance"]
    assert submitted["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    wire, uploaded = service.file("file-input_1")
    assert uploaded == len(wire) == first.input_bytes
    assert [
        (len(row), bytes_digest(row)) for row in wire.splitlines(keepends=True)
    ] == [(member.row_bytes, member.row_sha256) for member in first.members]
    body, size = service.file("file-output_1")
    assert size == len(body) > 12 * 1024**2
    frames = body.splitlines(keepends=True)
    assert len(frames) == first_count
    assert all(len(row) < 256 * 1024 for row in frames)

    # Make the output the only ready source so a fresh pass revisits it.
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )

    # The explicit budget remains binding. A fresh process using the automatic
    # budget can checkpoint, reopen without credentials, and continue collection.
    unfit = invoke(
        "collect", *selection, "--wait", "--max-io-steps", "1024", exit_code=3
    )
    assert "collection_budget_unfit" in unfit["collection"]["codes"]
    assert ("GET", "/v1/files/file-output_1/content") not in service.events()
    invoke(
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "20",
        cut="after_openai_batch_cursor",
        exit_code=77,
    )
    traffic = service.events()
    saved = invoke("status", *selection, key="")
    assert service.events() == traffic
    assert saved["batch"]["missing_members"] == total - 1
    assert saved["original_jobs"][0]["acceptance"] == receipt
    assert posts(service) == POSTS

    # Keep each pass well inside its deadline even on slower test runners.
    for missing in (37, 21, 5, 1):
        partial_status = invoke(
            "collect", *selection, "--wait", "--max-result-rows", "16", exit_code=3
        )
        assert partial_status["batch"]["missing_members"] == missing
        assert partial_status["original_jobs"][0]["acceptance"] == receipt
        assert posts(service) == POSTS
    with service.connect() as db:
        chunks, transferred = db.execute(
            "SELECT count(*),sum(byte_count) FROM reads WHERE file='file-output_1'"
        ).fetchone()
    assert chunks > 512 and transferred >= size
    final = invoke(
        "collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "20"
    )
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][0]["acceptance"] == receipt
    assert posts(service) == POSTS * 2
    audit = named_audit(tmp_path, selection)
    members = records(companion(audit, "members.jsonl"))
    assert len({member["preparation"]["attempt_id"] for member in members}) == total
    assert sum(len(member["result_ids"]) for member in members) == 2 * total
    assert (
        sum(member["evidence"]["usage"]["input_tokens"] for member in members)
        == 20 * total
    )
    assert (
        sum(member["evidence"]["usage"]["output_tokens"] for member in members)
        == 10 * total
    )


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_original_job_above_pilot(tmp_path: Path, comparative: bool) -> None:
    count = 130
    selection, service, prepared = prepare(
        tmp_path,
        comparative=comparative,
        requests=count,
        expected_jobs=1,
        reduced_jobs=False,
    )
    store = tmp_path / "store"
    (job,) = plan_batch_jobs("001", store=store, schema_version=2).jobs
    assert len(job.members) == count
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    receipt = submitted["original_jobs"][0]["acceptance"]
    assert receipt == invoke("submit", *selection)["original_jobs"][0]["acceptance"]
    wire, size = service.file("file-input_1")
    assert size == len(wire) == job.input_bytes
    assert [
        (len(row), bytes_digest(row)) for row in wire.splitlines(keepends=True)
    ] == [(member.row_bytes, member.row_sha256) for member in job.members]
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    # One pass can commit more than 128 rows. Its prefix must survive a fresh
    # process, and its earlier audit must still reopen after the final pass.
    progress = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "129", exit_code=3
    )
    assert progress["batch"]["missing_members"] == 1
    earlier = named_audit(tmp_path, selection)
    assert earlier["manifest"]["cut"]["member_receipt_count"] == 129
    final = invoke("collect", *selection, "--wait")
    assert final["batch"]["missing_members"] == 0
    assert final["original_jobs"][0]["acceptance"] == receipt
    assert final["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert posts(service) == POSTS

    audit = named_audit(tmp_path, selection)
    members = records(companion(audit, "members.jsonl"))
    assert len({entry["preparation"]["attempt_id"] for entry in members}) == count
    assert sum(len(entry["result_ids"]) for entry in members) == count * (
        1 if comparative else 2
    )
    assert (
        sum(entry["evidence"]["usage"]["input_tokens"] for entry in members)
        == 20 * count
    )
    assert (
        sum(entry["evidence"]["usage"]["output_tokens"] for entry in members)
        == 10 * count
    )
    assert earlier == cli(
        tmp_path,
        "results",
        "provenance",
        *selection,
        "--bundle-id",
        earlier["manifest"]["bundle_id"],
    )
    if not comparative:
        schedule = wave_schedule(tmp_path, selection, audit, "--require-settled")
        assert schedule["data"]["disposition"] == "settled"


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_extended_wait_recovers_slow_result_prefix(
    tmp_path: Path, comparative: bool
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        comparative=comparative,
        expected_jobs=1,
        reduced_jobs=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    before = service.events()
    invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "90",
        key="synthetic-replacement-key",
        exit_code=2,
        error_message="OpenAI Batch waves require their original credential",
    )
    assert service.events() == [*before, ("LOOKUP", "openai")]
    partial_status = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "2", exit_code=3
    )
    assert partial_status["batch"]["missing_members"] == 1
    earlier = named_audit(tmp_path, selection)
    assert earlier["manifest"]["cut"]["member_receipt_count"] == 2

    body, _ = service.file("file-output_1")
    prefix_size = sum(len(row) for row in body.splitlines(keepends=True)[:2])
    seconds_per_byte = 36 / prefix_size
    assert 36 < len(body) * seconds_per_byte < 60
    service.set("fragment_bytes", 64)
    service.set("content_seconds_per_byte", seconds_per_byte)

    def downloaded() -> int:
        with service.connect() as db:
            return db.execute(
                "SELECT coalesce(sum(byte_count), 0) FROM reads WHERE file='file-output_1'"
            ).fetchone()[0]

    # Both an explicit pass limit and a shorter overall wait still stop replay.
    for bounds in (
        ("--wait-seconds", "34"),
        ("--wait-seconds", "90", "--deadline-seconds", "30"),
    ):
        before = downloaded()
        stopped = invoke("collect", *selection, "--wait", *bounds, exit_code=3)
        assert stopped["batch"]["missing_members"] == 1
        assert 0 < downloaded() - before < prefix_size
        assert posts(service) == POSTS

    before = downloaded()
    advance = ("--advance-waves",) if comparative else ()
    final = invoke("collect", *selection, "--wait", "--wait-seconds", "90", *advance)
    assert downloaded() - before == len(body)
    assert final["batch"]["missing_members"] == 0
    assert (
        final["original_jobs"][0]["acceptance"]
        == submitted["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS

    audit = named_audit(tmp_path, selection)
    members = records(companion(audit, "members.jsonl"))
    assert len({member["preparation"]["attempt_id"] for member in members}) == 3
    assert sum(len(member["result_ids"]) for member in members) == (
        3 if comparative else 6
    )
    assert [member["evidence"]["usage"]["total_tokens"] for member in members] == [
        30,
        30,
        30,
    ]
    assert earlier == cli(
        tmp_path,
        "results",
        "provenance",
        *selection,
        "--bundle-id",
        earlier["manifest"]["bundle_id"],
    )


def test_installed_collect_only_finishes_output_replay_after_sixty_seconds(
    tmp_path: Path,
) -> None:
    selection, service, prepared = prepare(
        tmp_path,
        requests=5,
        expected_jobs=2,
        reduced_jobs=False,
        job_options=("--max-job-requests", "4"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection, exit_code=3)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    wait = ("collect", *selection, "--wait")
    first = invoke(*wait, "--max-result-rows", "3", exit_code=3)
    assert first["batch"]["missing_members"] == 2

    body, _ = service.file("file-output_1")
    prefix_size = sum(len(row) for row in body.splitlines(keepends=True)[:3])
    seconds_per_byte = 63 / prefix_size
    assert 63 < len(body) * seconds_per_byte < 90
    service.set("fragment_bytes", 64)
    service.set("content_seconds_per_byte", seconds_per_byte)

    before = service.events()
    invoke(
        *wait,
        "--wait-seconds",
        "90",
        key="synthetic-replacement-key",
        exit_code=2,
        error_message="OpenAI Batch waves require their original credential",
    )
    assert service.events() == [*before, ("LOOKUP", "openai")]
    unfit = invoke(*wait, "--wait-seconds", "90", "--max-io-steps", "40", exit_code=3)
    assert "collection_budget_unfit" in unfit["collection"]["codes"]
    assert ("GET", "/v1/files/file-output_1/content") not in service.events()[
        len(before) :
    ]
    short = invoke(*wait, "--wait-seconds", "60", exit_code=3)
    assert short["batch"]["missing_members"] == 2
    assert posts(service) == POSTS

    invoke(*wait, "--wait-seconds", "90", cut="after_openai_batch_cursor", exit_code=77)
    traffic = service.events()
    saved = invoke("status", *selection, key="")
    assert service.events() == traffic
    assert saved["batch"]["missing_members"] == 1
    assert saved["collection"]["pending_sources"] == 1
    assert saved["original_jobs"] == submitted["original_jobs"]

    final = invoke(*wait, "--wait-seconds", "90", exit_code=3)
    assert final["batch"]["missing_members"] == 1
    assert final["collection"]["pending_sources"] == 0
    assert final["original_jobs"] == submitted["original_jobs"]
    assert final["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert posts(service) == POSTS
    with ReadOnlyRepository(tmp_path / "store") as repository:
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM events WHERE run_id='001' "
                "AND new_state LIKE 'openai-collector-eof-v1:%'"
            ).fetchone()[0]
            == 1
        )
    audit = named_audit(tmp_path, selection)
    assert audit["manifest"]["cut"]["member_receipt_count"] == 4
    members = records(companion(audit, "members.jsonl"))
    assert len({member["preparation"]["attempt_id"] for member in members}) == 5
    assert sum(len(member["result_ids"]) for member in members) == 8
    assert (
        sum(
            member["evidence"]["usage"]["total_tokens"]
            for member in members
            if member["evidence"]
        )
        == 120
    )


@pytest.mark.parametrize("advance_waves", [False, True], ids=["collect", "advance"])
def test_installed_slow_replay_keeps_ready_source_rotation(
    tmp_path: Path, advance_waves: bool
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1,
        reduced_jobs=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection)
    invoke("collect", *selection, "--wait", "--max-result-rows", "2", exit_code=3)
    # Leave the independent error source ready, then rotate back to output.
    service.set("stall_content", "file-error_1")
    invoke("collect", *selection, "--wait", exit_code=3)
    service.set("stall_content", None)

    body, _ = service.file("file-output_1")
    prefix_size = sum(len(row) for row in body.splitlines(keepends=True)[:2])
    seconds_per_byte = 110 / prefix_size
    service.set("fragment_bytes", 64)
    service.set("content_seconds_per_byte", seconds_per_byte)
    with service.connect() as db:
        db.execute("DELETE FROM reads")
    before = len(service.events())
    advance = ("--advance-waves",) if advance_waves else ()
    slow = invoke(
        "collect", *selection, "--wait", "--wait-seconds", "120", *advance, exit_code=3
    )
    assert slow["batch"]["missing_members"] == 1
    with service.connect() as db:
        transferred = db.execute(
            "SELECT sum(byte_count) FROM reads WHERE file='file-output_1'"
        ).fetchone()[0]
    cap = 60 if advance_waves else 90
    assert cap <= transferred * seconds_per_byte < cap + 64 * seconds_per_byte
    assert (
        service.events()[before:].count(("GET", "/v1/files/file-output_1/content")) == 1
    )

    before = len(service.events())
    invoke("collect", *selection, "--wait", "--wait-seconds", "1", exit_code=3)
    assert ("GET", "/v1/files/file-error_1/content") in service.events()[before:]
    assert ("GET", "/v1/files/file-output_1/content") not in service.events()[before:]
    assert posts(service) == POSTS


def test_installed_upload_above_old_input_limit(tmp_path: Path) -> None:
    selection, service, _ = prepare(
        tmp_path,
        requests=18,
        input_padding=490_000,
        job_options=("--queue-input-tokens", "60_000_000"),
        expected_jobs=1,
        reduced_jobs=False,
    )
    store = tmp_path / "store"
    (job,) = plan_batch_jobs("001", store=store, schema_version=2).jobs
    assert 16 * 1024**2 < job.input_bytes <= 32 * 1024**2
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    wire, size = service.file("file-input_1")
    assert size == len(wire) == job.input_bytes
    assert [
        (len(row), bytes_digest(row)) for row in wire.splitlines(keepends=True)
    ] == [(member.row_bytes, member.row_sha256) for member in job.members]
    assert posts(service) == POSTS
    output = invoke("collect", *selection, "--wait", exit_code=3)
    assert output["batch"]["missing_members"] == 0
    # A second pass verifies the present empty error file's EOF.
    final = invoke("collect", *selection, "--wait")
    assert ("GET", "/v1/files/file-error_1/content") in service.events()
    assert final["original_jobs"] == submitted["original_jobs"]
    assert posts(service) == POSTS


@pytest.mark.resource
@study_capacity_resource
@pytest.mark.parametrize(
    ("limit_mib", "requests", "quota"),
    [(32, 36, "100_000_000"), (128, 140, "400_000_000")],
)
def test_installed_study_batch_encoded_input_boundary(
    tmp_path: Path, limit_mib: int, requests: int, quota: str
) -> None:
    limit = limit_mib * 1024**2
    override = ("--max-job-input-bytes", str(limit)) if limit_mib == 128 else ()
    selection, service, prepared = prepare(
        tmp_path,
        requests=requests,
        input_padding=490_000,
        job_options=("--queue-input-tokens", quota, *override),
        expected_jobs=2,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        timeout_seconds=240,
    )
    first, second = prepared["original_jobs"]
    assert first["split_reason"] == "input_bytes"
    assert limit - 1024**2 < first["input_bytes"] <= limit
    assert first["input_bytes"] + second["input_bytes"] > limit
    assert first["members"] + second["members"] == requests

    final = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "180",
        study=True,
        timeout_seconds=210,
    )
    assert final["batch"]["accepted_jobs"] == 2
    assert final["batch"]["missing_members"] == 0
    assert posts(service) == POSTS * 2
    with ReadOnlyRepository(tmp_path / "store") as repository, service.connect() as db:
        for index, job in enumerate((first, second), 1):
            source = repository.connection.execute(
                "SELECT json_extract(record_json,'$.input.sha256') FROM batch_preparations "
                "WHERE run_id='001' AND shard_id=?",
                (job["shard_id"],),
            ).fetchone()[0]
            rowid, declared = db.execute(
                "SELECT rowid,declared FROM files WHERE id=?", (f"file-input_{index}",)
            ).fetchone()
            with db.blobopen("files", "body", rowid, readonly=True) as wire:
                assert sha256_stream(wire) == source
            assert declared == job["input_bytes"]


def sha256_stream(stream: sqlite3.Blob) -> str:
    digest = sha256()
    for chunk in iter(lambda: stream.read(65_536), b""):
        digest.update(chunk)
    return digest.hexdigest()


def test_new_original_result_file_cannot_exceed_its_physical_row_count(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1,
        reduced_jobs=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    body, _ = service.file("file-output_1")
    extra = body + body.splitlines(keepends=True)[0]
    service.file("file-output_1", body=extra, declared=len(extra))
    failed = invoke("collect", *selection, "--wait", exit_code=1)
    assert "source_framing" in failed["collection"]["codes"]
    assert failed["original_jobs"] == submitted["original_jobs"]
    audit = named_audit(tmp_path, selection)
    assert audit["manifest"]["cut"]["member_receipt_count"] == 3
    assert posts(service) == POSTS


def test_expanded_source_limit_uses_sealed_job_members(tmp_path: Path) -> None:
    selection, service, _ = prepare(
        tmp_path,
        comparative=True,
        job_options=(
            "--max-job-requests",
            "25000",
            "--max-job-input-bytes",
            "134217728",
        ),
        expected_jobs=1,
    )
    plan = plan_batch_jobs("001", store=tmp_path / "store")
    assert plan.effective_limits.max_requests == 512
    assert plan.effective_limits.max_input_bytes == 32 * 1024**2
    assert plan.route_limits is not None
    assert plan.route_limits.max_result_source_bytes == 128 * 1024**2
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    service.file(
        "file-output_1", declared=3 * plan.route_limits.max_result_record_bytes + 1
    )
    result = invoke("collect", *selection, "--wait", exit_code=1)
    assert "source_limit" in result["collection"]["codes"]
    assert result["original_jobs"] == submitted["original_jobs"]
    assert ("GET", "/v1/files/file-output_1/content") not in service.events()
    assert posts(service) == POSTS


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True], ids=["deadline", "interrupt"])
async def test_original_wave_wait_reports_progress_and_preserves_accepted_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    _, service, _ = prepare(tmp_path)
    store = tmp_path / "store"
    service.set("initial_status", "in_progress")
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)
    events: list[BatchProgressEventV1] = []
    # Keep the split virtual sleeps exact across the 24-hour wait.
    with batch_clock(monkeypatch, origin=2400.0) as clock:

        async def idle(seconds: float) -> None:
            with ReadOnlyRepository(store) as repo:
                assert not executor_is_active(repo, "001")
            if seconds and interrupt:
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
            # Advance past a progress tick between deliberately distant poll rounds.
            if seconds and not interrupt:
                clock.advance(10)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                clock.advance(seconds - 10)
            await asyncio.sleep(0)

        monkeypatch.setattr(native_batch, "sleep", idle)

        async def collect():
            return await acollect_batch(
                "001",
                store=store,
                wait=True,
                advance_waves=True,
                options=BatchControlOptionsV1(poll_interval_seconds=6 * 3600),
                progress=events.append,
            )

        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.create_task(collect())
            assert [event.stage for event in events] == ["started", "interrupted"]
            with ReadOnlyRepository(store) as repo:
                assert not executor_is_active(repo, "001")
            traffic = list(service.events())
            status = native_batch.get_batch_status("001", store=store)
            assert status.batch.accepted_jobs == 1
            assert (
                status.original_jobs and status.original_jobs[0].acceptance is not None
            )
            assert traffic == service.events()
        else:
            pending = await collect()
            assert pending.batch.accepted_jobs == 1 and pending.outcome == "partial"
            assert clock.time() == clock.start + 86_400
            assert (
                len(
                    [
                        event
                        for event in service.events()
                        if event == ("GET", "/v1/batches/batch_1")
                    ]
                )
                == 4
            )
            assert events[0].stage == "started"
            assert any(event.stage == "heartbeat" for event in events)
            assert any(
                event.stage == "pending"
                and event.local
                and event.local.accepted_jobs == 1
                for event in events
            )
            assert events[-1].stage == "deadline_expired"
            assert events[-1].elapsed_seconds == 86_400
    assert posts(service) == POSTS


def test_wave_wait_keeps_rejected_create_held_without_authoritative_recovery(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(tmp_path)
    invoke = partial(cli, tmp_path, "batch", study=True)
    wait = ("collect", *selection, "--wait", "--advance-waves", "--wait-seconds", "10")
    service.set("reject_create_for_capacity", True)
    pending = invoke(*wait, exit_code=3)
    assert pending["batch"]["accepted_jobs"] == 0
    assert pending["batch"]["unresolved_operations"] == 1
    assert posts(service) == POSTS
    with service.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone() == (0,)
    service.set("reject_create_for_capacity", False)
    reopened = invoke(*wait, exit_code=3)
    assert reopened["original_jobs"] == pending["original_jobs"]
    assert posts(service) == POSTS


@pytest.mark.asyncio
async def test_original_wave_does_not_forward_after_final_guard_expires_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, service, _ = prepare(tmp_path)
    store = tmp_path / "store"
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)
    original_guard = _openai_original_waves.OpenAIBatchSession.check_forward
    guard_times: list[float] = []

    with batch_clock(monkeypatch) as clock, monkeypatch.context() as patch:

        def final_guard(session: _openai_original_waves.OpenAIBatchSession) -> None:
            original_guard(session)
            guard_times.append(clock.time())
            clock.advance(2)

        patch.setattr(
            _openai_original_waves.OpenAIBatchSession, "check_forward", final_guard
        )
        pending = await acollect_batch(
            "001", store=store, wait=True, advance_waves=True, wait_seconds=1
        )
        assert guard_times == [clock.start]
        assert clock.time() == clock.start + 2

    assert posts(service) == []
    assert pending.outcome == "partial"
    assert pending.batch.accepted_jobs == 0
    assert pending.batch.unresolved_operations == 1
    assert pending.original_jobs is not None
    assert [job.state for job in pending.original_jobs] == [
        "acceptance_uncertain",
        "capacity_waiting",
    ]
    reopened = await acollect_batch(
        "001", store=store, wait=True, advance_waves=True, wait_seconds=1
    )
    assert reopened.original_jobs == pending.original_jobs
    assert posts(service) == []


def test_installed_wave_wait_stops_on_unfit_collection_budget(tmp_path: Path) -> None:
    selection, service, _ = prepare(tmp_path, explanations=4096)
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, exit_code=3)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    first = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3
    )
    assert first["batch"]["missing_members"] == 2

    def checkpoint() -> tuple[tuple[str, str], ...]:
        with ReadOnlyRepository(tmp_path / "store") as repo:
            return tuple(
                (row[0], row[1])
                for row in repo.connection.execute(
                    "SELECT entity_id, receipt_sha256 FROM batch_facts WHERE run_id='001' "
                    "AND kind='cursor' AND json_extract(record_json,'$.prefix_sha256') IS NOT NULL "
                    "ORDER BY fact_seq"
                )
            )

    before = checkpoint()
    assert len(before) == 1
    traffic_start = len(service.events())
    result = invoke(
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "2",
        "--max-io-steps",
        "40",
        exit_code=3,
    )
    assert result["collection"]["selection_pending"]
    assert "collection_budget_unfit" in result["collection"]["codes"]
    assert result["original_jobs"] == first["original_jobs"]
    assert result["batch"]["missing_members"] == 2
    assert checkpoint() == before
    assert [
        event for event in service.events()[traffic_start:] if event[0] == "GET"
    ] == [("GET", "/v1/files/file-output_1")]
    assert posts(service) == POSTS
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]


def expire_wave(service: Service, ordinal: int, *, count: int) -> list[str]:
    output_id = f"file-output_{ordinal}"
    lines = service.file(output_id)[0].splitlines(keepends=True)
    expired = [json.loads(line)["custom_id"] for line in lines[:count]]
    output = b"".join(lines[count:])
    errors = b"".join(error_row(key, "batch_expired") for key in expired)
    service.file(output_id, body=output, declared=len(output))
    service.file(f"file-error_{ordinal}", body=errors, declared=len(errors))
    return expired


def prepare_expired_waves(
    tmp_path: Path,
    *,
    comparative: bool,
    overflow: bool = False,
    input_padding: int = 0,
    job_options: tuple[str, ...] = (),
):
    saved, service, _ = prepare(
        tmp_path,
        comparative=comparative,
        requests=4,
        input_padding=input_padding,
        job_options=job_options,
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved, exit_code=3)
    failed = expire_wave(service, 1, count=1)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("collect", *saved, "--wait", exit_code=3)
    partial_audit = named_audit(tmp_path, saved)
    partial_args = (
        "retry",
        *saved,
        "--bundle-id",
        partial_audit["manifest"]["bundle_id"],
    )
    pending = invoke(*partial_args, "--inspect", key="")
    eligible = [
        row for row in pending["requests"] if row["reason"] == "verified_expiration"
    ]
    assert len(eligible) == 1
    assert (
        sum(row["reason"] == "missing_member_evidence" for row in pending["requests"])
        == 2
    )
    invoke(
        *partial_args,
        "--retry-id",
        "too-early",
        "--request-uid",
        eligible[0]["request_uid"],
        exit_code=2,
        error_category="validation",
        error_message="Collect and verify all original OpenAI Batch waves before retrying",
    )
    assert posts(service) == POSTS

    invoke("resume", *saved, exit_code=3)
    failed += expire_wave(service, 2, count=2 if overflow else 1)
    invoke("resume", *saved, exit_code=3)
    invoke("resume", *saved)
    original = named_audit(tmp_path, saved)
    return saved, service, invoke, original, failed, partial_audit


def exercise_partitioned_wave_retry(
    tmp_path: Path,
    *,
    comparative: bool = False,
    job_options: tuple[str, ...] = (),
    wait: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    saved, service, invoke, original, failed, partial_audit = prepare_expired_waves(
        tmp_path,
        comparative=comparative,
        overflow=True,
        job_options=job_options,
    )
    all_members = records(companion(original, "members.jsonl"))
    parents = [
        row["preparation"]
        for row in all_members
        if row["preparation"]["member_key"] in failed
    ]
    with service.connect() as db:
        for parent in parents:
            request_uid = parent["request_uid"]
            child_key = semantic_digest(
                "batch-member-key-v1",
                ["001", request_uid, stable_id("attempt", "001", request_uid, 2)],
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child_key, parent["member_key"]),
            )

    retry = (
        "retry",
        *saved,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "partitioned",
    )
    if comparative:
        retry += tuple(
            argument
            for parent in reversed(parents)
            for argument in ("--request-uid", parent["request_uid"])
        )
    service.set("initial_status", "expired")
    wait_args = ("--wait-seconds", "20")
    if wait:
        invoke(*retry, *wait_args, exit_code=2, error_category="validation")
        assert posts(service) == POSTS * 2
    invoke(*retry, cut="after_openai_retry_attempts", exit_code=77)
    assert posts(service) == POSTS * 2
    registered = named_audit(tmp_path, saved)
    jobs = records(companion(registered, "jobs.jsonl"))
    retry_ids = [job["preparation"]["shard_id"] for job in jobs[2:]]
    assert [job["preparation"]["member_count"] for job in jobs] == [2, 2, 2, 1]
    assert [job["remote_id"] for job in jobs] == ["batch_1", "batch_2", None, None]

    if wait:
        service.set("initial_status", "in_progress")
        first = invoke(
            *retry, "--wait-seconds", "1", cut="retry_wait_clock", exit_code=3
        )
        assert [event for event in service.events() if event[0] == "SLEEP"] == [
            ("SLEEP", "0"),
            ("SLEEP", "1.0"),
        ]
        assert service.events()[-1] == ("SLEEP", "1.0")
        with service.connect() as db:
            db.execute(
                "UPDATE jobs SET body=json_set(body, '$.status', 'expired') WHERE id='batch_3'"
            )
    else:
        first = invoke(*retry, exit_code=3)
    assert first["retry_shard_id"] == retry_ids[0]
    assert first["retry_shard_ids"] == retry_ids
    assert first["eligible_requests"] == first["selected_requests"] == 3
    assert first["retried_requests"] == 2
    assert first["create_receipt"]["remote_id"] == "batch_3"
    assert invoke(*retry, exit_code=3) == first
    assert posts(service) == POSTS * 3

    expire_wave(service, 3, count=1)
    traffic = service.events()
    invoke("status", *saved, key="")
    assert service.events() == traffic
    invoke("collect", *saved, "--wait", exit_code=3)
    if not wait:
        invoke("resume", *saved, exit_code=3)
    assert posts(service) == POSTS * 3
    service.set("initial_status", "completed")
    service.set("lose_create_ack", True)
    uncertain = invoke(*retry, *(wait_args if wait else ()), exit_code=3)
    assert uncertain["retry_shard_ids"] == retry_ids
    assert uncertain["retried_requests"] == 2
    assert uncertain["successful_requests"] == 1
    assert uncertain["batch"]["unresolved_operations"] == 1
    service.set("lose_create_ack", False)
    invoke(
        *retry,
        *(wait_args if wait else ()),
        key="synthetic-replacement-key",
        exit_code=2,
        error_category="retry_account_unverified",
    )
    service.set("incomplete_batch_listing", True)
    invoke(*retry, *(wait_args if wait else ()), exit_code=3)
    invoke("collect", *saved, "--wait", exit_code=3)
    assert posts(service) == POSTS * 4
    service.set("incomplete_batch_listing", False)
    accepted = invoke(*retry, *(wait_args if wait else ()))
    assert accepted["retry_shard_ids"] == retry_ids
    assert accepted["retried_requests"] == 3
    assert accepted["create_receipt"]["remote_id"] == "batch_4"
    if not wait:
        invoke("collect", *saved, "--wait", exit_code=3)
        invoke("resume", *saved)
        invoke("collect", *saved, "--wait")
    else:
        assert accepted["successful_requests"] == 2
    final = invoke(*retry)
    assert final["successful_requests"] == 2
    assert final["remaining_failed_requests"] == 1
    assert final["original_jobs"] == first["original_jobs"]
    assert final["create_receipt"] == accepted["create_receipt"]
    assert posts(service) == POSTS * 4

    original_wire = {
        row["custom_id"]: row
        for i in (1, 2)
        for row in map(json.loads, service.file(f"file-input_{i}")[0].splitlines())
    }
    retry_wire = [
        row
        for i in (3, 4)
        for row in map(json.loads, service.file(f"file-input_{i}")[0].splitlines())
    ]
    combined = named_audit(tmp_path, saved)
    members = records(companion(combined, "members.jsonl"))
    assert members[:4] == all_members
    assert [job["remote_id"] for job in records(companion(combined, "jobs.jsonl"))] == [
        "batch_1",
        "batch_2",
        "batch_3",
        "batch_4",
    ]
    for child, wire, parent in zip(members[4:], retry_wire, parents, strict=True):
        prepared = child["preparation"]
        assert prepared["parent_receipt_sha256"]
        assert prepared["attempt_id"] == stable_id(
            "attempt", "001", parent["request_uid"], 2
        )
        assert prepared["member_key"] == wire["custom_id"] != parent["member_key"]
        assert wire == {
            **original_wire[parent["member_key"]],
            "custom_id": wire["custom_id"],
        }
    for audit in (original, registered):
        assert (
            cli(
                tmp_path,
                "results",
                "provenance",
                *saved,
                "--bundle-id",
                audit["manifest"]["bundle_id"],
            )
            == audit
        )

    observations = [row["evidence"] for row in members]
    assert len({row["identity"]["observation_id"] for row in observations}) == 7
    assert sum(row["usage"]["input_tokens"] or 0 for row in observations) == 60
    assert sum(row["usage"]["output_tokens"] or 0 for row in observations) == 30
    assert sum(row["usage"]["input_tokens"] is None for row in observations) == 4
    assert all(row["usage"]["reported_cost"] is None for row in observations)
    with ReadOnlyRepository(Path(saved[-1])) as repository:
        summary = repository.summary("001")
        assert summary.logical_completed_tasks == (3 if comparative else 6)
        assert summary.attempts == 7
    if not comparative and not job_options:
        store = Path(saved[-1])
        before, traffic = snapshot(store), service.events()
        pinned: list[dict[str, Any]] = []
        for audit, kind, disposition in (
            (partial_audit, "original", "partial"),
            (original, "original", "settled"),
            (registered, "combined", "partial"),
            (combined, "combined", "settled"),
        ):
            flags = ("--include-retries",) if kind == "combined" else ()
            if disposition == "settled":
                flags += ("--require-settled",)
            reply = wave_schedule(tmp_path, saved, audit, *flags)
            data = reply["data"]
            assert data["rubric_schedule_version"] == 2
            assert (data["cut_kind"], data["disposition"]) == (kind, disposition)
            assert data["audit_manifest"] == audit["manifest"]
            assert data["audit"]["manifest_sha256"] == bytes_digest(
                Path(audit["manifest_path"]).read_bytes()
            )
            assert data["audit"]["cut"] == audit["manifest"]["cut"]
            assert data["row_count"] == 8
            path = Path(reply["artifacts"]["rubric_schedule"])
            assert bytes_digest(path.read_bytes()) == data["file"]["sha256"]
            pinned.append(data["file"])
            assert [(row["item_id"], row["trait_id"]) for row in records(path)] == [
                (f"{item:03d}", f"{trait:03d}")
                for item in range(4)
                for trait in range(2)
            ]
        assert pinned == [pinned[0]] * len(pinned)
        destination = tmp_path / "rubric-schedule"
        output_before = snapshot(destination)
        assert (
            wave_schedule(tmp_path, saved, combined, exit_code=2)["error"]["category"]
            == "validation"
        )
        assert (
            wave_schedule(tmp_path, saved, original, "--include-retries", exit_code=2)[
                "error"
            ]["category"]
            == "validation"
        )
        assert (
            wave_schedule(
                tmp_path, saved, partial_audit, "--require-settled", exit_code=1
            )["error"]["category"]
            == "execution"
        )
        assert (
            wave_schedule(
                tmp_path,
                saved,
                original,
                exit_code=1,
                digest=bytes_digest(Path(combined["manifest_path"]).read_bytes()),
            )["error"]["category"]
            == "execution"
        )
        assert snapshot(destination) == output_before
        assert snapshot(store) == before and service.events() == traffic

        # Alter the combined companion only in this freshly generated fixture.
        member_path = companion(combined, "members.jsonl")
        raw = member_path.read_bytes()
        parent = members[-1]["preparation"]["parent_receipt_sha256"]
        assert parent
        try:
            member_path.write_bytes(raw.replace(parent.encode(), b"0" * 64))
            assert (
                wave_schedule(
                    tmp_path, saved, combined, "--include-retries", exit_code=1
                )["error"]["category"]
                == "execution"
            )
        finally:
            member_path.write_bytes(raw)
        assert snapshot(destination) == output_before
    return original, combined


@pytest.mark.parametrize(
    "job_options",
    [
        (),
        ("--max-job-requests", "4", "--max-job-input-bytes", "4000"),
        ("--max-job-requests", "4", "--queue-input-tokens", "22000"),
    ],
    ids=["requests", "bytes", "queue"],
)
def test_installed_partitioned_wave_retry(
    tmp_path: Path, job_options: tuple[str, ...]
) -> None:
    exercise_partitioned_wave_retry(tmp_path, job_options=job_options)


def test_installed_wait_advances_partitioned_rubric_retry(tmp_path: Path) -> None:
    exercise_partitioned_wave_retry(tmp_path, wait=True)


@contextmanager
def capture_retry_progress(monkeypatch: pytest.MonkeyPatch) -> Generator[list[str]]:
    progress: list[str] = []
    run = subprocess.run

    def capture(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        result = cast("subprocess.CompletedProcess[str]", run(*args, **kwargs))
        progress.extend(
            record["category"]
            for line in result.stderr.splitlines()
            if (record := json.loads(line))["event"] == "progress"
        )
        return result

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", capture)
        yield progress


@pytest.mark.parametrize("boundary", ["receipt-conflict", "eof-and-deadline"])
def test_retry_wait_checks_every_predecessor_and_the_forward_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    saved, service, _ = prepare(tmp_path, requests=6)
    invoke = partial(cli, tmp_path, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved, exit_code=3)
    failed: list[str] = []
    for ordinal in range(1, 4):
        failed += expire_wave(service, ordinal, count=2)
        invoke("collect", *saved, "--wait", exit_code=3)
        invoke("collect", *saved, "--wait", exit_code=3 if ordinal < 3 else 0)
        if ordinal < 3:
            invoke("resume", *saved, exit_code=3)
    original = named_audit(tmp_path, saved)
    with service.connect() as db:
        for row in records(companion(original, "members.jsonl")):
            parent = row["preparation"]
            assert parent["member_key"] in failed
            uid = parent["request_uid"]
            child = semantic_digest(
                "batch-member-key-v1", ["001", uid, stable_id("attempt", "001", uid, 2)]
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child, parent["member_key"]),
            )

    db_path = Path(saved[-1]) / "registry.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        (original_event,) = db.execute("SELECT max(event_seq) FROM events").fetchone()
    retry = (
        "retry",
        *saved,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "three-jobs",
    )
    service.set("initial_status", "completed")
    for accepted in (2, 4):
        accepted_status = invoke(*retry, exit_code=3)
        assert accepted_status["retried_requests"] == accepted
        for _ in range(2):
            invoke("collect", *saved, "--wait", exit_code=3)
    assert posts(service) == POSTS * 5
    wait = (*retry, "--wait-seconds", "20")

    if boundary == "receipt-conflict":
        first_retry = accepted_status["retry_shard_ids"][0]
        with (
            Repository(Path(saved[-1])) as repository,
            ExecutorOwnership(repository, "001") as owner,
        ):
            assert owner.owner is not None
            seq, raw = repository.connection.execute(
                "SELECT f.fact_seq,f.record_json FROM batch_facts f JOIN batch_operations o "
                "ON f.run_id=o.run_id AND f.entity_id=o.instance_id "
                "WHERE o.shard_id=? AND o.kind='upload' AND f.kind='operation'",
                (first_retry,),
            ).fetchone()
            genuine = BatchOperationReceiptV1.model_validate_json(raw)
            contrary = genuine.model_copy(update={"remote_id": "file-contradictory"})
            digest = fact(
                repository,
                "001",
                owner.owner.token,
                "operation",
                genuine.instance_id,
                contrary,
            )
        with corrupt_synthetic_registry(db_path, "batch_facts_immutable_update") as db:
            # Keep both retained receipts with the genuine projection latest.
            (later,) = db.execute(
                "SELECT fact_seq FROM batch_facts WHERE receipt_sha256=?", (digest,)
            ).fetchone()
            db.execute("UPDATE batch_facts SET fact_seq=-1 WHERE fact_seq=?", (seq,))
            db.execute(
                "UPDATE batch_facts SET fact_seq=? WHERE fact_seq=?", (seq, later)
            )
            db.execute("UPDATE batch_facts SET fact_seq=? WHERE fact_seq=-1", (later,))

        def journal() -> tuple[list[tuple[object, ...]], ...]:
            with closing(sqlite3.connect(db_path)) as db:
                return (
                    db.execute(
                        "SELECT * FROM retry_operations ORDER BY rowid"
                    ).fetchall(),
                    db.execute(
                        "SELECT * FROM batch_operations ORDER BY rowid"
                    ).fetchall(),
                    db.execute(
                        "SELECT * FROM batch_prepared_members ORDER BY rowid"
                    ).fetchall(),
                    db.execute(
                        "SELECT record_json FROM batch_facts WHERE kind='operation' AND entity_id=? ORDER BY fact_seq",
                        (genuine.instance_id,),
                    ).fetchall(),
                )

        before = journal()
        assert [
            BatchOperationReceiptV1.model_validate_json(str(row[0]))
            for row in before[-1]
        ] == [contrary, genuine]
        try:
            invoke(*wait, exit_code=1, error_category="execution")
        finally:
            assert posts(service) == POSTS * 5
        assert journal() == before
        return

    # Hide EOF from the first retry job while leaving the immediate predecessor intact.
    with corrupt_synthetic_registry(db_path, "events_no_update") as db:
        seq, state = db.execute(
            "SELECT event_seq,new_state FROM events WHERE event_seq>? "
            "AND new_state LIKE 'openai-collector-eof-v1:%' ORDER BY event_seq LIMIT 1",
            (original_event,),
        ).fetchone()
        db.execute("UPDATE events SET new_state=NULL WHERE event_seq=?", (seq,))
    invoke(*wait, exit_code=1, error_category="execution")
    assert posts(service) == POSTS * 5
    with corrupt_synthetic_registry(db_path, "events_no_update") as db:
        db.execute("UPDATE events SET new_state=? WHERE event_seq=?", (state, seq))

    with capture_retry_progress(monkeypatch) as progress:
        timed_out = invoke(
            *wait, "--progress-jsonl", exit_code=3, cut="expire_retry_forward"
        )
    assert ("DEADLINE", "retry_forward") in service.events()
    assert timed_out["retried_requests"] == timed_out["successful_requests"] == 4
    assert posts(service) == POSTS * 5
    assert timed_out["create_receipt"] == accepted_status["create_receipt"]
    assert timed_out["retry_shard_ids"] == accepted_status["retry_shard_ids"]
    assert progress == ["checking", "accepted"]
    # The registered upload intent has no acceptance. A fresh waiter can only look it up.
    invoke(*wait, exit_code=3)
    assert posts(service) == POSTS * 5
    with (
        Repository(Path(saved[-1])) as repository,
        ExecutorOwnership(repository, "001"),
    ):
        put(
            repository,
            "001",
            BatchStopV1(run_id="001", kind="stop"),
            reference="batch/stop.json",
        )
    traffic = len(service.events())
    invoke(*wait, exit_code=2, error_category="validation")
    assert not [
        event for event in service.events()[traffic:] if event[0] in ("GET", "POST")
    ]


@pytest.mark.parametrize("boundary", ["before-create", "after-create-receipt"])
def test_retry_wait_deadline_reports_the_latest_committed_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    saved, service, invoke, original, failed, _ = prepare_expired_waves(
        tmp_path, comparative=False, overflow=True
    )
    with service.connect() as db:
        for row in records(companion(original, "members.jsonl")):
            parent = row["preparation"]
            if parent["member_key"] in failed:
                uid = parent["request_uid"]
                child = semantic_digest(
                    "batch-member-key-v1",
                    ["001", uid, stable_id("attempt", "001", uid, 2)],
                )
                db.execute(
                    "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                    (child, parent["member_key"]),
                )
    retry = (
        "retry",
        *saved,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "receipt-deadline",
    )
    service.set("initial_status", "completed")
    first = invoke(*retry, exit_code=3)
    assert first["retried_requests"] == 2
    for _ in range(2):
        invoke("collect", *saved, "--wait", exit_code=3)
    assert posts(service) == POSTS * 3

    before_create = boundary == "before-create"
    if before_create:
        # Save the upload acknowledgment so the next invocation reaches create.
        invoke(*retry, cut="after_batch_operation_receipt", exit_code=77)
        assert posts(service) == POSTS * 3 + POSTS[:1]
    expected_posts = POSTS * 3 + POSTS[:1] if before_create else POSTS * 4
    traffic = len(service.events())
    with capture_retry_progress(monkeypatch) as progress:
        timed_out = invoke(
            *retry,
            "--wait-seconds",
            "20",
            "--progress-jsonl",
            exit_code=3,
            cut="expire_retry_forward"
            if before_create
            else "expire_retry_create_receipt",
        )
    events = service.events()[traffic:]
    assert (
        "DEADLINE",
        "retry_forward" if before_create else "retry_create_receipt",
    ) in events
    assert posts(service) == expected_posts
    assert ("GET", "/v1/batches/batch_4") not in events
    assert timed_out["selected_requests"] == 3
    assert timed_out["retried_requests"] == (2 if before_create else 3)
    assert timed_out["successful_requests"] == 2
    assert timed_out["retry_shard_ids"] == first["retry_shard_ids"]
    assert progress == ["checking", "accepted"]
    with ReadOnlyRepository(Path(saved[-1])) as repository:
        job = first["retry_shard_ids"][int(not before_create)]
        (raw,) = repository.connection.execute(
            "SELECT f.record_json FROM batch_facts f JOIN batch_operations o "
            "ON f.run_id=o.run_id AND f.entity_id=o.instance_id "
            "JOIN submissions s ON s.run_id=o.run_id AND s.submission_id=o.instance_id "
            "WHERE o.shard_id=? AND o.kind='create' AND f.kind='operation' AND s.certainty='accepted'",
            (job,),
        ).fetchone()
        receipt = BatchOperationReceiptV1.model_validate_json(raw)
    assert receipt.remote_id == ("batch_3" if before_create else "batch_4")
    assert timed_out["create_receipt"] == receipt.model_dump(mode="json")
    final = invoke(*retry, "--wait-seconds", "20", exit_code=3 if before_create else 0)
    assert final["create_receipt"] == timed_out["create_receipt"]
    assert final["retried_requests"] == timed_out["retried_requests"]
    assert posts(service) == expected_posts


def exercise_wave_retry(
    tmp_path: Path, *, comparative: bool, overflow: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    saved, service, invoke, original, failed, _ = prepare_expired_waves(
        tmp_path, comparative=comparative, overflow=overflow
    )
    all_members = records(companion(original, "members.jsonl"))
    parents = [
        row["preparation"]
        for row in all_members
        if row["preparation"]["member_key"] in failed
    ]
    args = ("retry", *saved, "--bundle-id", original["manifest"]["bundle_id"])
    inspected = invoke(*args, "--inspect", key="")
    assert [
        row["request_uid"]
        for row in inspected["requests"]
        if row["reason"] == "verified_expiration"
    ] == [parent["request_uid"] for parent in parents]
    success = next(
        row for row in inspected["requests"] if row["reason"] == "successful"
    )
    invoke(
        *args,
        "--retry-id",
        "ineligible",
        "--request-uid",
        success["request_uid"],
        exit_code=2,
        error_category="validation",
    )
    assert posts(service) == POSTS * 2
    original_status = invoke("status", *saved, key="")
    with service.connect() as db:
        for parent in parents:
            request_uid = parent["request_uid"]
            child_key = semantic_digest(
                "batch-member-key-v1",
                ["001", request_uid, stable_id("attempt", "001", request_uid, 2)],
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child_key, parent["member_key"]),
            )
    service.set("initial_status", "completed")
    retry = (*args, "--retry-id", "wave-retry")
    selected = parents[-1:] if comparative or overflow else parents
    selection = (
        ("--request-uid", selected[0]["request_uid"]) if len(selected) == 1 else ()
    )
    if comparative:
        invoke(*retry, *selection, cut="create-receipt", exit_code=77)
        accepted_from_command = invoke(*retry, *selection)
    else:
        service.set("lose_upload_ack", True)
        partial_upload = invoke(*retry, *selection, exit_code=3)
        service.set("lose_upload_ack", False)
        service.set("lose_create_ack", True)
        partial_create = invoke(*retry, *selection, exit_code=3)
        service.set("lose_create_ack", False)
        assert partial_upload["retry_shard_id"] == partial_create["retry_shard_id"]
        pending_audit = named_audit(tmp_path, saved)
        assert records(companion(pending_audit, "jobs.jsonl"))[-1]["remote_id"] is None
        before = service.events()
        invoke(
            *retry,
            *selection,
            key="synthetic-replacement-key",
            exit_code=2,
            error_category="retry_account_unverified",
        )
        assert service.events()[len(before) :] == [("LOOKUP", "openai")]
        if overflow:
            invoke(
                *args,
                "--retry-id",
                "competing",
                "--request-uid",
                parents[0]["request_uid"],
                exit_code=2,
                error_category="validation",
                error_message="Reconcile and collect the existing OpenAI Batch retry before starting another",
            )
        invoke("collect", *saved, "--wait", exit_code=3)
        assert posts(service) == POSTS * 3
        service.set("incomplete_batch_listing", True)
        assert (
            invoke(*retry, *selection, exit_code=3)["retry_shard_id"]
            == partial_create["retry_shard_id"]
        )
        service.set("incomplete_batch_listing", False)
        assert posts(service) == POSTS * 3
        accepted_from_command = invoke(*retry, *selection)
        assert (
            cli(
                tmp_path,
                "results",
                "provenance",
                *saved,
                "--bundle-id",
                pending_audit["manifest"]["bundle_id"],
            )
            == pending_audit
        )

    assert "retry_shard_ids" not in accepted_from_command
    assert accepted_from_command["eligible_requests"] == len(parents)
    assert accepted_from_command["retried_requests"] == len(selected)
    assert accepted_from_command["create_receipt"]["remote_id"] == "batch_3"
    assert accepted_from_command["original_jobs"] == original_status["original_jobs"]
    original_wire = {
        row["custom_id"]: row
        for i in (1, 2)
        for row in map(json.loads, service.file(f"file-input_{i}")[0].splitlines())
    }
    rows = list(map(json.loads, service.file("file-input_3")[0].splitlines()))
    for child, parent in zip(rows, selected, strict=True):
        wire = original_wire[parent["member_key"]]
        assert child["custom_id"] != wire["custom_id"]
        assert child == {**wire, "custom_id": child["custom_id"]}

    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("resume", *saved)
    final_status = invoke(*retry, *selection)
    assert final_status["successful_requests"] == len(selected)
    assert final_status["create_receipt"] == accepted_from_command["create_receipt"]
    assert posts(service) == POSTS * 3
    combined = named_audit(tmp_path, saved)
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *saved,
            "--bundle-id",
            original["manifest"]["bundle_id"],
        )
        == original
    )
    members = records(companion(combined, "members.jsonl"))
    assert members[:4] == all_members
    assert [row["remote_id"] for row in records(companion(combined, "jobs.jsonl"))] == [
        "batch_1",
        "batch_2",
        "batch_3",
    ]
    for child, parent in zip(members[4:], selected, strict=True):
        prepared = child["preparation"]
        assert (
            prepared["parent_receipt_sha256"]
            and prepared["attempt_id"] != parent["attempt_id"]
        )
        assert [
            prepared[k]
            for k in ("payload", "prompt", "request_uid", "membership_sha256")
        ] == [
            parent[k] for k in ("payload", "prompt", "request_uid", "membership_sha256")
        ]
    observations = [row["evidence"] for row in members]
    assert len({row["identity"]["observation_id"] for row in observations}) == 4 + len(
        selected
    )
    assert (
        sum(row["usage"]["input_tokens"] or 0 for row in observations)
        == (4 - len(failed) + len(selected)) * 20
    )
    assert (
        sum(row["usage"]["output_tokens"] or 0 for row in observations)
        == (4 - len(failed) + len(selected)) * 10
    )
    assert all(row["usage"]["reported_cost"] is None for row in observations)
    assert sum(row["usage"]["input_tokens"] is None for row in observations) == len(
        failed
    )
    with ReadOnlyRepository(Path(saved[-1])) as repository:
        summary = repository.summary("001")
        assert summary.logical_completed_tasks == (4 - len(failed) + len(selected)) * (
            1 if comparative else 2
        )
        assert summary.attempts == 4 + len(selected)
    if overflow:
        # The first retry's collector-owned EOF releases capacity for the two
        # remaining failures. The original cut still identifies both parents.
        second_retry = (*args, "--retry-id", "remaining")
        accepted = invoke(*second_retry)
        assert accepted["retried_requests"] == 2
        assert accepted["create_receipt"]["remote_id"] == "batch_4"
        invoke("resume", *saved, exit_code=3)
        invoke("resume", *saved)
        assert invoke(*second_retry)["successful_requests"] == 2
        assert posts(service) == POSTS * 4
        assert (
            len(records(companion(named_audit(tmp_path, saved), "members.jsonl"))) == 7
        )
    return original, combined


@pytest.mark.parametrize("overflow", [False, True], ids=["all", "bounded-selection"])
def test_installed_original_waves_retry_rubric(tmp_path: Path, overflow: bool) -> None:
    exercise_wave_retry(tmp_path, comparative=False, overflow=overflow)


@pytest.mark.parametrize("kind", ["upload", "create"])
def test_incomplete_retry_journal_holds_original_wave_run(
    tmp_path: Path, kind: str
) -> None:
    saved, service, invoke, original, failed, _ = prepare_expired_waves(
        tmp_path, comparative=False
    )
    parents = {
        row["preparation"]["member_key"]: row["preparation"]["request_uid"]
        for row in records(companion(original, "members.jsonl"))
    }
    selected, other = (parents[key] for key in failed)
    retry_id = "interrupted"
    retry_shard = stable_id("native-batch-retry-shard", "001", retry_id)
    args = ("retry", *saved, "--bundle-id", original["manifest"]["bundle_id"])
    retry = (*args, "--retry-id", retry_id, "--request-uid", selected)
    if kind == "upload":
        # The service accepted the upload. The receipt survived before projection.
        invoke(*retry, cut="after_batch_operation_receipt", exit_code=77)
    else:
        key = semantic_digest(
            "batch-member-key-v1",
            ["001", selected, stable_id("attempt", "001", selected, 2)],
        )
        with service.connect() as db:
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (key, failed[0]),
            )
        service.set("initial_status", "completed")
        service.set("lose_create_ack", True)
        assert invoke(*retry, exit_code=3)["retry_shard_id"] == retry_shard
        service.set("lose_create_ack", False)
    before = posts(service)
    assert before == POSTS * 2 + (POSTS[:1] if kind == "upload" else POSTS)

    store = Path(saved[-1])
    run = run_directory_path(store, "001")
    db_path = store / "registry.sqlite3"
    with corrupt_synthetic_registry(
        db_path,
        "batch_operations_immutable_delete",
        "submissions_no_delete",
        "events_no_delete",
        "artifacts_no_delete",
    ) as db:
        instance, digest = db.execute(
            "SELECT instance_id,intent_sha256 FROM batch_operations WHERE shard_id=? AND kind=?",
            (retry_shard, kind),
        ).fetchone()
        db.execute("DELETE FROM batch_operations WHERE instance_id=?", (instance,))
        db.execute("DELETE FROM submissions WHERE submission_id=?", (instance,))
        db.execute(
            "DELETE FROM events WHERE entity_kind='submission' AND entity_id=?",
            (instance,),
        )
        db.execute(
            "DELETE FROM events WHERE entity_kind='artifact' AND entity_id=?", (digest,)
        )
        db.execute("DELETE FROM artifacts WHERE sha256=?", (digest,))
        intent_path = run / "objects" / digest[:2] / digest
        receipt_path = run / "batch" / "operations" / f"{instance}.json"
        if kind == "upload":
            intent_path.unlink()
            assert receipt_path.is_file()
        else:
            assert intent_path.is_file() and not receipt_path.exists()

    try:
        invoke(*retry, exit_code=1, error_category="execution")
        invoke("collect", *saved, "--wait", exit_code=3)
        invoke(
            *args,
            "--retry-id",
            "replacement",
            "--request-uid",
            other,
            exit_code=2,
            error_category="validation",
            error_message="Reconcile and collect the existing OpenAI Batch retry before starting another",
        )
    finally:
        assert posts(service) == before
    with ReadOnlyRepository(store) as repository:
        assert repository.summary("001").attempts == 5
        assert [
            row[0]
            for row in repository.connection.execute(
                "SELECT operation_id FROM retry_operations WHERE run_id='001'"
            )
        ] == [retry_id]
        assert (
            repository.connection.execute(
                "SELECT remote_id FROM batches WHERE batch_uid=?", (retry_shard,)
            ).fetchone()[0]
            is None
        )
        assert [
            row[0]
            for row in repository.connection.execute(
                "SELECT kind FROM batch_operations WHERE shard_id=?", (retry_shard,)
            )
        ] == ([] if kind == "upload" else ["upload"])
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *saved,
            "--bundle-id",
            original["manifest"]["bundle_id"],
        )
        == original
    )


@pytest.mark.parametrize("boundary", ["cancel_all", "dispute"])
def test_original_wave_retry_rechecks_evidence_under_ownership(
    tmp_path: Path, boundary: str
) -> None:
    saved, service, invoke, original, failed, _ = prepare_expired_waves(
        tmp_path, comparative=False
    )
    retry = (
        "retry",
        *saved,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "interrupted",
    )
    if boundary == "cancel_all":
        invoke(*retry, cut="after_openai_retry_attempts", exit_code=77)
        with (
            Repository(Path(saved[-1])) as repository,
            ExecutorOwnership(repository, "001"),
        ):
            put(
                repository,
                "001",
                BatchStopV1(run_id="001", kind="cancel_all"),
                reference="batch/cancel_all.json",
            )
        invoke(*retry, exit_code=2, error_category="validation")
    else:
        service.set("disputed_original_member", failed[-1])
        blocked = invoke(*retry, cut="dispute_at_retry_forward", exit_code=3)
        assert blocked["batch"]["unresolved_operations"] == 1
    assert posts(service) == POSTS * 2
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *saved,
            "--bundle-id",
            original["manifest"]["bundle_id"],
        )
        == original
    )


@pytest.mark.r_interop
@pytest.mark.parametrize(
    ("partitioned", "wait"),
    [(False, False), (True, False), (True, True)],
    ids=["single", "partitioned", "partitioned-wait"],
)
def test_r_reads_installed_comparative_wave_retry(
    tmp_path: Path, partitioned: bool, wait: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if (console_python := os.environ.get("JUDGMENTLLM_R_CONSOLE_PYTHON")) is not None:
        monkeypatch.setenv("JUDGMENTLLM_TEST_WHEEL_PYTHON", console_python)
    original, combined = (
        exercise_partitioned_wave_retry(tmp_path, comparative=True, wait=wait)
        if partitioned
        else exercise_wave_retry(tmp_path, comparative=True)
    )
    saved = ("--run", "001", "--store", str(tmp_path / "store"))
    reader = cli(tmp_path, "installed-identity")["package_payload_sha256"]
    for report, count in ((original, 4), (combined, 7 if partitioned else 5)):
        cut = (*saved, "--bundle-id", report["manifest"]["bundle_id"])
        published = cli(tmp_path, "batch", "crosswalk", *cut, "--file")
        envelope = cli(
            tmp_path,
            "batch",
            "result-cut",
            *cut,
            "--reader-sha256",
            reader,
            "--audit-manifest-sha256",
            published["audit"]["manifest_sha256"],
            full_envelope=True,
        )
        assert envelope["data"]["audit_manifest"] == report["manifest"]
        assert envelope["data"]["crosswalk"]["row_count"] == count
    rscript = shutil.which("Rscript")
    assert rscript is not None
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            rows <- function(path) lapply(readLines(path), jsonlite::fromJSON)
            x <- rows(args[[1L]])
            original <- rows(args[[2L]])
            final <- rows(args[[3L]])
            members <- rows(args[[4L]])
            csv <- read.csv(args[[5L]], colClasses = "character", na.strings = "NA")
            attempt <- function(row) row$attempt_id
            crosswalk_ids <- vapply(x, attempt, "")
            csv_order <- match(crosswalk_ids, csv$attempt_id)
            stopifnot(!anyNA(csv_order), !anyDuplicated(csv_order),
                      length(csv_order) == nrow(csv))
            for (i in seq.int(5L, length(x))) {
              child <- x[[i]]
              parent <- Filter(function(row) row$request_uid == child$request_uid &&
                               row$attempt_number == 1L, x)
              stopifnot(
                length(parent) == 1L, child$attempt_number == 2L,
                identical(child$pair_uid, csv$pair_uid[[csv_order[[i]]]]),
                identical(child$pair_uid, parent[[1L]]$pair_uid),
                identical(child$presented_order, parent[[1L]]$presented_order),
                identical(child$original_order, c("001", "002"))
              )
            }
            physical <- lapply(members, function(row) row$evidence)
            partitioned <- length(x) == 7L
            stopifnot(
              identical(original, final[seq_along(original)]),
              identical(vapply(final, attempt, ""), csv$attempt_id),
              identical(sort(csv$status[csv_order][-seq_along(original)]),
                        if (partitioned) c("complete", "complete", "errored") else "complete"),
              all(is.na(csv$p_left)),
              sum(vapply(physical, function(x) is.null(x$usage$input_tokens), FALSE)) ==
                if (partitioned) 4L else 2L,
              sum(vapply(physical, function(x) sum(x$usage$input_tokens), 0)) == 60
            )
            """,
            envelope["artifacts"]["crosswalk"],
            str(companion(original, "results.jsonl")),
            str(companion(combined, "results.jsonl")),
            str(companion(combined, "members.jsonl")),
            str(companion(combined, "results_r.csv")),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
