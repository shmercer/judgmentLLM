"""Public study capacity, recovery and retry on the Messages Batch route."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_original_waves_cli import (
    _audit,  # pyright: ignore[reportPrivateUsage]
    _posts,  # pyright: ignore[reportPrivateUsage]
    _proof,  # pyright: ignore[reportPrivateUsage]
)
from test_anthropic_study_batch_cli import BATCH, HAIKU, cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import companion, records

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from scripts.anthropic_batch_fixture import Service, write_case


def prepare(
    root: Path, count: int, *limits: str, capture: str = "full", input_padding: int = 0
) -> tuple[Service, tuple[str, ...], dict[str, Any]]:
    service = Service(root / "service.sqlite")
    service.set("study_capacity", True)
    config = write_case(root, capture=capture, count=count)
    if input_padding:
        text = 'Synthetic water sample: "snow" 雪.\n' * input_padding
        with (root / "responses.jsonl").open("w", encoding="utf-8") as stream:
            for index in range(1, count + 1):
                stream.write(
                    json.dumps(
                        {"item_id": f"{index:03}", "text": text}, ensure_ascii=False
                    )
                    + "\n"
                )
    spec = json.loads(config.read_bytes())
    spec.update(
        model=HAIKU,
        generation={"max_output_tokens": 2048},
        prompt={
            "structured_output": "native",
            "native_mechanism": "anthropic.messages.output_config.format",
        },
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    scope = ("--run", "001", "--store", str(root / "store"))
    prepared = cli(
        root,
        "batch",
        "prepare",
        *scope,
        "--config",
        str(config),
        *limits,
        mode="closed",
    )
    return service, scope, prepared


def test_new_small_default_uses_study_contract(tmp_path: Path) -> None:
    service, scope, prepared = prepare(tmp_path, 2)
    data = prepared["data"]
    assert data["anthropic_capacity"] == {
        "schema_version": 1,
        "max_requests": 5000,
        "max_input_bytes": 32 * 1024**2,
        "result_record_bytes": 64 * 1024,
        "max_result_source_bytes": 5000 * 64 * 1024,
        "original_job_count": 1,
        "accepted_original_jobs": 0,
        "next_job_ordinal": None,
    }
    manifest = Path(prepared["artifacts"]["manifest"]).read_bytes()
    assert json.loads(manifest)["ordinary_partition"]["envelope_version"] == 2
    job = data["original_jobs"][0]
    seal = hashlib.sha256(manifest).hexdigest()
    assert _proof(tmp_path, scope, seal, job)["state"] == "unresolved"
    cli(tmp_path, "batch", "collect", *scope, mode="ordinary", code=3)
    assert _posts(service) == []
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        mode="ordinary",
        fault="after_batch_operation_receipt",
        code=77,
    )
    assert _proof(tmp_path, scope, seal, job)["state"] == "accepted"
    intent = original_create_intents(tmp_path)
    assert len(intent) == 1
    cli(tmp_path, "batch", "collect", *scope, mode="ordinary-replaced", code=2)
    assert _posts(service) == [("POST", BATCH)]
    assert original_create_intents(tmp_path) == intent
    status = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--wait-seconds",
        "10",
        "--deadline-seconds",
        "31",
        mode="ordinary",
    )
    assert status["data"]["batch"]["accepted_jobs"] == 1
    assert original_create_intents(tmp_path) == intent
    assert len(records(companion(_audit(tmp_path, scope), "members.jsonl"))) == 2
    assert _posts(service) == [("POST", BATCH)]


def test_study_pages_all_257_jobs_offline(tmp_path: Path) -> None:
    service, scope, prepared = prepare(tmp_path, 257, "--max-job-requests", "1")
    page = prepared["data"]
    seen: list[str] = []
    page_sizes: list[int] = []
    while True:
        capacity = page["anthropic_capacity"]
        assert capacity["original_job_count"] == 257
        assert page["batch"]["accepted_jobs"] == 0
        jobs = page["original_jobs"]
        page_sizes.append(len(jobs))
        assert [job["ordinal"] for job in jobs] == list(
            range(len(seen), len(seen) + len(jobs))
        )
        seen.extend(job["shard_id"] for job in jobs)
        offset = capacity["next_job_ordinal"]
        if offset is None:
            break
        page = cli(
            tmp_path,
            "batch",
            "status",
            *scope,
            "--original-job-offset",
            str(offset),
            mode="closed",
        )["data"]
    assert page_sizes == [128, 128, 1]
    assert len(set(seen)) == 257
    assert service.events() == []


@pytest.mark.parametrize(
    "count",
    [
        pytest.param(5, id="small"),
        pytest.param(25_001, id="study", marks=pytest.mark.resource),
    ],
)
def test_study_retry_dispatch_after_staged_recovery(tmp_path: Path, count: int) -> None:
    if count == 25_001 and (
        not os.environ.get("JUDGMENTLLM_TEST_ANTHROPIC_STUDY_RESOURCE")
        or not os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
    ):
        pytest.skip("requires the isolated installed Messages Batch resource lane")
    limit = 25_000 if count == 25_001 else 3
    if count == 25_001:
        assert shutil.disk_usage(tmp_path).free > 5 * 1024**3
    byte_limit = ("--max-job-input-bytes", "134217728") if count == 25_001 else ()
    service, scope, _ = prepare(
        tmp_path, count, "--max-job-requests", str(limit), *byte_limit
    )
    service.set("expire_entire_jobs", [1, 2])
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "3600",
        mode="ordinary",
    )
    original = _audit(tmp_path, scope)
    bundle = original["manifest"]["bundle_id"]
    args = ("batch", "retry", *scope, "--bundle-id", bundle)
    selection = cli(tmp_path, *args, "--inspect", mode="closed")["data"]
    assert len(selection["requests"]) == count
    assert all(row["reason"] == "verified_expiration" for row in selection["requests"])
    uids = tmp_path / "selection.txt"
    uids.write_text(
        "".join(row["request_uid"] + "\n" for row in selection["requests"]),
        encoding="ascii",
    )
    command = (*args, "--retry-id", "study-retry", "--request-uid-file", str(uids))
    before = _posts(service)
    cli(
        tmp_path,
        *command,
        "--wait-seconds",
        "3600",
        mode="ordinary",
        fault="after_anthropic_retry_prepared_page",
        code=77,
    )
    assert _posts(service) == before
    cli(tmp_path, "batch", "collect", *scope, mode="ordinary")
    assert _posts(service) == before
    retry = cli(
        tmp_path,
        *command,
        "--wait-seconds",
        "7200" if count == 25_001 else "3600",
        mode="ordinary",
        timeout=7500 if count == 25_001 else None,
    )["data"]
    assert retry["eligible_requests"] == retry["selected_requests"] == count
    assert retry["retried_requests"] == retry["successful_requests"] == count
    assert retry["remaining_failed_requests"] == 0
    assert len(retry["retry_shard_ids"]) == len(_posts(service)) - len(before) == 2
    cumulative = _audit(tmp_path, scope)
    jobs = records(companion(cumulative, "jobs.jsonl"))
    assert [row["preparation"]["member_count"] for row in jobs] == [
        limit,
        count - limit,
    ] * 2
    members = records(companion(cumulative, "members.jsonl"))
    assert (
        len(members)
        == len({row["preparation"]["attempt_id"] for row in members})
        == 2 * count
    )
    parent_by_request = {
        row["preparation"]["request_uid"]: row
        for row in members
        if row["evidence"]["provider_result"] == "expired"
    }
    successful: list[dict[str, Any]] = []
    for row in members:
        if row["evidence"]["provider_result"] == "succeeded":
            member = row["preparation"]
            parent = parent_by_request[member["request_uid"]]
            assert member["parent_receipt_sha256"] == bytes_digest(
                canonical_bytes(parent["evidence"])
            )
            assert member["attempt_id"] != parent["preparation"]["attempt_id"]
            successful.append(row["evidence"]["usage"])
    assert (
        len(successful) == len({row["observation_id"] for row in successful}) == count
    )
    assert sum(row["input_tokens"] for row in successful) == 7 * count
    assert sum(row["output_tokens"] for row in successful) == 3 * count
    assert (
        len(
            records(
                companion(
                    _audit(tmp_path, scope, "--bundle-id", bundle), "members.jsonl"
                )
            )
        )
        == count
    )


def test_study_retry_only_allows_attributed_server_errors_and_expirations(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare(tmp_path, 4)
    service.set("first_result", "server_error")
    service.set("invalid_positions", [1])
    service.set("expire_original_positions", [2])
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "15",
        mode="ordinary",
    )
    original = _audit(tmp_path, scope)
    bundle = original["manifest"]["bundle_id"]
    args = ("batch", "retry", *scope, "--bundle-id", bundle)
    selection = cli(tmp_path, *args, "--inspect", mode="closed")["data"]
    assert [row["reason"] for row in selection["requests"]] == [
        "verified_server_error",
        "other_provider_outcome",
        "verified_expiration",
        "successful",
    ]
    command = (*args, "--retry-id", "server-error-retry")
    before = service.events()
    cli(
        tmp_path,
        *command,
        "--request-uid",
        selection["requests"][1]["request_uid"],
        mode="ordinary",
        code=2,
    )
    assert service.events() == before
    result = cli(tmp_path, *command, "--wait-seconds", "15", mode="ordinary")["data"]
    assert result["retried_requests"] == result["successful_requests"] == 2


def test_study_collect_commits_successive_short_passes(tmp_path: Path) -> None:
    service, scope, _ = prepare(tmp_path, 4)
    service.set("fragment_bytes", 37)
    cli(tmp_path, "batch", "submit", *scope, mode="ordinary", code=3)
    for completed in (1, 2):
        envelope = cli(
            tmp_path,
            "batch",
            "collect",
            *scope,
            "--wait",
            "--max-result-rows",
            "1",
            mode="ordinary",
            code=3,
        )
        assert envelope["data"]["collection"]["failed_sources"] == 0
        report = _audit(tmp_path, scope)
        assert (
            sum(
                row["evidence"] is not None
                for row in records(companion(report, "members.jsonl"))
            )
            == completed
        )
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--wait-seconds",
        "15",
        mode="ordinary",
    )
    assert _posts(service) == [("POST", BATCH)]


@pytest.mark.resource
@pytest.mark.parametrize(("limit_mib", "count"), [(32, 34), (128, 124)])
def test_installed_study_exact_body_boundary(
    tmp_path: Path, limit_mib: int, count: int
) -> None:
    require_resource()
    limit = limit_mib * 1024**2
    options = ("--max-job-input-bytes", str(limit)) if limit_mib == 128 else ()
    service, scope, prepared = prepare(tmp_path, count, *options, input_padding=31_000)
    from judgmentllm.persistence.repository import ReadOnlyRepository

    with ReadOnlyRepository(tmp_path / "store") as repository:
        shards = [
            json.loads(raw)
            for (raw,) in repository.connection.execute(
                "SELECT record_json FROM batch_preparations ORDER BY ordinal"
            )
        ]
        next_row_size = repository.connection.execute(
            "SELECT json_extract(record_json,'$.row_bytes') FROM batch_prepared_members "
            "WHERE shard_id=? ORDER BY position LIMIT 1",
            (shards[1]["shard_id"],),
        ).fetchone()[0]
    first, second = shards
    assert (
        first["input"]["byte_length"]
        <= limit
        < first["input"]["byte_length"] + 1 + next_row_size
    )
    assert prepared["data"]["anthropic_capacity"]["max_input_bytes"] == limit
    assert first["member_count"] + second["member_count"] == count
    service.set(
        "study_create_witnesses",
        [{**shard["input"], "member_count": shard["member_count"]} for shard in shards],
    )
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        "--deadline-seconds",
        "180",
        mode="ordinary",
        code=3,
    )
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "900",
        mode="ordinary",
    )
    for ordinal, shard in enumerate(shards, 1):
        assert (
            hashlib.sha256(service.body(ordinal)).hexdigest()
            == shard["input"]["sha256"]
        )
    assert _posts(service) == [("POST", BATCH)] * 2


def require_resource() -> None:
    if not os.environ.get(
        "JUDGMENTLLM_TEST_ANTHROPIC_STUDY_RESOURCE"
    ) or not os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON"):
        pytest.skip("requires the isolated installed Messages Batch resource lane")


@pytest.mark.resource
def test_installed_default_boundary_large_collection_and_cumulative_cut(
    tmp_path: Path,
) -> None:
    require_resource()
    service, scope, prepared = prepare(tmp_path, 5001)
    assert prepared["data"]["anthropic_capacity"]["original_job_count"] == 2
    service.set("study_frame_bytes", 32_768)
    service.set("expire_original_positions", list(range(512)))
    submitted = cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        "--deadline-seconds",
        "600",
        mode="ordinary",
        code=3,
    )["data"]
    assert submitted["batch"]["accepted_jobs"] == 1
    assert _posts(service) == [("POST", BATCH)]
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--deadline-seconds",
        "300",
        "--max-result-rows",
        "720",
        mode="ordinary",
        code=3,
    )
    cut = _audit(tmp_path, scope)
    partial = [
        row
        for row in records(companion(cut, "members.jsonl"))
        if row["evidence"] is not None
    ]
    assert len(partial) == 720
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "1200",
        mode="ordinary",
    )
    cut = _audit(tmp_path, scope)
    originals = records(companion(cut, "members.jsonl"))
    assert len(originals) == 5001
    assert (
        sum(row["evidence"]["provider_result"] == "expired" for row in originals) == 512
    )
    jobs = records(companion(cut, "jobs.jsonl"))
    assert [job["preparation"]["member_count"] for job in jobs] == [5000, 1]
    bundle = cut["manifest"]["bundle_id"]
    retry = cli(
        tmp_path,
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        bundle,
        "--retry-id",
        "eligible-512",
        "--wait-seconds",
        "1200",
        mode="ordinary",
    )["data"]
    assert retry["retried_requests"] == retry["successful_requests"] == 512
    cumulative = _audit(tmp_path, scope)
    members = records(companion(cumulative, "members.jsonl"))
    assert (
        len(members)
        == len({row["preparation"]["attempt_id"] for row in members})
        == 5513
    )
    usage = [
        row["evidence"]["usage"]
        for row in members
        if row["evidence"]["provider_result"] == "succeeded"
    ]
    assert len(usage) == len({row["observation_id"] for row in usage}) == 5001
    assert sum(row["input_tokens"] for row in usage) == 5001 * 7
    assert sum(row["output_tokens"] for row in usage) == 5001 * 3
    before = service.events()
    assert _audit(tmp_path, scope, "--bundle-id", bundle)["manifest"] == cut["manifest"]
    assert (
        _audit(tmp_path, scope, "--bundle-id", cumulative["manifest"]["bundle_id"])[
            "manifest"
        ]
        == cumulative["manifest"]
    )
    assert service.events() == before
    assert _posts(service) == [("POST", BATCH)] * 3


@pytest.mark.r_interop
@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_study_rubric_audit_from_installed_r(tmp_path: Path, capture: str) -> None:
    import subprocess

    from test_anthropic_study_batch_cli import ROOT

    service, scope, prepared = prepare(tmp_path, 2, capture=capture)
    assert prepared["data"]["anthropic_capacity"]["max_requests"] == 5000
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--config",
        str(tmp_path / "config.json"),
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "15",
        mode="ordinary",
    )
    report = _audit(tmp_path, scope)
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    checked = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(ROOT / "examples/anthropic_batch_interoperability.R"),
            report["manifest_path"],
            capture,
            "rubric",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert checked.returncode == 0, checked.stderr
    assert _posts(service) == [("POST", BATCH)]


def test_study_comparative_cut_preserves_occurrence_and_presentation(
    tmp_path: Path,
) -> None:
    from test_anthropic_ordinary_comparative_batch import comparative_case, verify_cut

    Service(tmp_path / "service.sqlite").set("study_capacity", True)
    service, scope, manifest, schedule = comparative_case(tmp_path, HAIKU)
    status = cli(tmp_path, "batch", "status", *scope, mode="closed")["data"]
    assert status["anthropic_capacity"]["max_requests"] == 5000
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "15",
        mode="ordinary",
    )
    report = _audit(tmp_path, scope)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    reader = (
        cli(tmp_path, "installed-identity", mode="closed")["data"]
        if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
        else None
    )
    crosswalk = records(verify_cut(tmp_path, scope, report, reader, seal))
    assert len(crosswalk) == len(schedule)
    assert {row["pair_uid"] for row in crosswalk} == {
        row["pair_uid"] for row in schedule
    }
    assert _posts(service) == [("POST", BATCH)]


@pytest.mark.resource
def test_installed_study_settles_more_than_32_original_jobs(tmp_path: Path) -> None:
    require_resource()
    service, scope, _ = prepare(tmp_path, 35, "--max-job-requests", "1")
    settled = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        "--original-only",
        "--wait-seconds",
        "600",
        mode="ordinary",
    )["data"]
    assert settled["anthropic_capacity"]["original_job_count"] == 35
    assert settled["anthropic_capacity"]["accepted_original_jobs"] == 35
    assert (
        settled["batch"]["accepted_jobs"] == 35
        and settled["batch"]["missing_members"] == 0
    )
    assert len(records(companion(_audit(tmp_path, scope), "jobs.jsonl"))) == 35
    assert _posts(service) == [("POST", BATCH)] * 35


def original_create_intents(root: Path) -> list[tuple[str, str]]:
    from judgmentllm.persistence.repository import ReadOnlyRepository

    with ReadOnlyRepository(root / "store") as repository:
        return [
            (row[0], row[1])
            for row in repository.connection.execute(
                "SELECT instance_id,record_json FROM batch_operations "
                "WHERE run_id='001' AND kind='create' ORDER BY sequence"
            )
        ]


def test_study_create_reconstruction_deadline_leaves_no_intent_or_send(
    tmp_path: Path,
) -> None:
    service, scope, prepared = prepare(tmp_path, 2, input_padding=2000)
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        mode="ordinary",
        fault="deadline_during_create_reconstruction",
        code=3,
    )
    assert service.events() == [("DEADLINE", "sealed-body")]
    assert original_create_intents(tmp_path) == []
    cli(tmp_path, "batch", "collect", *scope, mode="ordinary", code=3)
    assert _posts(service) == []
    # A new explicit submit can act because no intent or forward was committed.
    cli(tmp_path, "batch", "submit", *scope, mode="ordinary", code=3)
    assert _posts(service) == [("POST", BATCH)]
    [(instance, raw)] = original_create_intents(tmp_path)
    manifest = Path(prepared["artifacts"]["manifest"]).read_bytes()
    assert json.loads(raw)["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    cli(tmp_path, "batch", "collect", *scope, "--wait", mode="ordinary")
    assert [intent for intent, _ in original_create_intents(tmp_path)] == [instance]
    assert _posts(service) == [("POST", BATCH)]


@pytest.mark.parametrize(
    ("fault", "exit_code", "post_count"),
    [
        ("before_batch_forward", 77, 0),
        ("interrupt_during_create_stream", 77, 1),
        ("lost_ack", 3, 1),
    ],
)
def test_study_unacknowledged_create_holds_same_intent(
    tmp_path: Path,
    fault: str,
    exit_code: int,
    post_count: int,
) -> None:
    service, scope, prepared = prepare(tmp_path, 2, input_padding=2200)
    manifest = Path(prepared["artifacts"]["manifest"]).read_bytes()
    seal = hashlib.sha256(manifest).hexdigest()
    job = prepared["data"]["original_jobs"][0]
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault=fault,
        code=exit_code,
        mode="ordinary",
    )
    intent = original_create_intents(tmp_path)
    assert len(intent) == 1
    assert json.loads(intent[0][1])["manifest_sha256"] == seal
    assert _proof(tmp_path, scope, seal, job)["state"] == "unresolved"
    assert _posts(service) == [("POST", BATCH)] * post_count
    if fault == "interrupt_during_create_stream":
        assert ("CREATE_BYTES", "65536") in service.events()
    elif fault == "lost_ack":
        # The provider fixture accepted the whole create despite the lost response.
        assert len(json.loads(service.body())["requests"]) == 2

    traffic = service.events()
    for action in ("collect", "resume", "submit"):
        result = cli(tmp_path, "batch", action, *scope, mode="ordinary", code=3)["data"]
        assert result["original_jobs"][0]["state"] == "acceptance_uncertain"
        assert result["batch"]["accepted_jobs"] == 0
        assert original_create_intents(tmp_path) == intent
        assert service.events() == traffic


@pytest.mark.resource
@pytest.mark.parametrize("job_count", [257, 1025])
def test_installed_study_job_directory_storage_profile(
    tmp_path: Path, job_count: int
) -> None:
    require_resource()
    service, scope, prepared = prepare(tmp_path, job_count, "--max-job-requests", "1")
    status = cli(
        tmp_path,
        "batch",
        "status",
        *scope,
        "--original-job-offset",
        "128",
        mode="closed",
    )["data"]
    assert prepared["data"]["anthropic_capacity"]["original_job_count"] == job_count
    assert status["anthropic_capacity"]["original_job_count"] == job_count
    assert len(status["original_jobs"]) == 128
    assert service.events() == []
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        "--deadline-seconds",
        "180",
        mode="ordinary",
        code=3,
    )
    status = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--deadline-seconds",
        "180",
        mode="ordinary",
        code=3,
    )["data"]
    assert status["anthropic_capacity"]["accepted_original_jobs"] == 1
    assert _posts(service) == [("POST", BATCH)]
