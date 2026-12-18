"""Installed original waves at practical study capacity."""

from collections import Counter
from pathlib import Path

import pytest
from test_openai_original_waves_cli import (
    expire_wave,
    named_audit,
    posts,
    prepare,
    study_capacity_resource,
)
from test_openai_responses_batch_study import cli, companion, records

from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.planning import stable_id


@pytest.mark.parametrize(
    ("model", "utilization", "fit", "queue_budget"),
    [
        ("gpt-6.1-terra", None, 292, 2_400_000),
        ("gpt-6-luna", "1", 24, 200_000),
    ],
)
def test_installed_study_splits_using_unknown_tier_fallback(
    tmp_path: Path, model: str, utilization: str | None, fit: int, queue_budget: int
) -> None:
    selection, service, prepared = prepare(
        tmp_path,
        requests=fit + 1,
        comparative=True,
        model=model,
        reduced_jobs=False,
        legacy_envelope=False,
        expected_jobs=2,
        job_options=("--queue-utilization-percent", utilization) if utilization else (),
    )
    capacity = prepared["openai_capacity"]
    assert capacity["queue_source"] == "openai_build_2026_12"
    assert capacity["queue_budget"] == queue_budget
    assert capacity["request_ceiling_at_token_floor"] == fit
    assert [job["members"] for job in prepared["original_jobs"]] == [fit, 1]
    assert prepared["original_jobs"][0]["split_reason"] == "queue_tokens"
    settled = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "45",
        study=True,
        timeout_seconds=50,
    )
    assert settled["batch"]["missing_members"] == 0
    assert len(posts(service)) == 4


def test_study_waves_settle_more_than_thirty_two_jobs(tmp_path: Path) -> None:
    count = 35
    selection, service, prepared = prepare(
        tmp_path,
        requests=count,
        comparative=True,
        reduced_jobs=False,
        legacy_envelope=False,
        expected_jobs=count,
        job_options=("--max-job-requests", "1"),
    )
    assert prepared["openai_capacity"]["original_job_count"] == count
    assert prepared["original_jobs"][0]["split_reason"] == "request_count"
    assert prepared["original_jobs"][-1]["split_reason"] == "end_of_run"
    page = cli(tmp_path, "batch", "status", *selection, "--original-job-offset", "32")
    assert [job["ordinal"] for job in page["original_jobs"]] == [32, 33, 34]
    settled = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "180",
        study=True,
        timeout_seconds=190,
    )
    assert settled["batch"]["accepted_jobs"] == count
    assert settled["batch"]["missing_members"] == 0
    assert sum(job["collected_members"] for job in settled["original_jobs"]) == count
    assert len(posts(service)) == 2 * count
    audit = named_audit(tmp_path, selection)
    rows = records(companion(audit, "members.jsonl"))
    assert len({row["preparation"]["attempt_id"] for row in rows}) == count
    assert sum(row["evidence"]["usage"]["input_tokens"] for row in rows) == count * 20


@pytest.mark.resource
@study_capacity_resource
def test_installed_default_count_boundary_and_expanded_retry(tmp_path: Path) -> None:
    count = 5_000
    failures = 512
    selection, service, prepared = prepare(
        tmp_path,
        requests=count + 1,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        expected_jobs=2,
        timeout_seconds=180,
        job_options=("--queue-input-tokens", "100000000"),
    )
    first, second = prepared["original_jobs"]
    assert first["members"] == count and first["input_bytes"] < 32 * 1024**2
    assert first["split_reason"] == "request_count" and second["members"] == 1
    service.set("initial_status", "expired")
    cli(tmp_path, "batch", "submit", *selection, study=True, exit_code=3)
    expired = set(expire_wave(service, 1, count=failures))
    service.set("initial_status", "completed")
    collected = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "360",
        study=True,
        timeout_seconds=375,
    )
    assert collected["batch"]["accepted_jobs"] == 2
    assert collected["batch"]["missing_members"] == 0
    original = cli(tmp_path, "results", "provenance", *selection, timeout_seconds=180)
    original_bundle = original["manifest"]["bundle_id"]
    parents = {
        row["preparation"]["request_uid"]: row["preparation"]["member_key"]
        for row in records(companion(original, "members.jsonl"))
        if row["preparation"]["member_key"] in expired
    }
    assert len(parents) == failures
    with service.connect() as db:
        for request_uid, member_key in parents.items():
            child = stable_id("attempt", "001", request_uid, 2)
            child_key = semantic_digest(
                "batch-member-key-v1", ["001", request_uid, child]
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child_key, member_key),
            )
    retry = (
        "batch",
        "retry",
        *selection,
        "--bundle-id",
        original_bundle,
        "--retry-id",
        "expanded-retry",
        "--wait-seconds",
        "360",
    )
    retried = cli(tmp_path, *retry, study=True, timeout_seconds=375)
    assert retried["selected_requests"] == retried["successful_requests"] == failures
    assert retried["retry_shard_id"]
    assert "retry_shard_ids" not in retried
    assert len(posts(service)) == 6
    cumulative = cli(tmp_path, "results", "provenance", *selection, timeout_seconds=180)
    rows = records(companion(cumulative, "members.jsonl"))
    assert len(rows) == count + 1 + failures
    assert len({row["preparation"]["attempt_id"] for row in rows}) == len(rows)
    assert Counter(
        tuple(
            row["evidence"]["usage"][field]
            for field in ("input_tokens", "output_tokens", "total_tokens")
        )
        for row in rows
    ) == Counter({(20, 10, 30): count + 1, (None, None, None): failures})
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *selection,
            "--bundle-id",
            original_bundle,
            timeout_seconds=180,
        )
        == original
    )
    assert len(posts(service)) == 6


@pytest.mark.resource
@study_capacity_resource
def test_installed_explicit_twenty_five_thousand_request_capacity(
    tmp_path: Path,
) -> None:
    count = 25_000
    selection, service, prepared = prepare(
        tmp_path,
        requests=count,
        comparative=True,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        expected_jobs=1,
        timeout_seconds=900,
        job_options=(
            "--max-job-requests",
            str(count),
            "--max-job-input-bytes",
            str(128 * 1024**2),
            "--queue-input-tokens",
            "800000000",
        ),
    )
    job = prepared["original_jobs"][0]
    assert job["members"] == count and job["input_bytes"] < 128 * 1024**2
    assert prepared["openai_capacity"]["max_requests"] == count
    # Allow for exact full-capture projection and release proof on a local disk.
    # Small-cap and deadline regressions exercise shorter caller budgets separately.
    settled = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "1800",
        study=True,
        timeout_seconds=1820,
    )
    assert settled["batch"]["accepted_jobs"] == 1
    assert settled["batch"]["missing_members"] == 0
    assert settled["original_jobs"][0]["collected_members"] == count
    assert len(posts(service)) == 2
    audit = cli(tmp_path, "results", "provenance", *selection, timeout_seconds=480)
    assert audit["manifest"]["cut"]["member_receipt_count"] == count
    reopen = cli(
        tmp_path,
        "results",
        "provenance",
        *selection,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        timeout_seconds=480,
    )
    assert reopen == audit
