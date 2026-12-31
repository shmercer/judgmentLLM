"""Installed original waves at practical study capacity."""

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from test_openai_original_waves_cli import (
    expire_wave,
    named_audit,
    posts,
    prepare,
    study_capacity_resource,
)
from test_openai_responses_batch_study import cli, companion, records

from judgmentllm.execution._openai_batch_retry_dispatch import (
    RegisteredRetryPreparation,
    read_plan,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.repository import ReadOnlyRepository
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
    # The wait clock is synthetic. Give real SDK and storage operations their
    # own process watchdog, including verification under shared runner load.
    try:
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
            cut="original_wait_clock",
            timeout_seconds=420,
        )
    except subprocess.TimeoutExpired as error:
        calls = Counter(method for method, _ in service.events())
        pytest.fail(
            f"Offline {count}-job collect exceeded the {error.timeout:g}s process "
            f"watchdog. Fixture event counts: {dict(calls)}."
        )
    assert settled["batch"]["accepted_jobs"] == count
    assert settled["batch"]["missing_members"] == 0
    assert sum(job["collected_members"] for job in settled["original_jobs"]) == count
    assert len(posts(service)) == 2 * count
    audit = named_audit(tmp_path, selection)
    rows = records(companion(audit, "members.jsonl"))
    assert len({row["preparation"]["attempt_id"] for row in rows}) == count
    assert sum(row["evidence"]["usage"]["input_tokens"] for row in rows) == count * 20


def test_installed_study_pages_all_prepared_original_jobs(tmp_path: Path) -> None:
    count = 257
    selection, service, prepared = prepare(
        tmp_path,
        requests=count,
        comparative=True,
        reduced_jobs=False,
        legacy_envelope=False,
        expected_jobs=count,
        job_options=("--max-job-requests", "1"),
    )
    assert len(prepared["original_jobs"]) == 128
    assert prepared["openai_capacity"]["next_job_ordinal"] == 128
    offset = 0
    jobs: list[dict[str, Any]] = []
    for next_offset in (128, 256, None):
        page = cli(
            tmp_path,
            "batch",
            "status",
            *selection,
            "--original-job-offset",
            str(offset),
        )
        assert page["source_manifest_sha256"] == prepared["source_manifest_sha256"]
        assert page["batch"] == prepared["batch"]
        assert page["batch"]["jobs"] == page["batch"]["missing_members"] == count
        assert page["batch"]["accepted_jobs"] == 0
        assert page["openai_capacity"]["original_job_count"] == count
        assert page["openai_capacity"]["next_job_ordinal"] == next_offset
        assert len(page["original_jobs"]) == (next_offset or count) - offset
        jobs.extend(page["original_jobs"])
        offset = page["openai_capacity"]["next_job_ordinal"]

    assert jobs[:128] == prepared["original_jobs"]
    assert [job["ordinal"] for job in jobs] == list(range(count))
    assert len({job["shard_id"] for job in jobs}) == count
    assert sum(job["members"] for job in jobs) == count
    assert sum(job["collected_members"] for job in jobs) == 0
    assert Counter(job["state"] for job in jobs) == {
        "ready": 1,
        "capacity_waiting": 256,
    }
    assert service.events() == []


def register_expired_study_selection(tmp_path: Path, count: int) -> None:
    per_job = (count + 1) // 2
    selection, service, prepared = prepare(
        tmp_path,
        requests=count,
        comparative=True,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        expected_jobs=2,
        timeout_seconds=1500,
        job_options=(
            "--max-job-requests",
            str(per_job),
            "--queue-input-tokens",
            "800000000",
        ),
    )
    first, second = prepared["original_jobs"]
    assert (first["members"], second["members"]) == (per_job, count - per_job)
    service.set("initial_status", "expired")
    service.set("all_members_expire", True)
    settled = cli(
        tmp_path,
        "batch",
        "collect",
        *selection,
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "2700",
        study=True,
        timeout_seconds=2760,
    )
    assert settled["batch"]["accepted_jobs"] == 2
    assert settled["batch"]["missing_members"] == settled["batch"]["conflicts"] == 0
    assert [job["collected_members"] for job in settled["original_jobs"]] == [
        per_job,
        count - per_job,
    ]
    original_posts = posts(service)
    assert len(original_posts) == 4
    original = cli(tmp_path, "results", "provenance", *selection, timeout_seconds=900)
    audit = original["manifest"]
    assert audit["cut"]["member_receipt_count"] == count
    base = ("batch", "retry", *selection, "--bundle-id", audit["bundle_id"])
    traffic = service.events()
    inspected = cli(tmp_path, *base, "--inspect", timeout_seconds=1500)
    requests = inspected["requests"]
    assert len(requests) == count
    assert all(
        request["reason"] == "verified_expiration"
        and request["failure_category"] == "batch_expired"
        for request in requests
    )
    assert service.events() == traffic
    sources = {request["request_uid"]: request["shard_id"] for request in requests}
    assert len(sources) == count
    assert Counter(sources.values()) == {
        first["shard_id"]: per_job,
        second["shard_id"]: count - per_job,
    }
    selector = tmp_path / "retry-uids.txt"
    selector.write_text("".join(f"{uid}\n" for uid in sources), encoding="utf-8")
    retry_id = "verified-large-selection"
    retry = (
        *base,
        "--retry-id",
        retry_id,
        "--request-uid-file",
        str(selector),
        "--wait-seconds",
        "2700",
    )
    store = Path(selection[-1])
    cli(
        tmp_path,
        *retry,
        study=True,
        cut="after_openai_retry_prepared_page",
        exit_code=77,
        timeout_seconds=2760,
    )
    with ReadOnlyRepository(store) as repository:
        partial = read_plan(repository, "001", retry_id)
        assert isinstance(partial, RegisteredRetryPreparation)
        assert not partial.complete and not partial.jobs
        assert partial.preparation.explicit_selection_sha256 is not None
        assert partial.preparation.eligible_requests == count
        assert [job.count for job in partial.preparation.selections] == [
            per_job,
            count - per_job,
        ]
        assert all(
            1 <= page.count <= 256
            for job in partial.preparation.selections
            for page in job.pages
        )
        first_page = partial.preparation.selections[0].pages[0]
        assert repository.summary("001").attempts == count + first_page.count
    assert posts(service) == original_posts

    cli(
        tmp_path,
        *retry,
        study=True,
        cut="after_openai_retry_attempts",
        exit_code=77,
        timeout_seconds=2760,
    )
    status = cli(tmp_path, "batch", "status", *selection, timeout_seconds=180)
    assert status["batch"]["jobs"] == 4
    assert status["batch"]["missing_members"] == count
    assert status["batch"]["accepted_jobs"] == 2
    assert status["batch"]["unresolved_operations"] == 0
    with ReadOnlyRepository(store) as repository:
        registered = read_plan(repository, "001", retry_id)
        assert isinstance(registered, RegisteredRetryPreparation)
        assert registered.complete and registered.preparation == partial.preparation
        assert [job.shard.ordinal for job in registered.jobs] == [2, 3]
        assert [job.shard.member_count for job in registered.jobs] == [
            per_job,
            count - per_job,
        ]
        actual = {
            uid: original_job["shard_id"]
            for job, original_job in zip(registered.jobs, (first, second), strict=True)
            for uid in job.request_uids
        }
        assert actual == sources
        lineage = repository.connection.execute(
            "SELECT a.request_uid, a.attempt_id, parent.attempt_id FROM attempts a "
            "JOIN attempts parent ON parent.run_id=a.run_id AND parent.request_uid=a.request_uid "
            "AND parent.attempt_number=1 WHERE a.run_id=? AND a.authorization_id=? "
            "AND a.attempt_number=2 AND a.state='prepared'",
            ("001", retry_id),
        ).fetchall()
        expected_parents = {
            request["request_uid"]: request["original_attempt_id"]
            for request in requests
        }
        assert len(lineage) == count
        assert {row[0]: row[2] for row in lineage} == expected_parents
        assert all(
            child == stable_id("attempt", "001", uid, 2) for uid, child, _ in lineage
        )
        assert repository.summary("001").attempts == 2 * count
    assert posts(service) == original_posts


@pytest.mark.resource
@study_capacity_resource
def test_installed_registers_more_than_twenty_five_thousand_verified_retries(
    tmp_path: Path,
) -> None:
    register_expired_study_selection(tmp_path, 25_001)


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
