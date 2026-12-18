"""Measure and verify recovery beyond the historical OpenAI result-file limit."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from time import perf_counter

import pytest
from test_openai_original_waves_cli import (
    POSTS,
    posts,
    prepare,
    study_capacity_resource,
)
from test_openai_responses_batch_study import cli, companion, records

from judgmentllm.persistence.repository import run_directory_path


@pytest.mark.resource
@study_capacity_resource
def test_installed_expanded_result_source_recovers_and_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGMENTLLM_TEST_OPENAI_RESOURCE", "1")
    members, traits, interrupted_at = 1_200, 8, 720
    selection, service, prepared = prepare(
        tmp_path,
        requests=members,
        traits=traits,
        explanations=16_384,
        explanation_sample=(
            "The response identifies a reason for its conclusion and connects the claim "
            "to a concrete observation in the second paragraph. It could develop the "
            "counterargument by distinguishing evidence from its interpretation. "
        ),
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        job_options=(
            "--max-job-requests",
            str(members),
            "--queue-input-tokens",
            "100000000",
        ),
        timeout_seconds=240,
    )
    invoke = partial(cli, tmp_path, "batch", study=True, timeout_seconds=240)
    submitted = invoke("submit", *selection)
    output = "file-output_1"
    with service.connect() as db:
        size = db.execute(
            "SELECT declared FROM files WHERE id=?", (output,)
        ).fetchone()[0]
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    assert 144 * 1024**2 < size < members * 256 * 1024

    service.set("fragment_bytes", 32 * 1024)
    initial_start = perf_counter()
    invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "300",
        cut=f"expanded_collection_prefix:{interrupted_at}",
        exit_code=77,
    )
    initial_seconds = perf_counter() - initial_start
    traffic = service.events()
    partial_status = invoke("status", *selection, key="")
    assert partial_status["batch"]["missing_members"] == members - interrupted_at
    assert service.events() == traffic
    assert posts(service) == POSTS
    assert (
        partial_status["original_jobs"][0]["acceptance"]
        == submitted["original_jobs"][0]["acceptance"]
    )

    def transferred() -> int:
        with service.connect() as db:
            return db.execute(
                "SELECT coalesce(sum(byte_count), 0) FROM reads WHERE file=?", (output,)
            ).fetchone()[0]

    frontier_bytes = transferred()
    assert 80 * 1024**2 < frontier_bytes < size
    # Force the first committed prefix alone past the old 90-second limit.
    service.set("content_seconds_per_byte", 105 / frontier_bytes)
    before = len(service.events())
    stopped = invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "300",
        "--deadline-seconds",
        "30",
        exit_code=3,
    )
    assert stopped["batch"]["missing_members"] == members - interrupted_at
    get = ("GET", "/v1/files/" + output + "/content")
    assert service.events()[before:].count(get) == 1

    before_bytes, before_events = transferred(), len(service.events())
    recovery_start = perf_counter()
    settled = invoke("collect", *selection, "--wait", "--wait-seconds", "300")
    recovery_seconds = perf_counter() - recovery_start
    assert transferred() - before_bytes == size
    assert service.events()[before_events:].count(get) == 1
    assert settled["batch"]["missing_members"] == 0
    assert settled["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert (
        settled["original_jobs"][0]["acceptance"]
        == submitted["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS

    publication_start = perf_counter()
    audit = cli(tmp_path, "results", "provenance", *selection, timeout_seconds=240)
    publication_seconds = perf_counter() - publication_start
    rows = records(companion(audit, "members.jsonl"))
    assert len(rows) == members
    assert (
        len({row["evidence"]["identity"]["observation_id"] for row in rows}) == members
    )
    assert all(len(row["result_ids"]) == traits for row in rows)
    assert sum(row["evidence"]["usage"]["total_tokens"] for row in rows) == 30 * members
    traffic = service.events()
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *selection,
            "--bundle-id",
            audit["manifest"]["bundle_id"],
            key="",
            timeout_seconds=240,
        )
        == audit
    )
    assert service.events() == traffic
    print(
        f"result bytes={size}, interrupted bytes={frontier_bytes}, "
        f"initial seconds={initial_seconds:.2f}, "
        f"recovery seconds={recovery_seconds:.2f}, "
        f"publication seconds={publication_seconds:.2f}"
    )
    metrics = records(tmp_path / "fixture-resources.jsonl")
    assert [metric["command"] for metric in metrics].count(["batch", "collect"]) == 3
    print(json.dumps(metrics))


def test_expanded_replay_rejects_a_changed_committed_frame(tmp_path: Path) -> None:
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    paused = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "1", exit_code=3
    )
    assert paused["batch"]["missing_members"] == 2

    raw, size = service.file("file-output_1")
    changed = raw.replace(b"resp_offline", b"resp_changed", 1)
    assert changed != raw and len(changed) == size
    service.file("file-output_1", body=changed, declared=size)
    disputed = invoke(
        "collect", *selection, "--wait", "--wait-seconds", "20", exit_code=1
    )
    assert disputed["batch"]["missing_members"] == 2
    assert "source_conflict" in disputed["collection"]["codes"]
    assert (
        disputed["original_jobs"][0]["acceptance"]
        == submitted["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS


def test_expanded_collection_checks_active_preparation_receipt(tmp_path: Path) -> None:
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection)
    raw, _ = service.file("file-output_1")
    key = json.loads(raw.splitlines()[0])["custom_id"]
    store = tmp_path / "store"
    with closing(sqlite3.connect(store / "registry.sqlite3")) as db:
        relative = db.execute(
            "SELECT a.relative_path FROM batch_prepared_members m JOIN artifacts a "
            "ON a.run_id=m.run_id AND a.sha256=m.receipt_sha256 WHERE m.member_key=?",
            (key,),
        ).fetchone()[0]
    (run_directory_path(store, "001") / relative).write_bytes(b"{}")
    invoke("collect", *selection, "--wait", exit_code=1, error_category="execution")
    with closing(sqlite3.connect(store / "registry.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 0
    assert posts(service) == POSTS


def test_expanded_collection_preserves_credential_and_wait_bounds(
    tmp_path: Path,
) -> None:
    selection, service, _ = prepare(
        tmp_path,
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        job_options=("--max-job-requests", "3"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    submitted = invoke("submit", *selection)
    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body, '$.error_file_id', NULL) WHERE id='batch_1'"
        )
    paused = invoke(
        "collect", *selection, "--wait", "--max-result-rows", "2", exit_code=3
    )
    assert paused["batch"]["missing_members"] == 1
    traffic = service.events()
    invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "90",
        key="synthetic-replacement-key",
        exit_code=2,
    )
    assert all(method != "GET" for method, _ in service.events()[len(traffic) :])
    service.set("stall_content", "file-output_1")
    stalled = invoke(
        "collect", *selection, "--wait", "--wait-seconds", "90", exit_code=3
    )
    assert stalled["batch"]["missing_members"] == 1
    service.set("stall_content", None)
    raw, _ = service.file("file-output_1")
    prefix = sum(len(row) for row in raw.splitlines(keepends=True)[:2])
    service.set("fragment_bytes", 32)
    service.set("content_seconds_per_byte", 42 / prefix)
    short = invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "90",
        "--deadline-seconds",
        "30",
        exit_code=3,
    )
    assert short["batch"]["missing_members"] == 1
    settled = invoke("collect", *selection, "--wait", "--wait-seconds", "90")
    assert settled["batch"]["missing_members"] == 0
    assert (
        settled["original_jobs"][0]["acceptance"]
        == submitted["original_jobs"][0]["acceptance"]
    )
    assert posts(service) == POSTS
