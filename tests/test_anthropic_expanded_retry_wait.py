"""Acceptance for a selected Messages retry on an expanded wave seal."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_comparative_batch_cli import CJ, MECHANISM, study_spec
from test_anthropic_ordinary_comparative_batch import verify_cut
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_original_waves_cli import (
    _audit,  # pyright: ignore[reportPrivateUsage]
    _posts,  # pyright: ignore[reportPrivateUsage]
    _status,  # pyright: ignore[reportPrivateUsage]
)
from test_anthropic_study_batch_cli import BATCH, HAIKU, cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import companion, records

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from scripts.anthropic_batch_fixture import Service, write_case


def _expanded_wave(
    root: Path, comparative: bool
) -> tuple[Service, tuple[str, ...], str, dict[str, Any]]:
    service = Service(root / "service.sqlite")
    service.set("original_wave_requests", 2)
    responses = root / "responses.jsonl"
    if comparative:
        first = records(CJ / "pairs_demo.jsonl")[0]
        reverse = records(CJ / "pairs_reversal_demo.jsonl")[0]
        pairs = root / "pairs.jsonl"
        pairs.write_bytes(
            b"".join(
                canonical_bytes(row) + b"\n"
                for row in (
                    reverse,
                    first,
                    *(
                        first
                        | {
                            "pair_uid": f"{index:04}",
                            "source_pair_uid": first["pair_uid"],
                            "repetition_index": index,
                        }
                        for index in (1, 2)
                    ),
                )
            )
        )
        spec = study_spec(HAIKU)
        spec["pairs"]["path"] = str(pairs)
        item_ids = (first["left_item_id"], first["right_item_id"])
    else:
        spec = json.loads(write_case(root, capture="full", count=4).read_bytes())
        spec.update(
            model=HAIKU,
            generation={"max_output_tokens": 2048},
            prompt={"structured_output": "native", "native_mechanism": MECHANISM},
        )
        item_ids = tuple(f"{i:03}" for i in range(1, 5))
    spec.update(input=str(responses), capture="full")
    text = 'Water was measured near the lower bank. 雪 "sample" retained.\n'
    text *= 36_000 if comparative else 72_000
    responses.write_text(
        "".join(
            json.dumps({"item_id": item_id, "text": text}, ensure_ascii=False) + "\n"
            for item_id in item_ids
        ),
        encoding="utf-8",
    )
    service, scope, manifest = prepare_case(root, spec)
    service.set("pairwise", comparative)
    service.set("expire_positions_by_job", {"1": [0], "2": [0]})
    sealed = json.loads(manifest.read_bytes())
    assert sealed["ordinary_partition"]["max_input_bytes"] == 32 * 1024**2
    assert sealed["batch_shard_count"] == 2
    ordinary(
        root,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--advance-waves",
        fault="advance_wait_clock",
    )
    original = _audit(root, scope)
    for ordinal, job in enumerate(records(companion(original, "jobs.jsonl")), 1):
        body = service.body(ordinal)
        identity = job["preparation"]["input"]
        assert 4 * 1024**2 < len(body) <= 32 * 1024**2
        assert len(body) == identity["byte_length"]
        assert bytes_digest(body) == identity["sha256"]
    return service, scope, bytes_digest(manifest.read_bytes()), original


@pytest.mark.parametrize(
    ("comparative", "fault"),
    [
        (False, "after_ordinary_create_binding"),
        (True, "after_ordinary_create_binding"),
        (True, "after_batch_forward"),
        (False, "expire_at_create_boundary"),
    ],
    ids=[
        "rubric-retained",
        "comparative-retained",
        "comparative-missing",
        "rubric-deadline",
    ],
)
def test_installed_expanded_wave_wait_for_one_selected_retry(
    tmp_path: Path, comparative: bool, fault: str
) -> None:
    service, scope, seal, original = _expanded_wave(tmp_path, comparative)
    original_jobs = _status(tmp_path, scope)["original_jobs"]
    frozen = {
        file["name"]: bytes_digest(companion(original, file["name"]).read_bytes())
        for file in original["manifest"]["files"]
    }
    bundle = ("--bundle-id", original["manifest"]["bundle_id"])
    retry = ("batch", "retry", *scope, *bundle)
    choice = cli(tmp_path, *retry, "--inspect", mode="closed")["data"]
    eligible = [
        row for row in choice["requests"] if row["reason"] == "verified_expiration"
    ]
    assert len(eligible) == 2
    selected, excluded = eligible
    exact = (
        *retry,
        "--retry-id",
        "expanded-wait",
        "--expected-create-proof-sha256",
        choice["create_proof_sha256"],
        "--request-uid",
        selected["request_uid"],
    )
    wait = ("--wait-seconds", "20")

    def durable_counts(expected_operations: int, expected_attempts: int) -> None:
        with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
            assert db.execute("SELECT count(*) FROM retry_operations").fetchone() == (
                expected_operations,
            )
            assert db.execute("SELECT count(*) FROM attempts").fetchone() == (
                expected_attempts,
            )

    traffic = service.events()
    ordinary(tmp_path, *exact, *wait, code=2)
    durable_counts(0, 4)
    ordinary(tmp_path, *exact, fault="after_anthropic_retry_attempts", code=77)
    durable_counts(1, 5)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    assert service.events() == traffic
    if fault == "after_ordinary_create_binding":
        pending_bundle = _audit(tmp_path, scope)["manifest"]["bundle_id"]
        assert pending_bundle != bundle[-1]
        for changed in (
            (*retry[:-1], pending_bundle, *exact[len(retry) :]),
            (*exact[:-1], excluded["request_uid"]),
            (*exact[:-3], "0" * 64, *exact[-2:]),
        ):
            rejected = ordinary(tmp_path, *changed, *wait, code=2)
            assert "different retry command" in rejected["error"]["message"]
        wrong_account = cli(tmp_path, *exact, *wait, mode="ordinary-replaced", code=2)
        assert (
            "requires its original ANTHROPIC_API_KEY"
            in wrong_account["error"]["message"]
        )
        assert service.events() == traffic

    deadline = fault == "expire_at_create_boundary"
    ordinary(tmp_path, *exact, *wait, fault=fault, code=3 if deadline else 77)
    assert _posts(service) == [("POST", BATCH)] * (2 if deadline else 3)
    traffic = service.events()
    if deadline:
        assert traffic[-1] == ("DEADLINE", "create")
    with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
        assert db.execute(
            "SELECT count(*) FROM batch_operations WHERE kind='create'"
        ).fetchone() == (3,)
    if fault != "after_ordinary_create_binding":
        partial = ordinary(tmp_path, *exact, *wait, code=3)["data"]
        assert partial.get("create_receipt") is None
        assert partial["batch"]["unresolved_operations"] == 1
        assert partial["selected_requests"] == 1
        assert partial["retried_requests"] == partial["successful_requests"] == 0
        assert partial["original_jobs"] == original_jobs
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
        assert service.events() == traffic
        durable_counts(1, 5)
        assert _audit(tmp_path, scope, *bundle)["manifest"] == original["manifest"]
        return

    service.set("status_by_job", {"3": "in_progress"})
    partial = ordinary(tmp_path, *exact, *wait, fault="advance_wait_clock", code=3)[
        "data"
    ]
    assert partial["create_receipt"]["remote_id"] == "msgbatch_3"
    assert partial["retried_requests"] == partial["selected_requests"] == 1
    assert partial["successful_requests"] == 0
    assert partial["original_jobs"] == original_jobs
    assert _posts(service) == [("POST", BATCH)] * 3

    service.set("status_by_job", {})
    settled = ordinary(tmp_path, *exact, *wait)["data"]
    assert settled["create_receipt"] == partial["create_receipt"]
    assert settled["original_jobs"] == original_jobs
    assert (
        settled["successful_requests"] == 1
        and settled["remaining_failed_requests"] == 0
    )
    traffic = service.events()
    ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    assert ordinary(tmp_path, *exact, *wait)["data"] == settled
    assert service.events() == traffic
    durable_counts(1, 5)

    original_reopened = _audit(tmp_path, scope, *bundle)
    assert original_reopened["manifest"] == original["manifest"]
    for name, digest in frozen.items():
        assert bytes_digest(companion(original_reopened, name).read_bytes()) == digest
    combined = _audit(tmp_path, scope)
    old_members = records(companion(original_reopened, "members.jsonl"))
    members = records(companion(combined, "members.jsonl"))
    assert members[:-1] == old_members
    child = members[-1]
    (parent,) = [
        row
        for row in old_members
        if row["preparation"]["request_uid"] == selected["request_uid"]
    ]
    assert child["preparation"]["request_uid"] == selected["request_uid"]
    assert child["preparation"]["parent_receipt_sha256"] == bytes_digest(
        canonical_bytes(parent["evidence"])
    )
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == 5
    assert [row["input_tokens"] for row in usage] == [None, 7, None, 7, 7]
    assert all(
        row["reported_cost"] is None and row["estimated_cost"] is None for row in usage
    )
    (parent_wire,) = [
        row
        for row in json.loads(service.body(1))["requests"]
        if row["custom_id"] == selected["member_key"]
    ]
    assert 4 * 1024**2 < len(service.body(3)) <= 32 * 1024**2
    (child_wire,) = json.loads(service.body(3))["requests"]
    assert child_wire["params"] == parent_wire["params"]
    assert child_wire["custom_id"] != parent_wire["custom_id"]

    old_results = records(companion(original_reopened, "results.jsonl"))
    results = records(companion(combined, "results.jsonl"))
    assert results[: len(old_results)] == old_results
    recovered = results[len(old_results) :]
    assert len(recovered) == (1 if comparative else 2)
    assert all(row["request_uid"] == selected["request_uid"] for row in recovered)
    by_task = {row["task_id"]: row for row in old_results}
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        original_crosswalk = records(
            verify_cut(tmp_path, scope, original_reopened, reader, seal)
        )
        crosswalk = records(verify_cut(tmp_path, scope, combined, reader, seal))
        assert crosswalk[:-1] == original_crosswalk
        link = crosswalk[-1]
        assert link["attempt_number"] == 2
        (prior,) = [
            row
            for row in original_crosswalk
            if row["attempt_id"] == selected["original_attempt_id"]
        ]
        for name in (
            "pair_id",
            "pair_uid",
            "request_uid",
            "task_id",
            "original_order",
            "presented_order",
        ):
            assert link[name] == prior[name]
        (row,) = recovered
        assert row["presented_order"] == prior["presented_order"]
        assert row["winner_id"] == prior["presented_order"][0]
        assert row["p_left"] is row["p_right"] is row["p_tie"] is None
    else:
        for row in recovered:
            prior = by_task[row["task_id"]]
            assert row["item_id"] == prior["item_id"] == "001"
            assert row["trait_id"] == prior["trait_id"]
            assert row["primary_score"] == 2
            assert row["probabilities"] is None
