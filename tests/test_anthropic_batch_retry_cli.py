"""Offline configured Messages Batch retry through fresh console processes."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import pytest
from test_anthropic_ordinary_comparative_batch import comparative_case, verify_cut
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_study_batch_cli import BATCH, HAIKU, SONNET, cli, read_create_proof
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_original_waves_cli import corrupt_synthetic_registry
from test_openai_responses_batch_study import companion, records
from test_readonly_inspection import snapshot

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from scripts.anthropic_batch_fixture import Service, write_case


def _direct(root: Path):
    spec = json.loads(write_case(root, capture="full", count=3).read_bytes())
    spec.update(
        model=HAIKU,
        generation={"max_output_tokens": 4096},
        prompt={
            "structured_output": "native",
            "native_mechanism": "anthropic.messages.output_config.format",
        },
    )
    return prepare_case(root, spec)


def _settle(root: Path, scope: tuple[str, ...], *extra: str):
    return ordinary(root, "batch", "resume", *scope, *extra)["data"]


def _audit(root: Path, scope: tuple[str, ...], *extra: str):
    return cli(root, "results", "provenance", *scope, *extra, mode="closed")["data"]


def _posts(service: Service) -> list[tuple[str, str]]:
    return [event for event in service.events() if event[0] == "POST"]


def _rubric_schedule(
    root: Path,
    scope: tuple[str, ...],
    seal: str,
    report: dict[str, Any],
    *,
    code: int = 0,
) -> dict[str, Any]:
    destination = root / "rubric-schedule"
    destination.mkdir(exist_ok=True)
    return cli(
        root,
        "batch",
        "rubric-schedule",
        *scope,
        "--source-manifest-sha256",
        seal,
        "--bundle-id",
        report["manifest"]["bundle_id"],
        "--audit-manifest-sha256",
        bytes_digest(Path(report["manifest_path"]).read_bytes()),
        "--destination",
        str(destination),
        mode="closed",
        code=code,
    )


@pytest.mark.parametrize(
    "route", ["haiku-direct", "sonnet-comparative-selected", "sonnet-comparative-all"]
)
def test_installed_retry_collects_same_run_and_keeps_named_audit(
    tmp_path: Path,
    route: Literal[
        "haiku-direct", "sonnet-comparative-selected", "sonnet-comparative-all"
    ],
):
    comparative = route != "haiku-direct"
    select_subset = route == "sonnet-comparative-selected"
    eligible_count = 3 if select_subset else 2
    if comparative:
        service, scope, manifest, _ = comparative_case(
            tmp_path, SONNET, "medium", repeats=2 if select_subset else 1
        )
    else:
        service, scope, manifest = _direct(tmp_path)
    ordinary(tmp_path, "batch", "submit", *scope)
    service.set("expire_original_positions", list(range(eligible_count)))
    _settle(tmp_path, scope)
    original = _audit(tmp_path, scope)
    bundle_id = original["manifest"]["bundle_id"]
    old_rows = records(companion(original, "members.jsonl"))
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    proof = read_create_proof(tmp_path, scope, seal)
    source = ("--bundle-id", bundle_id)
    commitment = ("--expected-create-proof-sha256", proof["create_proof_sha256"])
    old_events = service.events()
    store = tmp_path / "store"
    before = snapshot(store)
    schedule_bytes = None
    original_schedule = None
    if not comparative:
        original_schedule = _rubric_schedule(tmp_path, scope, seal, original)
        schedule_path = Path(original_schedule["artifacts"]["rubric_schedule"])
        schedule_bytes = schedule_path.read_bytes()
        assert len(records(schedule_path)) == 6
        assert snapshot(store) == before

    inspected = cli(
        tmp_path,
        "batch",
        "retry",
        *scope,
        *source,
        *commitment,
        "--inspect",
        mode="closed",
        fault="forbid_ordinary_auth",
    )["data"]
    assert snapshot(tmp_path / "store") == before
    assert service.events() == old_events
    assert [row["reason"] for row in inspected["requests"]] == (
        ["verified_expiration"] * eligible_count + ["successful"]
    )
    *eligible, successful = inspected["requests"]
    retry = ("batch", "retry", *scope, *source, *commitment, "--retry-id", "retry-001")
    rejected = (
        *retry,
        "--request-uid",
        eligible[0]["request_uid"],
        "--request-uid",
        successful["request_uid"],
    )
    ordinary(tmp_path, *rejected, code=2)
    cli(tmp_path, *retry, mode="ordinary-replaced", code=2)
    ordinary(
        tmp_path,
        "batch",
        "retry",
        *scope,
        *source,
        "--retry-id",
        "wrong-proof",
        "--expected-create-proof-sha256",
        "0" * 64,
        code=2,
    )
    assert service.events() == old_events
    selected = eligible[:2] if select_subset else eligible
    submission = retry
    selector = tmp_path / "explicit request selection.txt"
    if select_subset:
        selector.write_bytes(
            b"".join(
                f"{member['request_uid']}\r\n".encode("ascii")
                for member in reversed(selected)
            )
        )
        submission += ("--request-uid-file", str(selector))
        for member in selected:
            retry += ("--request-uid", member["request_uid"])
    ordinary(tmp_path, *submission, fault="after_anthropic_retry_attempts", code=77)
    if select_subset:
        selector.unlink()
    assert service.events() == old_events
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    assert service.events() == old_events
    ordinary(tmp_path, *retry, fault="after_ordinary_create_binding", code=77)
    assert _posts(service) == [("POST", BATCH)] * 2
    sent = json.loads(service.body(2))["requests"]
    originals = {
        row["custom_id"]: row["params"]
        for row in json.loads(service.body())["requests"]
    }
    assert len(sent) == len(selected)
    assert [row["params"] for row in sent] == [
        originals[row["member_key"]] for row in selected
    ]
    assert all(row["custom_id"] not in originals for row in sent)

    # The original proof still works even though a different receipt exists.
    assert read_create_proof(tmp_path, scope, seal) == proof
    _settle(tmp_path, scope, *commitment)
    settled_events = service.events()
    _settle(tmp_path, scope, *commitment)
    assert service.events() == settled_events
    repeated = ordinary(tmp_path, *retry, "--progress-jsonl")["data"]
    assert repeated["create_receipt"]["remote_id"] == "msgbatch_2"
    assert repeated["create_proof_sha256"] == proof["create_proof_sha256"]
    assert repeated["eligible_requests"] == eligible_count
    assert (
        repeated["retried_requests"] == repeated["successful_requests"] == len(selected)
    )
    assert repeated["remaining_failed_requests"] == 0
    ordinary(
        tmp_path,
        "batch",
        "retry",
        *scope,
        *source,
        "--retry-id",
        "different-slot",
        code=2,
    )
    assert _posts(service) == [("POST", BATCH)] * 2

    reopened = _audit(tmp_path, scope, *source)
    assert reopened["manifest"] == original["manifest"]
    assert records(companion(reopened, "members.jsonl")) == old_rows
    combined = _audit(tmp_path, scope)
    members = records(companion(combined, "members.jsonl"))
    assert [row["preparation"]["position"] for row in members] == list(
        range(len(old_rows) + len(selected))
    )
    originals_by_request = {row["preparation"]["request_uid"]: row for row in old_rows}
    for row in members[len(old_rows) :]:
        preparation = row["preparation"]
        parent = originals_by_request[preparation["request_uid"]]
        assert preparation["parent_receipt_sha256"] == bytes_digest(
            canonical_bytes(parent["evidence"])
        )
        assert row["evidence"]["identity"]["attempt_id"] == preparation["attempt_id"]
        assert row["evidence"]["usage"]["request_uid"] == preparation["request_uid"]
        assert preparation["payload"] == parent["preparation"]["payload"]
        assert row["evidence"]["provider_result"] == "succeeded"
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == len(usage)
    assert [row["input_tokens"] for row in usage] == [None] * eligible_count + [7] * (
        1 + len(selected)
    )
    assert all(
        row["reported_cost"] is None and row["estimated_cost"] is None for row in usage
    )
    old_results = records(companion(original, "results.jsonl"))
    results = records(companion(combined, "results.jsonl"))
    old_attempts = {row["attempt_id"] for row in old_results}
    assert [row for row in results if row["attempt_id"] in old_attempts] == old_results
    assert all(
        row["status"] == "complete"
        for row in results
        if row["attempt_id"] not in old_attempts
    )
    assert (
        repeated["batch"]["accepted_jobs"] == 2
        and repeated["batch"]["recovery_required"] is False
    )
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        verify_cut(tmp_path, scope, reopened, reader, seal)
        crosswalk = records(verify_cut(tmp_path, scope, combined, reader, seal))
        assert len(crosswalk) == len(members)
        by_attempt = {row["attempt_id"]: row for row in crosswalk}
        for candidate, child in zip(selected, crosswalk[len(old_rows) :], strict=True):
            parent = by_attempt[candidate["original_attempt_id"]]
            for field in (
                "pair_id",
                "pair_uid",
                "task_id",
                "request_uid",
                "original_order",
                "presented_order",
            ):
                assert child[field] == parent[field]
            assert child["attempt_number"] == 2 and parent["attempt_number"] == 1
            assert child["attempt_id"] != parent["attempt_id"]
            assert child["member_key"] != parent["member_key"]
            assert (
                next(
                    row for row in results if row["attempt_id"] == child["attempt_id"]
                )["status"]
                == "complete"
            )
        assert all(row["p_left"] is None and row["p_right"] is None for row in results)
    else:
        assert len(results) == 10
        assert {row["item_id"] for row in results} == {"001", "002", "003"}
        assert all(row["probabilities"] is None for row in results)

        before, traffic = snapshot(store), service.events()
        assert _rubric_schedule(tmp_path, scope, seal, reopened) == original_schedule
        assert original_schedule is not None
        assert (
            Path(original_schedule["artifacts"]["rubric_schedule"]).read_bytes()
            == schedule_bytes
        )
        assert (
            _rubric_schedule(tmp_path, scope, seal, combined, code=1)["error"][
                "category"
            ]
            == "execution"
        )
        assert snapshot(store) == before and service.events() == traffic
        copied = tmp_path / "historical-copy"
        shutil.copytree(store, copied)
        watermark = original["manifest"]["cut"]["fact_high_water_mark"]
        with corrupt_synthetic_registry(
            copied / "registry.sqlite3", "batch_facts_immutable_delete"
        ) as db:
            assert (
                db.execute(
                    "DELETE FROM batch_facts WHERE run_id=? AND fact_seq<? AND kind='cursor' "
                    "AND entity_id=(SELECT entity_id FROM batch_facts WHERE run_id=? AND fact_seq=?) "
                    "AND json_extract(record_json,'$.position')=1",
                    ("001", watermark, "001", watermark),
                ).rowcount
                == 1
            )
        copy_scope = ("--run", "001", "--store", str(copied))
        before = snapshot(copied)
        named = _audit(tmp_path, copy_scope, *source)
        assert named["manifest"] == original["manifest"]
        assert (
            _rubric_schedule(tmp_path, copy_scope, seal, named, code=1)["error"][
                "category"
            ]
            == "execution"
        )
        assert snapshot(copied) == before and service.events() == traffic


@pytest.mark.parametrize("fault", ["after_batch_forward", "after_batch_intent"])
def test_ambiguous_retry_never_reissues_create(tmp_path: Path, fault: str):
    service, scope, _ = _direct(tmp_path)
    ordinary(tmp_path, "batch", "submit", *scope)
    service.set("first_result", "expired")
    _settle(tmp_path, scope)
    bundle = _audit(tmp_path, scope)["manifest"]["bundle_id"]
    retry = ("batch", "retry", *scope, "--bundle-id", bundle, "--retry-id", "retry-001")
    ordinary(tmp_path, *retry, fault=fault, code=77)
    before = service.events()
    ordinary(tmp_path, *retry, code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    ordinary(tmp_path, *retry[:-1], "retry-002", code=2)
    assert service.events() == before
    assert len(_posts(service)) == (2 if fault == "after_batch_forward" else 1)
    if fault == "after_batch_forward":
        run = next((tmp_path / "store").glob("runs/*"))
        with corrupt_synthetic_registry(
            tmp_path / "store" / "registry.sqlite3",
            "batch_operations_immutable_delete",
            "submissions_no_delete",
        ) as db:
            child = db.execute(
                "SELECT shard_id FROM batch_preparations WHERE ordinal=1"
            ).fetchone()[0]
            db.execute("DELETE FROM batch_operations WHERE shard_id=?", (child,))
            db.execute("DELETE FROM submissions WHERE batch_uid=?", (child,))
        (run / "batch/ordinary-anthropic-retry-sender.json").unlink()
        ordinary(tmp_path, *retry, code=3)
        assert service.events() == before


def test_missing_expired_row_does_not_authorize_any_retry(tmp_path: Path):
    service, scope, _ = _direct(tmp_path)
    service.set("expire_original_positions", [0, 1])
    service.set("missing", True)
    ordinary(tmp_path, "batch", "submit", *scope)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=3)
    bundle = _audit(tmp_path, scope)["manifest"]["bundle_id"]
    retry = ("batch", "retry", *scope, "--bundle-id", bundle)
    inspected = cli(tmp_path, *retry, "--inspect", mode="closed")["data"]
    assert [row["reason"] for row in inspected["requests"]] == [
        "missing_member_evidence",
        "original_source_unverified",
        "successful",
    ]
    before = service.events()
    ordinary(tmp_path, *retry, "--retry-id", "retry-001", code=2)
    assert service.events() == before
