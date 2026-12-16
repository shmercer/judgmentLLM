"""Exercise verified original Messages waves and one retry in the installed CLI."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from test_anthropic_comparative_batch_cli import CJ, study_spec
from test_anthropic_ordinary_comparative_batch import verify_cut
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_original_waves_cli import (
    _audit,  # pyright: ignore[reportPrivateUsage]
    _posts,  # pyright: ignore[reportPrivateUsage]
    _status,  # pyright: ignore[reportPrivateUsage]
    prepare,
)
from test_anthropic_study_batch_cli import BATCH, SONNET, cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import companion, records

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from scripts.anthropic_batch_fixture import Service


def _settled(root: Path, comparative: bool):
    if comparative:
        service = Service(root / "service.sqlite")
        service.set("original_wave_requests", 2)
        first = records(CJ / "pairs_demo.jsonl")[0]
        reverse = records(CJ / "pairs_reversal_demo.jsonl")[0]
        pairs = root / "pairs.jsonl"
        pairs.write_bytes(
            b"".join(
                canonical_bytes(row) + b"\n"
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
                        for index in (1, 2)
                    ),
                )
            )
        )
        spec = study_spec(SONNET)
        spec["pairs"]["path"] = str(pairs)
        spec["capture"] = "full"
        service, scope, manifest = prepare_case(root, spec)
        service.set("pairwise", True)
        seal = bytes_digest(manifest.read_bytes())
    else:
        service, scope, seal = prepare(root, False)
    service.set("expire_positions_by_job", {"1": [0, 1], "2": [0]})
    ordinary(root, "batch", "submit", *scope, code=3)
    ordinary(root, "batch", "resume", *scope, code=3)
    pending_bundle = _audit(root, scope)["manifest"]["bundle_id"]
    before = service.events()
    ordinary(
        root,
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        pending_bundle,
        "--retry-id",
        "pending",
        code=2,
    )
    assert service.events() == before
    ordinary(root, "batch", "collect", *scope, "--wait")
    original = _audit(root, scope)
    source = ("--bundle-id", original["manifest"]["bundle_id"])
    return service, scope, seal, original, source


@pytest.mark.parametrize(
    "comparative", [False, True], ids=["haiku-rubric", "sonnet-comparative"]
)
def test_installed_wave_retry_preserves_original_cut_and_physical_usage(
    tmp_path: Path, comparative: bool
):
    service, scope, seal, original, source = _settled(tmp_path, comparative)
    original_jobs = _status(tmp_path, scope)["original_jobs"]
    before = service.events()
    selection = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    *eligible, successful = selection["requests"]
    assert [row["reason"] for row in eligible] == ["verified_expiration"] * 3
    assert successful["reason"] == "successful"

    retry = ("batch", "retry", *scope, *source, "--retry-id", "retry-001")
    selected = (eligible[0], eligible[-1])
    exact = (
        *retry,
        "--request-uid",
        selected[0]["request_uid"],
        "--request-uid",
        selected[1]["request_uid"],
    )
    proof_option = "--expected-create-proof-sha256"
    ordinary(tmp_path, *retry, code=2)  # Three expirations exceed the two-member seal.
    ordinary(tmp_path, *retry, "--request-uid", successful["request_uid"], code=2)
    ordinary(
        tmp_path, *exact, proof_option, original_jobs[0]["create_proof_sha256"], code=2
    )
    cli(tmp_path, *exact, mode="ordinary-replaced", code=2)
    with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM retry_operations").fetchone() == (0,)
    assert service.events() == before

    exact += (proof_option, selection["create_proof_sha256"])
    if not comparative:
        ordinary(tmp_path, *exact, fault="after_anthropic_retry_attempts", code=77)
        with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
            assert db.execute(
                "SELECT count(*) FROM attempts WHERE authorization_id='retry-001'"
            ).fetchone() == (2,)
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
        assert service.events() == before
    ordinary(tmp_path, *exact, fault="after_ordinary_create_binding", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    parent_wire = {
        row["custom_id"]: row["params"]
        for ordinal in (1, 2)
        for row in json.loads(service.body(ordinal))["requests"]
    }
    child_wire = json.loads(service.body(3))["requests"]
    assert [row["params"] for row in child_wire] == [
        parent_wire[row["member_key"]] for row in selected
    ]
    assert all(row["custom_id"] not in parent_wire for row in child_wire)

    collected = ordinary(tmp_path, "batch", "collect", *scope, "--wait")["data"]
    assert collected["batch"]["accepted_jobs"] == 3
    assert collected["original_jobs"] == original_jobs
    settled_events = service.events()
    ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    repeated = ordinary(tmp_path, *exact)["data"]
    assert repeated["selected_requests"] == repeated["successful_requests"] == 2
    assert repeated["eligible_requests"] == 3
    assert service.events() == settled_events

    reopened = _audit(tmp_path, scope, *source)
    assert reopened["manifest"] == original["manifest"]
    combined = _audit(tmp_path, scope)
    old_members = records(companion(original, "members.jsonl"))
    members = records(companion(combined, "members.jsonl"))
    assert members[:4] == old_members
    by_uid = {m["preparation"]["request_uid"]: m for m in old_members}
    for child, candidate in zip(members[4:], selected, strict=True):
        prepared = child["preparation"]
        assert prepared["request_uid"] == candidate["request_uid"]
        parent = by_uid[prepared["request_uid"]]
        assert prepared["parent_receipt_sha256"] == bytes_digest(
            canonical_bytes(parent["evidence"])
        )
        assert child["evidence"]["provider_result"] == "succeeded"
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == 6
    assert [row["input_tokens"] for row in usage] == [None, None, None, 7, 7, 7]
    assert all(
        row["reported_cost"] is None and row["estimated_cost"] is None for row in usage
    )
    old_results = records(companion(original, "results.jsonl"))
    results = records(companion(combined, "results.jsonl"))
    assert results[: len(old_results)] == old_results
    assert len(results[len(old_results) :]) == (2 if comparative else 4)
    assert all(row["status"] == "complete" for row in results[len(old_results) :])
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        crosswalk = records(verify_cut(tmp_path, scope, combined, reader, seal))
        by_attempt = {row["attempt_id"]: row for row in crosswalk}
        for child, candidate in zip(crosswalk[4:], selected, strict=True):
            parent = by_attempt[candidate["original_attempt_id"]]
            assert child["attempt_number"] == 2
            for key in (
                "pair_id",
                "task_id",
                "request_uid",
                "original_order",
                "presented_order",
            ):
                assert child[key] == parent[key]


def test_installed_wave_retry_lost_ack_retains_slot(tmp_path: Path):
    service, scope, _, _, source = _settled(tmp_path, False)
    selection = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    uid = selection["requests"][0]["request_uid"]
    retry = ("batch", "retry", *scope, *source, "--request-uid", uid, "--retry-id")
    ordinary(tmp_path, *retry, "retry-001", fault="after_batch_forward", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    traffic = service.events()
    ordinary(tmp_path, *retry, "retry-001", code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    ordinary(tmp_path, *retry, "retry-002", code=2)
    assert service.events() == traffic
