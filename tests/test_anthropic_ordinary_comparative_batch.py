"""Ordinary public Messages Batch on the archived #39 comparative criterion."""

import csv
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_comparative_batch_cli import CJ, expected_wire, study_spec
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_study_batch_cli import (
    BATCH,
    HAIKU,
    SONNET,
    assert_collection_session_mismatch,
    cli,
    read_create_proof,
    store_bytes,
)
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import archived_previews as archived_previews
from test_openai_responses_batch_study import companion, records

from judgmentllm.anthropic_batch_transport import HAIKU_SENDER, SONNET_SENDER
from judgmentllm.evidence.usage import ReportedUsageInput
from scripts.anthropic_batch_fixture import Service

THINKING_MARKER = "synthetic-screened-haiku-thinking"
SIGNATURE_MARKER = "synthetic-screened-haiku-signature"


def comparative_case(
    root: Path,
    model: str,
    effort: str | None = None,
    *,
    repeats: int = 1,
    reasoning_mode: str = "adaptive",
) -> tuple[Service, tuple[str, ...], Path, list[dict[str, Any]]]:
    original = records(CJ / "pairs_demo.jsonl")[0]
    reversal = records(CJ / "pairs_reversal_demo.jsonl")[0]
    schedule = [
        original,
        reversal,
        *(
            original
            | {
                "pair_uid": f"{index:04}",
                "source_pair_uid": original["pair_uid"],
                "repetition_index": index,
            }
            for index in range(1, repeats + 1)
        ),
    ]
    pairs = root / "pairs.jsonl"
    pairs.write_text(
        "".join(json.dumps(row) + "\n" for row in schedule), encoding="utf-8"
    )
    spec = study_spec(model)
    spec["pairs"]["path"] = str(pairs)
    spec["capture"] = "full" if model == HAIKU else "minimal"
    if effort is not None:
        spec["generation"]["reasoning"] = {"effort": effort, "mode": reasoning_mode}
    service, scope, manifest = prepare_case(root, spec)
    service.set("pairwise", True)
    return service, scope, manifest, schedule


def audit(root: Path, scope: tuple[str, ...]) -> dict[str, Any]:
    return cli(root, "results", "provenance", *scope, mode="closed")["data"]


def artifact_bytes(path: Path, identity: dict[str, Any]) -> bytes:
    raw = path.read_bytes()
    assert len(raw) == identity["byte_length"]
    assert hashlib.sha256(raw).hexdigest() == identity["sha256"]
    return raw


def verify_cut(
    root: Path,
    scope: tuple[str, ...],
    report: dict[str, Any],
    reader: dict[str, Any] | None,
    seal: str,
) -> Path:
    manifest = report["manifest"]
    bundle = manifest["bundle_id"]
    selection = (*scope, "--bundle-id", bundle)
    crosswalk = cli(root, "batch", "crosswalk", *selection, "--file", mode="closed")
    path = Path(crosswalk["artifacts"]["crosswalk"])
    descriptor = crosswalk["data"]
    manifest_path = Path(report["manifest_path"])
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert json.loads(manifest_bytes) == manifest
    assert descriptor["source_manifest_sha256"] == seal
    assert descriptor["audit"] == {
        "schema_version": 1,
        "bundle_id": bundle,
        "manifest_sha256": manifest_sha,
        "cut": manifest["cut"],
    }
    assert (
        len(artifact_bytes(path, descriptor["file"]).splitlines())
        == descriptor["row_count"]
    )
    for file in manifest["files"]:
        artifact_bytes(companion(report, file["name"]), file["artifact"])
    if reader is None:
        # The named result verifier requires wheel metadata. The editable
        # development lane still exercises collection and the audit export.
        return path
    assert (
        manifest["schema_version"]
        in reader["named_batch_audit_verification"]["audit_schema_versions"]
    )
    before = store_bytes(root)
    verified = cli(
        root,
        "batch",
        "result-cut",
        *selection,
        "--reader-sha256",
        reader["package_payload_sha256"],
        "--audit-manifest-sha256",
        manifest_sha,
        mode="closed",
    )
    assert verified["run_id"] == manifest["run_id"] == "001"
    assert verified["run_status"] is None and verified["error"] is None
    assert verified["data"]["result_cut_version"] == 1
    assert verified["data"]["crosswalk"] == descriptor | {
        "schema_version": 1,
        "run_id": "001",
        "artifacts": crosswalk["artifacts"],
    }
    assert verified["artifacts"]["crosswalk"] == str(path)
    assert verified["artifacts"]["audit_manifest"] == str(manifest_path)
    assert verified["data"]["audit_manifest"] == manifest
    assert verified["data"]["reader"] == reader
    assert store_bytes(root) == before
    (root / f"verified-{bundle}.json").write_text(
        json.dumps(verified), encoding="utf-8"
    )
    return path


def assert_screened_haiku_row(
    run: Path, evidence: dict[str, Any], wire: dict[str, Any]
) -> None:
    message = wire["result"]["message"]
    usage = evidence["usage"]
    assert evidence["disposition"] == "redacted" and evidence["original"] is None
    retained = evidence["retained"]
    expected = {
        "schema_version": 1,
        "record_type": "screened_anthropic_batch_row_v1",
        "custom_id": wire["custom_id"],
        "provider_result": "succeeded",
        "kind": "response",
        "assessment_text": message["content"][0]["text"],
        "usage": {field: usage[field] for field in ReportedUsageInput.model_fields},
        "remote_response_id": message["id"],
        "reported_model": HAIKU,
        "provider_outcome": "completed",
    }
    raw = artifact_bytes(run / retained["relative_path"], retained)
    assert raw == json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture(scope="module", params=[(HAIKU, "medium"), (SONNET, None)])
def comparative_lifecycle(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
) -> tuple[Path, dict[str, Any], Path]:
    model, effort = request.param
    root = tmp_path_factory.mktemp(model)
    service, scope, manifest, schedule = comparative_case(root, model, effort)
    original_manifest = manifest.read_bytes()
    seal = hashlib.sha256(original_manifest).hexdigest()
    links = cli(root, "batch", "crosswalk", *scope, mode="closed")["data"]["rows"]
    reader = None
    if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON"):
        reader = cli(root, "installed-identity", mode="closed")["data"]
        assert reader["installed_identity_version"] == 1
    for identity in ("pair_uid", "task_id", "request_uid", "attempt_id", "member_key"):
        assert len({link[identity] for link in links}) == len(schedule)

    ordinary(
        root, "batch", "submit", *scope, fault="after_ordinary_create_binding", code=77
    )
    assert service.events() == [("POST", BATCH)]
    status = cli(root, "batch", "status", *scope, mode="closed")["data"]["batch"]
    assert status["accepted_jobs"] == 0 and status["unresolved_operations"] == 1
    proof = read_create_proof(root, scope, seal)
    assert service.events() == [("POST", BATCH)]
    assert proof["state"] == "accepted"
    acceptance = proof["acceptance"]
    receipt = acceptance["create_receipt"]
    assert (
        receipt["outcome"] == "accepted"
        and receipt["created_at"] < receipt["expires_at"]
    )
    assert acceptance["source_manifest_sha256"] == seal
    assert {link["shard_id"] for link in links} == {acceptance["shard_id"]}
    assert acceptance["submission_id"] == receipt["instance_id"]
    commitment = proof["create_proof_sha256"]
    proof_options = ("--expected-create-proof-sha256", commitment)
    receipt_path = (
        manifest.parent / "batch/operations" / (receipt["instance_id"] + ".json")
    )
    assert not receipt_path.exists()
    wrong_proof = ("--expected-create-proof-sha256", "0" * 64)
    assert read_create_proof(root, scope, seal, *wrong_proof)["state"] == "mismatch"
    cli(
        root,
        "batch",
        "collect",
        *scope,
        *wrong_proof,
        mode="ordinary",
        fault="forbid_ordinary_auth",
        code=2,
    )
    assert_collection_session_mismatch(
        root, scope, "collect", commitment, "drift_unprojected_receipt"
    )
    assert not receipt_path.exists()
    assert read_create_proof(root, scope, seal, *proof_options) == proof

    expected = expected_wire(archived_previews[1], model, schedule, links)
    if effort is not None:
        body = json.loads(expected)
        for member in body["requests"]:
            member["params"]["output_config"]["effort"] = effort
            member["params"]["thinking"] = {"type": "adaptive"}
        expected = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    assert service.body() == expected
    before = store_bytes(root)
    cli(root, "batch", "status", *scope, "--refresh", mode="ordinary-replaced", code=2)
    assert service.events() == [("POST", BATCH)] and store_bytes(root) == before

    requests = json.loads(expected)["requests"]
    wire_rows = service.result_rows(1, requests, False)
    repeat, reverse, _ = wire_rows
    reverse["result"]["message"]["content"][0]["text"] = '{"winner_id":"essay_02"}'
    overrides = {"1": json.dumps(reverse)}
    if model == HAIKU:
        for position, wire in enumerate(wire_rows):
            message = wire["result"]["message"]
            index = len(wire_rows) - position - 1
            message["id"] = f"msg_synthetic_screened_{index}"
            message["usage"] = {
                "input_tokens": 7 + index,
                "output_tokens": 3 + 2 * index,
            }
            message["content"].append(
                {
                    "type": "thinking",
                    "thinking": THINKING_MARKER,
                    "signature": SIGNATURE_MARKER,
                }
            )
            overrides[str(position)] = json.dumps(wire)
    service.set("wire_overrides", overrides)
    partial = ordinary(
        root,
        "batch",
        "collect",
        *scope,
        *proof_options,
        "--wait",
        "--max-result-rows",
        "1",
        code=3,
    )
    assert partial["data"]["batch"]["missing_members"] == 2
    assert partial["data"]["create_proof_sha256"] == commitment
    receipt_bytes = receipt_path.read_bytes()
    assert json.loads(receipt_bytes) == receipt
    traffic = service.events()
    returned = cli(root, "batch", "submit", *scope, mode="closed")["data"]
    assert (
        returned["create_receipt"] == receipt
        and returned["source_manifest_sha256"] == seal
    )
    for action in ("collect", "resume"):
        assert_collection_session_mismatch(
            root, scope, action, commitment, "drift_create_proof_job"
        )
    assert service.events() == traffic
    assert read_create_proof(root, scope, seal, *proof_options) == proof
    checkpoint = audit(root, scope)
    partial_path = companion(checkpoint, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    assert [row["pair_uid"] for row in records(partial_path)] == ["0001"]
    (partial_member,) = [
        row
        for row in records(companion(checkpoint, "members.jsonl"))
        if row["evidence"] is not None
    ]
    assert partial_member["preparation"]["member_key"] == repeat["custom_id"]
    assert records(verify_cut(root, scope, checkpoint, reader, seal)) == links

    ahead_evidence = None
    if model == HAIKU:
        assert_screened_haiku_row(manifest.parent, partial_member["evidence"], repeat)
        ordinary(
            root, "batch", "resume", *scope, fault="after_batch_member_receipt", code=77
        )
        ahead = manifest.parent / "batch/members" / (reverse["custom_id"] + ".json")
        ahead_bytes = ahead.read_bytes()
        ahead_evidence = json.loads(ahead_bytes)
        assert ahead_evidence["source_position"] == 1
        assert_screened_haiku_row(manifest.parent, ahead_evidence, reverse)
        service.set("interrupt_result_job", 1)
        ordinary(root, "batch", "resume", *scope, code=3)
        interrupted = audit(root, scope)
        assert companion(interrupted, "results.jsonl").read_bytes() == partial_bytes
        assert (
            sum(
                row["evidence"] is not None
                for row in records(companion(interrupted, "members.jsonl"))
            )
            == 1
        )
        assert ahead.read_bytes() == ahead_bytes
        service.set("interrupt_result_job", None)

    settled = ordinary(root, "batch", "resume", *scope, *proof_options)
    assert settled["run_status"] == "completed"
    assert settled["data"]["create_proof_sha256"] == commitment
    assert read_create_proof(root, scope, seal, *proof_options) == proof
    (root / "create-proof.json").write_text(
        json.dumps(
            {"proof": proof, "partial": partial["data"], "settled": settled["data"]}
        ),
        encoding="utf-8",
    )
    report = audit(root, scope)
    crosswalk = verify_cut(root, scope, report, reader, seal)
    assert records(crosswalk) == links
    assert report["manifest"]["bundle_id"] != checkpoint["manifest"]["bundle_id"]
    assert verify_cut(root, scope, checkpoint, reader, seal) == crosswalk
    rows = records(companion(report, "results.jsonl"))
    members = records(companion(report, "members.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in rows}
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert by_key[repeat["custom_id"]] == partial_member["evidence"]
    if ahead_evidence is not None:
        assert by_key[reverse["custom_id"]] == ahead_evidence
    with companion(report, "results_r.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        csv_by_attempt = {row["attempt_id"]: row for row in csv.DictReader(source)}
    assert len(rows) == len(by_attempt) == len(members) == len(by_key) == 3
    assert csv_by_attempt.keys() == by_attempt.keys()
    for index, link in enumerate(links):
        row = by_attempt[link["attempt_id"]]
        for field in (
            "pair_uid",
            "pair_id",
            "trait_id",
            "task_id",
            "request_uid",
            "original_order",
            "presented_order",
        ):
            assert row[field] == link[field]
        assert row["manifest_sha256"] == seal
        assert (
            row["run_id"],
            row["provider"],
            row["endpoint"],
            row["model"],
            row["mode"],
        ) == (
            "001",
            "anthropic",
            "messages",
            model,
            "batch_native",
        )
        assert row["status"] == "complete" and row["tie"] is False
        assert row["winner_id"] == link["presented_order"][int(index == 1)]
        csv_row = csv_by_attempt[link["attempt_id"]]
        assert [csv_row["ID1"], csv_row["ID2"]] == link["presented_order"]
        assert csv_row["better_id"] == row["winner_id"]
        assert csv_row["result"] == ("0" if index == 1 else "1")
        assert all(
            row[field] is None
            for field in ("p_left", "p_right", "p_tie", "confidence", "explanation")
        )
        evidence = by_key[link["member_key"]]
        usage = evidence["usage"]
        identity = evidence["identity"]
        assert {field: usage[field] for field in identity} == identity
        assert (
            identity["run_id"],
            identity["request_uid"],
            identity["attempt_id"],
            identity["submission_id"],
        ) == ("001", link["request_uid"], link["attempt_id"], receipt["instance_id"])
        wire = wire_rows[-1 - index]
        assert usage["remote_response_id"] == wire["result"]["message"]["id"]
        assert usage["reported_model"] == model
        counters = (7 + index, 3 + 2 * index) if model == HAIKU else (7, 3)
        assert (usage["input_tokens"], usage["output_tokens"]) == counters
        assert all(
            usage[field] is None
            for field in ("total_tokens", "reasoning_tokens", "reported_cost")
        )
        if model == HAIKU:
            assert evidence["source_position"] == len(wire_rows) - index - 1
            assert_screened_haiku_row(manifest.parent, evidence, wire)
    assert len({row["identity"]["observation_id"] for row in by_key.values()}) == 3
    assert by_attempt[links[1]["attempt_id"]]["is_reversal"] is True
    assert by_attempt[links[2]["attempt_id"]]["repetition_index"] == 1
    (operation,) = records(companion(report, "operations.jsonl"))
    assert operation["receipt"] == receipt and operation["intent"]["sequence"] == 1
    traffic = service.events()
    job = BATCH + "/" + receipt["remote_id"]
    assert [path for method, path in traffic if method == "POST"] == [BATCH]
    assert {path for method, path in traffic if method == "GET"} == {
        job,
        job + "/results",
    }
    replay_status = ordinary(root, "batch", "resume", *scope)
    assert "create_proof_sha256" not in replay_status["data"]
    replay = audit(root, scope)
    assert records(companion(replay, "members.jsonl")) == members
    assert records(companion(replay, "results.jsonl")) == rows
    assert service.events() == traffic
    assert (
        manifest.read_bytes() == original_manifest
        and receipt_path.read_bytes() == receipt_bytes
    )
    assert partial_path.read_bytes() == partial_bytes
    for raw in store_bytes(root).values():
        assert b"synthetic-anthropic-carrier-alpha-key" not in raw
        assert b"synthetic-anthropic-replaced-key" not in raw
        assert (
            THINKING_MARKER.encode() not in raw and SIGNATURE_MARKER.encode() not in raw
        )
    return root, report, crosswalk


def test_ordinary_comparative_installed(
    comparative_lifecycle: tuple[Path, dict[str, Any], Path],
) -> None:
    assert comparative_lifecycle[2].is_file()


@pytest.mark.parametrize(
    ("model", "case"),
    [
        (HAIKU, "resume"),
        (SONNET, "complete"),
        (HAIKU, "declared"),
        (SONNET, "streamed"),
    ],
)
def test_ordinary_comparative_collection_envelope(
    tmp_path: Path, model: str, case: str
) -> None:
    service, scope, manifest, schedule = comparative_case(tmp_path, model, repeats=25)
    submission = ordinary(tmp_path, "batch", "submit", *scope)["data"]
    receipt = submission["create_receipt"]
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    proof = read_create_proof(tmp_path, scope, seal)
    assert proof["acceptance"]["create_receipt"] == receipt
    pin = ("--expected-create-proof-sha256", proof["create_proof_sha256"])
    job = BATCH + "/" + receipt["remote_id"]
    result_get = ("GET", job + "/results")
    requests = json.loads(service.body())["requests"]
    assert len(requests) == len(schedule) == 27
    assert len(service.body()) < 100_000

    # Valid JSONL records at the framed record ceiling, in reverse member order.
    frame_sizes = [65_536] * len(requests)
    assert sum(frame_sizes) == 1_769_472 > 1_048_576
    oversize = case in {"declared", "streamed"}
    if oversize:
        service.set("duplicate", True)
        frame_sizes.append(1024)
    service.set("frame_size", frame_sizes)
    if case != "streamed":
        service.set("declared_length", sum(frame_sizes))
    service.set("track_result_reads", True)

    partial_snapshot: tuple[Path, bytes, dict[str, Any]] | None = None
    if case == "resume":
        unfit = ordinary(
            tmp_path, "batch", "collect", *scope, *pin, "--max-io-steps", "128", code=3
        )["data"]
        assert unfit["collection"]["codes"] == ["collection_budget_unfit"]
        assert result_get not in service.events()
        partial = ordinary(
            tmp_path,
            "batch",
            "collect",
            *scope,
            *pin,
            "--max-io-steps",
            "192",
            "--max-result-rows",
            "13",
            code=3,
        )["data"]
        assert partial["batch"]["missing_members"] == 14
        assert partial["create_proof_sha256"] == proof["create_proof_sha256"]
        checkpoint = audit(tmp_path, scope)
        partial_path = companion(checkpoint, "members.jsonl")
        partial_bytes = partial_path.read_bytes()
        prefix = {
            row["preparation"]["member_key"]: row["evidence"]
            for row in records(partial_path)
            if row["evidence"] is not None
        }
        assert set(prefix) == {request["custom_id"] for request in requests[-13:]}
        partial_snapshot = (partial_path, partial_bytes, prefix)

    result = ordinary(
        tmp_path,
        "batch",
        "resume" if case == "resume" else "collect",
        *scope,
        *pin,
        "--max-io-steps",
        "192",
        code=1 if oversize else 0,
    )["data"]
    accepted = 0 if case == "declared" else len(requests)
    assert result["create_proof_sha256"] == proof["create_proof_sha256"]
    assert result["batch"]["missing_members"] == len(requests) - accepted
    assert result["batch"]["recovery_required"] is oversize
    assert result["collection"]["codes"] == (["source_limit"] if oversize else [])
    report = audit(tmp_path, scope)
    (operation,) = records(companion(report, "operations.jsonl"))
    assert operation["receipt"] == receipt and operation["intent"]["sequence"] == 1
    results = records(companion(report, "results.jsonl"))
    members = records(companion(report, "members.jsonl"))
    evidence = {
        row["preparation"]["member_key"]: row["evidence"]
        for row in members
        if row["evidence"] is not None
    }
    assert len(results) == len(evidence) == accepted
    assert len(members) == len(requests)
    observations: set[str] = set()
    for position, wire in enumerate(service.result_rows(1, requests, False)[:accepted]):
        key = wire["custom_id"]
        member = evidence[key]
        usage = member["usage"]
        assert member["source_position"] == position
        assert usage["submission_id"] == receipt["instance_id"]
        assert usage["remote_response_id"] == wire["result"]["message"]["id"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (7, 3)
        observations.add(usage["observation_id"])
        raw = json.dumps(wire, separators=(",", ":")).encode().ljust(65_535, b" ")
        original = member["original"]
        assert original["byte_length"] == len(raw)
        assert original["sha256"] == hashlib.sha256(raw).hexdigest()
        assert original["relative_path"] is None
        retained = member["retained"]
        safe = json.dumps(wire, sort_keys=True, separators=(",", ":")).encode()
        assert retained["sha256"] == hashlib.sha256(safe).hexdigest()
        if model == HAIKU:
            assert (
                artifact_bytes(manifest.parent / retained["relative_path"], retained)
                == safe
            )
        else:
            assert retained["relative_path"] is None
    assert len(observations) == accepted
    assert {row["attempt_id"] for row in results} == {
        member["usage"]["attempt_id"] for member in evidence.values()
    }
    with closing(sqlite3.connect(tmp_path / "store" / "registry.sqlite3")) as registry:
        assert registry.execute("SELECT count(*) FROM observations").fetchone() == (
            accepted,
        )
    if case == "resume":
        assert partial_snapshot is not None
        partial_path, partial_bytes, prefix = partial_snapshot
        assert {key: evidence[key] for key in prefix} == prefix
        assert partial_path.read_bytes() == partial_bytes

    traffic = service.events()
    assert traffic.count(("POST", BATCH)) == 1
    assert traffic.count(result_get) == (2 if case == "resume" else 1)
    assert traffic.count(("READ", "/results")) == (
        0 if case == "declared" else traffic.count(result_get)
    )
    assert read_create_proof(tmp_path, scope, seal, *pin) == proof
    ordinary(tmp_path, "batch", "resume", *scope, *pin, code=1 if oversize else 0)
    assert service.events() == traffic


@pytest.mark.parametrize(
    ("model", "fault"), [(HAIKU, "wrong_model"), (SONNET, "shared_response")]
)
def test_ordinary_comparative_withholds_bad_binding(
    tmp_path: Path, model: str, fault: str
) -> None:
    effort = "high" if model == SONNET else None
    service, scope, manifest, _ = comparative_case(tmp_path, model, effort)
    submission = ordinary(tmp_path, "batch", "submit", *scope)["data"]
    receipt = submission["create_receipt"]
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert submission["source_manifest_sha256"] == seal
    proof = read_create_proof(tmp_path, scope, seal)
    assert proof["state"] == "accepted" and proof["source_manifest_sha256"] == seal
    assert proof["acceptance"]["create_receipt"] == receipt
    assert service.events() == [("POST", BATCH)]
    requests = json.loads(service.body())["requests"]
    params = requests[0]["params"]
    if effort is None:
        assert "effort" not in params["output_config"] and "thinking" not in params
    else:
        assert params["output_config"]["effort"] == effort
        assert params["thinking"] == {"type": "adaptive"}
    first, bad, later = service.result_rows(1, requests, False)
    message = bad["result"]["message"]
    if fault == "wrong_model":
        message["model"] = SONNET
    else:
        message["id"] = first["result"]["message"]["id"]
    service.set("wire_overrides", {"1": json.dumps(bad)})
    ordinary(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3)
    ordinary(tmp_path, "batch", "resume", *scope, code=1)
    denied = cli(tmp_path, "batch", "status", *scope, mode="closed")["data"]
    assert denied["outcome"] == "error"
    assert denied["collection"]["codes"] == ["source_conflict"]
    assert denied["batch"]["missing_members"] == 2
    report = audit(tmp_path, scope)
    (accepted,) = records(companion(report, "results.jsonl"))
    assert accepted["pair_uid"] == "0001"
    by_key = {
        row["preparation"]["member_key"]: row["evidence"]
        for row in records(companion(report, "members.jsonl"))
    }
    assert by_key[first["custom_id"]]["usage"]["remote_response_id"] == "msg_2"
    assert by_key[bad["custom_id"]] is by_key[later["custom_id"]] is None
    traffic = service.events()
    assert [path for method, path in traffic if method == "POST"] == [BATCH]
    assert {path for method, path in traffic if method == "GET"} == {
        BATCH + "/" + receipt["remote_id"],
        BATCH + "/" + receipt["remote_id"] + "/results",
    }
    ordinary(tmp_path, "batch", "resume", *scope, code=1)
    assert service.events() == traffic


@pytest.mark.parametrize("model", [HAIKU, SONNET])
def test_ordinary_comparative_lost_ack_never_resends(
    tmp_path: Path, model: str
) -> None:
    service, scope, manifest, _ = comparative_case(tmp_path, model)
    ordinary(tmp_path, "batch", "submit", *scope, fault="lost_ack", code=3)
    proof = read_create_proof(
        tmp_path, scope, hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert proof["state"] == "unresolved"
    assert proof["acceptance"] is None and proof["create_proof_sha256"] is None
    cli(
        tmp_path,
        "batch",
        "resume",
        *scope,
        "--expected-create-proof-sha256",
        "0" * 64,
        mode="ordinary",
        fault="forbid_ordinary_auth",
        code=2,
    )
    for action, options in (("submit", ()), ("status", ("--refresh",)), ("resume", ())):
        unresolved = cli(
            tmp_path, "batch", action, *scope, *options, mode="closed", code=3
        )
        assert unresolved["data"]["batch"]["unresolved_operations"] == 1
        assert unresolved["data"]["batch"]["accepted_jobs"] == 0
    assert service.events() == [("POST", BATCH)]
    assert not list((manifest.parent / "batch/operations").glob("*.json"))


def test_ordinary_comparative_requires_committed_create_binding(tmp_path: Path) -> None:
    service, scope, manifest, _ = comparative_case(tmp_path, HAIKU)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    fresh = read_create_proof(tmp_path, scope, seal)
    assert fresh["state"] == "unresolved"
    assert fresh["acceptance"] is fresh["create_proof_sha256"] is None
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="before_ordinary_create_binding_commit",
        code=77,
    )
    assert (manifest.parent / "batch/anthropic-ordinary-haiku-create.json").is_file()
    assert read_create_proof(tmp_path, scope, seal) == fresh
    assert service.events() == [("POST", BATCH)]


def test_ordinary_comparative_reads_historical_named_receipt(tmp_path: Path) -> None:
    service, scope, manifest, _ = comparative_case(tmp_path, HAIKU)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="historical_named_receipt",
        code=77,
    )
    (named,) = (manifest.parent / "batch/operations").glob("*.json")
    raw = named.read_bytes()
    registry = tmp_path / "store/registry.sqlite3"
    with closing(
        sqlite3.connect(registry.as_uri() + "?mode=ro", uri=True)
    ) as connection:
        assert (
            connection.execute(
                "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=?",
                ("001", hashlib.sha256(raw).hexdigest()),
            ).fetchone()
            is None
        )
    proof = read_create_proof(tmp_path, scope, seal)
    assert proof["state"] == "accepted"
    assert proof["acceptance"]["create_receipt"] == json.loads(raw)
    assert service.events() == [("POST", BATCH)] and named.read_bytes() == raw


@pytest.mark.parametrize("contradiction", ["sender", "projected_job", "receipt_file"])
def test_ordinary_comparative_proof_withholds_inconsistent_acceptance(
    tmp_path: Path, contradiction: str
) -> None:
    service, scope, manifest, _ = comparative_case(tmp_path, HAIKU)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    submitted = ordinary(tmp_path, "batch", "submit", *scope)["data"]
    registry = tmp_path / "store/registry.sqlite3"
    if contradiction == "receipt_file":
        (named,) = (manifest.parent / "batch/operations").glob("*.json")
        named.unlink()
        named.mkdir()
    else:
        with closing(sqlite3.connect(registry)) as connection, connection:
            if contradiction == "sender":
                changed = connection.execute(
                    "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
                    "SELECT run_id,kind,?,receipt_sha256,record_json FROM batch_facts "
                    "WHERE run_id=? AND kind='cursor' AND entity_id=?",
                    (SONNET_SENDER, "001", HAIKU_SENDER),
                )
            else:
                changed = connection.execute(
                    "UPDATE batches SET remote_id=? WHERE run_id=? AND remote_id=?",
                    (
                        "msgbatch_inconsistent",
                        "001",
                        submitted["create_receipt"]["remote_id"],
                    ),
                )
            assert changed.rowcount == 1
    proof = read_create_proof(tmp_path, scope, seal)
    assert proof["state"] == "mismatch"
    assert proof["acceptance"] is proof["create_proof_sha256"] is None
    assert service.events() == [("POST", BATCH)]


def test_ordinary_comparative_requires_original_sources(tmp_path: Path) -> None:
    service, scope, _, _ = comparative_case(tmp_path, HAIKU)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_bytes(pairs.read_bytes() + b"\n")
    before = store_bytes(tmp_path)
    ordinary(tmp_path, "batch", "submit", *scope, code=1)
    assert service.events() == [] and store_bytes(tmp_path) == before


@pytest.mark.r_interop
def test_r_reads_verified_ordinary_comparative_cut(
    comparative_lifecycle: tuple[Path, dict[str, Any], Path],
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    root, report, crosswalk = comparative_lifecycle
    code = """
args <- commandArgs(TRUE)
links <- jsonlite::stream_in(file(args[1]), verbose = FALSE)
canonical <- jsonlite::stream_in(file(args[2]), verbose = FALSE)
csv <- read.csv(args[3], colClasses = "character", na.strings = "NA")
members <- jsonlite::stream_in(file(args[4]), verbose = FALSE)
idx <- match(links$attempt_id, canonical$attempt_id)
csv <- csv[match(links$attempt_id, csv$attempt_id), ]
member_idx <- match(links$member_key, members$preparation$member_key)
usage <- members$evidence$usage[member_idx, ]
haiku <- all(canonical$model == "claude-haiku-5-5")
saved <- jsonlite::fromJSON(args[5], simplifyVector = FALSE)
ops <- lapply(readLines(args[6], warn = FALSE), jsonlite::fromJSON, simplifyVector = FALSE)
proof <- saved$proof
identity <- proof$acceptance
receipt_fields <- function(receipt) receipt[sort(names(receipt))]
stopifnot(length(ops) == 1L, proof$proof_version == 1L, identical(proof$state, "accepted"),
          identical(identity$run_id, "001"),
          identical(unique(canonical$manifest_sha256), identity$source_manifest_sha256),
          identical(unique(links$shard_id), identity$shard_id),
          identical(ops[[1]]$intent$instance_id, identity$submission_id),
          identical(receipt_fields(ops[[1]]$receipt), receipt_fields(identity$create_receipt)),
          identical(saved$partial$create_proof_sha256, proof$create_proof_sha256),
          identical(saved$settled$create_proof_sha256, proof$create_proof_sha256))
stopifnot(nrow(links) == 3, nrow(canonical) == 3, nrow(csv) == 3, nrow(members) == 3,
          all(csv$run_id == "001"), links$pair_uid[3] == "0001",
          identical(links$pair_uid, csv$pair_uid),
          identical(links$task_id, canonical$task_id[idx]),
          identical(links$request_uid, canonical$request_uid[idx]),
          identical(links$attempt_id, members$evidence$identity$attempt_id[member_idx]),
          identical(links$original_order, canonical$original_order[idx]),
          identical(links$presented_order, canonical$presented_order[idx]),
          identical(csv$ID1, vapply(links$presented_order, `[[`, "", 1)),
          identical(csv$ID2, vapply(links$presented_order, `[[`, "", 2)),
          identical(csv$better_id, canonical$winner_id[idx]),
          identical(csv$result, c("1", "0", "1")),
          all(is.na(csv$p_left)), all(is.na(csv$p_right)), all(is.na(csv$p_tie)),
          all(is.na(csv$p_first)), all(is.na(csv$p_second)), all(is.na(csv$confidence)),
          identical(usage$reported_model, canonical$model[idx]),
          identical(usage$remote_response_id, paste0(if (haiku) "msg_synthetic_screened_" else "msg_", 0:2)),
          identical(usage$input_tokens, if (haiku) 7:9 else rep(7L, 3)),
          identical(usage$output_tokens, if (haiku) c(3L, 5L, 7L) else rep(3L, 3)),
          identical(usage$attempt_id, links$attempt_id),
          identical(usage$request_uid, links$request_uid),
          all(usage$submission_id == identity$submission_id),
          identical(usage$observation_id, members$evidence$identity$observation_id[member_idx]),
          length(unique(usage$observation_id)) == 3L,
          all(is.na(usage$total_tokens)), all(usage$invocation_kind == "native_batch"))
if (requireNamespace("pairwiseLLM", quietly = TRUE)) {
  bt <- pairwiseLLM::build_bt_data(csv)
  stopifnot(identical(as.character(bt$object1), csv$ID1),
            identical(as.character(bt$object2), csv$ID2),
            identical(as.numeric(bt$result), c(1, 0, 1)))
  cat("pairwiseLLM", as.character(packageVersion("pairwiseLLM")), "\n")
}
"""
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            code,
            str(crosswalk),
            str(companion(report, "results.jsonl")),
            str(companion(report, "results_r.csv")),
            str(companion(report, "members.jsonl")),
            str(root / "create-proof.json"),
            str(companion(report, "operations.jsonl")),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)
    (root / "r-consumer.txt").write_text(process.stdout, encoding="utf-8")
