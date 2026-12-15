"""Installed configured Gemini Developer File collection at the sealed bound."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_gemini_batch import facts
from test_gemini_batch_study import MODELS, audit_file, installed_cli, jsonl
from test_gemini_ordinary_batch_cli import CHANGED_KEY

from judgmentllm import plan_batch_jobs
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository
from scripts.gemini_batch_fixture import (
    CONFIGURED_KEY,
    INPUT,
    JOB,
    OUTPUT,
    Service,
    write_case,
)

PILOT_BYTES = 65_536
EXPANDED_BYTES = 131_072
STREAMED_BYTES = 8 * 1024**2
STREAMED_FRAME_BYTES = 512 * 1024
MEMBERS = 16
THOUGHT = "Synthetic private comparative analysis. "


def _configured_case(
    directory: Path, *, comparative: bool = False, count: int = MEMBERS
) -> tuple[Service, Path, Callable[..., dict[str, Any]]]:
    config = write_case(
        directory,
        count=count,
        pairwise=comparative,
        capture="minimal" if comparative else "full",
    )
    values = json.loads(config.read_bytes())
    model = MODELS[0] if comparative else MODELS[1]
    if comparative:
        pairs = Path(values["pairs"])
        originals = jsonl(pairs)
        with pairs.open("wb") as file:
            for index in range(count):
                row = originals[index % 2] | {"pair_uid": f"{index:03}"}
                file.write(canonical_bytes(row) + b"\n")
    template = directory / "capacity-prompt.txt"
    template.write_text(
        "Compare these synthetic passages independently.\n"
        "{{ criterion }}\n{{ first_response }}\n{{ second_response }}\n"
        "{{ output_instructions }}"
        if comparative
        else "Assign ordered labels and explain each label from the passage.\n"
        "{{ rubric }}\n{{ response }}\n{{ output_instructions }}",
        encoding="utf-8",
    )
    values["model"] = model
    values["prompt"] = {
        "file": str(template),
        "structured_output": "native",
        "native_mechanism": "gemini.generate_content.response_json_schema",
    }
    values["execution"]["explanations"] = not comparative
    values["generation"] = {"max_output_tokens": 2048}
    if comparative:
        values["generation"]["reasoning"] = {"effort": "minimal"}
    config.write_bytes(canonical_bytes(values))

    service = Service(directory)
    service.set("model", f"models/{model}")
    service.set("configured_media_chunks", True)
    service.set("native_prompt_prefix", template.read_text().splitlines()[0])
    store = directory / "store"

    def cli(
        *args: str, expected: int = 0, key: str | None = CONFIGURED_KEY
    ) -> dict[str, Any]:
        return installed_cli(
            directory,
            *args,
            "--run",
            "001",
            "--store",
            str(store),
            expected=expected,
            configured=True,
            credential=("GEMINI_API_KEY", key) if key is not None else None,
        )

    return service, config, cli


def _prepare(
    prepare: Callable[..., dict[str, Any]], config: Path, *, streamed: bool = False
) -> dict[str, Any]:
    return prepare(
        "batch",
        "prepare",
        "--enable-remote",
        "--gemini-stream-result-file" if streamed else "--gemini-expanded-result-file",
        "--config",
        str(config),
        key=None,
    )


def _row(key: str, index: int, *, comparative: bool, streamed: bool = False) -> bytes:
    passage = (
        f"Passage {index:03} makes a specific claim, explains an example, "
        "and relates the evidence back to the stated criterion. "
    )
    parts = (
        [{"thought": True, "text": THOUGHT * (7013 if streamed else 113)}]
        if comparative
        else []
    )
    scores = [
        {
            "trait_id": trait,
            "category_label": label,
            "explanation": passage * (1200 if streamed else 19),
        }
        for trait, label in (("01", "top"), ("02", "001"))
    ]
    assessment = {"winner_id": "essay_01"} if comparative else {"scores": scores}
    parts.append({"text": canonical_bytes(assessment).decode()})
    return canonical_bytes(
        {
            "key": key,
            "response": {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 160,
                    "candidatesTokenCount": 4 if comparative else 1100,
                    "totalTokenCount": 1260,
                    **({"thoughtsTokenCount": 1096} if comparative else {}),
                },
            },
        }
    )


@pytest.mark.serial
@pytest.mark.parametrize("streamed", [False, True], ids=["v18", "v19"])
@pytest.mark.parametrize(
    "comparative", [False, True], ids=["rubric-full", "comparative-minimal"]
)
def test_configured_gemini_expanded_file_resumes_from_original_job(
    tmp_path: Path, comparative: bool, streamed: bool
) -> None:
    service, config, cli = _configured_case(tmp_path, comparative=comparative)
    prepared = _prepare(cli, config, streamed=streamed)
    frame_bytes = STREAMED_FRAME_BYTES if streamed else PILOT_BYTES
    source_bytes = STREAMED_BYTES if streamed else EXPANDED_BYTES
    manifest_path = Path(prepared["artifacts"]["manifest"])
    manifest_raw = manifest_path.read_bytes()
    seal = bytes_digest(manifest_raw)
    manifest = json.loads(manifest_raw)
    assert (manifest["schema_version"], manifest["max_result_file_bytes"]) == (
        19 if streamed else 18,
        source_bytes,
    )
    assert prepared["data"]["source_manifest_sha256"] == seal
    store = tmp_path / "store"
    if not comparative:
        limits = plan_batch_jobs("001", store=store).route_limits
        assert limits is not None
        assert (limits.input.max_requests, limits.input.max_input_bytes) == (
            16,
            16 * 1024**2,
        )
        assert (limits.max_result_record_bytes, limits.max_result_source_bytes) == (
            frame_bytes,
            source_bytes,
        )
    remote = ("--gemini-developer-seal", seal)
    verified = cli(
        "batch",
        "verify-gemini-preparation",
        "--manifest-sha256",
        seal,
        "--config",
        str(config),
        key=None,
    )
    assert verified["data"]["source_manifest_sha256"] == seal
    cli("batch", "submit", "--gemini-developer-seal", "0" * 64, expected=2)
    cli("batch", "submit", "--gemini-keyring-seal", seal, expected=2, key=None)
    assert service.calls() == []
    cli("batch", "submit", *remote)
    assert service.calls() == ["start", "finalize", "input", "create"]
    (receipt_path,) = (
        p
        for p in (manifest_path.parent / "batch/operations").glob("*.json")
        if json.loads(p.read_bytes())["remote_id"] == JOB
    )
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    assert receipt["input"]["file"] == INPUT and receipt["member_count"] == MEMBERS
    keys: list[str] = service.get("keys")
    assert len(keys) == MEMBERS
    rows = {
        key: _row(key, index, comparative=comparative, streamed=streamed)
        for index, key in enumerate(keys)
    }
    ordered = list(reversed(rows.values()))
    assert max(map(len, ordered)) <= frame_bytes
    raw = b"\n".join(ordered) + (b"" if streamed and not comparative else b"\n")
    assert (4 * 1024**2 if streamed else PILOT_BYTES) < len(raw) <= source_bytes
    service.set("result", raw.decode())
    service.set("omit_result_size", comparative)
    if streamed:
        service.set("result_checksum", "body")
        service.set("configured_media_cut_bytes", 786_432)

    unfit = cli("batch", "resume", *remote, "--max-io-steps", "420", expected=3)
    assert unfit["data"]["collection"]["codes"] == ["collection_budget_unfit"]
    assert "media" not in service.calls() and not facts(store, "gemini-admission:")
    service.set("configured_cut", "media")
    cli("batch", "resume", *remote, expected=73)
    service.set("configured_cut", None)
    assert service.calls().count("media") == 1
    assert not facts(store, "gemini-eof:") and not facts(store, "gemini-source:")
    status = cli("batch", "status", key=None)["data"]["batch"]
    assert status["accepted_jobs"] == 1 and status["missing_members"] == MEMBERS

    before = service.calls()
    cli("batch", "resume", *remote, expected=2, key=CHANGED_KEY)
    receipt_path.unlink()
    try:
        cli("batch", "resume", *remote, expected=1)
        assert service.calls() == before
    finally:
        receipt_path.write_bytes(receipt_raw)
    partial = cli("batch", "resume", *remote, "--max-result-rows", "1", expected=3)
    assert partial["data"]["batch"]["missing_members"] == MEMBERS - 1
    earlier = cli("results", "provenance", key=None)["data"]
    earlier_results = audit_file(earlier, "results.jsonl").read_bytes()

    if streamed:
        frontier = facts(store, "gemini-source:")
        service.set("configured_cut", "member_receipt")
        cli("batch", "resume", *remote, expected=73)
        service.set("configured_cut", None)
        assert facts(store, "gemini-source:") == frontier
        assert len(list((manifest_path.parent / "batch/members").glob("*.json"))) == 2

    resumed = cli("batch", "resume", *remote)
    assert resumed["data"]["batch"]["missing_members"] == 0
    assert not resumed["data"]["batch"]["recovery_required"]
    assert service.calls().count("media") == (4 if streamed else 3)
    (proof,) = facts(store, "gemini-eof:")
    binding = proof["binding"]
    assert (proof["record_type"], binding["record_type"], binding["name"]) == (
        "gemini_batch_eof_v3" if streamed else "gemini_batch_eof_v2",
        "gemini_batch_file_v3" if streamed else "gemini_batch_file_v2",
        OUTPUT,
    )
    assert binding["submission_id"] == receipt["instance_id"]
    assert binding["create_sha256"] == bytes_digest(receipt_raw)
    assert binding["size"] == (None if comparative else len(raw))
    assert proof["scan"].get("local_sha256") == (
        None if comparative else bytes_digest(raw)
    )
    assert proof["scan"].get("byte_length") == (None if comparative else len(raw))
    assert proof["scan"].get("provider_checksum_verified") is (
        True if streamed else None
    )

    report = cli("results", "provenance", key=None)["data"]
    results = jsonl(audit_file(report, "results.jsonl"))
    members = jsonl(audit_file(report, "members.jsonl"))
    assert len(results) == (MEMBERS if comparative else 2 * MEMBERS)
    evidence = {row["evidence"]["member_key"]: row["evidence"] for row in members}
    assert evidence.keys() == rows.keys()
    assert (
        len({row["identity"]["observation_id"] for row in evidence.values()}) == MEMBERS
    )
    assert (
        sum(row["usage"]["total_tokens"] for row in evidence.values()) == MEMBERS * 1260
    )
    assert all(
        row["status"] == "complete" and row["manifest_sha256"] == seal
        for row in results
    )
    if comparative:
        schedule = cli("batch", "crosswalk", key=None)["data"]["rows"]
        by_attempt = {row["attempt_id"]: row for row in results}
        for link in schedule:
            row = by_attempt[link["attempt_id"]]
            assert (row["original_order"], row["presented_order"]) == (
                link["original_order"],
                link["presented_order"],
            )
            assert row["winner_id"] == link["presented_order"][0]
            assert row["p_left"] is None and row["confidence"] is None
        assert all(row["original"] is None for row in evidence.values())
    else:
        assert {row["item_id"] for row in results} == {f"{i:03}" for i in range(1, 17)}
        assert {(row["trait_id"], row["category_label"]) for row in results} == {
            ("01", "top"),
            ("02", "001"),
        }
        for key, row in evidence.items():
            assert (
                manifest_path.parent / row["retained"]["relative_path"]
            ).read_bytes() == rows[key]

    before = service.calls()
    cli("batch", "submit", *remote)
    cli("batch", "resume", *remote)
    assert service.calls() == before and before.count("create") == 1
    for cut, wanted in (
        (earlier, earlier_results),
        (report, audit_file(report, "results.jsonl").read_bytes()),
    ):
        named = cli(
            "results",
            "provenance",
            "--bundle-id",
            cut["manifest"]["bundle_id"],
            key=None,
        )
        assert audit_file(named["data"], "results.jsonl").read_bytes() == wanted
    assert (
        receipt_path.read_bytes() == receipt_raw
        and manifest_path.read_bytes() == manifest_raw
    )
    if comparative:
        prohibited = (
            THOUGHT.encode(),
            CONFIGURED_KEY.encode(),
            bytes_digest(raw).encode(),
        )
        for path in store.rglob("*"):
            if path.is_file():
                contents = path.read_bytes()
                assert all(value not in contents for value in prohibited)


@pytest.mark.serial
@pytest.mark.parametrize(
    "scenario", ["declared-over", "unknown-over", "declared-short", "bad-rows"]
)
def test_configured_gemini_expanded_file_clips_source_and_frames(
    tmp_path: Path, scenario: str
) -> None:
    service, config, cli = _configured_case(tmp_path, count=3)
    seal = _prepare(cli, config)["data"]["source_manifest_sha256"]
    remote = ("--gemini-developer-seal", seal)
    cli("batch", "submit", *remote)
    keys: list[str] = service.get("keys")
    prior = _row(keys[0], 0, comparative=False)
    good = _row(keys[2], 2, comparative=False)
    oversized = prior + b" " * (PILOT_BYTES + 1 - len(prior))
    foreign = _row("f" * 64, 1, comparative=False)
    mixed = oversized + b"\n" + foreign + b"\n" + good + b"\n"
    if scenario == "bad-rows":
        raw = mixed
    elif scenario == "declared-short":
        raw = mixed
        service.set("declared_result_size", PILOT_BYTES + 1)
    else:
        raw = mixed + b" " * (EXPANDED_BYTES + 1 - len(mixed))
        service.set("omit_result_size", scenario == "unknown-over")
    service.set("result", raw.decode())
    status = cli(
        "batch", "resume", *remote, expected=3 if scenario == "bad-rows" else 1
    )["data"]
    store = tmp_path / "store"
    proof = facts(store, "gemini-eof:")
    report = cli("results", "provenance", key=None)["data"]
    results = jsonl(audit_file(report, "results.jsonl"))
    members = jsonl(audit_file(report, "members.jsonl"))
    if scenario == "bad-rows":
        assert (
            PILOT_BYTES < len(raw) <= EXPANDED_BYTES
            and len(oversized) == PILOT_BYTES + 1
        )
        assert len(proof) == 1
        scan = proof[0]["scan"]
        assert scan["malformed_rows"] == scan["unknown_key_rows"] == 1
        assert scan["missing_keys"] == sorted(keys[:2])
        assert "local_sha256" not in scan and "byte_length" not in scan
        assert len(results) == 2 and {r["item_id"] for r in results} == {"003"}
        evidence = [row["evidence"] for row in members if row["evidence"] is not None]
        assert len(evidence) == 1
        assert evidence[0]["member_key"] == keys[2]
        assert evidence[0]["usage"]["total_tokens"] == 1260
        forbidden = tuple(
            bytes_digest(data).encode() for data in (raw, oversized, foreign)
        )
        for path in store.rglob("*"):
            if path.is_file():
                persisted = path.read_bytes()
                assert all(value not in persisted for value in forbidden)
    else:
        assert not proof and not facts(store, "gemini-source:")
        assert not results and all(row["evidence"] is None for row in members)
        assert status["collection"]["codes"] == ["source_integrity"]
        assert service.calls().count("media") == int(scenario != "declared-over")
        before = service.calls()
        cli("batch", "resume", *remote, expected=1)
        assert service.calls() == before
    assert service.calls().count("create") == 1


@pytest.mark.parametrize(
    "option", ["--gemini-expanded-result-file", "--gemini-stream-result-file"]
)
def test_expanded_configured_gemini_preparation_rejects_second_shard(
    tmp_path: Path,
    option: str,
) -> None:
    service, config, cli = _configured_case(tmp_path, count=MEMBERS + 1)
    response = cli(
        "batch",
        "prepare",
        "--enable-remote",
        option,
        "--config",
        str(config),
        expected=2,
        key=None,
    )
    assert "exactly one native Batch job" in response["error"]["message"]
    assert not list((tmp_path / "store").rglob("manifest.json")) and not service.calls()


@pytest.mark.serial
@pytest.mark.parametrize(
    "damage",
    ["missing-declaration", "frame-overflow", "checksum", "deadline", "replay"],
)
def test_streamed_gemini_rejects_unverified_media(tmp_path: Path, damage: str) -> None:
    service, config, cli = _configured_case(tmp_path, comparative=True, count=3)
    seal = _prepare(cli, config, streamed=True)["data"]["source_manifest_sha256"]
    remote = ("--gemini-developer-seal", seal)
    cli("batch", "submit", *remote)
    keys: list[str] = service.get("keys")
    rows = [_row(key, i, comparative=True, streamed=True) for i, key in enumerate(keys)]
    store = tmp_path / "store"
    committed = int(damage == "replay")
    cut = None
    if committed:
        service.set("result", (b"\n".join(rows) + b"\n").decode())
        cli("batch", "resume", *remote, "--max-result-rows", "1", expected=3)
        proof = facts(store, "gemini-eof:")
        cursor = facts(store, "gemini-source:")
        assert len(proof) == len(cursor) == 1
        assert cursor[0]["position"] == 1
        cut = cli("results", "provenance", key=None)["data"]
        assert len(jsonl(audit_file(cut, "results.jsonl"))) == 1
        service.set("configured_cut", "media")
        for _ in range(3):
            cli("batch", "resume", *remote, expected=73)
        service.set("configured_cut", None)
        rows[-1] = rows[-1].replace(b"essay_01", b"essay_02")
    else:
        proof, cursor = [], []
    if damage == "missing-declaration":
        service.set("omit_result_size", True)
    elif damage == "frame-overflow":
        rows[1] = rows[1].ljust(STREAMED_FRAME_BYTES + 1)
    elif damage == "checksum":
        service.set("result_checksum", "wrong")
    service.set("result", (b"\n".join(rows) + b"\n").decode())
    if damage == "deadline":
        service.set("configured_media_delay", 5)
        response = cli(
            "batch", "resume", *remote, "--deadline-seconds", "2.5", expected=3
        )["data"]
        assert response["collection"]["codes"] == ["collection_budget_unfit"]
    else:
        command = (
            ("collect", *remote, "--gemini-retry-download")
            if committed
            else ("resume", *remote)
        )
        response = cli("batch", *command, expected=1)["data"]
        assert "source_integrity" in response["collection"]["codes"]
    assert response["batch"]["missing_members"] == 3 - committed
    assert facts(store, "gemini-eof:") == proof
    assert facts(store, "gemini-source:") == cursor
    assert service.calls().count("media") == 1 + 4 * committed
    assert service.calls().count("create") == 1
    if cut is not None:
        before = service.calls()
        cli("batch", "collect", *remote, "--gemini-retry-download", expected=1)
        assert service.calls() == before
        named = cli(
            "results",
            "provenance",
            "--bundle-id",
            cut["manifest"]["bundle_id"],
            key=None,
        )["data"]
        assert named["manifest"] == cut["manifest"]
    if damage == "deadline":
        service.set("configured_media_delay", None)
        assert cli("batch", "resume", *remote)["data"]["batch"]["missing_members"] == 0
        assert service.calls().count("media") == 2
        assert service.calls().count("create") == 1


@pytest.mark.serial
def test_streamed_gemini_explicit_download_recovers_original_job(
    tmp_path: Path,
) -> None:
    service, config, cli = _configured_case(tmp_path)
    prepared = _prepare(cli, config, streamed=True)
    seal = prepared["data"]["source_manifest_sha256"]
    remote = ("--gemini-developer-seal", seal)
    retry = (*remote, "--gemini-retry-download")
    store = tmp_path / "store"
    run = Path(prepared["artifacts"]["manifest"]).parent
    cli("batch", "submit", *remote)
    (receipt,) = (
        p
        for p in (run / "batch/operations").glob("*.json")
        if json.loads(p.read_bytes())["remote_id"] == JOB
    )
    original = receipt.read_bytes()
    keys = service.get("keys")
    raw = (
        b"\n".join(
            _row(key, i, comparative=False, streamed=True)
            for i, key in enumerate(reversed(keys))
        )
        + b"\n"
    )
    assert len(raw) > 4 * 1024**2
    service.set("result", raw.decode())
    service.set("configured_cut", "media")
    service.set("configured_media_cut_bytes", 786_432)
    for _ in range(3):
        cli("batch", "resume", *remote, expected=73)
    service.set("configured_cut", None)
    prior = facts(store, "gemini-admission:")
    assert [row["stalls"] for row in prior] == [1, 2, 3]
    paused = cli("batch", "status", key=None)["data"]["collection"]
    assert paused["codes"] == ["collection_retry_download_required"]
    assert paused["failed_sources"] == 0 and paused["pending_sources"] == 1
    assert not facts(store, "gemini-failure:")
    assert not facts(store, "gemini-eof:") and not facts(store, "gemini-source:")
    assert not list((run / "batch/members").glob("*.json"))
    earlier = cli("results", "provenance", key=None)["data"]
    assert earlier["manifest"]["cut"]["member_receipt_count"] == 0

    blocked = service.calls()
    for args in (("resume",), ("collect", "--wait", "--wait-seconds", "2")):
        result = cli("batch", *args, *remote, expected=3)["data"]
        assert result["collection"] == paused
    cli("batch", "collect", *retry, "--wait", expected=2)
    cli("batch", "submit", *retry, expected=2)
    cli("batch", "collect", *retry, expected=2, key=CHANGED_KEY)
    with Repository(store) as repository, ExecutorOwnership(repository, "001"):
        denied = cli("batch", "collect", *retry, expected=1)
        assert "ownership" in denied["error"]["message"]
    receipt.unlink()
    try:
        cli("batch", "collect", *retry, expected=1)
    finally:
        receipt.write_bytes(original)
    assert service.calls() == blocked

    limited = cli("batch", "collect", *retry, "--max-io-steps", "420", expected=3)
    assert limited["data"]["collection"]["codes"] == [
        "collection_budget_unfit",
        "collection_retry_download_required",
    ]
    assert facts(store, "gemini-admission:") == prior
    assert service.calls().count("media") == 3

    service.set("configured_cut", "media")
    cli("batch", "collect", *retry, expected=73)
    service.set("configured_cut", None)
    attempts = facts(store, "gemini-admission:")
    assert attempts[:3] == prior and attempts[3]["stalls"] == 3
    assert attempts[3]["retry_of"] == bytes_digest(canonical_bytes(attempts[2]))
    assert not facts(store, "gemini-eof:") and not facts(store, "gemini-source:")
    calls = service.calls()
    cli("batch", "resume", *remote, expected=3)
    assert service.calls() == calls

    settled = cli("batch", "collect", *retry)["data"]
    assert settled["batch"]["missing_members"] == 0
    assert settled["collection"]["failed_sources"] == 0
    assert settled["collection"]["pending_sources"] == 0
    assert "collection_retry_download_required" not in settled["collection"]["codes"]
    attempts = facts(store, "gemini-admission:")
    assert attempts[4]["retry_of"] == bytes_digest(canonical_bytes(attempts[3]))
    assert [row["sequence"] for row in attempts] == list(range(1, 6))
    assert service.calls().count("media") == 5
    assert service.calls().count("create") == service.calls().count("finalize") == 1
    assert receipt.read_bytes() == original
    report = cli("results", "provenance", key=None)["data"]
    members = jsonl(audit_file(report, "members.jsonl"))
    evidence = [member["evidence"] for member in members]
    assert len({row["identity"]["observation_id"] for row in evidence}) == MEMBERS
    assert sum(row["usage"]["total_tokens"] for row in evidence) == 1260 * MEMBERS
    assert len(jsonl(audit_file(report, "results.jsonl"))) == 2 * MEMBERS
    for saved in (earlier, report):
        result = cli(
            "results",
            "provenance",
            "--bundle-id",
            saved["manifest"]["bundle_id"],
            key=None,
        )["data"]
        assert result["manifest"] == saved["manifest"]


@pytest.mark.serial
@pytest.mark.parametrize("guard", ["local-stop", "changed-file"])
def test_streamed_gemini_download_retry_keeps_collection_guards(
    tmp_path: Path, guard: str
) -> None:
    service, config, cli = _configured_case(tmp_path, count=3)
    seal = _prepare(cli, config, streamed=True)["data"]["source_manifest_sha256"]
    remote = ("--gemini-developer-seal", seal)
    retry = (*remote, "--gemini-retry-download")
    cli("batch", "submit", *remote)
    raw = (
        b"\n".join(
            _row(key, i, comparative=False, streamed=True)
            for i, key in enumerate(service.get("keys"))
        )
        + b"\n"
    )
    service.set("result", raw.decode())
    service.set("configured_cut", "media")
    for _ in range(3):
        cli("batch", "resume", *remote, expected=73)
    service.set("configured_cut", None)
    if guard == "local-stop":
        cli("runs", "cancel", key=None)
        before = service.calls()
        failure = cli("batch", "collect", *retry, expected=2)
        assert "local stop" in failure["error"]["message"]
        assert service.calls() == before
    else:
        service.set("declared_result_size", len(raw) + 1)
        failure = cli("batch", "collect", *retry, expected=1)
        assert failure["data"]["collection"]["codes"] == ["source_integrity"]
    assert service.calls().count("media") == 3
    assert service.calls().count("create") == service.calls().count("finalize") == 1
    store = tmp_path / "store"
    assert len(facts(store, "gemini-admission:")) == 3
    assert not facts(store, "gemini-eof:") and not facts(store, "gemini-source:")
