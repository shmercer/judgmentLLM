"""Installed offline Messages Batch acceptance for the original #39 comparisons."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_study_batch_cli import BATCH, HAIKU, SONNET, cli, prepare_study
from test_openai_responses_batch_study import PACKAGE, companion, records
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm.config import load_run_spec
from judgmentllm.persistence.repository import ReadOnlyRepository

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study store"
)
CJ = PACKAGE / "sources/cj"
MECHANISM = "anthropic.messages.output_config.format"
CAP = 2048


def study_spec(model: str) -> dict[str, Any]:
    stem = model.replace("-", "_")
    source = CJ / "configs" / f"{stem}__cj_13_independent_score_only.yaml"
    data = load_run_spec(source).model_dump(mode="json")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"]["mode"] = "batch_native"
    return data | {"generation": {"max_output_tokens": CAP}}


def test_unsupported_native_comparative_preparation(tmp_path: Path) -> None:
    baseline = study_spec(HAIKU)
    run = ("--run", "001", "--store", str(tmp_path / "store"))
    config = tmp_path / "config.json"
    for override in (
        {"allow_ties": True},
        {"execution": baseline["execution"] | {"explanations": True}},
        {"execution": baseline["execution"] | {"grouping": "grouped"}},
        {"execution": baseline["execution"] | {"tier": "standard"}},
        {"execution": baseline["execution"] | {"cache_policy": "auto"}},
        {"generation": {"max_output_tokens": CAP, "temperature": 0}},
        {"generation": {"max_output_tokens": CAP, "top_p": 1}},
        {"generation": {"max_output_tokens": CAP, "reasoning": {"effort": "none"}}},
        {
            "generation": {
                "max_output_tokens": CAP,
                "reasoning": {"mode": "between_tools"},
            }
        },
        {"prompt": baseline["prompt"] | {"native_mechanism": None}},
    ):
        config.write_text(json.dumps(baseline | override), encoding="utf-8")
        result = cli(
            tmp_path,
            "batch",
            "prepare",
            *run,
            "--config",
            str(config),
            mode="closed",
            code=2,
        )
        assert result["status"] == "error", override
        assert not (tmp_path / "store" / "runs").exists(), override


def expected_wire(
    archives: list[dict[str, Any]],
    model: str,
    schedule: list[dict[str, Any]],
    links: list[dict[str, Any]],
) -> bytes:
    archived = {
        row["files"]["00.prompt.txt"]
        .split("Criterion ID: `", 1)[1]
        .split("`", 1)[0]: row["files"]
        for row in archives
        if (row["model"], row["scenario"], row["tier"])
        == (model, "cj", "standard_only")
    }
    assert len(archived) == 13
    encoded: list[str] = []
    for link, pair in zip(links, schedule, strict=True):
        assert link["pair_uid"] == pair["pair_uid"]
        assert link["pair_id"] == pair["pair_id"]
        assert link["trait_id"] == pair["trait_id"]
        original = [pair["left_item_id"], pair["right_item_id"]]
        assert link["original_order"] == original
        assert link["presented_order"] == pair.get("presented_order", original)
        assert link["attempt_number"] == 1

        fixture = archived[link["trait_id"]]
        prompt = fixture["00.prompt.txt"]
        payload = fixture["00.payload.json"]
        if pair.get("is_reversal"):
            stem = model.replace("-", "_")
            sample = (
                (
                    CJ
                    / "rendered_samples"
                    / (
                        f"{stem}__cj_13_independent_score_only__{link['trait_id']}__reversed.txt"
                    )
                )
                .read_bytes()
                .decode("utf-8")
            )
            section = "\n## Essays\n"
            prefix, _ = prompt.split(section, 1)
            _, reversed_essays = sample.split(section, 1)
            payload = payload.replace(
                json.dumps(prompt, ensure_ascii=False),
                json.dumps(prefix + section + reversed_essays, ensure_ascii=False),
                1,
            )
        params = json.loads(payload)
        assert all(item not in params["messages"][0]["content"] for item in original)
        assert params["max_tokens"] == CAP
        assert set(params) == {
            "model",
            "messages",
            "max_tokens",
            "output_config",
            "service_tier",
            "stream",
        }
        assert params["output_config"] == {
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "winner_id": {
                            "type": "string",
                            "enum": ["essay_01", "essay_02"],
                        }
                    },
                    "required": ["winner_id"],
                    "additionalProperties": False,
                },
            }
        }
        encoded.append(f'{{"custom_id":"{link["member_key"]}","params":{payload}}}')
    return ('{"requests":[' + ",".join(encoded) + "]}").encode("utf-8")


def exercise(
    root: Path, archives: list[dict[str, Any]], model: str, capture: str
) -> tuple[dict[str, Any], Path]:
    originals = records(CJ / "pairs_demo.jsonl")
    reversals = records(CJ / "pairs_reversal_demo.jsonl")
    repeat = originals[0] | {
        "pair_uid": "0001",
        "source_pair_uid": originals[0]["pair_uid"],
        "repetition_index": 1,
    }
    schedule = originals + reversals + [repeat]
    pairs = root / "pairs.jsonl"
    pairs.write_text(
        "".join(json.dumps(row) + "\n" for row in schedule), encoding="utf-8"
    )
    data = study_spec(model)
    data["capture"] = capture
    data["pairs"]["path"] = str(pairs)
    config = root / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    service, scope, approval, run = prepare_study(
        root, config, model, capture, max_members=len(schedule)
    )
    manifest = json.loads((Path(run) / "manifest.json").read_bytes())
    assert (
        manifest["native_comparative"] is True and manifest["batch_member_count"] == 27
    )
    selection = scope[:-2]
    crosswalk = cli(root, "batch", "crosswalk", *selection, mode="closed")["data"]
    links = crosswalk["rows"]
    assert crosswalk["presentation_version"] == 2
    assert crosswalk["source_manifest_sha256"] == scope[-1]
    assert len(links) == 27
    for field in ("pair_uid", "task_id", "request_uid", "member_key", "attempt_id"):
        assert len({row[field] for row in links}) == len(schedule)
    assert len({row["shard_id"] for row in links}) == 1

    for args in (
        approval,
        ("batch", "submit", *scope),
        ("batch", "collect", *scope, "--wait", "--wait-seconds", "2"),
        ("batch", "resume", *scope),
    ):
        denied = cli(root, *args, mode="closed", code=2)
        assert denied["error"]["category"] == "unsupported_capability"
    assert service.events() == []

    service.set("pairwise", True)
    assert cli(root, *approval)["data"]["approved"] is True
    approved_events = service.events()
    for action, flags in (
        ("submit", ()),
        ("status", ("--refresh",)),
        ("collect", ()),
        ("cancel", ()),
    ):
        denied = cli(root, "batch", action, *selection, *flags, mode="ordinary", code=2)
        assert denied["error"]["category"] == "unsupported_capability"
    assert service.events() == approved_events
    cli(root, "batch", "submit", *scope, fault="after_batch_operation_receipt", code=77)
    assert service.body() == expected_wire(archives, model, schedule, links)
    (receipt,) = (Path(run) / "batch/operations").glob("*.json")
    receipt_bytes = receipt.read_bytes()
    approval_path = Path(run) / "batch/anthropic-study-approval.json"
    approval_bytes = approval_path.read_bytes()
    job = BATCH + "/" + json.loads(receipt_bytes)["remote_id"]
    with ReadOnlyRepository(root / "store") as repository:
        operations = repository.connection.execute(
            "SELECT record_json FROM batch_operations"
        ).fetchall()
    assert len(operations) == 1
    assert (
        cli(root, "batch", "status", *selection, mode="closed")["data"]["batch"][
            "accepted_jobs"
        ]
        == 0
    )
    before = service.events()
    detached = receipt.with_suffix(".detached")
    receipt.rename(detached)
    try:
        cli(root, "batch", "resume", *scope, code=3)
    finally:
        detached.rename(receipt)
    cli(root, "batch", "submit", *scope, code=1)
    assert service.events() == before

    # The service streams the accepted members in reverse request order.
    requests = json.loads(service.body())["requests"]
    output = service.result_rows(1, requests, False)
    malformed = {
        1: '{"winner_id":"essay_01","winner_id":"essay_02"}',
        2: json.dumps({"winner_id": originals[2]["left_item_id"]}),
        3: '{"winner_id":null,"tie":true}',
        4: '{"winner_id":"essay_01","explanation":"extra"}',
        5: '{"winner_id":"essay_01","p_left":0.8,"confidence":0.6}',
    }
    overrides = {}
    for index, text in malformed.items():
        record = output[-1 - index]
        record["result"]["message"]["content"][0]["text"] = text
        overrides[str(len(output) - 1 - index)] = json.dumps(record)
    flipped = len(originals) + 1
    record = output[-1 - flipped]
    record["result"]["message"]["content"][0]["text"] = '{"winner_id":"essay_02"}'
    overrides[str(len(output) - 1 - flipped)] = json.dumps(record)
    truncated = 6
    record = output[-1 - truncated]
    record["result"]["message"]["stop_reason"] = "max_tokens"
    overrides[str(len(output) - 1 - truncated)] = json.dumps(record)
    unsupported = 7
    record = output[-1 - unsupported]
    record["result"]["message"]["stop_details"] = {"type": "unknown"}
    overrides[str(len(output) - 1 - unsupported)] = json.dumps(record)
    service.set("wire_overrides", overrides)

    checkpoint = cli(
        root,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--wait-seconds",
        "2",
        "--max-result-rows",
        "1",
        fault="advance_wait_clock",
        code=3,
    )["data"]
    assert checkpoint["source_manifest_sha256"] == scope[-1]
    assert checkpoint["batch"]["accepted_jobs"] == 1
    assert checkpoint["batch"]["missing_members"] == len(links) - 1
    assert checkpoint["batch"]["recovery_required"] is True
    waiting = service.events()[len(before) :]
    assert [event for event in waiting if event[0] == "GET"] == [
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
    ]
    assert [event for event in waiting if event[0] == "WAIT"] == [("WAIT", "2")]
    partial = cli(root, "results", "provenance", *selection)["data"]
    partial_path = companion(partial, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    assert [row["pair_uid"] for row in records(partial_path)] == ["0001"]
    before = service.events()
    receipt.rename(detached)
    try:
        cli(root, "batch", "resume", *scope, code=1)
    finally:
        detached.rename(receipt)
    assert service.events() == before

    cli(root, "batch", "resume", *scope, fault="after_batch_member_receipt", code=77)
    member_receipt = Path(run) / "batch/members" / f"{links[-2]['member_key']}.json"
    member_receipt_bytes = member_receipt.read_bytes()
    cli(root, "batch", "resume", *scope)
    report = cli(root, "results", "provenance", *selection)["data"]
    results = records(companion(report, "results.jsonl"))
    members = records(companion(report, "members.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in results}
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert (
        len(by_attempt) == len(by_key) == len(results) == len(members) == len(schedule)
    )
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
        assert (
            row["run_id"],
            row["provider"],
            row["endpoint"],
            row["model"],
            row["mode"],
        ) == ("001", "anthropic", "messages", model, "batch_native")
        assert row["manifest_sha256"] == scope[-1]
        assert row["tie"] is False
        assert all(
            row[field] is None
            for field in ("p_left", "p_right", "p_tie", "confidence", "explanation")
        )
        if index in malformed:
            assert (row["status"], row["winner_id"]) == ("invalid", None)
        elif index in (truncated, unsupported):
            assert (row["status"], row["winner_id"]) == ("errored", None)
        else:
            assert (row["status"], row["winner_id"]) == (
                "complete",
                link["presented_order"][int(index == flipped)],
            )
        assert bool(row["raw_response_path"]) == (capture == "full")
        evidence = by_key[link["member_key"]]
        for field in ("attempt_id", "request_uid"):
            assert evidence["identity"][field] == link[field]
        usage = evidence["usage"]
        assert (
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        ) == (7, 3, None)
        assert usage["reported_cost"] is None
        assert (
            usage["sdk_version"],
            usage["invocation_kind"],
            usage["reported_model"],
            usage["remote_response_id"],
        ) == ("2.3.0", "native_batch", model, f"msg_{index}")
        assert usage["provider_outcome"] == {
            truncated: "output_limit",
            unsupported: "unsupported_output",
        }.get(index, "completed")
    assert len({row["identity"]["observation_id"] for row in by_key.values()}) == len(
        schedule
    )
    assert by_attempt[links[-1]["attempt_id"]]["repetition_index"] == 1
    assert by_attempt[links[len(originals)]["attempt_id"]]["is_reversal"] is True

    traffic = [event for event in service.events() if event[0] in {"GET", "POST"}]
    cli(root, "batch", "resume", *scope)
    replay = cli(root, "results", "provenance", *selection)["data"]
    assert records(companion(replay, "results.jsonl")) == results
    assert records(companion(replay, "members.jsonl")) == members
    assert (
        partial_path.read_bytes() == partial_bytes
        and receipt.read_bytes() == receipt_bytes
    )
    assert member_receipt.read_bytes() == member_receipt_bytes
    assert approval_path.read_bytes() == approval_bytes
    with ReadOnlyRepository(root / "store") as repository:
        assert (
            repository.connection.execute(
                "SELECT record_json FROM batch_operations"
            ).fetchall()
            == operations
        )
    assert [
        event for event in service.events() if event[0] in {"GET", "POST"}
    ] == traffic
    assert [event for event in traffic if event[0] == "POST"] == [("POST", BATCH)]
    assert {path for method, path in traffic if method == "GET"} == {
        job,
        job + "/results",
    }
    audit = report["manifest"]
    descriptor = cli(
        root,
        "batch",
        "crosswalk",
        *selection,
        "--file",
        "--bundle-id",
        audit["bundle_id"],
    )["data"]
    crosswalk_path = Path(run) / descriptor["file"]["relative_path"]
    assert descriptor["source_manifest_sha256"] == scope[-1]
    assert descriptor["audit"]["cut"] == audit["cut"]
    assert descriptor["row_count"] == len(links)
    assert (
        hashlib.sha256(crosswalk_path.read_bytes()).hexdigest()
        == descriptor["file"]["sha256"]
    )
    assert records(crosswalk_path) == links
    return report, crosswalk_path


@pytest.mark.parametrize(("model", "capture"), [(HAIKU, "full"), (SONNET, "minimal")])
def test_installed_native_comparative_batch(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
    capture: str,
) -> None:
    exercise(tmp_path, archived_previews[1], model, capture)


@pytest.mark.parametrize("fault", ["missing", "wrong_model", "shared_message"])
def test_installed_native_comparative_unattributable_result(
    tmp_path: Path, fault: str
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(study_spec(HAIKU)), encoding="utf-8")
    service, scope, approval, run = prepare_study(
        tmp_path, config, HAIKU, "minimal", max_members=13
    )
    cli(tmp_path, *approval)
    service.set("pairwise", True)
    cli(tmp_path, "batch", "submit", *scope)
    requests = json.loads(service.body())["requests"]
    rows = service.result_rows(1, requests, False)
    conflicting = rows[-1]
    message = conflicting["result"]["message"]
    if fault == "missing":
        service.set("missing", True)
    else:
        if fault == "wrong_model":
            message["model"] = SONNET
        else:
            message["id"] = rows[0]["result"]["message"]["id"]
        service.set("last_wire_row", json.dumps(conflicting))

    cli(
        tmp_path, "batch", "collect", *scope, "--wait", "--max-result-rows", "1", code=3
    )
    code = 3 if fault == "missing" else 1
    resumed = cli(tmp_path, "batch", "resume", *scope, code=code)["data"]
    assert resumed["batch"]["accepted_jobs"] == 1
    assert resumed["batch"]["missing_members"] == 1
    assert resumed["batch"]["recovery_required"] is True
    if code == 1:
        before = service.events()
        status = cli(tmp_path, "batch", "status", *scope[:-2], mode="closed")["data"]
        assert status["outcome"] == "error"
        assert status["collection"]["codes"] == ["source_conflict"]
        assert service.events() == before

    key = conflicting["custom_id"]
    assert not (Path(run) / "batch/members" / f"{key}.json").exists()
    report = cli(tmp_path, "results", "provenance", *scope[:-2])["data"]
    results = records(companion(report, "results.jsonl"))
    members = records(companion(report, "members.jsonl"))
    assert len(results) == 12
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert by_key.pop(key) is None
    assert {row["attempt_id"] for row in results} == {
        evidence["identity"]["attempt_id"] for evidence in by_key.values()
    }
    assert (
        len({evidence["usage"]["remote_response_id"] for evidence in by_key.values()})
        == 12
    )
    assert all(
        evidence["usage"]["reported_model"] == HAIKU for evidence in by_key.values()
    )
    assert (
        sum(evidence["usage"]["input_tokens"] for evidence in by_key.values()) == 12 * 7
    )
    before = service.events()
    cli(tmp_path, "batch", "resume", *scope, code=code)
    assert [
        event
        for event in service.events()[len(before) :]
        if event[0] in {"GET", "POST"}
    ] == []
    assert [event for event in before if event[0] == "POST"] == [("POST", BATCH)]


@pytest.mark.parametrize("fault", ["shared_message", "changed_dispute", "wrong_model"])
def test_installed_native_comparative_disputed_message(
    tmp_path: Path, fault: str
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(study_spec(HAIKU)), encoding="utf-8")
    service, scope, approval, run = prepare_study(
        tmp_path, config, HAIKU, "minimal", max_members=13
    )
    cli(tmp_path, *approval)
    service.set("pairwise", True)
    cli(tmp_path, "batch", "submit", *scope)
    run_dir = Path(run)
    (receipt,) = (run_dir / "batch/operations").glob("*.json")
    original_receipt = receipt.read_bytes()
    job = BATCH + "/" + json.loads(original_receipt)["remote_id"]
    requests = json.loads(service.body())["requests"]
    first, _, later, *_ = service.result_rows(1, requests, False)
    first_key = first["custom_id"]
    later_key = later["custom_id"]
    source_row = first if fault == "wrong_model" else later
    message = source_row["result"]["message"].copy()
    repeated = {
        "custom_id": first_key,
        "result": {"type": "succeeded", "message": message},
    }
    if fault == "wrong_model":
        message["model"] = SONNET
    service.set("wire_overrides", {"1": json.dumps(repeated)})

    checkpoint_rows = 1 if fault == "wrong_model" else 2
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--max-result-rows",
        str(checkpoint_rows),
        code=3 if fault == "wrong_model" else 1,
    )
    selection = scope[:-2]
    before = cli(tmp_path, "results", "provenance", *selection)["data"]
    partial_path = companion(before, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    (original,) = records(partial_path)
    (member_before,) = [
        row["evidence"]
        for row in records(companion(before, "members.jsonl"))
        if row["evidence"] is not None
    ]
    assert member_before["usage"]["remote_response_id"] == "msg_12"
    assert member_before["identity"]["attempt_id"] == original["attempt_id"]
    assert original["status"] == "complete"
    assert original["winner_id"] == original["presented_order"][0]
    first_path = run_dir / "batch/members" / f"{first_key}.json"
    first_bytes = first_path.read_bytes()

    if fault == "changed_dispute":
        message["id"] = "msg_changed_dispute"
        service.set("wire_overrides", {"1": json.dumps(repeated)})
    cli(tmp_path, "batch", "resume", *scope, code=1)
    status = cli(tmp_path, "batch", "status", *selection, mode="closed")["data"]
    assert status["batch"]["missing_members"] == len(requests) - 1
    assert status["batch"]["conflicts"] == checkpoint_rows - 1
    assert status["collection"]["codes"] == ["source_conflict"]
    report = cli(tmp_path, "results", "provenance", *selection)["data"]
    assert records(companion(report, "results.jsonl")) == [original]
    members = records(companion(report, "members.jsonl"))
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert by_key[first_key] == member_before
    assert by_key[later_key] is None
    assert not (run_dir / "batch/members" / f"{later_key}.json").exists()
    assert first_path.read_bytes() == first_bytes
    assert receipt.read_bytes() == original_receipt
    assert partial_path.read_bytes() == partial_bytes
    traffic = service.events()
    assert [event for event in traffic if event[0] == "POST"] == [("POST", BATCH)]
    assert [event for event in traffic if event[0] == "GET"].count(
        ("GET", job + "/results")
    ) == 2


@pytest.mark.parametrize("prefix_rows", [0, 1], ids=["empty", "nonempty"])
def test_installed_native_comparative_receipt_with_interrupted_stream(
    tmp_path: Path, prefix_rows: int
) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(study_spec(HAIKU) | {"capture": "full"}), encoding="utf-8"
    )
    service, scope, approval, run = prepare_study(
        tmp_path, config, HAIKU, "full", max_members=13
    )
    service.set("pairwise", True)
    cli(tmp_path, *approval)
    cli(tmp_path, "batch", "submit", *scope)
    run_dir = Path(run)
    (create_receipt,) = (run_dir / "batch/operations").glob("*.json")
    create_bytes = create_receipt.read_bytes()
    job = BATCH + "/" + json.loads(create_bytes)["remote_id"]
    requests = json.loads(service.body())["requests"]
    rows = service.result_rows(1, requests, False)
    if prefix_rows:
        cli(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3)
    cli(
        tmp_path, "batch", "resume", *scope, fault="after_batch_member_receipt", code=77
    )

    ahead_key = rows[prefix_rows]["custom_id"]
    member_receipt = run_dir / "batch/members" / f"{ahead_key}.json"
    member_bytes = member_receipt.read_bytes()
    saved = json.loads(member_bytes)
    assert saved["source_position"] == prefix_rows and saved["capture"] == "full"
    selection = scope[:-2]
    before = cli(tmp_path, "batch", "status", *selection, mode="closed")["data"]
    assert before["batch"]["missing_members"] == len(requests) - prefix_rows

    service.set("interrupt_result_job", 1)
    before_resume = len(service.events())
    resumed = cli(tmp_path, "batch", "resume", *scope, code=3)["data"]
    assert resumed["batch"]["missing_members"] == len(requests) - 1
    report = cli(tmp_path, "results", "provenance", *selection)["data"]
    (result,) = records(companion(report, "results.jsonl"))
    members = records(companion(report, "members.jsonl"))
    (accepted,) = [row for row in members if row["evidence"] is not None]
    assert accepted["preparation"]["member_key"] == rows[0]["custom_id"]
    evidence = accepted["evidence"]
    assert evidence["identity"]["attempt_id"] == result["attempt_id"]
    assert (result["status"], result["winner_id"]) == (
        "complete",
        result["presented_order"][0],
    )
    usage = evidence["usage"]
    assert (
        usage["remote_response_id"],
        usage["input_tokens"],
        usage["output_tokens"],
    ) == (
        "msg_12",
        7,
        3,
    )
    assert member_receipt.read_bytes() == member_bytes
    assert create_receipt.read_bytes() == create_bytes
    events = service.events()
    assert ("GET", job + "/results") in events[before_resume:]
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH)]


@pytest.mark.r_interop
def test_r_reads_native_comparative_batch(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    report, crosswalk = exercise(tmp_path, archived_previews[1], SONNET, "minimal")
    code = """
args <- commandArgs(TRUE)
links <- jsonlite::stream_in(file(args[1]), verbose = FALSE)
canonical <- jsonlite::stream_in(file(args[2]), verbose = FALSE)
csv <- read.csv(args[3], colClasses = "character", na.strings = "NA",
                check.names = FALSE)
members <- jsonlite::stream_in(file(args[4]), verbose = FALSE)
idx <- match(links$attempt_id, canonical$attempt_id)
csv_idx <- match(links$attempt_id, csv$attempt_id)
member_idx <- match(links$member_key, members$preparation$member_key)
usage <- members$evidence$usage
failed <- csv$status != "complete"
stopifnot(nrow(links) == 27, nrow(canonical) == 27, nrow(csv) == 27,
          nrow(members) == 27, !anyNA(idx), !anyNA(csv_idx), !anyNA(member_idx),
          all(csv$run_id == "001"), "0001" %in% csv$pair_uid,
          identical(links$pair_uid, canonical$pair_uid[idx]),
          identical(links$pair_uid, csv$pair_uid[csv_idx]),
          identical(links$task_id, canonical$task_id[idx]),
          identical(links$request_uid, canonical$request_uid[idx]),
          identical(links$attempt_id, members$evidence$identity$attempt_id[member_idx]),
          identical(links$original_order, canonical$original_order[idx]),
          identical(links$presented_order, canonical$presented_order[idx]),
          identical(csv$ID1[csv_idx], vapply(links$presented_order, `[[`, "", 1)),
          identical(csv$ID2[csv_idx], vapply(links$presented_order, `[[`, "", 2)),
          identical(csv$winner_id[csv_idx], canonical$winner_id[idx]),
          all(is.na(csv$p_left)), all(is.na(csv$p_right)),
          all(is.na(csv$p_first)), all(is.na(csv$p_second)), all(is.na(csv$confidence)),
          sum(csv$status == "invalid") == 5, sum(csv$status == "errored") == 2,
          all(is.na(csv$winner_pos[failed])), all(is.na(csv$result[failed])),
          all(canonical$model == "claude-sonnet-5-5"),
          sum(usage$input_tokens) == 27 * 7, sum(usage$output_tokens) == 27 * 3,
          all(is.na(usage$total_tokens)), all(usage$invocation_kind == "native_batch"))
"""
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            code,
            str(crosswalk),
            str(companion(report, "results.jsonl")),
            str(companion(report, "results_r.csv")),
            str(companion(report, "members.jsonl")),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
