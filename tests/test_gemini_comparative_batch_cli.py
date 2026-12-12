"""Installed offline Gemini Batch acceptance for the original #39 comparisons."""

import json
import shutil
import subprocess
from base64 import b64encode
from pathlib import Path
from typing import Any

import pytest
from test_gemini_batch_processes import cut
from test_gemini_batch_study import MODELS, PACKAGE, audit_file, installed_cli, jsonl

from judgmentllm.config import load_run_spec
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.providers.gemini_batch_response import screen_row
from judgmentllm.study.sources import archive
from scripts.gemini_batch_fixture import JOB, Service, shard_resource

CJ = PACKAGE / "sources/cj"
MECHANISM = "gemini.generate_content.response_json_schema"
MODEL_STATUS_ROWS = frozenset({1, 7, 10, 11, 14, 16, 19, 26})
MODEL_STATUS_MESSAGE = "Synthetic model lifecycle notice for comparative Batch"


def study_spec(model: str) -> dict[str, Any]:
    stem = model.replace("-", "_").replace(".", "_")
    source = CJ / "configs" / f"{stem}__cj_13_independent_score_only.yaml"
    data = load_run_spec(source).model_dump(mode="json", exclude_none=True)
    data.pop("output_path")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"]["mode"] = "batch_native"
    return data | {"generation": {"max_output_tokens": 2048}}


def test_preparation_is_offline_and_checks_scope(tmp_path: Path) -> None:
    data = study_spec(MODELS[0])
    store = tmp_path / "store"
    config = tmp_path / "config.json"
    selection = ("--run", "001", "--store", str(store))
    prepare = ("batch", "prepare", "--config", str(config), *selection)
    for override in (
        {"model": MODELS[0] + "-other"},
        {"allow_ties": True},
        {"strict_capabilities": True},
        {"account_scope": "other"},
        {"execution": data["execution"] | {"explanations": True}},
        {"execution": data["execution"] | {"grouping": "grouped"}},
        {"execution": data["execution"] | {"tier": "standard"}},
        {"generation": data["generation"] | {"temperature": 0}},
        {"generation": data["generation"] | {"top_p": 1}},
        {"generation": data["generation"] | {"reasoning": {"effort": "none"}}},
        {"prompt": data["prompt"] | {"native_mechanism": None}},
    ):
        config.write_text(json.dumps(data | override), encoding="utf-8")
        denied = installed_cli(tmp_path, *prepare, expected=2)
        assert denied["error"]["category"] == "validation"
        assert not store.exists()

    config.write_text(json.dumps(data), encoding="utf-8")
    prepared = installed_cli(tmp_path, *prepare)
    manifest = json.loads(Path(prepared["artifacts"]["manifest"]).read_bytes())
    assert manifest["schema_version"] == 15 and manifest["native_comparative"] is True
    assert prepared["data"]["batch"]["accepted_jobs"] == 0
    crosswalk = installed_cli(tmp_path, "batch", "crosswalk", *selection)["data"]
    assert len(crosswalk["rows"]) == 13
    assert Service(tmp_path).calls() == []


def test_model_status_preserves_only_a_matching_historical_classification() -> None:
    key = "1" * 64
    body = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"text": '{"winner_id":"essay_01"}'}],
                },
            }
        ],
        "modelVersion": MODELS[0],
        "responseId": "synthetic",
        "usageMetadata": {"totalTokenCount": 10},
        "modelStatus": {"message": MODEL_STATUS_MESSAGE},
    }
    raw = canonical_bytes({"key": key, "response": body})
    # An unknown output field gives the same screened record as the old
    # comparative allowlist gave for modelStatus.
    old = screen_row(
        canonical_bytes({"key": key, "response": body | {"unknownOutput": True}}),
        {key},
        credential=None,
        native_comparative=True,
    )
    assert old[1].kind == "provider_error"
    current = screen_row(raw, {key}, credential=None, native_comparative=True)
    assert current[1].kind == "response"
    assert old[2] == current[2]
    assert not old[4] and not current[4]
    for committed, expected in (
        ({key: bytes_digest(old[3])}, old),
        ({key: bytes_digest(current[3])}, current),
        ({key: "0" * 64}, current),
    ):
        projected = screen_row(
            raw,
            {key},
            credential=None,
            native_comparative=True,
            committed_rows=committed,
        )
        assert projected == expected


def expected_rows(
    model: str,
    schedule: list[dict[str, Any]],
    links: list[dict[str, Any]],
    effort: str | None = None,
) -> dict[str, bytes]:
    archived = {
        row["files"]["00.prompt.txt"]
        .split("Criterion ID: `", 1)[1]
        .split("`", 1)[0]: row["files"]
        for row in archive(PACKAGE / "native-previews.jsonl.gz.base64")
        if (row["model"], row["scenario"], row["tier"]) == (model, "cj", "standard")
    }
    assert len(archived) == len({pair["trait_id"] for pair in schedule}) == 13
    rows: dict[str, bytes] = {}
    for pair, link in zip(schedule, links, strict=True):
        for field in ("pair_id", "pair_uid", "trait_id"):
            assert link[field] == pair[field]
        original = [pair["left_item_id"], pair["right_item_id"]]
        assert link["original_order"] == original
        assert link["presented_order"] == pair.get("presented_order", original)
        assert link["attempt_number"] == 1

        fixture = archived[link["trait_id"]]
        body = json.loads(fixture["00.payload.json"])
        assert body.pop("serviceTier") == "standard"
        prompt = fixture["00.prompt.txt"]
        assert body["contents"][0]["parts"][0]["text"] == prompt
        if pair.get("is_reversal"):
            stem = model.replace("-", "_").replace(".", "_")
            sample = (
                (
                    CJ
                    / "rendered_samples"
                    / f"{stem}__cj_13_independent_score_only__{link['trait_id']}__reversed.txt"
                )
                .read_bytes()
                .decode("utf-8")
            )
            section = "\n## Essays\n"
            prefix, _ = prompt.split(section, 1)
            _, reversed_essays = sample.split(section, 1)
            prompt = prefix + section + reversed_essays
            body["contents"][0]["parts"][0]["text"] = prompt
        assert all(item not in prompt for item in original)
        assert "Required JSON schema:" not in prompt
        assert body["generationConfig"] == {
            "candidateCount": 1,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
            "responseJsonSchema": {
                "type": "object",
                "properties": {
                    "winner_id": {"type": "string", "enum": ["essay_01", "essay_02"]}
                },
                "required": ["winner_id"],
                "additionalProperties": False,
                "propertyOrdering": ["winner_id"],
            },
        }
        if effort is not None:
            body["generationConfig"]["thinkingConfig"] = {
                "thinkingLevel": effort.upper()
            }
        payload = json.dumps(body, ensure_ascii=True)
        key = link["member_key"]
        rows[key] = f'{{"key":"{key}","request":{payload}}}\n'.encode()
    return rows


def response_rows(
    links: list[dict[str, Any]], model: str
) -> tuple[dict[str, str], dict[str, str]]:
    malformed = {
        1: '{"winner_id":"essay_01","winner_id":"essay_02"}',
        2: json.dumps({"winner_id": links[2]["original_order"][0]}),
        3: '{"winner_id":null,"tie":true}',
        4: '{"winner_id":"essay_01","explanation":"extra"}',
        5: '{"winner_id":"essay_01","p_left":0.8,"confidence":0.6}',
        6: '```json\n{"winner_id":"essay_01"}\n```',
    }
    rows: dict[str, str] = {}
    outcomes: dict[str, str] = {}
    for index, link in enumerate(links):
        key = link["member_key"]
        alias = "essay_02" if index in (14, 26) else "essay_01"
        candidate: dict[str, Any] = {
            "finishReason": "STOP",
            "content": {
                "role": "model",
                "parts": [
                    {"text": malformed.get(index, json.dumps({"winner_id": alias}))}
                ],
            },
        }
        body: dict[str, Any] = {
            "candidates": [candidate],
            "modelVersion": model,
            "responseId": f"synthetic_{index:03}",
            "usageMetadata": {
                "promptTokenCount": 7,
                "candidatesTokenCount": 3,
                "totalTokenCount": 10,
            },
        }
        if index == 7:
            candidate["finishReason"] = "MAX_TOKENS"
        elif index == 8:
            candidate.pop("finishReason")
        elif index == 9:
            candidate["continuationToken"] = "another_candidate"
        elif index == 10:
            body["promptFeedback"] = {"blockReason": "SAFETY"}
        elif index == 11:
            body["error"] = {"code": 13}
        elif index == 12:
            candidate["content"]["parts"].append({"text": '{"winner_id":"essay_02"}'})
        elif index == 13:
            candidate["content"]["parts"].append(
                {"functionCall": {"name": "unexpected"}}
            )
        elif index == 15:
            candidate["finishReason"] = {"reason": "STOP"}
        elif index == 16:
            body["responseMimeType"] = "text/plain"
        elif index == 17:
            candidate["content"]["role"] = "user"
        elif index == 18:
            body["candidates"].append(candidate)
        elif index == 19:
            body.pop("usageMetadata")
        elif index == 20:
            candidate["content"]["parts"].insert(
                0, {"thought": True, "text": "Synthetic thought"}
            )
        if index in MODEL_STATUS_ROWS:
            body["modelStatus"] = {
                "modelStage": "STABLE",
                "retirementTime": "2031-01-01T00:00:00Z",
                "message": MODEL_STATUS_MESSAGE,
            }
        if index in malformed:
            outcomes[key] = "invalid"
        elif index == 10:
            outcomes[key] = "refused"
        elif index in {7, 8, 9, 11, 12, 13, 15, 16, 17, 18}:
            outcomes[key] = "errored"
        else:
            outcomes[key] = link["presented_order"][int(alias == "essay_02")]
        rows[key] = json.dumps({"key": key, "response": body}) + "\n"
    return rows, outcomes


def exercise(
    root: Path, model: str, capture: str, *, effort: str | None = None
) -> tuple[dict[str, Any], Path]:
    originals = jsonl(CJ / "pairs_demo.jsonl")
    reversals = jsonl(CJ / "pairs_reversal_demo.jsonl")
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
    config = root / "config.json"
    data = study_spec(model)
    if effort is not None:
        data["generation"]["reasoning"] = {"effort": effort}
    data["capture"] = capture
    data["pairs"]["path"] = str(pairs)
    config.write_text(json.dumps(data), encoding="utf-8")
    store = root / "store"
    selection = ("--run", "001", "--store", str(store))
    service = Service(root)
    service.set("model", f"models/{model}")
    service.set("shards", 2)

    prepared = installed_cli(
        root, "batch", "prepare", "--enable-remote", "--config", str(config), *selection
    )
    manifest_path = Path(prepared["artifacts"]["manifest"])
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    assert (manifest["schema_version"], manifest["native_comparative"]) == (16, True)
    assert manifest["batch_member_count"] == 27
    seal = bytes_digest(manifest_bytes)
    crosswalk = installed_cli(root, "batch", "crosswalk", *selection)["data"]
    assert crosswalk["source_manifest_sha256"] == seal
    assert crosswalk["presentation_version"] == 2
    links = crosswalk["rows"]
    assert len(links) == 27
    for field in ("pair_uid", "task_id", "request_uid", "member_key", "attempt_id"):
        assert len({row[field] for row in links}) == len(schedule)
    assert len({row["shard_id"] for row in links}) == 2
    requests = expected_rows(model, schedule, links, effort)
    responses, outcomes = response_rows(links, model)

    for action in (
        (
            "approve-gemini-submit",
            "--manifest-sha256",
            seal,
            "--credential-selector",
            "provider=gemini",
        ),
        ("submit", "--gemini-keyring-seal", seal),
        ("status", "--refresh", "--gemini-keyring-seal", seal),
        ("collect", "--gemini-keyring-seal", seal),
        ("resume", "--gemini-keyring-seal", seal),
        ("submit",),
        ("cancel",),
    ):
        denied = installed_cli(
            root, "batch", *action, *selection, expected=2, fixture=False
        )
        assert denied["error"]["category"] == "unsupported_capability"
    assert service.calls() == []
    run = manifest_path.parent
    assert not list((run / "batch/operations").glob("*.json"))
    assert not (run / "batch/gemini-keyring-grant.json").exists()

    cut(root, "submit", "after_batch_operation_receipt:create")
    (receipt_path, first_receipt) = next(
        (path, path.read_bytes())
        for path in (run / "batch/operations").glob("*.json")
        if json.loads(path.read_bytes())["remote_id"] == JOB
    )
    assert service.calls() == ["start", "finalize", "input", "create"]
    assert (
        installed_cli(root, "batch", "status", *selection, fixture=False)["data"][
            "batch"
        ]["accepted_jobs"]
        == 0
    )
    submitted = installed_cli(root, "batch", "submit", *selection)["data"]
    assert submitted["batch"]["accepted_jobs"] == 2
    for slot, shard_links in enumerate((links[:16], links[16:])):
        keys = [link["member_key"] for link in shard_links]
        assert service.get("keys", slot) == keys
        upload = b"".join(requests[key] for key in keys)
        assert (
            service.get("digest", slot)
            == b64encode(bytes_digest(upload).encode()).decode()
        )
        # Reverse each File and repeat an identical row within its bound source.
        service.set(
            "result",
            "".join(responses[key] for key in [*reversed(keys), keys[-1]]),
            slot,
        )

    installed_cli(root, "batch", "status", "--refresh", *selection)
    installed_cli(
        root, "batch", "collect", "--max-result-rows", "1", *selection, expected=3
    )
    partial = installed_cli(root, "results", "provenance", *selection)["data"]
    partial_path = audit_file(partial, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    assert [row["pair_uid"] for row in jsonl(partial_path)] == [links[15]["pair_uid"]]
    cut(root, "collect", "after_batch_member_receipt")
    (member_receipt,) = (run / "batch/members").glob(f"{links[-1]['member_key']}.json")
    member_bytes = member_receipt.read_bytes()
    installed_cli(root, "batch", "resume", *selection, expected=3)
    resumed = installed_cli(root, "batch", "resume", *selection)["data"]
    assert resumed["batch"]["missing_members"] == 0
    assert not resumed["batch"]["recovery_required"]

    report = installed_cli(root, "results", "provenance", *selection)["data"]
    results = jsonl(audit_file(report, "results.jsonl"))
    members = jsonl(audit_file(report, "members.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in results}
    evidence = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert len(results) == len(members) == len(by_attempt) == len(evidence) == 27
    operations = jsonl(audit_file(report, "operations.jsonl"))
    create = {
        row["receipt"]["remote_id"]: row["receipt"]
        for row in operations
        if row["intent"]["kind"] == "create"
    }
    assert set(create) == {JOB, shard_resource(JOB, 1)}
    assert create[JOB] == json.loads(first_receipt)
    for index, (pair, link) in enumerate(zip(schedule, links, strict=True)):
        row = by_attempt[link["attempt_id"]]
        for field in (
            "pair_id",
            "pair_uid",
            "trait_id",
            "task_id",
            "request_uid",
            "original_order",
            "presented_order",
        ):
            assert row[field] == link[field]
        for field in ("source_pair_uid", "reversal_group"):
            assert row[field] == pair.get(field)
        assert row["repetition_index"] == pair.get("repetition_index", 0)
        assert row["is_reversal"] is pair.get("is_reversal", False)
        assert (
            row["run_id"],
            row["provider"],
            row["endpoint"],
            row["model"],
            row["mode"],
        ) == (
            "001",
            "gemini",
            "models.generate_content",
            model,
            "batch_native",
        )
        assert row["manifest_sha256"] == seal
        assert row["tie"] is False
        assert all(
            row[field] is None
            for field in ("p_left", "p_right", "p_tie", "confidence", "explanation")
        )
        key = link["member_key"]
        outcome = outcomes[key]
        if outcome in ("invalid", "errored", "refused"):
            assert (row["status"], row["winner_id"]) == (outcome, None)
        else:
            assert (row["status"], row["winner_id"]) == ("complete", outcome)
        receipt = evidence[key]
        assert (
            receipt["identity"]["submission_id"]
            == create[shard_resource(JOB, index // 16)]["instance_id"]
        )
        assert receipt["identity"]["attempt_id"] == link["attempt_id"]
        assert receipt["identity"]["request_uid"] == link["request_uid"]
        assert receipt["source_position"] == (15 if index < 16 else 26) - index
        assert receipt["usage"]["remote_response_id"] == f"synthetic_{index:03}"
        assert receipt["usage"]["invocation_kind"] == "native_batch"
        assert receipt["usage"]["total_tokens"] == (None if index == 19 else 10)
        assert receipt["usage"]["reported_cost"] is None
        if index in MODEL_STATUS_ROWS:
            assert receipt["disposition"] == "redacted"
            assert receipt["original"] is None
        elif index == 0:
            # An eligible row without modelStatus keeps the original commitment.
            assert receipt["disposition"] == "exact"
            assert receipt["original"]["sha256"] == bytes_digest(
                responses[key].removesuffix("\n").encode()
            )
    assert (
        len({receipt["identity"]["observation_id"] for receipt in evidence.values()})
        == 27
    )
    assert (
        sum(receipt["usage"]["total_tokens"] or 0 for receipt in evidence.values())
        == 260
    )

    calls = service.calls()
    installed_cli(root, "batch", "resume", *selection)
    replay = installed_cli(root, "results", "provenance", *selection)["data"]
    assert jsonl(audit_file(replay, "results.jsonl")) == results
    assert jsonl(audit_file(replay, "members.jsonl")) == members
    original_cut = installed_cli(
        root,
        "results",
        "provenance",
        "--bundle-id",
        partial["manifest"]["bundle_id"],
        *selection,
        fixture=False,
    )["data"]
    assert audit_file(original_cut, "results.jsonl") == partial_path
    assert partial_path.read_bytes() == partial_bytes
    assert receipt_path.read_bytes() == first_receipt
    assert member_receipt.read_bytes() == member_bytes
    assert service.calls() == calls
    assert [
        stage for stage in calls if stage in ("start", "finalize", "input", "create")
    ] == [
        "start",
        "finalize",
        "input",
        "create",
    ] * 2
    prohibited = [b'"modelStatus"', MODEL_STATUS_MESSAGE.encode()]
    status_rows = [responses[links[i]["member_key"]] for i in MODEL_STATUS_ROWS]
    for raw in (
        *(row.removesuffix("\n") for row in status_rows),
        service.get("result", 0),
        service.get("result", 1),
    ):
        digest = bytes_digest(raw.encode())
        prohibited.extend((digest.encode(), bytes.fromhex(digest)))
    for path in store.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert all(value not in content for value in prohibited), path.relative_to(
                store
            )
    crosswalk_path = root / "crosswalk.json"
    crosswalk_path.write_text(json.dumps(crosswalk), encoding="utf-8")
    return report, crosswalk_path


@pytest.mark.parametrize(
    ("model", "capture"), tuple(zip(MODELS, ("full", "minimal"), strict=True))
)
def test_installed_comparative_batch(tmp_path: Path, model: str, capture: str) -> None:
    exercise(tmp_path, model, capture)


@pytest.mark.r_interop
def test_r_consumes_native_comparative_batch(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required local Rscript is unavailable"
    report, crosswalk = exercise(tmp_path, MODELS[0], "full", effort="minimal")
    code = """
args <- commandArgs(TRUE)
links <- jsonlite::fromJSON(args[[1]])$rows
rows <- jsonlite::stream_in(file(args[[2]]), verbose = FALSE)
tab <- read.csv(args[[3]], colClasses = "character", na.strings = "NA")
audit <- jsonlite::stream_in(file(args[[4]]), verbose = FALSE)
members <- audit$evidence
j <- match(links$attempt_id, rows$attempt_id)
i <- match(links$attempt_id, tab$attempt_id)
m <- match(links$attempt_id, members$identity$attempt_id)
stopifnot(nrow(rows) == 27L, nrow(tab) == 27L, nrow(members) == 27L,
  length(audit$preparation$output_commitment_sha256) == 27L,
  all(grepl("^[0-9a-f]{64}$", audit$preparation$output_commitment_sha256)),
  !anyNA(j), !anyNA(i), !anyNA(m), all(tab$run_id == "001"), "0001" %in% tab$pair_uid,
  identical(links$pair_uid, rows$pair_uid[j]), identical(links$pair_uid, tab$pair_uid[i]),
  identical(links$task_id, rows$task_id[j]),
  identical(links$request_uid, rows$request_uid[j]),
  identical(links$request_uid, members$identity$request_uid[m]),
  identical(links$original_order, rows$original_order[j]),
  identical(links$presented_order, rows$presented_order[j]),
  identical(tab$ID1[i], vapply(links$presented_order, `[[`, "", 1)),
  identical(tab$ID2[i], vapply(links$presented_order, `[[`, "", 2)),
  identical(tab$winner_id[i], rows$winner_id[j]),
  identical(tab$status[i], rows$status[j]),
  all(is.na(tab$p_left)), all(is.na(tab$p_right)), all(is.na(tab$p_tie)),
  all(is.na(tab$p_first)), all(is.na(tab$p_second)), all(is.na(tab$confidence)),
  all(is.na(rows$p_left)), all(is.na(rows$p_right)), all(is.na(rows$confidence)),
  sum(rows$status == "invalid") == 6L, sum(rows$status == "errored") == 10L,
  sum(rows$status == "refused") == 1L,
  all(is.na(tab$result[tab$status != "complete"])),
  all(is.na(tab$winner_pos[tab$status != "complete"])),
  sum(rows$is_reversal) == 13L, rows$repetition_index[rows$pair_uid == "0001"] == 1L,
  rows$winner_id[rows$pair_uid == "0001"] == links$presented_order[[27]][[2]],
  length(unique(members$identity$submission_id)) == 2L,
  length(unique(members$identity$observation_id)) == 27L,
  sum(is.na(members$usage$total_tokens)) == 1L,
  sum(members$usage$total_tokens, na.rm = TRUE) == 260L)
"""
    consumer = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            code,
            str(crosswalk),
            *(
                str(audit_file(report, name))
                for name in ("results.jsonl", "results_r.csv", "members.jsonl")
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert consumer.returncode == 0, (consumer.stdout, consumer.stderr)
