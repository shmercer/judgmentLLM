"""Installed CLI acceptance for the original #39 comparative study, entirely offline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from openai_batch_fixture import Service
from test_openai_responses_batch_study import (
    MECHANISM,
    PACKAGE,
    approval,
    cli,
    companion,
    records,
)
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm.batch_models import OpenAIBatchShardV1
from judgmentllm.config import load_run_spec
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository

CJ = PACKAGE / "sources/cj"
MODELS = ("gpt-6-luna", "gpt-6.1-terra")
CAP = 2048


def study_config(model: str) -> dict[str, Any]:
    stem = model.replace("-", "_").replace(".", "_")
    source = CJ / "configs" / f"{stem}__cj_13_independent_score_only.yaml"
    data = load_run_spec(source).model_dump(mode="json")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"]["mode"] = "batch_native"
    return data | {"capture": "full", "generation": {"max_output_tokens": CAP}}


def test_unsupported_comparative_batch_preparation_is_offline(tmp_path: Path) -> None:
    service = Service(tmp_path / "service.sqlite")
    config = tmp_path / "config.json"
    baseline = study_config(MODELS[0])
    for change in (
        {"allow_ties": True},
        {"execution": baseline["execution"] | {"explanations": True}},
        {"execution": baseline["execution"] | {"grouping": "grouped"}},
        {"execution": baseline["execution"] | {"tier": "flex"}},
        {"execution": baseline["execution"] | {"cache_policy": "auto"}},
        {"generation": {"max_output_tokens": CAP, "temperature": 0}},
        {"generation": {"max_output_tokens": CAP, "top_p": 1}},
        {"generation": {"max_output_tokens": CAP, "reasoning": {"effort": "unknown"}}},
        {"model": "gpt-6-luna-unknown"},
        {
            "endpoint": "chat.completions",
            "prompt": baseline["prompt"]
            | {"native_mechanism": "openai.chat.response_format"},
        },
        {
            "strict_capabilities": True,
            "prompt": {
                key: "auto" if key == "structured_output" else value
                for key, value in baseline["prompt"].items()
                if key != "native_mechanism"
            },
        },
    ):
        config.write_text(json.dumps(baseline | change), encoding="utf-8")
        cli(
            tmp_path,
            "batch",
            "prepare",
            "--config",
            str(config),
            "--run",
            "001",
            "--store",
            str(tmp_path / "store"),
            study=True,
            keyring=True,
            exit_code=2,
        )
    assert service.events() == []


@pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study receipt controls"
)
@pytest.mark.parametrize("model", MODELS)
def test_installed_comparative_batch(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
) -> None:
    exercise_study(tmp_path, archived_previews[1], model)


def exercise_study(
    root: Path, archives: list[dict[str, Any]], model: str
) -> tuple[dict[str, Any], Path]:
    pytest.importorskip("secretstorage")
    data = study_config(model)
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
    data["pairs"]["path"] = str(pairs)
    config = root / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = root / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    service = Service(root / "service.sqlite")
    plan = cli(root, "plan", "--config", str(config), study=True, keyring=True)
    assert (plan["logical_tasks"], plan["requests"]) == (27, 27)
    assert {row["trait_id"] for row in originals} == {
        row["trait_id"] for row in reversals
    }
    assert len({row["trait_id"] for row in originals}) == 13

    cli(
        root,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(config),
        study=True,
        keyring=True,
    )
    crosswalk = cli(root, "batch", "crosswalk", *selection, study=True, keyring=True)
    assert crosswalk["presentation_version"] == 2
    links = crosswalk["rows"]
    assert [link["pair_uid"] for link in links] == [
        pair["pair_uid"] for pair in schedule
    ]
    for field in ("task_id", "request_uid", "attempt_id", "member_key"):
        assert len({link[field] for link in links}) == len(schedule)
    assert all(link["attempt_number"] == 1 for link in links)
    assert all(link["shard_id"] == links[0]["shard_id"] for link in links)
    for link, pair in zip(links, schedule, strict=True):
        original_order = [pair["left_item_id"], pair["right_item_id"]]
        assert link["original_order"] == original_order
        assert link["presented_order"] == pair.get("presented_order", original_order)
        for field in ("pair_id", "trait_id"):
            assert link[field] == pair[field]

    archived = {
        row["files"]["00.prompt.txt"]
        .split("Criterion ID: `", 1)[1]
        .split("`", 1)[0]: row["files"]
        for row in archives
        if (row["model"], row["scenario"], row["tier"]) == (model, "cj", "default")
    }
    assert len(archived) == 13
    with ReadOnlyRepository(store) as repo:
        identifier = repo.get_manifest("001").artifact
        run = repo.run_directory("001")
        artifact_store = ArtifactStore(run, create=False)
        manifest = json.loads(artifact_store.read(identifier))
        assert manifest["native_comparative"] is True
        assert identifier.sha256 == crosswalk["source_manifest_sha256"]
        assert manifest["execution"]["grouping"] == "independent"
        assert manifest["batch_member_count"] == len(schedule)
        (shard_row,) = repo.connection.execute(
            "SELECT record_json FROM batch_preparations"
        )
        shard = OpenAIBatchShardV1.model_validate_json(shard_row[0])
        upload = artifact_store.read(shard.input)

    prompts: list[str] = []
    for raw, link, pair in zip(upload.splitlines(), links, schedule, strict=True):
        row = json.loads(raw)
        prompt = row["body"]["input"][0]["content"][0]["text"]
        prompts.append(prompt)
        fixture = archived[link["trait_id"]]
        assert all(identifier not in prompt for identifier in link["original_order"])
        assert "Required JSON schema:" not in prompt
        stem = model.replace("-", "_").replace(".", "_")
        orientation = "reversed" if pair.get("is_reversal") else "original"
        sample = (
            (
                CJ
                / "rendered_samples"
                / (
                    f"{stem}__cj_13_independent_score_only__{link['trait_id']}__{orientation}.txt"
                )
            )
            .read_bytes()
            .decode("utf-8")
        )
        section = "\n## Essays\n"
        native_prefix, original_essays = fixture["00.prompt.txt"].split(section, 1)
        essay_text = sample.split(section, 1)[1]
        assert (
            native_prefix.split("\n## Output Format\n")[0]
            == (sample.split("\n## Output Format\n")[0])
        )
        assert prompt == native_prefix + section + essay_text
        if orientation == "original":
            assert essay_text == original_essays
        # The native archive contains original orientations. Apply the archived
        # V3 text reversal and the current cache-OFF field to the exact body.
        original_body = fixture["00.payload.json"].encode("utf-8")
        expected_body = original_body.replace(
            json.dumps(fixture["00.prompt.txt"], ensure_ascii=False).encode("utf-8"),
            json.dumps(prompt, ensure_ascii=False).encode("utf-8"),
            1,
        ).replace(
            b',"store":false',
            b',"prompt_cache_options":{"mode":"explicit"},"store":false',
            1,
        )
        header = json.dumps(
            dict(custom_id=link["member_key"], method="POST", url="/v1/responses"),
            separators=(",", ":"),
        ).encode()
        assert raw == header[:-1] + b',"body":' + expected_body + b"}"
    assert len({bytes_digest(prompt.encode()) for prompt in prompts}) == 26
    assert prompts[0] == prompts[-1] and prompts[0] != prompts[len(originals)]

    seal = crosswalk["source_manifest_sha256"]
    consent = approval(
        seal,
        members=len(schedule),
        input_bytes=len(upload),
        tokens=CAP,
        selector="provider=openai",
        expires_at=datetime(2500, 1, 1, tzinfo=UTC),
    )
    sealed = (*selection, "--openai-keyring-seal", seal)

    def invoke(
        operation: str,
        *args: str,
        exit_code: int = 0,
        cut: str = "",
        error_category: str | None = None,
    ) -> dict[str, Any]:
        return cli(
            root,
            "batch",
            operation,
            *args,
            exit_code=exit_code,
            cut=cut,
            study=True,
            keyring=True,
            error_category=error_category,
        )

    for operation, args in (
        ("approve-openai-submit", (*selection, *consent)),
        ("submit", selection),
        ("status", (*sealed, "--refresh")),
        ("collect", sealed),
        ("collect", (*sealed, "--wait", "--wait-seconds", "1")),
        ("resume", sealed),
        ("cancel", selection),
    ):
        invoke(operation, *args, exit_code=2, error_category="unsupported_capability")
    assert service.events() == []
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == 0
    service.set("native_comparative_fixture", True)
    service.set("keyring_case", "original")
    service.set("initial_status", "in_progress")
    service.configure(store, load_run_spec(config))
    malformed = (
        '{"winner_id":"essay_01","winner_id":"essay_02"}',
        '{"winner_id":"student_opaque_Z19"}',
        '{"winner_id":null,"tie":true}',
        '{"winner_id":"essay_01","explanation":"extra"}',
        '{"p_left":0.2,"p_right":0.8,"confidence":0.7}',
    )
    invalid_keys = {row["member_key"] for row in links[1:6]}
    flipped = links[len(originals) + 1]["member_key"]
    with service.connect() as db:
        db.executemany(
            "UPDATE outputs SET text=? WHERE member=?",
            zip(malformed, (row["member_key"] for row in links[1:6]), strict=True),
        )
        db.execute(
            "UPDATE outputs SET text=? WHERE member=?",
            ('{"winner_id":"essay_02"}', flipped),
        )

    invoke("approve-openai-submit", *selection, *consent)
    before = service.events()
    invoke("collect", *sealed, exit_code=2, error_category="validation")
    assert service.events() == before
    invoke("submit", *sealed, cut="create_receipt", exit_code=77)
    service.set("comparative_read_only", True)
    receipt_path = next(
        path
        for path in (run / "batch/operations").glob("*.json")
        if json.loads(path.read_bytes())["remote_id"] == "batch_1"
    )
    original_receipt = receipt_path.read_bytes()
    approval_path = run / "batch/openai-study-approval.json"
    original_approval = approval_path.read_bytes()
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == 0
    before = service.events()
    invoke(
        "collect",
        *selection,
        "--openai-keyring-seal",
        "0" * 64,
        exit_code=2,
        error_category="validation",
    )
    invoke("collect", *sealed, "--wait", cut="expired", exit_code=2)
    detached = receipt_path.with_suffix(".detached")
    receipt_path.rename(detached)
    try:
        invoke(
            "collect",
            *sealed,
            "--wait",
            "--wait-seconds",
            "1",
            exit_code=2,
            error_category="validation",
        )
        invoke("resume", *sealed, exit_code=2, error_category="validation")
    finally:
        detached.rename(receipt_path)
    assert service.events() == before
    with Repository(store) as repo:
        operations = repo.connection.execute(
            "SELECT record_json FROM batch_operations ORDER BY rowid"
        ).fetchall()
        repo.connection.execute("UPDATE batches SET remote_id='batch_conflicting'")
    invoke("collect", *sealed, exit_code=1)
    with Repository(store) as repo:
        repo.connection.execute("UPDATE batches SET remote_id=NULL")
    assert service.events() == before
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == 0

    pending = invoke("collect", *sealed, exit_code=3)
    assert pending["source_manifest_sha256"] == seal
    assert pending["batch"]["accepted_jobs"] == 1
    assert pending["batch"]["missing_members"] == len(links)
    assert pending["batch"]["recovery_required"]
    assert all(method == "KEYRING" for method, _ in service.events()[len(before) :])

    before = service.events()
    receipt_path.rename(detached)
    invoke("collect", *sealed, exit_code=2, error_category="validation")
    detached.rename(receipt_path)
    assert service.events() == before

    waiting = invoke("collect", *sealed, "--wait", "--max-polls", "1", exit_code=3)
    assert waiting["batch"] == pending["batch"]
    assert [
        event for event in service.events()[len(before) :] if event[0] != "KEYRING"
    ] == [("GET", "/v1/batches/batch_1")]

    output, _ = service.file("file-output_1")
    unsupported = links[6]["member_key"]
    unknown = links[-1]["member_key"]
    nonstrict = links[-2]["member_key"]
    committed_format = json.loads(upload.splitlines()[0])["body"]["text"]["format"]
    contradictions = {
        links[7]["member_key"]: {"text": {"format": {"type": "text"}}},
        nonstrict: {"text": {"format": committed_format | {"strict": False}}},
        links[9]["member_key"]: {"incomplete_details": {"reason": "max_output_tokens"}},
    }
    rows = [json.loads(line) for line in output.splitlines()]
    for row in rows:
        body = row["response"]["body"]
        body.update(contradictions.get(row["custom_id"], {}))
        if row["custom_id"] == links[10]["member_key"]:
            body.update(
                text={"format": {"type": "json_schema"}}, incomplete_details=None
            )
        if row["custom_id"] == unsupported:
            body["output"] = [{"type": "function_call"}]
        if row["custom_id"] == unknown:
            body["usage"] = None
    output = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    service.file("file-output_1", body=output, declared=len(output))
    with service.connect() as db:
        db.execute("UPDATE jobs SET body=json_set(body,'$.status','completed')")

    assert invoke("status", *sealed, "--refresh")["batch"]["accepted_jobs"] == 1
    row_limited = invoke("collect", *sealed, "--max-result-rows", "1", exit_code=3)
    assert row_limited["batch"]["missing_members"] == len(links) - 1
    partial = cli(root, "results", "provenance", *selection)
    partial_path = companion(partial, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    assert [row["pair_uid"] for row in records(partial_path)] == [repeat["pair_uid"]]
    invoke("resume", *sealed, exit_code=3)
    invoke("resume", *sealed, cut="after_batch_member_observation", exit_code=77)
    member_receipt = run / "batch" / "members" / f"{nonstrict}.json"
    interrupted_receipt = member_receipt.read_bytes()
    assert not invoke("resume", *sealed)["batch"]["recovery_required"]
    assert member_receipt.read_bytes() == interrupted_receipt
    final = cli(root, "results", "provenance", *selection)
    results = records(companion(final, "results.jsonl"))
    members = records(companion(final, "members.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in results}
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert (
        len(by_attempt) == len(by_key) == len(results) == len(members) == len(schedule)
    )
    rejected = {
        link["member_key"]: by_attempt[link["attempt_id"]]
        for link in links
        if link["member_key"] in contradictions
    }
    assert {
        key: (row["status"], row["winner_id"]) for key, row in rejected.items()
    } == dict.fromkeys(contradictions, ("invalid", None))
    for link in links:
        row = by_attempt[link["attempt_id"]]
        key = link["member_key"]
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
        assert (row["run_id"], row["endpoint"], row["model"], row["mode"]) == (
            "001",
            "responses",
            model,
            "batch_native",
        )
        assert row["manifest_sha256"] == seal
        assert all(
            row[field] is None
            for field in ("p_left", "p_right", "p_tie", "confidence", "explanation")
        )
        assert row["tie"] is False
        if key == unsupported:
            assert row["status"] == "errored" and row["winner_id"] is None
        elif key in contradictions:
            assert row["error_kind"] == "invalid_output"
        elif key in invalid_keys:
            assert row["status"] == "invalid" and row["winner_id"] is None
            raw = json.loads((run / row["raw_response_path"]).read_bytes())
            assert (
                raw["response"]["body"]["output"][0]["content"][0]["text"] in malformed
            )
        else:
            assert row["status"] == "complete"
            assert row["winner_id"] == link["presented_order"][int(key == flipped)]
        usage = by_key[key]["usage"]
        assert (
            usage["invocation_kind"] == "native_batch"
            and usage["sdk_version"] == "3.42.1"
        )
        assert usage["reported_model"] == "synthetic-reported-model"
        assert usage["remote_response_id"] == "resp_offline"
        assert usage["total_tokens"] == (None if key == unknown else 30)
    assert by_attempt[links[-1]["attempt_id"]]["repetition_index"] == 1
    assert by_attempt[links[len(originals)]["attempt_id"]]["is_reversal"] is True
    assert len({row["identity"]["observation_id"] for row in by_key.values()}) == len(
        schedule
    )
    assert sum(row["usage"]["total_tokens"] or 0 for row in by_key.values()) == 30 * (
        len(schedule) - 1
    )

    settled = invoke("collect", *sealed, "--wait", "--wait-seconds", "2")
    assert settled["source_manifest_sha256"] == seal
    assert settled["batch"]["accepted_jobs"] == 1
    assert settled["batch"]["missing_members"] == 0
    replay = cli(root, "results", "provenance", *selection)
    assert records(companion(replay, "results.jsonl")) == results
    assert records(companion(replay, "members.jsonl")) == members
    assert partial_path.read_bytes() == partial_bytes
    assert receipt_path.read_bytes() == original_receipt
    assert approval_path.read_bytes() == original_approval
    with ReadOnlyRepository(store) as repo:
        assert (
            repo.connection.execute(
                "SELECT record_json FROM batch_operations ORDER BY rowid"
            ).fetchall()
            == operations
        )
    traffic = service.events()
    assert [event for event in traffic if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
    assert all(
        path == "/v1/batches/batch_1"
        or path.startswith(("/v1/files/file-output_1", "/v1/files/file-error_1"))
        for method, path in traffic
        if method == "GET"
    )
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
        assert db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchall() == [(upload,)]
    bundle_id = final["manifest"]["bundle_id"]
    descriptor = cli(
        root,
        "batch",
        "crosswalk",
        *selection,
        "--file",
        "--bundle-id",
        bundle_id,
    )
    crosswalk_path = run / descriptor["file"]["relative_path"]
    assert descriptor["audit"]["bundle_id"] == bundle_id
    assert descriptor["audit"]["cut"] == final["manifest"]["cut"]
    assert descriptor["source_manifest_sha256"] == seal
    assert descriptor["row_count"] == len(links)
    assert bytes_digest(crosswalk_path.read_bytes()) == descriptor["file"]["sha256"]
    assert records(crosswalk_path) == links
    return final, crosswalk_path


@pytest.mark.r_interop
@pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study receipt controls"
)
def test_r_consumes_native_comparative_batch(
    tmp_path: Path, archived_previews: tuple[dict[str, Any], list[dict[str, Any]]]
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    report, crosswalk = exercise_study(tmp_path, archived_previews[1], MODELS[0])
    code = """
args <- commandArgs(TRUE)
links <- jsonlite::stream_in(file(args[1]), verbose = FALSE)
canonical <- jsonlite::stream_in(file(args[2]), verbose = FALSE)
csv <- read.csv(args[3], colClasses = "character", na.strings = "NA",
                check.names = FALSE)
idx <- match(links$attempt_id, canonical$attempt_id)
csv_idx <- match(links$attempt_id, csv$attempt_id)
stopifnot(nrow(links) == 27, nrow(canonical) == 27, nrow(csv) == 27,
          !anyNA(idx), !anyNA(csv_idx),
          all(csv$run_id == "001"), "0001" %in% csv$pair_uid,
          identical(links$pair_uid, canonical$pair_uid[idx]),
          identical(links$pair_uid, csv$pair_uid[csv_idx]),
          identical(links$task_id, canonical$task_id[idx]),
          identical(links$request_uid, canonical$request_uid[idx]),
          identical(links$original_order, canonical$original_order[idx]),
          identical(links$presented_order, canonical$presented_order[idx]),
          identical(csv$ID1[csv_idx], vapply(links$presented_order, `[[`, "", 1)),
          identical(csv$ID2[csv_idx], vapply(links$presented_order, `[[`, "", 2)),
          identical(csv$winner_id[csv_idx], canonical$winner_id[idx]),
          all(is.na(csv$p_left)), all(is.na(csv$p_right)),
          all(is.na(csv$p_first)), all(is.na(csv$p_second)), all(is.na(csv$confidence)),
          sum(canonical$status == "invalid") == 8,
          all(is.na(csv$result[csv$status == "invalid"])),
          all(is.na(csv$winner_pos[csv$status == "invalid"])),
          sum(canonical$status == "errored") == 1)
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
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)
