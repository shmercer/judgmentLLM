"""Configured Gemini Batch through the installed CLI and guarded offline wire."""

import json
import subprocess
from base64 import b64encode
from pathlib import Path
from typing import Any

import pytest
from test_gemini_batch_study import (
    MODELS,
    PACKAGE,
    audit_file,
    batch_config,
    installed_cli,
    jsonl,
)
from test_gemini_comparative_batch_cli import CJ, expected_rows, study_spec

from judgmentllm.gemini_prompts import RenderedGeminiPromptV1
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.preparation import open_prepared_run
from judgmentllm.study.sources import archive
from scripts.gemini_batch_fixture import CONFIGURED_KEY, INPUT, JOB, OUTPUT, Service

CHANGED_KEY = "synthetic-gemini-developer-changed"
THOUGHT = "private_synthetic_thought"


def exercise(
    root: Path,
    model: str,
    comparative: bool,
    *,
    effort: str | None = None,
    order: tuple[str, ...] = (),
) -> tuple[Path, Path, Path]:
    service = Service(root)
    service.set("model", f"models/{model}")
    source = "GEMINI_API_KEY" if model == MODELS[0] else "GOOGLE_API_KEY"
    different_source = (
        "GOOGLE_API_KEY" if source == "GEMINI_API_KEY" else "GEMINI_API_KEY"
    )
    original = (source, CONFIGURED_KEY)
    selection = ("--run", "001", "--store", str(root / "store"))

    schedule: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    configuration_id = ""
    rubric_explanations = False
    if comparative:
        schedule = (
            jsonl(CJ / "pairs_demo.jsonl") + jsonl(CJ / "pairs_reversal_demo.jsonl")[:2]
        )
        pairs = root / "pairs.jsonl"
        pairs.write_text(
            "".join(json.dumps(row) + "\n" for row in schedule), encoding="utf-8"
        )
        data = study_spec(model)
        data["pairs"]["path"] = str(pairs)
        data["capture"] = "minimal"
        config = root / "config.json"
        config.write_text(json.dumps(data), encoding="utf-8")
        count = len(schedule)
    else:
        scenario = (
            "independent_explanations" if model == MODELS[0] else "grouped_explanations"
        )
        config, configuration_id = batch_config(root, model, scenario)
        count = 12 if scenario.startswith("independent") else 1
        rubric_explanations = scenario.endswith("explanations")

    if effort is not None or order:
        data = json.loads(config.read_bytes())
        if effort is not None:
            data["generation"]["reasoning"] = {"effort": effort}
        if order:
            data["prompt"]["output_order"] = f"{order[0]}_first"
        config.write_text(json.dumps(data), encoding="utf-8")

    def cli(
        *args: str, expected: int = 0, credential: tuple[str, str] | None = original
    ) -> dict[str, Any]:
        return installed_cli(
            root,
            *args,
            *selection,
            expected=expected,
            configured=True,
            credential=credential,
        )

    prepared = cli(
        "batch", "prepare", "--enable-remote", "--config", str(config), credential=None
    )
    manifest_path = Path(prepared["artifacts"]["manifest"])
    run = manifest_path.parent
    manifest_bytes = manifest_path.read_bytes()
    seal = bytes_digest(manifest_bytes)
    manifest = json.loads(manifest_bytes)
    assert manifest["schema_version"] == 16
    assert manifest["execution"]["cache_policy"] == "off"
    assert manifest["generation"]["settings"].get("reasoning") == (
        {"effort": effort} if effort is not None else None
    )
    remote = ("--gemini-developer-seal", seal)
    assert prepared["data"]["batch"]["jobs"] == 1
    assert service.get("configured_dispatches") is None
    cli("batch", "submit", "--gemini-developer-seal", "0" * 64, expected=2)
    cli("batch", "submit", *remote, expected=2, credential=None)
    assert service.get("configured_dispatches") is None

    interrupted_upload = model == MODELS[0] and not comparative
    interrupted_create = model == MODELS[0] or comparative
    if interrupted_upload:
        # Upload acknowledged at EOF, with the local owner gone before projection.
        service.set("configured_cut", "finalize")
        cli("batch", "submit", *remote, expected=73)
        service.set("configured_cut", None)
        cli("batch", "submit", *remote, expected=2, credential=(source, CHANGED_KEY))
        assert service.calls() == ["start", "finalize"]
        assert service.get("configured_dispatches") == 2
    if interrupted_create:
        service.set("configured_cut", "create")
    cli("batch", "submit", *remote, expected=73 if interrupted_create else 0)
    service.set("configured_cut", None)
    assert service.calls() == ["start", "finalize", "input", "create"]
    assert service.get("configured_dispatches") == 4
    assert cli("batch", "status", credential=None)["data"]["batch"][
        "accepted_jobs"
    ] == int(not interrupted_create)
    receipts = run / "batch/operations"
    (named,) = (
        path
        for path in receipts.glob("*.json")
        if json.loads(path.read_bytes())["remote_id"] == JOB
    )
    receipt_bytes = named.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert (receipt["model"], receipt["input"]["file"], receipt["member_count"]) == (
        f"models/{model}",
        INPUT,
        count,
    )

    cli("batch", "resume", *remote, expected=2, credential=(source, CHANGED_KEY))
    cli(
        "batch",
        "status",
        "--refresh",
        *remote,
        expected=2,
        credential=(different_source, CONFIGURED_KEY),
    )
    assert service.get("configured_dispatches") == 4
    assert cli("batch", "status", credential=None)["data"]["batch"][
        "accepted_jobs"
    ] == int(not interrupted_create)

    keys: list[str] = service.get("keys")
    assert len(keys) == count
    assessments: dict[str, dict[str, Any]] = {}
    if comparative:
        links = cli("batch", "crosswalk", credential=None)["data"]["rows"]
        expected = expected_rows(model, schedule, links, effort)
        assert keys == [row["member_key"] for row in links]
        upload = b"".join(expected[key] for key in keys)
        assessments = dict.fromkeys(keys, {"winner_id": "essay_01"})
    else:
        goldens = [
            row["files"]
            for row in archive(PACKAGE / "native-previews.jsonl.gz.base64")
            if row["configuration_id"] == configuration_id
        ]
        rows: list[bytes] = []
        rendered: list[RenderedGeminiPromptV1] = []
        if order:
            with open_prepared_run("001", store=root / "store") as frozen:
                for dependency in frozen.iter_request_dependencies():
                    prompt = frozen.render(dependency)
                    assert isinstance(prompt, RenderedGeminiPromptV1)
                    rendered.append(prompt)
        for index, (key, golden) in enumerate(zip(keys, goldens, strict=True)):
            body = json.loads(golden["00.payload.json"])
            assert body.pop("serviceTier") == "standard"
            generation = body["generationConfig"]
            if order:
                ordered_rubric_request(
                    body, rendered[index], golden["00.prompt.txt"], order
                )
            if effort is not None:
                generation["thinkingConfig"] = {"thinkingLevel": effort.upper()}
            assert generation["responseMimeType"] == "application/json"
            assert set(generation) == {
                "candidateCount",
                "maxOutputTokens",
                "responseMimeType",
                "responseJsonSchema",
            } | ({"thinkingConfig"} if effort is not None else set())
            rows.append(
                b'{"key":"'
                + key.encode()
                + b'","request":'
                + json.dumps(body, ensure_ascii=True).encode()
                + b"}\n"
            )
            schema = json.loads(golden["00.schema.json"])
            options = schema["properties"]["scores"]["items"]["oneOf"]
            scores = [
                {
                    "trait_id": option["properties"]["trait_id"]["const"],
                    "category_label": str((index + position) % 3) if order else "2",
                }
                for position, option in enumerate(options)
            ]
            if order:
                fields = {
                    "scores": scores,
                    "explanations": [
                        {
                            "trait_id": score["trait_id"],
                            "text": f"Synthetic explanation for {score['trait_id']}.",
                        }
                        for score in reversed(scores)
                    ],
                }
                # One independent response ignores the requested root order.
                observed = order[::-1] if count > 1 and index == 0 else order
                assessments[key] = {name: fields[name] for name in observed}
            else:
                if rubric_explanations:
                    for score in scores:
                        score["explanation"] = "Synthetic explanation."
                assessments[key] = {"scores": scores}
        upload = b"".join(rows)

    digest = bytes_digest(upload)
    assert service.get("digest") == b64encode(digest.encode()).decode()
    assert (receipt["input"]["sha256"], receipt["input"]["size"]) == (
        digest,
        len(upload),
    )

    def parts(key: str) -> list[dict[str, object]]:
        assessment: dict[str, object] = {"text": json.dumps(assessments[key])}
        if effort is None:
            return [assessment]
        # Inject an unexpected thought part to exercise privacy screening.
        return [{"thought": True, "text": THOUGHT}, assessment]

    output_rows: list[dict[str, Any]] = [
        {
            "key": key,
            "response": {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": parts(key),
                        },
                    }
                ],
                "modelVersion": model,
                "usageMetadata": {
                    "promptTokenCount": 7,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 10,
                    **({"thoughtsTokenCount": 0} if effort is not None else {}),
                },
            },
        }
        for key in reversed(keys)
    ]
    if comparative:
        output_rows[-1] = {
            "key": keys[0],
            "status": {"code": 13, "message": "Internal error encountered."},
        }
    service.set("result", "".join(json.dumps(row) + "\n" for row in output_rows))

    # Fresh resume can project the named receipt before the original Job read.
    if not interrupted_create:
        cli("batch", "status", "--refresh", *remote)
    row_limit = ("--max-result-rows", "1") if count > 1 else ()
    resumed = cli(
        "batch", "resume", *remote, *row_limit, expected=3 if row_limit else 0
    )
    assert resumed["data"]["batch"]["accepted_jobs"] == 1
    assert service.calls()[4:] == ["job", "job", "file", "media", "file", "job"]
    earlier = cli("results", "provenance", credential=None)["data"]
    earlier_results = audit_file(earlier, "results.jsonl")
    earlier_bytes = earlier_results.read_bytes()
    if row_limit:
        assert len(jsonl(earlier_results)) == 1

    dispatches = service.get("configured_dispatches")
    cli("batch", "collect", *remote, expected=2, credential=(source, CHANGED_KEY))
    named.unlink()
    cli("batch", "status", "--refresh", *remote, expected=1)
    assert service.get("configured_dispatches") == dispatches
    named.write_bytes(receipt_bytes)

    terminal_exit = 3 if comparative else 0
    settled = cli("batch", "resume", *remote, expected=terminal_exit)["data"]
    assert settled["batch"]["missing_members"] == 0
    assert not settled["batch"]["recovery_required"]
    report = cli("results", "provenance", credential=None)["data"]
    result_path = audit_file(report, "results.jsonl")
    member_path = audit_file(report, "members.jsonl")
    results = jsonl(result_path)
    members = jsonl(member_path)
    assert len(results) == (count if comparative else 12) and len(members) == count
    assert all(
        row["manifest_sha256"] == seal and row["run_id"] == "001" for row in results
    )
    assert sum(row["evidence"]["usage"]["total_tokens"] or 0 for row in members) == (
        (count - int(comparative)) * 10
    )
    for member in members:
        evidence = member["evidence"]
        key = evidence["member_key"]
        if effort is not None:
            assert "output_commitment_sha256" in member["preparation"]
        reasoning = (
            0 if effort is not None and (not comparative or key != keys[0]) else None
        )
        assert evidence["usage"]["reasoning_tokens"] == reasoning
        if order:
            assert evidence["original"] is None
            retained = json.loads(
                (run / evidence["retained"]["relative_path"]).read_bytes()
            )
            # Check the screened assessment itself, before the ID join and export.
            assert retained["assessment"] == json.dumps(assessments[key])
            actual_order = tuple(json.loads(retained["assessment"]))
            observed = order[::-1] if count > 1 and key == keys[0] else order
            assert actual_order == observed
    if comparative:
        by_attempt = {row["attempt_id"]: row for row in results}
        for index, link in enumerate(links):
            row = by_attempt[link["attempt_id"]]
            assert row["original_order"] == link["original_order"]
            assert row["presented_order"] == link["presented_order"]
            assert row["winner_id"] == (link["presented_order"][0] if index else None)
            assert row["status"] == ("complete" if index else "errored")
            assert row["p_left"] is None and row["confidence"] is None
    else:
        category_by_trait = {
            score["trait_id"]: score["category_label"]
            for assessment in assessments.values()
            for score in assessment["scores"]
        }
        assert len(category_by_trait) == len(results)
        assert all(
            row["category_label"] == category_by_trait[row["trait_id"]]
            and row["numeric_category_value"] == int(row["category_label"])
            and row["probabilities"] is None
            and row["explanation"]
            == (
                f"Synthetic explanation for {row['trait_id']}."
                if order
                else "Synthetic explanation."
            )
            for row in results
        )

    controls = jsonl(audit_file(report, "controls.jsonl"))
    (carrier,) = (
        row
        for row in controls
        if row["record"].get("carrier") == "configured_credential"
    )
    assert carrier["record"]["route"] == "developer_configured_v1"
    assert receipt["carrier_sha256"] == carrier["receipt_sha256"]
    http_records = [
        row["record"]
        for row in controls
        if row["record"].get("record_type") == "gemini_batch_http_v1"
    ]
    stages = {"start", "input", "job", "file", "media"}
    if not interrupted_upload:
        stages.add("finalize")
    if not interrupted_create:
        stages.add("create")
    assert {row["stage"] for row in http_records} == stages
    assert {row["carrier_sha256"] for row in http_records} == {
        carrier["receipt_sha256"]
    }
    (job,) = (
        row["record"] for row in controls if row["record"].get("output_file") == OUTPUT
    )
    assert (job["remote_id"], job["input_file"]) == (JOB, INPUT)

    before = service.calls()
    cli("batch", "submit", *remote)
    cli("batch", "resume", *remote, expected=terminal_exit)
    assert service.calls() == before and before.count("create") == 1
    reopened = cli(
        "results",
        "provenance",
        "--bundle-id",
        earlier["manifest"]["bundle_id"],
        credential=None,
    )["data"]
    assert audit_file(reopened, "results.jsonl").read_bytes() == earlier_bytes
    assert named.read_bytes() == receipt_bytes
    for path in (root / "store").rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            assert (
                CONFIGURED_KEY.encode() not in raw
                and CHANGED_KEY.encode() not in raw
                and THOUGHT.encode() not in raw
            )
    return result_path, audit_file(report, "results_r.csv"), member_path


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_configured_gemini_batch(
    tmp_path: Path, model: str, comparative: bool
) -> None:
    exercise(tmp_path, model, comparative)


def ordered_rubric_request(
    body: dict[str, Any],
    rendered: RenderedGeminiPromptV1,
    original: str,
    order: tuple[str, ...],
) -> None:
    before, after = original.split("## Output Format", 1)
    _, essay = after.split("## Student Essay", 1)
    assert rendered.text.startswith(before + "## Output Format")
    assert rendered.text.endswith("## Student Essay" + essay)
    assert 'Include "{}" before "{}".'.format(*order) in rendered.text
    assert "Provide exactly one concise sentence per scored trait" in rendered.text
    projection = rendered.output_commitment.projection
    assert projection is not None
    body["contents"][0]["parts"][0]["text"] = rendered.text
    generation = body["generationConfig"]
    generation.update(json.loads(projection.format_fragment_text))
    schema = generation["responseJsonSchema"]
    assert (
        list(schema["properties"])
        == schema["required"]
        == schema["propertyOrdering"]
        == list(order)
    )
    assert schema["additionalProperties"] is False
    scores = schema["properties"]["scores"]
    explanations = schema["properties"]["explanations"]
    traits: list[str] = []
    for choice in scores["items"]["anyOf"]:
        assert choice["propertyOrdering"] == ["trait_id", "category_label"]
        fields = choice["properties"]
        (trait,) = fields["trait_id"]["enum"]
        traits.append(trait)
        assert fields["category_label"]["enum"] == ["0", "1", "2"]
    assert explanations["items"]["propertyOrdering"] == ["trait_id", "text"]
    assert explanations["items"]["properties"]["trait_id"]["enum"] == traits
    for array in (scores, explanations):
        assert array["minItems"] == array["maxItems"] == len(traits)


@pytest.mark.parametrize(
    ("model", "comparative", "effort", "order"),
    [
        (MODELS[0], False, "minimal", ("scores", "explanations")),
        (MODELS[1], False, "medium", ("explanations", "scores")),
        (MODELS[0], True, "high", ()),
        (MODELS[1], True, "low", ()),
    ],
    ids=["lite-rubric", "flash-rubric", "lite-comparative", "flash-comparative"],
)
def test_installed_configured_gemini_study_controls(
    tmp_path: Path, model: str, comparative: bool, effort: str, order: tuple[str, ...]
) -> None:
    exercise(tmp_path, model, comparative, effort=effort, order=order)


@pytest.mark.parametrize(
    ("model", "comparative", "effort", "order"),
    [
        (MODELS[1], True, "minimal", None),
        (MODELS[0], False, "xhigh", None),
        (MODELS[0] + "-preview", False, "minimal", None),
        (MODELS[1], True, "medium", "explanations_first"),
        (MODELS[0], False, "minimal", "scores_first"),
    ],
    ids=[
        "flash-minimal",
        "lite-xhigh",
        "other-model",
        "comparative-order",
        "scores-only-order",
    ],
)
def test_configured_gemini_study_controls_reject_unsupported_preparation(
    tmp_path: Path, model: str, comparative: bool, effort: str, order: str | None
) -> None:
    service = Service(tmp_path)
    if comparative:
        data = study_spec(model)
        config = tmp_path / "config.json"
    else:
        config, _ = batch_config(tmp_path, MODELS[0], "grouped_scores")
        data = json.loads(config.read_bytes())
        data["model"] = model
    data["generation"]["reasoning"] = {"effort": effort}
    if order is not None:
        data["prompt"]["output_order"] = order
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    rejected = installed_cli(
        tmp_path,
        "batch",
        "prepare",
        "--enable-remote",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        "001",
        expected=2,
        configured=True,
        credential=("GOOGLE_API_KEY", CONFIGURED_KEY),
    )
    assert rejected["error"]["category"] == "validation"
    assert not store.exists() and not service.calls()
    assert service.get("configured_dispatches") is None


def test_uncertain_configured_create_never_repeats(tmp_path: Path) -> None:
    service = Service(tmp_path)
    service.set("model", f"models/{MODELS[0]}")
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_scores")
    selection = ("--run", "001", "--store", str(tmp_path / "store"))

    def cli(*args: str, expected: int = 0) -> dict[str, Any]:
        return installed_cli(
            tmp_path,
            "batch",
            *args,
            *selection,
            configured=True,
            credential=("GOOGLE_API_KEY", CONFIGURED_KEY),
            expected=expected,
        )

    prepared = cli("prepare", "--enable-remote", "--config", str(config))
    remote = ("--gemini-developer-seal", prepared["data"]["source_manifest_sha256"])
    service.set("configured_cut", "lost_create")
    cli("submit", *remote, expected=73)
    service.set("configured_cut", None)
    for verb in ("submit", "resume"):
        status = cli(verb, *remote, expected=3)["data"]
        assert status["batch"]["accepted_jobs"] == 0
        assert status["batch"]["unresolved_operations"] == 1
    assert service.calls() == ["start", "finalize", "input", "create"]
    assert service.get("configured_dispatches") == 4


def test_configured_gemini_rejects_two_sealed_jobs(tmp_path: Path) -> None:
    service = Service(tmp_path)
    spec = study_spec(MODELS[0])
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_bytes(
        (CJ / "pairs_demo.jsonl").read_bytes()
        + (CJ / "pairs_reversal_demo.jsonl").read_bytes()
    )
    spec["pairs"]["path"] = str(pairs)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    selection = ("--run", "001", "--store", str(tmp_path / "store"))
    prepared = installed_cli(
        tmp_path,
        "batch",
        "prepare",
        "--enable-remote",
        "--config",
        str(config),
        *selection,
        configured=True,
    )
    assert prepared["data"]["batch"]["jobs"] == 2
    denied = installed_cli(
        tmp_path,
        "batch",
        "submit",
        "--gemini-developer-seal",
        prepared["data"]["source_manifest_sha256"],
        *selection,
        configured=True,
        expected=2,
    )
    assert "exact V16 seal and one job" in denied["error"]["message"]
    assert service.get("configured_dispatches") is None
    assert not list(
        (Path(prepared["artifacts"]["manifest"]).parent / "batch/operations").glob(
            "*.json"
        )
    )


@pytest.mark.r_interop
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_r_reads_configured_gemini_exports(tmp_path: Path, comparative: bool) -> None:
    results, csv, members = exercise(
        tmp_path,
        MODELS[1],
        comparative,
        effort="low" if comparative else "medium",
        order=() if comparative else ("explanations", "scores"),
    )
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
        args <- commandArgs(trailingOnly = TRUE)
        results <- jsonlite::stream_in(file(args[[1]]), verbose = FALSE)
        tab <- read.csv(args[[2]], colClasses = "character", na.strings = "NA")
        members <- jsonlite::stream_in(file(args[[3]]), verbose = FALSE)
        matches <- match(results$attempt_id, tab$attempt_id)
        stopifnot(!anyNA(matches), all(tab$run_id == "001"),
                  setequal(results$attempt_id, members$evidence$identity$attempt_id))
        if (args[[4]] == "comparative") {
          stopifnot(nrow(results) == 15L, nrow(tab) == 15L, nrow(members) == 15L,
                    all(is.na(tab$p_left)),
                    identical(results$pair_uid, tab$pair_uid[matches]),
                    identical(results$winner_id, tab$winner_id[matches]),
                    sum(members$evidence$usage$total_tokens, na.rm = TRUE) == 140L,
                    sum(members$evidence$usage$reasoning_tokens == 0L, na.rm = TRUE) == 14L)
        } else {
          stopifnot(nrow(results) == 12L, nrow(tab) == 12L, nrow(members) == 1L,
                    setequal(results$category_label, c("0", "1", "2")),
                    identical(results$category_label, tab$category_label),
                    all(results$numeric_category_value == as.integer(results$category_label)),
                    all(results$explanation ==
                        paste0("Synthetic explanation for ", results$trait_id, ".")),
                    members$evidence$usage$total_tokens == 10L,
                    members$evidence$usage$reasoning_tokens == 0L)
        }
        """,
            str(results),
            str(csv),
            str(members),
            "comparative" if comparative else "rubric",
        ],
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
