"""Public Gemini Batch compilation and synthetic SDK lifecycle for Issue #39."""

import json
import os
import shutil
import subprocess
import sys
from base64 import b64encode
from pathlib import Path
from typing import Any

import pytest
from test_cli_lifecycle import control

from judgmentllm.gemini_prompts import RenderedGeminiPromptV1
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.preparation import open_prepared_run
from judgmentllm.study.definitions import SCENARIOS, configuration
from judgmentllm.study.sources import archive
from scripts.gemini_batch_fixture import INPUT, JOB, OUTPUT, Service

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples" / "study-native"
MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
SCORING = tuple(scenario for scenario in SCENARIOS if scenario != "cj")
EXPLANATION = "The synthetic essay supports this score."


def batch_config(directory: Path, model: str, scenario: str) -> tuple[Path, str]:
    source_id, original = configuration(PACKAGE, "gemini", model, scenario, "standard")
    data = original.model_dump(mode="json", exclude_none=True)
    data.pop("account_scope")
    data.pop("output_path")
    data["strict_capabilities"] = False
    data["execution"].pop("tier")
    data["execution"].update(mode="batch_native", concurrency=4)
    config = directory / "run.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    return config, source_id


def installed_cli(
    directory: Path,
    *arguments: str,
    expected: int = 0,
    fixture: bool = True,
    configured: bool = False,
    credential: tuple[str, str] | None = None,
) -> dict[str, Any]:
    python = os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON", sys.executable)
    console = Path(python).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    assert console.is_file(), "required installed judgmentllm executable is unavailable"
    command = (
        [
            python,
            str(ROOT / "scripts" / "gemini_batch_fixture.py"),
            "configured-cli" if configured else "cli",
            str(directory),
            str(console),
        ]
        if fixture
        else [str(console)]
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP"}
    }
    env.update(HOME=str(directory), USERPROFILE=str(directory))
    if credential is not None:
        env[credential[0]] = credential[1]
    completed = subprocess.run(
        [*command, *arguments, "--json"],
        cwd=directory,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert completed.returncode == expected, (completed.stdout, completed.stderr)
    if expected == 73:
        assert not completed.stdout
        return {}
    assert len(completed.stdout.splitlines()) == 1
    envelope = json.loads(completed.stdout)
    assert envelope["schema_version"] == 1
    for line in completed.stderr.splitlines():
        assert json.loads(line)["event"] in {"progress", "diagnostic"}
    return envelope


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit_file(report: dict[str, Any], name: str) -> Path:
    (artifact,) = (
        f["artifact"] for f in report["manifest"]["files"] if f["name"] == name
    )
    return Path(report["manifest_path"]).parents[2] / artifact["relative_path"]


def exercise(
    directory: Path,
    model: str,
    scenario: str,
    *,
    effort: str | None = None,
    order: str = "together",
) -> dict[str, Any]:
    config, source_id = batch_config(directory, model, scenario)
    if effort is not None or order != "together":
        data = json.loads(config.read_bytes())
        data["prompt"]["output_order"] = order
        if effort is not None:
            data["generation"]["reasoning"] = {"effort": effort}
        config.write_text(json.dumps(data), encoding="utf-8")
    store = directory / "store"
    selection = ("--run", "001", "--store", str(store))
    service = Service(directory)
    mixed_developer_file = scenario == "independent_explanations"
    service.set("model", f"models/{model}")
    if mixed_developer_file:
        service.set("developer_wire", True)
    explanation = SCENARIOS[scenario][2]
    count = 1 if scenario.startswith("grouped") else 12

    prepared = installed_cli(
        directory,
        "batch",
        "prepare",
        "--enable-remote",
        "--config",
        str(config),
        *selection,
    )
    assert prepared["data"]["batch"]["accepted_jobs"] == 0
    assert not service.calls()
    goldens = [
        row["files"]
        for row in archive(PACKAGE / "native-previews.jsonl.gz.base64")
        if row["configuration_id"] == source_id
    ]
    payloads: list[bytes] = []
    groups: list[tuple[str, ...]] = []
    with open_prepared_run("001", store=store) as frozen:
        rubric = frozen.spec.rubric
        assert rubric is not None
        labels = {
            trait.trait_id: str(index % 3) for index, trait in enumerate(rubric.traits)
        }
        assert len(labels) == 12
        assert frozen.manifest.capabilities is None
        assert frozen.manifest.execution.cache_policy == "off"
        dependencies = list(frozen.iter_request_dependencies())
        assert len(dependencies) == count
        for dependency, golden in zip(dependencies, goldens, strict=True):
            group = dependency.request.trait_ids
            groups.append(group)
            rendered = frozen.render(dependency)
            assert isinstance(rendered, RenderedGeminiPromptV1)
            output = rendered.output_commitment
            assert output.scope.model == model
            assert output.selection.native_support == "unknown"
            assert output.selection.authority_kind == "qualification_probe"
            assert output.projection is not None
            body = json.loads(golden["00.payload.json"])
            assert body.pop("serviceTier") == "standard"
            assert set(body["generationConfig"]) == {
                "candidateCount",
                "maxOutputTokens",
                "responseMimeType",
                "responseJsonSchema",
            }
            if order == "together":
                assert rendered.text == golden["00.prompt.txt"]
                assert output.schema_text == golden["00.schema.json"]
                assert (
                    output.projection.format_fragment_text
                    == json.loads(golden["00.projection.json"])["format_fragment_text"]
                )
            else:
                body["contents"][0]["parts"][0]["text"] = rendered.text
                body["generationConfig"].update(
                    json.loads(output.projection.format_fragment_text)
                )
            if effort is not None:
                body["generationConfig"]["thinkingConfig"] = {
                    "thinkingLevel": effort.upper()
                }
            payloads.append(json.dumps(body, ensure_ascii=True).encode("utf-8"))
        assert [trait for group in groups for trait in group] == list(labels)

    # The ordinary CLI still requires its existing remote authorization.
    if scenario == "grouped_scores":
        denied = installed_cli(
            directory, "batch", "submit", *selection, expected=2, fixture=False
        )
        assert denied["error"]["category"] == "unsupported_capability"
        assert not service.calls()

    submitted = installed_cli(directory, "batch", "submit", *selection)
    assert submitted["data"]["batch"]["accepted_jobs"] == 1
    keys: list[str] = service.get("keys")
    # The separate synthetic service recorded the actual finalized upload bytes.
    upload = b"".join(
        b'{"key":"' + key.encode("ascii") + b'","request":' + payload + b"}\n"
        for key, payload in zip(keys, payloads, strict=True)
    )
    assert service.get("digest") == b64encode(bytes_digest(upload).encode()).decode()

    rows: list[dict[str, object]] = []
    for key, group in zip(keys, groups, strict=True):
        scores = [dict(trait_id=trait, category_label=labels[trait]) for trait in group]
        assessment = {"scores": scores}
        if order != "together":
            assessment["explanations"] = [
                {"trait_id": trait, "text": f"{EXPLANATION} ({trait})"}
                for trait in reversed(group)
            ]
        elif explanation:
            for score in scores:
                score["explanation"] = EXPLANATION
        parts: list[dict[str, object]] = [{"text": json.dumps(assessment)}]
        usage = {"promptTokenCount": 7, "candidatesTokenCount": 3}
        if effort is not None:
            parts.insert(0, {"thought": True, "text": "private_synthetic_thought"})
            usage["thoughtsTokenCount"] = 0
        rows.append(
            {
                "key": key,
                "response": {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": parts,
                            },
                        }
                    ],
                    "modelVersion": model,
                    "usageMetadata": usage,
                },
            }
        )
    result = "".join(json.dumps(row) + "\n" for row in reversed(rows))
    original_operations = None
    if mixed_developer_file:
        accepted = installed_cli(directory, "results", "provenance", *selection)["data"]
        original_operations = audit_file(accepted, "operations.jsonl").read_bytes()
        assert service.calls() == ["start", "finalize", "input", "create"]
        result = '{broken\n{"key":"foreign","response":{}}\n' + result
    service.set("result", result)
    installed_cli(directory, "batch", "status", *selection, "--refresh")
    partial_cut = None
    if count > 1:
        collected = installed_cli(
            directory,
            "batch",
            "collect",
            *selection,
            "--max-result-rows",
            "1",
            expected=3,
        )
        earlier = installed_cli(directory, "results", "provenance", *selection)["data"]
        previous_path = audit_file(earlier, "results.jsonl")
        partial_cut = (previous_path, previous_path.read_bytes())
        assert [row["trait_id"] for row in jsonl(previous_path)] == list(groups[-1])
        if mixed_developer_file:
            assert collected["data"]["collection"]["codes"] == [
                "file_digest_omitted",
                "row_malformed",
                "row_unknown_key",
            ]
            assert service.calls()[4:] == ["job", "job", "file", "media", "file", "job"]

    installed_cli(
        directory,
        "batch",
        "resume",
        *selection,
        expected=3 if mixed_developer_file else 0,
    )
    report = installed_cli(directory, "results", "provenance", *selection)["data"]
    assert service.calls().count("start") == service.calls().count("create") == 1
    if partial_cut is not None:
        previous_path, previous = partial_cut
        assert previous_path.read_bytes() == previous
    results = jsonl(audit_file(report, "results.jsonl"))
    members = jsonl(audit_file(report, "members.jsonl"))
    assert len(results) == 12
    assert len(members) == count
    if effort is None:
        assert all("output_commitment_sha256" not in m["preparation"] for m in members)
    evidence = {m["evidence"]["identity"]["attempt_id"]: m["evidence"] for m in members}
    assert len(evidence) == count
    if original_operations is not None:
        operations = audit_file(report, "operations.jsonl")
        assert operations.read_bytes() == original_operations
        (create,) = (
            operation["receipt"]
            for operation in jsonl(operations)
            if operation["intent"]["kind"] == "create"
        )
        assert (create["remote_id"], create["model"], create["input"]["file"]) == (
            JOB,
            f"models/{model}",
            INPUT,
        )
        assert create["input"]["sha256"] == bytes_digest(upload)
        (job,) = jsonl(audit_file(report, "jobs.jsonl"))
        assert (job["remote_id"], job["submission_id"]) == (JOB, create["instance_id"])
        controls = jsonl(audit_file(report, "controls.jsonl"))
        (eof,) = (
            fact["record"]
            for fact in controls
            if fact["record"].get("record_type") == "gemini_batch_eof_v1"
        )
        binding = eof["binding"]
        assert binding["name"] == OUTPUT and binding["size"] == len(result.encode())
        assert binding["create_sha256"] == bytes_digest(canonical_bytes(create))
        assert binding["submission_id"] == create["instance_id"]
        (status,) = (
            fact["record"]
            for fact in controls
            if fact["kind"] == "status"
            and fact["receipt_sha256"] == binding["status_sha256"]
        )
        assert (status["remote_id"], status["input_file"], status["output_file"]) == (
            JOB,
            INPUT,
            OUTPUT,
        )
        assert [row["key"] for row in eof["rows"]] == list(reversed(keys))
        assert {
            (member["identity"]["submission_id"], member["source_id"])
            for member in evidence.values()
        } == {(create["instance_id"], binding["source_id"])}
    for row in results:
        label = labels[row["trait_id"]]
        assert row["item_id"] == "essay_demo_001" and row["run_id"] == "001"
        assert row["status"] == "complete" and row["model"] == model
        assert row["category_label"] == label and row["numeric_category_value"] == int(
            label
        )
        assert [
            (level["label"], level["numeric_value"]) for level in row["resolved_levels"]
        ] == [("0", 0), ("1", 1), ("2", 2)]
        expected_explanation = EXPLANATION if explanation else None
        if order != "together":
            expected_explanation = f"{EXPLANATION} ({row['trait_id']})"
        assert row.get("explanation") == expected_explanation
        assert row.get("probabilities") is None and row.get("expected_value") is None
        assert (
            evidence[row["attempt_id"]]["identity"]["request_uid"] == row["request_uid"]
        )
    assert {row["trait_id"] for row in results} == set(labels)
    assert all(
        member["usage"]["reasoning_tokens"] == (0 if effort is not None else None)
        for member in evidence.values()
    )
    if effort is not None:
        assert all(
            b"private_synthetic_thought" not in artifact.read_bytes()
            for artifact in store.rglob("*")
            if artifact.is_file()
        )
    assert (
        sum(member["usage"]["input_tokens"] for member in evidence.values())
        == 7 * count
    )
    assert (
        sum(member["usage"]["output_tokens"] for member in evidence.values())
        == 3 * count
    )
    if scenario == "grouped_explanations" and model == MODELS[0]:
        changed = json.loads(config.read_text(encoding="utf-8"))
        changed["model"] = MODELS[1]
        config.write_text(json.dumps(changed), encoding="utf-8")
        calls = service.calls()
        rejected = installed_cli(directory, "batch", "resume", *selection, expected=1)
        assert rejected["error"]["category"] == "execution"
        assert service.calls() == calls
    return report


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("scenario", SCORING)
def test_public_native_batch_study(tmp_path: Path, model: str, scenario: str) -> None:
    exercise(tmp_path, model, scenario)


def test_native_study_validate_plan_and_local_seal(tmp_path: Path) -> None:
    config, _ = batch_config(tmp_path, MODELS[0], "independent_explanations")
    store = tmp_path / "store"
    validated, _ = control(["validate", "--config", str(config)])
    assert validated["data"]["valid"]
    plan, _ = control(["plan", "--config", str(config)])
    assert plan["data"]["requests"] == plan["data"]["logical_tasks"] == 12
    control(
        [
            "batch",
            "prepare",
            "--config",
            str(config),
            "--store",
            str(store),
            "--run",
            "001",
        ]
    )
    with open_prepared_run("001", store=store) as prepared:
        assert prepared.manifest.schema_version == 20
        rendered = prepared.render(next(prepared.iter_request_dependencies()))
        assert isinstance(rendered, RenderedGeminiPromptV1)
        assert rendered.output_commitment.projection is not None


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        (None, "model", "gemini-3.8-flash-latest"),
        (None, "strict_capabilities", True),
        (
            "prompt",
            "native_mechanism",
            "gemini.generate_content.response_schema",
        ),
        ("execution", "grouping", "auto"),
        ("generation", "temperature", 0),
        ("generation", "top_p", 0.5),
        ("generation", "reasoning", {"effort": "none"}),
        ("generation", "reasoning", {"effort": "xhigh"}),
        ("generation", "reasoning", {"effort": "max"}),
        ("generation", "reasoning", {"effort": "low", "mode": "adaptive"}),
        ("generation", "reasoning", {"mode": "standard"}),
    ],
)
def test_native_study_rejects_unadmitted_intent_before_store(
    tmp_path: Path, section: str | None, field: str, value: object
) -> None:
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_explanations")
    data = json.loads(config.read_text(encoding="utf-8"))
    target = data if section is None else data[section]
    target[field] = value
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    error, _ = control(
        [
            "batch",
            "prepare",
            "--enable-remote",
            "--config",
            str(config),
            "--store",
            str(store),
        ],
        2,
    )
    assert error["error"]["category"] == "validation"
    assert not store.exists()


@pytest.mark.r_interop
def test_r_consumes_native_study_exports(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required local Rscript is unavailable"
    report = exercise(
        tmp_path,
        MODELS[1],
        "grouped_explanations",
        effort="medium",
        order="explanations_first",
    )
    consumed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(TRUE)
            records <- function(path) lapply(readLines(path, encoding = "UTF-8"),
              jsonlite::fromJSON, simplifyVector = FALSE)
            rows <- records(args[[1L]])
            tab <- read.csv(args[[2L]], colClasses = "character", na.strings = "NA")
            members <- records(args[[3L]])
            stopifnot(length(rows) == 12L, nrow(tab) == 12L, length(members) == 1L)
            digest <- members[[1L]]$preparation$output_commitment_sha256
            stopifnot(is.character(digest), grepl("^[0-9a-f]{64}$", digest))
            evidence <- members[[1L]]$evidence
            stopifnot(evidence$usage$input_tokens == 7L, evidence$usage$output_tokens == 3L,
              evidence$usage$reasoning_tokens == 0L,
              is.null(evidence$usage$reported_cost), length(unique(tab$trait_id)) == 12L)
            for (row in rows) {
              i <- which(tab$task_id == row$task_id)
              stopifnot(length(i) == 1L, row$run_id == "001", tab$run_id[[i]] == "001",
                row$item_id == "essay_demo_001", row$model == "gemini-3.8-flash",
                row$mode == "batch_native", row$status == "complete",
                identical(row$category_label, tab$category_label[[i]]),
                identical(row$numeric_category_value, as.numeric(tab$numeric_category_value[[i]])),
                identical(vapply(row$resolved_levels, `[[`, character(1L), "label"), c("0", "1", "2")),
                identical(vapply(row$resolved_levels, `[[`, numeric(1L), "numeric_value"), c(0, 1, 2)),
                identical(jsonlite::fromJSON(tab$resolved_levels_json[[i]], simplifyVector = FALSE),
                  row$resolved_levels), identical(row$explanation, tab$explanation[[i]]),
                identical(row$attempt_id, evidence$identity$attempt_id),
                identical(row$request_uid, evidence$identity$request_uid),
                is.null(row$probabilities), is.na(tab$probabilities_json[[i]]),
                is.null(row$expected_value), is.na(tab$expected_value[[i]]))
            }
            """,
            *(
                str(audit_file(report, name))
                for name in ("results.jsonl", "results_r.csv", "members.jsonl")
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert consumed.returncode == 0, (consumed.stdout, consumed.stderr)
