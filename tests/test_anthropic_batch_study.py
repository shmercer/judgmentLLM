"""Issue #39 rubric commitments through the offline Anthropic Batch CLI and SDK."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import pytest

from judgmentllm.anthropic_batch_transport import (
    BATCH_PATH,
    PreparedAnthropicBatchRequest,
)
from judgmentllm.batch_models import AnthropicBatchShardV1
from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.native_batch import rows
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import members_for, reconstruct
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.study.definitions import SCENARIOS, configuration
from judgmentllm.study.sources import archive
from scripts.anthropic_batch_fixture import SECRET, Service

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples" / "study-native"
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")
CONDITIONS = (
    "grouped_scores",
    "grouped_explanations",
    "independent_scores",
    "independent_explanations",
)
EXPLANATION = "The synthetic essay supports this score."


def _cli(
    directory: Path,
    *args: str,
    expected: int = 0,
    fixture: Literal["cli", "ordinary-cli", "historical-prepare-cli"] | None = None,
) -> dict[str, Any]:
    python = sys.executable
    if not fixture:
        python = os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON", python)
    console = Path(python).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    assert console.is_file()
    command = [str(console)]
    if fixture:
        command = [
            sys.executable,
            str(ROOT / "scripts" / "anthropic_batch_fixture.py"),
            fixture,
            str(directory),
            str(console) if os.name != "nt" else "-",
        ]
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP"}
    }
    env.update(HOME=str(directory), USERPROFILE=str(directory), PYTHONUTF8="1")
    if fixture == "ordinary-cli":
        env["ANTHROPIC_API_KEY"] = SECRET
    process = subprocess.run(
        [*command, *args, "--json"],
        cwd=directory,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert process.returncode == expected, (process.stdout, process.stderr)
    envelope, end = json.JSONDecoder().raw_decode(process.stdout)
    assert process.stdout[end:] == "\n"
    ControlEnvelope.model_validate(envelope)
    for line in process.stderr.splitlines():
        diagnostic = json.loads(line)
        assert diagnostic["event"] in {"progress", "diagnostic"}
        assert diagnostic["schema_version"] == 1
    return envelope


def _audit_file(report: dict[str, Any], name: str) -> Path:
    (artifact,) = (
        f["artifact"] for f in report["manifest"]["files"] if f["name"] == name
    )
    return Path(report["manifest_path"]).parents[2] / artifact["relative_path"]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _exercise(
    directory: Path,
    model: str,
    condition: str,
    *,
    malformed: bool = False,
    minimal: bool = False,
) -> dict[str, Any]:
    source_id, original = configuration(
        PACKAGE, "anthropic", model, condition, "standard_only"
    )
    config = original.model_dump(mode="json", exclude_none=True)
    del config["account_scope"], config["execution"]["tier"]
    config["strict_capabilities"] = False
    config["execution"]["mode"] = "batch_native"
    if minimal:
        config["capture"] = "minimal"
    config_path = directory / "run.json"
    config_path.write_bytes(canonical_bytes(config))
    store = directory / "store"
    select = ("--run", "001", "--store", str(store))
    from_config = ("--config", str(config_path))
    service = Service(directory / "service.sqlite")
    count = 1 if condition.startswith("grouped") else 12
    _, cap, explanations, _ = SCENARIOS[condition]
    originals = [
        row
        for row in archive(PACKAGE / "native-previews.jsonl.gz.base64")
        if row["configuration_id"] == source_id
    ]
    assert len(originals) == count

    assert original.rubric is not None
    preview = _cli(
        directory,
        "templates",
        "preview",
        *from_config,
        "--item-id",
        "essay_demo_001",
        "--trait",
        original.rubric.traits[0].trait_id,
    )["data"]
    assert preview["text"] == originals[0]["files"]["00.prompt.txt"]
    assert preview["output_commitment"]["projection"]["scope"]["model"] == model
    prepared = _cli(
        directory,
        "batch",
        "prepare",
        *from_config,
        *select,
        fixture="historical-prepare-cli",
    )
    assert prepared["data"]["batch"]["accepted_jobs"] == 0
    assert not service.events()

    payloads: list[dict[str, Any]] = []
    task_ids: dict[str, str] = {}
    attempts: dict[str, str] = {}
    trait_groups: list[tuple[str, ...]] = []
    with open_prepared_run("001", store=store) as frozen:
        manifest = frozen.manifest
        assert isinstance(manifest, ExecutableRunManifestV14)
        context = manifest.batch_context
        assert context.model == model and context.api_version == "2026-10-21"
        assert manifest.execution.cache_policy == "off"
        assert manifest.batch_member_count == count
        (shard,) = rows(
            frozen.repository, "batch_preparations", "001", AnthropicBatchShardV1
        )
        assert shard.context == context
        if minimal:
            assert shard.input.relative_path is None
        else:
            assert bytes_digest(frozen.store.read(shard.input)) == shard.input.sha256
        rubric = frozen.spec.rubric
        assert rubric is not None
        labels = {
            trait.trait_id: str(index % 3) for index, trait in enumerate(rubric.traits)
        }
        adapter = AnthropicBatchAdapter(context)
        for member, historical in zip(
            members_for(frozen, shard.shard_id), originals, strict=True
        ):
            dependency, wire = reconstruct(frozen, adapter, member)
            assert isinstance(wire, PreparedAnthropicBatchRequest)
            output = wire.output_commitment
            files = historical["files"]
            assert output.scope.model == model
            assert output.selection.kind == "qualification_probe"
            assert output.selection.native_support == "unknown"
            assert output.repetition == "omit" and output.reasoning_policy is None
            assert member.prompt.sha256 == historical["prompt_sha256"]
            assert output.schema_sha256 == historical["schema_sha256"]
            assert output.schema_text == files["00.schema.json"]
            assert output.projection is not None
            assert (
                canonical_bytes(output.projection).decode()
                == files["00.projection.json"]
            )
            assert wire.payload == files["00.payload.json"].encode()
            if minimal:
                assert member.prompt.relative_path is None
                assert member.payload.relative_path is None
            else:
                assert wire.payload == frozen.store.read(member.payload)
            assert wire.payload_sha256 == historical["payload_sha256"]
            params = json.loads(wire.payload)
            assert set(params) == {
                "max_tokens",
                "messages",
                "model",
                "output_config",
                "service_tier",
                "stream",
            }
            assert params["model"] == model and params["max_tokens"] == cap
            assert params["messages"] == [
                {"role": "user", "content": files["00.prompt.txt"]}
            ]
            output_config = params["output_config"]
            assert set(output_config) == {"format"}
            assert output_config["format"]["type"] == "json_schema"
            schemas = output_config["format"]["schema"]["properties"]["scores"][
                "items"
            ]["anyOf"]
            group = dependency.request.trait_ids
            assert [s["properties"]["trait_id"]["enum"][0] for s in schemas] == list(
                group
            )
            for schema in schemas:
                assert schema["properties"]["category_label"]["enum"] == ["0", "1", "2"]
                assert ("explanation" in schema["required"]) == explanations
                assert ("explanation" in schema["properties"]) == explanations
            trait_groups.append(group)
            payloads.append({"custom_id": member.member_key, "params": params})
            for task in dependency.request.tasks:
                task_ids[task.trait_id] = task.task_id
                attempts[task.trait_id] = member.attempt_id
        assert [trait for group in trait_groups for trait in group] == list(labels)

    if condition == "grouped_scores" and model == MODELS[0]:
        for action in (
            ("batch", "submit"),
            ("batch", "status", "--refresh"),
            ("batch", "collect"),
            ("batch", "collect", "--wait"),
            ("batch", "resume"),
            ("runs", "resume"),
            ("batch", "cancel"),
        ):
            denied = _cli(directory, *action, *select, expected=2)
            assert denied["error"]["category"] == "unsupported_capability"
        assert not service.events()
    fixture = "ordinary-cli" if model == MODELS[1] else "cli"
    submitted = _cli(directory, "batch", "submit", *select, fixture=fixture)
    assert submitted["data"]["batch"]["accepted_jobs"] == 1
    if model == MODELS[0]:
        assert submitted["data"].get("create_receipt") is None
    assert bytes_digest(service.body()) == shard.input.sha256
    assert json.loads(service.body())["requests"] == payloads

    overrides: dict[str, str] = {}
    for index, (member, group) in enumerate(zip(payloads, trait_groups, strict=True)):
        scores: list[dict[str, object]] = [
            {"trait_id": trait, "category_label": labels[trait]} for trait in group
        ]
        if explanations:
            for score in scores:
                score["explanation"] = EXPLANATION
        if malformed and index == 0:
            scores[0]["category_label"] = int(labels[group[0]])
        result = service.result(1, model, index, False)
        result["message"]["content"][0]["text"] = json.dumps({"scores": scores})
        overrides[str(count - 1 - index)] = json.dumps(
            {"custom_id": member["custom_id"], "result": result}
        )
    service.set("wire_overrides", overrides)
    _cli(directory, "batch", "status", "--refresh", *select, fixture=fixture)
    partial_cut = None
    if count > 1:
        _cli(
            directory,
            "batch",
            "collect",
            *select,
            "--max-result-rows",
            "1",
            fixture=fixture,
            expected=3,
        )
        cut = _cli(directory, "results", "provenance", *select)["data"]
        partial = _audit_file(cut, "results.jsonl")
        partial_cut = partial, partial.read_bytes()
        assert [row["trait_id"] for row in _jsonl(partial)] == list(trait_groups[-1])

    resumed = _cli(directory, "batch", "resume", *select, fixture=fixture)
    assert resumed["data"]["batch"]["accepted_jobs"] == 1
    assert [(verb, path) for verb, path in service.events() if verb == "POST"] == [
        ("POST", BATCH_PATH)
    ]
    if partial_cut is not None:
        partial, old_bytes = partial_cut
        assert partial.read_bytes() == old_bytes
    report = _cli(directory, "results", "provenance", *select)["data"]
    results = _jsonl(_audit_file(report, "results.jsonl"))
    members = _jsonl(_audit_file(report, "members.jsonl"))
    assert len(results) == len(labels) == 12
    assert len(members) == count
    for member in members:
        evidence = member["evidence"]
        assert evidence["provider_result"] == "succeeded"
        usage = evidence["usage"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (7, 3)
        assert usage["reported_cost"] is None
    assert len({m["evidence"]["identity"]["observation_id"] for m in members}) == count
    for row in results:
        trait = row["trait_id"]
        assert row["item_id"] == "essay_demo_001" and row["run_id"] == "001"
        assert row["model"] == model and row["mode"] == "batch_native"
        assert (
            row["task_id"] == task_ids[trait] and row["attempt_id"] == attempts[trait]
        )
        assert row["manifest_sha256"]
        assert (
            bool(row["prompt_path"]) == bool(row["raw_response_path"]) == (not minimal)
        )
        assert [
            (level["label"], level["numeric_value"]) for level in row["resolved_levels"]
        ] == [("0", 0), ("1", 1), ("2", 2)]
        assert row["probabilities"] is None and row["expected_value"] is None
        if malformed and trait == trait_groups[0][0]:
            assert row["status"] == "invalid"
            assert (
                row["category_label"] is None and row["numeric_category_value"] is None
            )
        else:
            assert row["status"] == "complete"
            assert row["category_label"] == labels[trait]
            assert row["numeric_category_value"] == int(labels[trait])
            assert row["explanation"] == (EXPLANATION if explanations else None)
    return report


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_study_native_batch(tmp_path: Path, model: str, condition: str) -> None:
    _exercise(tmp_path, model, condition)


def test_native_batch_keeps_valid_traits_when_one_category_is_numeric(
    tmp_path: Path,
) -> None:
    _exercise(tmp_path, MODELS[1], "grouped_explanations", malformed=True, minimal=True)


@pytest.mark.r_interop
def test_study_native_batch_r(tmp_path: Path) -> None:
    report = _exercise(tmp_path, MODELS[0], "grouped_explanations")
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
args <- commandArgs(trailingOnly = TRUE)
rows <- lapply(readLines(args[[1]], encoding = "UTF-8"), jsonlite::fromJSON,
               simplifyVector = FALSE)
csv <- read.csv(args[[2]], colClasses = "character", na.strings = "NA")
stopifnot(length(rows) == 12L, nrow(csv) == 12L,
          identical(csv$run_id, rep("001", 12L)),
          length(unique(csv$attempt_id)) == 1L,
          identical(csv$task_id, vapply(rows, function(row) row$task_id, character(1L))))
for (i in seq_along(rows)) {
  row <- rows[[i]]
  stopifnot(identical(row$category_label, csv$category_label[[i]]),
            row$numeric_category_value == as.numeric(csv$numeric_category_value[[i]]),
            identical(vapply(row$resolved_levels, function(x) x$label, character(1L)),
                      c("0", "1", "2")),
            identical(vapply(row$resolved_levels, function(x) x$numeric_value, numeric(1L)),
                      c(0, 1, 2)),
            is.null(row$probabilities), is.null(row$expected_value),
            nzchar(row$manifest_sha256), nzchar(row$raw_response_path))
}
""",
            str(_audit_file(report, "results.jsonl")),
            str(_audit_file(report, "results_r.csv")),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
