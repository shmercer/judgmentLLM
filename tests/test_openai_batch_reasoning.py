"""Offline reasoning on the exact OpenAI Responses native Batch routes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from openai_batch_fixture import Service
from test_openai_comparative_batch_cli import CAP, MODELS, study_config
from test_openai_lifecycle import envelope
from test_openai_responses_batch_study import MECHANISM, PACKAGE, approval, cli
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm import get_batch_crosswalk, prepare_batch, validate_inputs
from judgmentllm.assessment_errors import AssessmentOutputError
from judgmentllm.config import load_run_spec, validate_run_spec
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import (
    PreparedOpenAIBatchRequest,
    batch_context,
    require_openai_batch,
)
from judgmentllm.output_contracts import (
    PairwiseOutputContract,
    validate_pairwise_contract_output,
    validate_rubric_contract_output,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import iter_verified_batch_shards, reconstruct
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
CONDITION = "all_12_score_explanation"


def direct_config(model: str) -> dict[str, Any]:
    slug = model.replace("-", "_").replace(".", "_")
    config = PACKAGE / "sources/rubric/configs" / f"{slug}__{CONDITION}.yaml"
    data = load_run_spec(config).model_dump(mode="json")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"]["mode"] = "batch_native"
    return data | {"capture": "full", "generation": {"max_output_tokens": 8192}}


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_reasoning_preparation(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
    comparative: bool,
) -> None:
    config = study_config(model) if comparative else direct_config(model)
    scenario = "cj" if comparative else "grouped_explanations"
    archives = {
        row["prompt_sha256"]: row["files"]
        for row in archived_previews[1]
        if (row["model"], row["scenario"], row["tier"]) == (model, scenario, "default")
    }
    baseline_tasks: list[tuple[str, ...]] = []
    identities: list[tuple[str, str, str, str]] = []
    cases: tuple[tuple[str, dict[str, str]], ...] = (
        ("omitted", {}),
        *((effort, {"effort": effort}) for effort in EFFORTS),
        ("standard", {"mode": "standard"}),
        ("pro", {"effort": "high", "mode": "pro"}),
    )
    for name, requested in cases:
        generation = config["generation"].copy()
        if requested:
            generation["reasoning"] = requested
        spec = validate_run_spec(config | {"generation": generation})
        adapter = OpenAIBatchAdapter(batch_context(spec))
        store = tmp_path / name
        status = prepare_batch(spec, store=store, run_id="001")
        assert status.batch.accepted_jobs == 0
        with open_prepared_run(
            "001", store=store, capability_resolver=adapter.capabilities
        ) as prepared:
            manifest = prepared.manifest
            assert isinstance(manifest, ExecutableRunManifestV13)
            assert manifest.native_comparative is comparative
            assert manifest.generation.model_dump(mode="json")["settings"] == generation
            assert status.source_manifest_sha256 == prepared.manifest_sha256
            ((shard, members),) = iter_verified_batch_shards(
                prepared.repository, manifest
            )
            assert len(members) == len(archives)
            upload = prepared.store.read(shard.input)
            identities.append(
                (
                    manifest.generation.requested_sha256,
                    members[0].request_uid,
                    members[0].attempt_id,
                    shard.input.sha256,
                )
            )
            for member, line in zip(
                members, upload.splitlines(keepends=True), strict=True
            ):
                _, wire = reconstruct(prepared, adapter, member)
                assert isinstance(wire, PreparedOpenAIBatchRequest)
                output = wire.output_commitment
                assert output.selection.mechanism == MECHANISM
                assert output.selection.native_support == "unknown"
                archive = archives[member.prompt.sha256]
                assert output.schema_text == archive["00.schema.json"]
                assert output.projection is not None
                assert output.projection.model_dump(mode="json") == json.loads(
                    archive["00.projection.json"]
                )
                fields = b',"prompt_cache_options":{"mode":"explicit"}'
                policy = output.reasoning_policy
                if requested:
                    assert policy is not None
                    assert (policy.provider, policy.endpoint, policy.model) == (
                        "openai",
                        "responses",
                        model,
                    )
                    assert policy.requested.model_dump(mode="json") == requested
                    caps = policy.capabilities
                    assert manifest.generation.capabilities is not None
                    assert caps == manifest.generation.capabilities.reasoning
                    assert caps.efforts == EFFORTS
                    assert caps.documented_default_effort == "medium"
                    assert caps.sdk_version == "3.42.1"
                    assert (
                        caps.api_effort_field
                        == caps.sdk_effort_field
                        == "reasoning.effort"
                    )
                    fields += (
                        b',"reasoning":'
                        + json.dumps(requested, separators=(",", ":")).encode()
                    )
                    assert wire.task_ids == baseline_tasks[member.position]
                else:
                    assert policy is None
                    assert "reasoning_policy" not in output.model_dump(mode="json")
                    baseline_tasks.append(wire.task_ids)
                expected = (
                    archive["00.payload.json"]
                    .encode()
                    .replace(b',"store":false', fields + b',"store":false', 1)
                )
                assert prepared.store.read(member.payload) == wire.payload == expected
                assert json.loads(line) == {
                    "custom_id": member.member_key,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": json.loads(expected),
                }
                assert line.endswith(b',"body":' + expected + b"}\n")
                assert bytes_digest(line) == member.row_sha256
                if member.position == 0 and name in {"none", "medium", "high"}:
                    assert_screened_response(
                        member.member_key,
                        wire,
                        {"none": None, "medium": 0, "high": 3}[name],
                    )
        if comparative:
            crosswalk = get_batch_crosswalk("001", store=store)
            assert crosswalk.source_manifest_sha256 == status.source_manifest_sha256
            assert [row.task_id for row in crosswalk.rows] == [
                task for (task,) in baseline_tasks
            ]
            assert [row.member_key for row in crosswalk.rows] == [
                m.member_key for m in members
            ]
    for values in zip(*identities, strict=True):
        assert len(set(values)) == len(cases)


def assert_screened_response(
    member_key: str, wire: PreparedOpenAIBatchRequest, reasoning_tokens: int | None
) -> None:
    from judgmentllm.providers.openai_batch_response import parse, screen_result

    explanation = "The topic sentence identifies the argument."
    contract = wire.output_commitment.contract
    assessment: dict[str, Any]
    if isinstance(contract, PairwiseOutputContract):
        assert not contract.allow_ties and not contract.explanations
        assessment = {"winner_id": "essay_01"}
        for extra in ({"tie": True}, {"explanation": explanation}):
            with pytest.raises(AssessmentOutputError, match="invalid pairwise"):
                validate_pairwise_contract_output(assessment | extra, contract)
    else:
        assessment = {
            "scores": [
                {
                    "trait_id": trait.trait_id,
                    "category_label": trait.levels[0].label,
                    "explanation": explanation,
                }
                for trait in contract.traits
            ]
        }
    usage: dict[str, Any] = {"input_tokens": 7, "output_tokens": 11, "total_tokens": 18}
    if reasoning_tokens is not None:
        usage["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    body = envelope("responses", json.dumps(assessment))
    body.update(model=wire.model, usage=usage)
    body["output"].insert(
        0,
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "synthetic-private-summary"}],
            "encrypted_content": "synthetic-private-ciphertext",
        },
    )
    row = {"custom_id": member_key, "response": {"status_code": 200, "body": body}}
    screened = screen_result(json.dumps(row).encode(), {member_key: wire}, "responses")
    assert screened is not None
    _, response, reported, retained, exact = screened
    assert not exact
    assert b"synthetic-private-" not in retained + response.raw
    assert response.evidence is not None and not response.evidence.reasoning
    assert (
        reported.output_tokens,
        reported.total_tokens,
        reported.reasoning_tokens,
    ) == (11, 18, reasoning_tokens)
    parsed = parse(response).output
    assert parsed == assessment
    if isinstance(contract, PairwiseOutputContract):
        winner = validate_pairwise_contract_output(parsed, contract)
        assert winner.winner_id == contract.pair.presented_order[0]
        assert not winner.tie and winner.explanation is None
    else:
        scores = validate_rubric_contract_output(parsed, contract).scores
        assert all(score.explanation == explanation for score in scores)


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_incompatible_reasoning_fails_preparation(
    tmp_path: Path, comparative: bool
) -> None:
    data = study_config(MODELS[0]) if comparative else direct_config(MODELS[0])
    for reasoning, field in (
        ({"effort": "minimal"}, "effort"),
        ({"mode": "adaptive"}, "mode"),
    ):
        spec = validate_run_spec(data | {"generation": {"reasoning": reasoning}})
        report = validate_inputs(spec)
        assert not report.valid
        assert [
            issue.field for issue in report.issues if issue.severity == "error"
        ] == [f"generation.reasoning.{field}"]
        with pytest.raises(LifecycleError):
            prepare_batch(spec, store=tmp_path, run_id="001")
    for sampling in ({"temperature": 0}, {"top_p": 1}):
        effort = "none" if comparative else "medium"
        spec = validate_run_spec(
            data | {"generation": {"reasoning": {"effort": effort}, **sampling}}
        )
        if comparative:
            with pytest.raises(
                ValueError, match=r"generation\.temperature.*generation\.top_p"
            ):
                require_openai_batch(spec)
        else:
            report = validate_inputs(spec)
            assert not report.valid
            assert any(
                issue.field == "generation.temperature/top_p" for issue in report.issues
            )
        with pytest.raises(LifecycleError):
            prepare_batch(spec, store=tmp_path, run_id="001")
    with ReadOnlyRepository(tmp_path) as repo:
        assert repo.connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_reasoning_stays_outside_study_admission(
    tmp_path: Path, comparative: bool
) -> None:
    model = MODELS[0]
    data = study_config(model) if comparative else direct_config(model)
    data["generation"]["reasoning"] = {"effort": "medium"}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    service = Service(tmp_path / "service.sqlite")
    prepared = cli(
        tmp_path,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(config),
        study=True,
        keyring=True,
    )
    seal = prepared["source_manifest_sha256"]
    # Direct study control revalidates sources with the existing execution capabilities.
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *selection,
        *approval(
            seal,
            members=13,
            input_bytes=1_000_000,
            tokens=CAP if comparative else 8192,
            selector="provider=openai" if comparative else "OPENAI_API_KEY",
        ),
        study=True,
        keyring=True,
        exit_code=2 if comparative else 1,
        error_category="unsupported_capability" if comparative else "execution",
        error_message="OpenAI native comparative Batch remote controls are disabled"
        if comparative
        else "durable run integrity or storage operation failed",
    )
    assert service.events() == []
