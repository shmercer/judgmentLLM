"""Offline reasoning on the exact OpenAI Responses native Batch routes."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from openai_batch_fixture import Service
from test_openai_comparative_batch_cli import (
    CAP,
    CONSENT,
    MODELS,
    SPEND_LIMIT,
    budget_packet,
    issue_budget,
    study_config,
)
from test_openai_lifecycle import envelope
from test_openai_responses_batch_study import (
    ITEM,
    MECHANISM,
    PACKAGE,
    approval,
    cli,
    companion,
    records,
)
from test_openai_responses_batch_study import archived_previews as archived_previews
from test_prepared_request_preview import _terra_spec  # pyright: ignore[reportPrivateUsage]

from judgmentllm import get_batch_crosswalk, prepare_batch, validate_inputs
from judgmentllm.assessment_errors import AssessmentOutputError
from judgmentllm.batch_models import OpenAIBatchShardV1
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
from judgmentllm.persistence.artifacts import ArtifactStore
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
@pytest.mark.parametrize("lost", ["lose_upload_ack", "lose_create_ack"])
def test_installed_comparative_submit_stops_on_uncertain_acceptance(
    tmp_path: Path,
    lost: str,
) -> None:
    pytest.importorskip("secretstorage")
    data = study_config(MODELS[0])
    data["generation"]["reasoning"] = {"effort": "high", "mode": "pro"}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    service = Service(tmp_path / "service.sqlite")
    invoke = partial(cli, tmp_path, "batch", study=True, keyring=True)
    prepared = invoke("prepare", *selection, "--config", str(config))
    seal = prepared["source_manifest_sha256"]
    sealed = (*selection, "--openai-keyring-seal", seal)
    expiry = datetime(2500, 1, 1, tzinfo=UTC)
    issue_budget(service, budget_packet(store, expiry, CAP))
    approve = partial(
        invoke,
        "approve-openai-submit",
        *selection,
        *approval(
            seal,
            members=13,
            input_bytes=1_000_000,
            tokens=CAP,
            selector="provider=openai",
            expires_at=expiry,
        ),
        *CONSENT,
        *SPEND_LIMIT,
    )
    approve()
    service.configure(store, load_run_spec(config))
    service.set(lost, True)
    status = invoke("submit", *sealed, exit_code=3)
    assert status["batch"]["accepted_jobs"] == 0
    assert status["batch"]["unresolved_operations"] == 1
    before = service.events()
    assert [path for method, path in before if method == "POST"] == (
        ["/v1/files", "/v1/batches"] if lost == "lose_create_ack" else ["/v1/files"]
    )
    for op in ("submit", "collect", "resume"):
        invoke(op, *sealed, exit_code=2, error_category="validation")
    approve(exit_code=2, error_category="validation")
    assert service.events() == before


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.parametrize("sampling", [{"temperature": 0.2}, {"top_p": 0.9}])
def test_installed_direct_study_refuses_sampling(
    tmp_path: Path, sampling: dict[str, float]
) -> None:
    data = direct_config(MODELS[0])
    data["generation"].update(reasoning={"effort": "none"}, **sampling)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    scope = ("--run", "001", "--store", str(store))
    prepared = cli(tmp_path, "batch", "prepare", *scope, "--config", str(config))
    seal = prepared["source_manifest_sha256"]
    service = Service(tmp_path / "service.sqlite")
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *scope,
        *approval(seal, input_bytes=1_000_000, tokens=8192),
        study=True,
        exit_code=2,
        error_category="validation",
        error_message="OpenAI study Batch has unapproved generation controls",
    )
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        "--openai-study-seal",
        seal,
        study=True,
        exit_code=2,
    )
    assert service.events() == []


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.parametrize(
    "model,grouping,reasoning",
    [
        ("gpt-6-luna", "grouped", {"effort": "medium"}),
        ("gpt-6.1-terra", "independent", {"effort": "high", "mode": "pro"}),
    ],
    ids=["luna-grouped-medium", "terra-independent-high-pro"],
)
def test_installed_recovers_approved_direct_reasoning(
    tmp_path: Path, model: str, grouping: str, reasoning: dict[str, str]
) -> None:
    data = _terra_spec(tmp_path).model_dump(mode="json")
    data["model"] = model
    data["execution"]["grouping"] = grouping
    data["generation"]["reasoning"] = reasoning
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    spec = load_run_spec(config)
    assert spec.rubric is not None
    traits = [trait.trait_id for trait in spec.rubric.traits]
    groups = [traits] if grouping == "grouped" else [[trait] for trait in traits]
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    scope = ("--run", "001", "--store", str(store))
    prepared = cli(tmp_path, "batch", "prepare", *scope, "--config", str(config))
    seal = prepared["source_manifest_sha256"]
    sealed = (*scope, "--openai-study-seal", seal)
    with ReadOnlyRepository(store) as repo:
        run = repo.run_directory("001")
        (row,) = repo.connection.execute("SELECT record_json FROM batch_preparations")
        shard = OpenAIBatchShardV1.model_validate_json(row[0])
        original_upload = ArtifactStore(run, create=False).read(shard.input)
    assert shard.member_count == len(groups)
    service = Service(tmp_path / "service.sqlite")
    service.configure(store, spec)
    with service.connect() as db:
        for key, value in db.execute("SELECT member,text FROM outputs").fetchall():
            scores = json.loads(value)["scores"]
            explanations = [
                {"trait_id": score["trait_id"], "text": score.pop("explanation")}
                for score in scores
            ]
            db.execute(
                "UPDATE outputs SET text=? WHERE member=?",
                (json.dumps({"explanations": explanations, "scores": scores}), key),
            )

    study = partial(cli, tmp_path, "batch", study=True)
    approve = partial(study, "approve-openai-submit", *scope)
    approved_limits = partial(
        approval,
        seal,
        members=len(groups),
        input_bytes=len(original_upload),
        tokens=8192,
    )
    for limits in (
        approval("0" * 64),
        approved_limits(input_bytes=len(original_upload) - 1),
        approved_limits(tokens=8191),
    ):
        approve(*limits, exit_code=2, error_category="validation")
    assert service.events() == []
    approve(*approved_limits())
    omitted = tmp_path / "omitted.json"
    omitted.write_text(
        json.dumps(data | {"generation": {"max_output_tokens": 8192}}), encoding="utf-8"
    )
    study(
        "submit",
        *sealed,
        "--config",
        str(omitted),
        exit_code=1,
        error_category="execution",
    )
    study(
        "submit",
        *sealed,
        "--max-result-rows",
        "129",
        exit_code=2,
        error_category="validation",
    )
    assert service.events() == [("LOOKUP", "openai")]

    study("submit", *sealed, cut="create_receipt", exit_code=77)
    receipts = {
        path: path.read_bytes() for path in (run / "batch/operations").glob("*.json")
    }
    assert {json.loads(raw)["remote_id"] for raw in receipts.values()} == {
        "file-input_1",
        "batch_1",
    }
    assert cli(tmp_path, "batch", "status", *scope)["batch"]["accepted_jobs"] == 0
    before = service.events()
    study(
        "resume",
        *sealed,
        key="synthetic-replacement-key",
        exit_code=2,
        error_category="validation",
        error_message="OpenAI study Batch credential differs from its approval",
    )
    assert service.events() == [*before, ("LOOKUP", "openai")]

    recovered = study("status", *sealed, "--refresh")
    assert recovered["batch"]["accepted_jobs"] == 1
    assert recovered["source_manifest_sha256"] == seal
    study("resume", *sealed, exit_code=3)
    completed = study("resume", *sealed)
    assert completed["batch"]["accepted_jobs"] == 1
    assert not completed["batch"]["recovery_required"]
    replayed = study("submit", *sealed)
    assert replayed["batch"]["accepted_jobs"] == 1
    assert {
        path: path.read_bytes() for path in (run / "batch/operations").glob("*.json")
    } == receipts
    with service.connect() as db:
        (upload,) = db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchone()
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
    assert upload == original_upload
    assert [
        event for event in service.events() if event[0] not in ("LOOKUP", "GET")
    ] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
    for line, group in zip(upload.splitlines(), groups, strict=True):
        row = json.loads(line)
        assert row["url"] == "/v1/responses"
        body = row["body"]
        assert (body["model"], body["reasoning"], body["max_output_tokens"]) == (
            model,
            reasoning,
            8192,
        )
        assert {"temperature", "top_p"}.isdisjoint(body)
        assert body["store"] is False and body["service_tier"] == "default"
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        (message,) = body["input"]
        (content,) = message["content"]
        assert "prompt_cache_breakpoint" not in content
        prompt = content["text"]
        assert prompt.index(spec.exemplars[0].text) < prompt.index(
            spec.exemplars[1].text
        )
        assert 'Scores: {"introductory_sentence": "2"}' in prompt
        assert 'Scores: {"introductory_sentence": "0"}' in prompt
        output = body["text"]["format"]
        assert (output["type"], output["strict"]) == ("json_schema", True)
        properties = output["schema"]["properties"]
        assert list(properties) == ["explanations", "scores"]
        assert (
            properties["explanations"]["items"]["properties"]["trait_id"]["enum"]
            == group
        )
        assert [
            entry["properties"]["trait_id"]["enum"][0]
            for entry in properties["scores"]["items"]["anyOf"]
        ] == group

    report = cli(tmp_path, "results", "provenance", *scope)
    results = records(companion(report, "results.jsonl"))
    assert sorted(row["trait_id"] for row in results) == sorted(traits)
    assert {row["item_id"] for row in results} == {ITEM}
    assert {row["status"] for row in results} == {"complete"}
    assert {row["category_label"] for row in results} == {"0"}
    assert {row["explanation"].strip() for row in results} == {"Synthetic café"}
    for path in store.rglob("*"):
        if path.is_file():
            assert b"synthetic-batch-key" not in path.read_bytes()
            assert b"synthetic-replacement-key" not in path.read_bytes()
