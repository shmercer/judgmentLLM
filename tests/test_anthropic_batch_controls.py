"""Installed offline study controls over copies of the original #39 inputs."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_anthropic_batch_study import _cli as offline_cli  # pyright: ignore[reportPrivateUsage]
from test_anthropic_batch_wire_fixture import assert_sdk_post
from test_anthropic_comparative_batch_cli import CJ, MECHANISM, study_spec
from test_anthropic_study_batch_cli import HAIKU, SONNET, prepare_study
from test_anthropic_study_batch_cli import cli as study_cli
from test_anthropic_study_batch_cli import pytestmark as requires_private_linux_store
from test_openai_responses_batch_study import PACKAGE, records

from judgmentllm.anthropic_batch_transport import (
    PreparedAnthropicBatchRequest,
    batch_capabilities,
)
from judgmentllm.anthropic_transport import OutputCommitmentV5
from judgmentllm.assessment_errors import AssessmentOutputError
from judgmentllm.config import RunSpecV3, load_run_spec
from judgmentllm.output_contracts import (
    PairwiseOutputContract,
    RubricOutputContract,
    validate_pairwise_contract_output,
    validate_rubric_contract_output,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import iter_verified_batch_shards, reconstruct
from judgmentllm.preparation.freezing import PreparationError
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.providers.reasoning import documented_controls

MODELS = [(HAIKU, "medium"), (SONNET, "high")]
ORDERS = [
    ("together", ["scores"], '"trait_id", "category_label", and "explanation"'),
    ("scores_first", ["scores", "explanations"], '"scores" before "explanations"'),
    (
        "explanations_first",
        ["explanations", "scores"],
        '"explanations" before "scores"',
    ),
]


def direct_config(
    root: Path, model: str, layout: str, condition: str = "all_12_score_explanation"
) -> dict[str, Any]:
    stem = model.replace("-", "_")
    source = PACKAGE / "sources/rubric/configs" / f"{stem}__{condition}.yaml"
    original = load_run_spec(source)
    assert isinstance(original, RunSpecV3) and original.prompt.file is not None
    template = root / "prompt.txt"
    template.write_text(
        original.prompt.file.read_text(encoding="utf-8").replace(
            "{{ rubric }}", "{{ rubric }}\n\n## Scored Exemplars\n\n{{ exemplars }}"
        ),
        encoding="utf-8",
    )
    data = original.model_dump(mode="json")
    data["prompt"].update(
        file=str(template),
        structured_output="native",
        native_mechanism=MECHANISM,
        output_order=layout,
    )
    data["execution"]["mode"] = "batch_native"
    return data | {
        "capture": "full",
        "generation": {"max_output_tokens": 8192},
        "exemplars": [
            {
                "exemplar_id": "001",
                "text": "Synthetic exemplar with a clear introduction. 雪",
                "scores": {"introductory_sentence": "2"},
                "rationales": {"introductory_sentence": "It introduces the topic."},
            },
            {
                "exemplar_id": "002",
                "text": "Synthetic exemplar with no introduction.",
                "scores": {"introductory_sentence": "0"},
            },
        ],
    }


def prepare(
    root: Path, data: dict[str, Any], reasoning: dict[str, str]
) -> tuple[Path, Path]:
    root.mkdir()
    config = root / "config.json"
    generation = data["generation"] | ({"reasoning": reasoning} if reasoning else {})
    config.write_text(json.dumps(data | {"generation": generation}), encoding="utf-8")
    store = root / "store"
    envelope = offline_cli(
        root,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        "001",
    )
    assert envelope["data"]["batch"]["accepted_jobs"] == 0
    return config, store


def assert_reasoning(
    params: dict[str, Any],
    requested: dict[str, str],
    default: str,
    manifest: ExecutableRunManifestV14,
    output: OutputCommitmentV5,
) -> None:
    assert {"temperature", "top_p"}.isdisjoint(params)
    assert params["service_tier"] == "standard_only"
    effort = requested.get("effort")
    assert list(params["output_config"]) == (
        ["format"] if effort is None else ["format", "effort"]
    )
    assert params["output_config"].get("effort") == effort
    mode = requested.get("mode")
    if mode is not None:
        assert params["thinking"] == {"type": mode}
    else:
        assert "thinking" not in params
    settings = manifest.generation.model_dump(mode="json")["settings"]
    capability = manifest.generation.capabilities
    assert capability is not None and manifest.capabilities is not None
    assert manifest.capabilities.generation == capability
    policy = output.reasoning_policy
    if requested:
        assert settings["reasoning"] == requested
        assert policy is not None and capability.reasoning is not None
        assert policy.requested.model_dump(mode="json") == requested
        assert policy.capabilities.documented_default_effort == default
        assert policy.capabilities.documented_default_mode == "adaptive"
        assert policy.capabilities == capability.reasoning
        alternate = (mode,) if mode in {"disabled", "between_tools"} else ()
        assert capability.reasoning.modes == ("adaptive", *alternate)
        assert capability.reasoning.restricted_modes == alternate
    else:
        assert "reasoning" not in settings
        assert "reasoning" not in capability.model_dump(mode="json")
        assert policy is None
    assert output.selection.native_support == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("model,default", MODELS)
@pytest.mark.parametrize("layout,keys,instruction", ORDERS)
async def test_installed_direct_reasoning_and_order(
    tmp_path: Path,
    model: str,
    default: str,
    layout: str,
    keys: list[str],
    instruction: str,
) -> None:
    data = direct_config(tmp_path, model, layout)
    efforts = {
        "together": ("low", "high" if default == "medium" else "medium"),
        "scores_first": ("xhigh",),
        "explanations_first": ("max",),
    }
    cases = [
        {},
        {"effort": default},
        *({"effort": effort, "mode": "adaptive"} for effort in efforts[layout]),
    ]
    identities: list[tuple[str, ...]] = []
    task_ids = None
    baseline_prompt = None
    omitted_spec = None
    for index, reasoning in enumerate(cases):
        config, store = prepare(tmp_path / str(index), data, reasoning)
        spec = load_run_spec(config)
        assert spec.rubric is not None
        if not reasoning:
            omitted_spec = spec
        elif index == 1:
            assert omitted_spec is not None
            with pytest.raises(
                PreparationError, match="differs from immutable manifest"
            ):
                open_prepared_run(
                    "001",
                    store=store,
                    spec=omitted_spec,
                    capability_resolver=batch_capabilities,
                )
        traits = tuple(trait.trait_id for trait in spec.rubric.traits)
        assert len(traits) == 12 and traits[8] == "rephrasing_of_the_thesis_statement"
        with open_prepared_run(
            "001", store=store, capability_resolver=batch_capabilities
        ) as prepared:
            manifest = prepared.manifest
            assert isinstance(manifest, ExecutableRunManifestV14)
            assert tuple(trait.trait_id for trait in manifest.traits) == traits
            assert [exemplar.exemplar_id for exemplar in manifest.exemplars] == [
                "001",
                "002",
            ]
            ((shard, (member,)),) = iter_verified_batch_shards(
                prepared.repository, manifest
            )
            adapter = AnthropicBatchAdapter(manifest.batch_context)
            dependency, wire = reconstruct(prepared, adapter, member)
            assert isinstance(wire, PreparedAnthropicBatchRequest)
            contract = wire.output_commitment.contract
            assert isinstance(contract, RubricOutputContract)
            assert dependency.request.trait_ids == traits
            assert task_ids is None or wire.task_ids == task_ids
            task_ids = wire.task_ids
            body = prepared.store.read(shard.input)
            assert bytes_digest(body) == shard.input.sha256
            identities.append(
                (
                    manifest.generation.requested_sha256,
                    member.request_uid,
                    member.attempt_id,
                    member.member_key,
                    member.payload.sha256,
                    shard.input.sha256,
                )
            )
            params = json.loads(wire.payload)
            assert json.loads(body)["requests"] == [
                {"custom_id": member.member_key, "params": params}
            ]
            assert wire.payload == prepared.store.read(member.payload)
            assert_reasoning(
                params, reasoning, default, manifest, wire.output_commitment
            )
            if layout == "together" and index == 1:
                output = wire.output_commitment
                direct = documented_controls(spec, output.scope)
                alternate_mode = "disabled" if model == HAIKU else "between_tools"
                assert direct is not None and direct.modes == (
                    "adaptive",
                    alternate_mode,
                )
                assert direct.restricted_modes == (alternate_mode,)
                policy = output.reasoning_policy
                assert policy is not None
                assert OutputCommitmentV5.model_validate(dict(output)) == output
                with pytest.raises(ValidationError, match="evidence_invalid"):
                    OutputCommitmentV5.model_validate(
                        dict(output)
                        | {"reasoning_policy": dict(policy) | {"capabilities": direct}}
                    )
            prompt = params["messages"][0]["content"]
            assert prompt == prepared.store.read(member.prompt).decode("utf-8")
            assert baseline_prompt is None or prompt == baseline_prompt
            baseline_prompt = prompt
            assert instruction in prompt
            assert prompt.index(spec.exemplars[0].text) < prompt.index(
                spec.exemplars[1].text
            )
            assert 'Scores: {"introductory_sentence": "2"}' in prompt
            assert 'Scores: {"introductory_sentence": "0"}' in prompt
            assert "It introduces the topic." in prompt
            schema = params["output_config"]["format"]["schema"]
            assert list(schema["properties"]) == schema["required"] == keys
            members = schema["properties"]["scores"]["items"]["anyOf"]
            assert [
                part["properties"]["trait_id"]["enum"][0] for part in members
            ] == list(traits)
            fields = ["trait_id", "category_label"] + (
                ["explanation"] if layout == "together" else []
            )
            for part in members:
                assert list(part["properties"]) == part["required"] == fields
                assert part["properties"]["category_label"]["enum"] == ["0", "1", "2"]
            scores = [{"trait_id": trait, "category_label": "1"} for trait in traits]
            if layout == "together":
                for score in scores:
                    score["explanation"] = score["trait_id"]
                result = {"scores": scores}
            else:
                explanation = schema["properties"]["explanations"]["items"]
                assert (
                    list(explanation["properties"])
                    == explanation["required"]
                    == ["trait_id", "text"]
                )
                assert explanation["properties"]["trait_id"]["enum"] == list(traits)
                # Reorder the synthetic response independently of the requested schema.
                result = {
                    "scores": scores,
                    "explanations": [
                        {"trait_id": trait, "text": trait} for trait in reversed(traits)
                    ],
                }
            parsed = validate_rubric_contract_output(json.dumps(result), contract)
            assert [
                (row.trait_id, row.category_label, row.explanation)
                for row in parsed.scores
            ] == [(trait, "1", trait) for trait in traits]
            if index == len(cases) - 1:
                preview = offline_cli(
                    config.parent,
                    "templates",
                    "preview",
                    "--config",
                    str(config),
                    "--item-id",
                    "essay_demo_001",
                    "--trait",
                    traits[0],
                )["data"]
                assert preview["text"] == prompt
                assert preview["output_commitment"]["projection"][
                    "native_schema_text"
                ] == (
                    wire.output_commitment.projection.native_schema_text
                    if wire.output_commitment.projection is not None
                    else None
                )
        await assert_sdk_post(body)
    assert all(
        len(set(column)) == len(cases) for column in zip(*identities, strict=True)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model,default", MODELS)
async def test_installed_comparative_reasoning_keeps_forced_choice(
    tmp_path: Path, model: str, default: str
) -> None:
    data: dict[str, Any] = study_spec(model) | {"capture": "full"}
    original = records(CJ / "pairs_demo.jsonl")[-1]
    reversed_pair = records(CJ / "pairs_reversal_demo.jsonl")[-1]
    assert (
        original["trait_id"] == reversed_pair["trait_id"] == "overall_writing_quality"
    )
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        json.dumps(original) + "\n" + json.dumps(reversed_pair) + "\n", encoding="utf-8"
    )
    data["pairs"]["path"] = str(pairs)
    baseline = None
    identities: list[tuple[str, str, str]] = []
    no_upfront = "disabled" if model == HAIKU else "between_tools"
    cases: tuple[dict[str, str], ...] = (
        {},
        {"mode": "adaptive"},
        {"effort": default},
        {"effort": "low"},
        {"mode": no_upfront},
        {"effort": "low", "mode": no_upfront},
    )
    for index, reasoning in enumerate(cases):
        _, store = prepare(tmp_path / str(index), data, reasoning)
        scope = ("--store", str(store), "--run", "001")
        crosswalk = offline_cli(tmp_path, "batch", "crosswalk", *scope)["data"]["rows"]
        with open_prepared_run(
            "001", store=store, capability_resolver=batch_capabilities
        ) as prepared:
            manifest = prepared.manifest
            assert (
                isinstance(manifest, ExecutableRunManifestV14)
                and manifest.native_comparative
            )
            ((shard, members),) = iter_verified_batch_shards(
                prepared.repository, manifest
            )
            body = prepared.store.read(shard.input)
            assert bytes_digest(body) == shard.input.sha256
            identities.append(
                (
                    crosswalk[0]["request_uid"],
                    crosswalk[0]["attempt_id"],
                    shard.input.sha256,
                )
            )
            science: list[tuple[str, list[str], str, dict[str, Any]]] = []
            for row, member, occurrence in zip(
                crosswalk, members, (original, reversed_pair), strict=True
            ):
                _, wire = reconstruct(
                    prepared, AnthropicBatchAdapter(manifest.batch_context), member
                )
                assert isinstance(wire, PreparedAnthropicBatchRequest)
                contract = wire.output_commitment.contract
                assert (
                    isinstance(contract, PairwiseOutputContract)
                    and not contract.explanations
                )
                assert row["member_key"] == member.member_key
                assert row["pair_uid"] == occurrence["pair_uid"]
                assert row["original_order"] == [
                    occurrence["left_item_id"],
                    occurrence["right_item_id"],
                ]
                assert row["presented_order"] == occurrence.get(
                    "presented_order", row["original_order"]
                )
                params = json.loads(wire.payload)
                prompt = params["messages"][0]["content"]
                assert all(item not in prompt for item in row["original_order"])
                schema = params["output_config"]["format"]["schema"]
                assert list(schema["properties"]) == schema["required"] == ["winner_id"]
                assert schema["properties"]["winner_id"]["enum"] == [
                    "essay_01",
                    "essay_02",
                ]
                assert_reasoning(
                    params, reasoning, default, manifest, wire.output_commitment
                )
                winner = validate_pairwise_contract_output(
                    '{"winner_id":"essay_01"}', contract
                )
                assert winner.winner_id == row["presented_order"][0]
                with pytest.raises(AssessmentOutputError):
                    validate_pairwise_contract_output(
                        '{"winner_id":"essay_01","explanation":"extra"}', contract
                    )
                science.append((row["task_id"], row["presented_order"], prompt, schema))
            assert baseline is None or science == baseline
            baseline = science
        await assert_sdk_post(body)
    assert all(
        len(set(column)) == len(cases) for column in zip(*identities, strict=True)
    )


@requires_private_linux_store
@pytest.mark.parametrize(
    "layout,reasoning",
    [
        ("together", {"effort": "medium"}),
        ("explanations_first", None),
    ],
)
def test_installed_approval_keeps_original_scope(
    tmp_path: Path, layout: str, reasoning: dict[str, str] | None
) -> None:
    data = direct_config(tmp_path, HAIKU, layout)
    data["generation"]["max_output_tokens"] = 2048
    if reasoning is not None:
        data["generation"]["reasoning"] = reasoning
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    service, scope, approval, _ = prepare_study(tmp_path, config, HAIKU, "full")
    error = study_cli(tmp_path, *approval, code=2)["error"]
    assert error["category"] == "validation"
    study_cli(tmp_path, "batch", "submit", *scope, code=2)
    assert service.events() == []


def test_rubric_batch_opt_in_projects_exemplar_annotations(tmp_path: Path) -> None:
    data = direct_config(tmp_path, HAIKU, "scores_first", "one_trait_score_explanation")
    anchor = data["exemplars"][0]
    anchor["scores"]["thesis_statement"] = "1"
    anchor["rationales"]["thesis_statement"] = "Thesis-only rationale."
    for label, project in (("legacy", False), ("projected", True)):
        if project:
            data["prompt"]["exemplar_projection"] = "request_traits"
        config, _ = prepare(tmp_path / label, data, {})
        preview = offline_cli(
            config.parent,
            "templates",
            "preview",
            "--config",
            str(config),
            "--item-id",
            "essay_demo_001",
            "--trait",
            "introductory_sentence",
        )["data"]
        text = preview["text"]
        assert "It introduces the topic." in text
        assert ("Thesis-only rationale." not in text) == project
        scores = [
            json.loads(line.removeprefix("Scores: "))
            for line in text.splitlines()
            if line.startswith("Scores: ")
        ]
        assert len(scores) == 2
        assert ("thesis_statement" not in scores[0]) == project
