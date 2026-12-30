"""Exact offline controls for the two Gemini Developer Batch study models."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_cli_lifecycle import control
from test_gemini_batch_study import MODELS, batch_config
from test_gemini_comparative_batch_cli import study_spec

from judgmentllm import _gemini_batch_keyring, get_batch_crosswalk, prepare_batch
from judgmentllm.batch_models import BatchMemberV1
from judgmentllm.config import load_run_spec, validate_run_spec
from judgmentllm.gemini_batch_transport import compile_member
from judgmentllm.gemini_prompts import RenderedGeminiPromptV1
from judgmentllm.gemini_transport import (
    GeminiBatchReasoningPolicyV1,
    OutputCommitmentV6,
    build_gemini_request_body,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import _prepare_batch  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import put, register
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import (
    iter_verified_batch_shards,
    reconstruct_gemini_member,
    shard_membership_digest,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV15
from judgmentllm.providers.gemini_batch import GeminiBatchAdapter
from judgmentllm.transport import TransportIntegrityError

LEVELS = {
    MODELS[0]: ("minimal", "low", "medium", "high"),
    MODELS[1]: ("low", "medium", "high"),
}
DEFAULTS: dict[str, str] = dict(zip(MODELS, ("minimal", "medium"), strict=True))
# Grouped explanations output commitments reconstructed at base 2f6b6c3.
OMITTED_DIGESTS: dict[str, str] = {
    MODELS[0]: "f57d1791fa9f8e342a095d68bf6bd6cb13b27d1c38120c17807225940176f7f4",
    MODELS[1]: "4a7c9014c8bac976f59f81114e830b2b7cb5768b40bf5db120e586037fc73ed0",
}
ORDERS = {
    "together": ["scores"],
    "scores_first": ["scores", "explanations"],
    "explanations_first": ["explanations", "scores"],
}


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "scenario", ("grouped_explanations", "independent_explanations")
)
def test_native_rubric_controls(tmp_path: Path, model: str, scenario: str) -> None:
    config, _ = batch_config(tmp_path, model, scenario)
    data = json.loads(config.read_bytes())
    traits = [trait["trait_id"] for trait in data["rubric"]["traits"]]
    original_template = Path(data["prompt"]["file"]).read_text(encoding="utf-8")
    template = tmp_path / "references.txt"
    template.write_text(
        original_template.replace(
            "## Output Format", "{{ exemplars }}\n\n## Output Format"
        ),
        encoding="utf-8",
    )
    data["prompt"]["file"] = str(template)
    reference_texts = (
        "A complete first synthetic reference.",
        "A complete second synthetic reference.",
    )
    data["exemplars"] = [
        {
            "schema_version": 1,
            "exemplar_id": "001",
            "text": reference_texts[0],
            "scores": {trait: "1" for trait in traits},
            "rationales": {traits[0]: "A human scored reference rationale."},
        },
        {"schema_version": 1, "exemplar_id": "002", "text": reference_texts[1]},
    ]
    # The explicit default can be compared to omission with no other input change.
    cases = [(None, "together"), (DEFAULTS[model], "together")]
    cases.extend(
        zip(
            (level for level in LEVELS[model] if level != DEFAULTS[model]),
            ("scores_first", "explanations_first", "together"),
            strict=False,
        )
    )
    baseline: list[tuple[str, str, str, tuple[str, ...]]] = []
    identities: list[tuple[str, str, str]] = []
    for effort, order in cases:
        generation = data["generation"].copy()
        if effort is not None:
            generation["reasoning"] = {"effort": effort}
        spec = validate_run_spec(
            data
            | {
                "generation": generation,
                "prompt": data["prompt"] | {"output_order": order},
            }
        )
        store = tmp_path / f"store-{effort}"
        status = prepare_batch(spec, store=store, run_id="001")
        assert status.batch.accepted_jobs == 0
        with open_prepared_run(
            "001", store=store, spec=spec if effort is None else None
        ) as prepared:
            manifest = prepared.manifest
            assert isinstance(manifest, ExecutableRunManifestV15)
            assert manifest.schema_version == 20 and manifest.capabilities is None
            assert manifest.generation.model_dump(mode="json")["settings"] == generation
            assert [entry.exemplar_id for entry in manifest.exemplars] == ["001", "002"]
            assert status.source_manifest_sha256 == prepared.manifest_sha256
            caps = manifest.generation.capabilities
            if effort is None:
                assert caps is None
            else:
                assert caps is not None and caps.reasoning is not None
                facts = caps.reasoning
                assert facts.efforts == LEVELS[model]
                assert facts.documented_default_effort == DEFAULTS[model]
                assert facts.sdk_version == "3.5.0" and not facts.live_qualified
                assert (
                    facts.api_effort_field
                    == "generationConfig.thinkingConfig.thinkingLevel"
                )
            ((shard, members),) = iter_verified_batch_shards(
                prepared.repository, manifest
            )
            identities.append(
                (
                    manifest.generation.requested_sha256,
                    members[0].request_uid,
                    shard.input.sha256,
                )
            )
            rows = prepared.store.read(shard.input).splitlines(keepends=True)
            for dependency, member, line in zip(
                prepared.iter_request_dependencies(), members, rows, strict=True
            ):
                rendered = prepared.render(dependency)
                assert isinstance(rendered, RenderedGeminiPromptV1)
                assert rendered.exemplar_ids == ["001", "002"]
                output = rendered.output_commitment
                assert output.projection is not None
                assert output.selection.native_support == "unknown"
                payload = prepared.store.read(member.payload)
                assert (
                    line
                    == b'{"key":"'
                    + member.member_key.encode()
                    + b'","request":'
                    + payload
                    + b"}\n"
                )
                request = json.loads(payload)
                assert request["contents"][0]["parts"][0]["text"] == rendered.text
                assert prepared.store.read(member.prompt) == rendered.text.encode()
                config_wire = request["generationConfig"]
                if effort is None:
                    assert "thinkingConfig" not in config_wire
                else:
                    assert config_wire["thinkingConfig"] == {
                        "thinkingLevel": effort.upper()
                    }
                assert not {"temperature", "topP", "cachedContent"} & config_wire.keys()
                schema = config_wire["responseJsonSchema"]
                assert schema == json.loads(output.projection.native_schema_text)
                assert (
                    list(schema["properties"])
                    == schema["required"]
                    == schema["propertyOrdering"]
                    == ORDERS[order]
                )
                properties = rendered.output_schema["properties"]
                assert (
                    isinstance(properties, dict) and list(properties) == ORDERS[order]
                )
                groups = dependency.request.trait_ids
                if scenario == "grouped_explanations":
                    assert list(groups) == traits
                else:
                    assert groups == (traits[member.position],)
                choices = schema["properties"]["scores"]["items"]["anyOf"]
                for choice, trait in zip(choices, groups, strict=True):
                    assert choice["properties"]["trait_id"]["enum"] == [trait]
                    assert choice["properties"]["category_label"]["enum"] == [
                        "0",
                        "1",
                        "2",
                    ]
                    assert choice["propertyOrdering"] == [
                        "trait_id",
                        "category_label",
                    ] + (["explanation"] if order == "together" else [])
                if order != "together":
                    root = " before ".join(json.dumps(key) for key in ORDERS[order])
                    assert f"Include {root}." in rendered.text
                    explanations = schema["properties"]["explanations"]["items"]
                    assert explanations["properties"]["trait_id"]["enum"] == list(
                        groups
                    )
                    assert explanations["propertyOrdering"] == ["trait_id", "text"]
                assert rendered.text.index(reference_texts[0]) < rendered.text.index(
                    reference_texts[1]
                )
                assert "A human scored reference rationale." in rendered.text
                assert (
                    "Provide exactly one concise sentence per scored trait"
                    in rendered.text
                )
                prefix, _, rest = rendered.text.partition("## Output Format")
                _, _, essay = rest.partition("## Student Essay")
                tasks = tuple(task.task_id for task in dependency.request.tasks)
                if effort is None:
                    baseline.append((prefix, essay, rendered.text, tasks))
                else:
                    before, after, original, original_tasks = baseline[member.position]
                    assert (prefix, essay, tasks) == (before, after, original_tasks)
                    if order == "together":
                        assert rendered.text == original
    assert all(
        len(set(values)) == len(cases) for values in zip(*identities, strict=True)
    )


@pytest.mark.parametrize("model", MODELS)
def test_explicit_default_binds_batch_output_commitment(
    tmp_path: Path, model: str
) -> None:
    config, _ = batch_config(tmp_path, model, "grouped_explanations")
    data = json.loads(config.read_bytes())
    outputs: list[OutputCommitmentV6] = []
    for explicit in (False, True):
        if explicit:
            data["generation"]["reasoning"] = {"effort": DEFAULTS[model]}
            config.write_text(json.dumps(data), encoding="utf-8")
        store = tmp_path / ("explicit" if explicit else "omitted")
        _prepare_batch(config, store=store, run_id="001", _legacy_gemini_fixture=True)
        with open_prepared_run("001", store=store) as prepared:
            assert isinstance(prepared.manifest, ExecutableRunManifestV15)
            ((shard, (member,)),) = iter_verified_batch_shards(
                prepared.repository, prepared.manifest
            )
            rendered = prepared.render(next(prepared.iter_request_dependencies()))
            assert isinstance(rendered, RenderedGeminiPromptV1)
            output = rendered.output_commitment
            outputs.append(output)
            encoded = canonical_bytes(output)
            assert OutputCommitmentV6.model_validate_json(encoded) == output
            if not explicit:
                assert output.commitment_sha256 == OMITTED_DIGESTS[model]
                assert b'"reasoning_policy"' not in encoded
                assert b'"output_commitment_sha256"' not in canonical_bytes(member)
                assert shard.membership_sha256 == semantic_digest(
                    "batch-shard-members-v1", [member.member_key]
                )
                continue
            assert member.output_commitment_sha256 == output.commitment_sha256
            assert shard.membership_sha256 == semantic_digest(
                "gemini-batch-shard-member-outputs-v1",
                [[member.member_key, output.commitment_sha256]],
            )
            policy = output.reasoning_policy
            assert isinstance(policy, GeminiBatchReasoningPolicyV1)
            assert policy.requested.effort == DEFAULTS[model]
            assert policy.thinking_level == DEFAULTS[model].upper()
            assert policy.reasoning_policy_version == 1
            assert policy.wire_protocol == "gemini-developer-batch-rest-v1"
            caps = prepared.manifest.generation.capabilities
            assert caps is not None and caps.reasoning == policy.capabilities
            assert (
                policy.capabilities.api_effort_field
                == "generationConfig.thinkingConfig.thinkingLevel"
            )
            with pytest.raises(TransportIntegrityError):
                build_gemini_request_body(
                    endpoint=prepared.spec.endpoint,
                    model=model,
                    prompt=rendered.text,
                    output=output,
                    generation=prepared.spec.generation,
                )
            invalid = json.loads(encoded)
            invalid["reasoning_policy"]["thinking_level"] = "HIGH"
            with pytest.raises(ValidationError, match="Invalid evidence record"):
                OutputCommitmentV6.model_validate_json(json.dumps(invalid))
            invalid = json.loads(encoded)
            invalid["context_sha256"] = "f" * 64
            with pytest.raises(ValidationError, match="Invalid evidence record"):
                OutputCommitmentV6.model_validate_json(json.dumps(invalid))
    omitted, explicit_output = outputs
    assert omitted.model_dump(
        exclude={"reasoning_policy"}
    ) == explicit_output.model_dump(exclude={"reasoning_policy"})
    assert omitted.commitment_sha256 != explicit_output.commitment_sha256


@pytest.mark.parametrize("enable_remote", [False, True], ids=["v15", "v16"])
def test_changed_policy_with_same_wire_cannot_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enable_remote: bool
) -> None:
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_explanations")
    data = json.loads(config.read_bytes())
    data["generation"]["reasoning"] = {"effort": "minimal"}
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    _prepare_batch(
        config,
        store=store,
        run_id="001",
        enable_remote=enable_remote,
        _legacy_gemini_fixture=True,
    )
    with open_prepared_run("001", store=store) as prepared:
        manifest = prepared.manifest
        assert isinstance(manifest, ExecutableRunManifestV15)
        ((_, (member,)),) = iter_verified_batch_shards(prepared.repository, manifest)
        request = next(prepared.iter_request_dependencies()).request
        original = reconstruct_gemini_member(prepared, member, request)
        assert original.output_commitment_sha256 == member.output_commitment_sha256

        def different_policy_digest(output: OutputCommitmentV6) -> str:
            # Simulate a changed interpreter that emits identical REST bytes.
            record = json.loads(canonical_bytes(output))
            record["reasoning_policy"]["wire_protocol"] = (
                "gemini-developer-batch-rest-v2"
            )
            return semantic_digest("gemini-output-commitment-v6", record)

        monkeypatch.setattr(
            OutputCommitmentV6, "commitment_sha256", property(different_policy_digest)
        )
        changed = compile_member(
            prepared.spec,
            request,
            prepared._get,  # pyright: ignore[reportPrivateUsage]
            member_key=member.member_key,
            template=prepared.template,
        )
        assert (changed.prompt, changed.payload, changed.row) == (
            original.prompt,
            original.payload,
            original.row,
        )
        assert changed.output_commitment_sha256 != original.output_commitment_sha256
        with pytest.raises(IntegrityError, match="member output commitment differs"):
            reconstruct_gemini_member(prepared, member, request)
    with pytest.raises(IntegrityError, match="member output commitment differs"):
        open_prepared_run("001", store=store).close()


def test_rehashed_member_policy_cannot_bypass_shard_seal(tmp_path: Path) -> None:
    from test_batch_compatibility import _edit_v12_row  # pyright: ignore[reportPrivateUsage]

    data = study_spec(MODELS[0])
    data["generation"]["reasoning"] = {"effort": "minimal"}
    config = tmp_path / "comparison.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001", enable_remote=True)
    assert len(get_batch_crosswalk("001", store=store).rows) == 13
    with open_prepared_run("001", store=store) as prepared:
        manifest = prepared.manifest
        assert isinstance(manifest, ExecutableRunManifestV15)
        ((shard, members),) = iter_verified_batch_shards(prepared.repository, manifest)
    with Repository(store) as repository:
        row = repository.connection.execute(
            "SELECT record_json FROM batch_prepared_members WHERE run_id='001' AND position=0"
        ).fetchone()
        member = BatchMemberV1.model_validate_json(row[0])
        assert member.output_commitment_sha256 is not None
        changed = member.model_copy(update={"output_commitment_sha256": "f" * 64})
        receipt = put(repository, "001", changed)
        register(repository, "001", receipt)
        _edit_v12_row(
            repository,
            "batch_prepared_members_immutable_update",
            "UPDATE batch_prepared_members SET record_json=?,receipt_sha256=? WHERE run_id='001' AND position=0",
            (canonical_bytes(changed).decode(), receipt.sha256),
        )
    # Crosswalk inspection verifies the shard seal without running the compiler.
    with pytest.raises(LifecycleError, match="durable run integrity"):
        get_batch_crosswalk("001", store=store)
    changed_shard = shard.model_copy(
        update={
            "membership_sha256": shard_membership_digest(
                manifest, (changed, *members[1:])
            ),
        }
    )
    with Repository(store) as repository:
        receipt = put(repository, "001", changed_shard)
        register(repository, "001", receipt)
        _edit_v12_row(
            repository,
            "batch_preparations_immutable_update",
            "UPDATE batch_preparations SET record_json=?,receipt_sha256=? WHERE run_id='001' AND ordinal=0",
            (canonical_bytes(changed_shard).decode(), receipt.sha256),
        )
    # A consistent replacement shard still differs from the original manifest index.
    with ReadOnlyRepository(store) as repository:
        with pytest.raises(IntegrityError, match="shard index differs from the seal"):
            tuple(iter_verified_batch_shards(repository, manifest))


def test_flash_keeps_minimal_out_of_native_comparative_preparation(
    tmp_path: Path,
) -> None:
    data = study_spec(MODELS[1])
    config = tmp_path / "comparison.json"
    selection = ["--store", str(tmp_path / "store"), "--run", "001"]
    data["generation"]["reasoning"] = {"effort": "minimal"}
    config.write_text(json.dumps(data), encoding="utf-8")
    control(["batch", "prepare", "--config", str(config), *selection], 2)
    assert not (tmp_path / "store").exists()
    data["generation"]["reasoning"]["effort"] = "high"
    config.write_text(json.dumps(data), encoding="utf-8")
    assert control(["validate", "--config", str(config)])[0]["data"]["valid"]
    control(["batch", "prepare", "--config", str(config), *selection])
    crosswalk = get_batch_crosswalk("001", store=tmp_path / "store")
    assert len(crosswalk.rows) == 13


@pytest.mark.parametrize(
    ("effort", "order"), [("minimal", "together"), (None, "scores_first")]
)
def test_study_direct_controls_stop_before_live_keyring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort: str | None, order: str
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("offline Batch encountered a keyring or SDK lookup")

    monkeypatch.setattr(_gemini_batch_keyring, "_gemini_batch_key", unexpected)
    monkeypatch.setattr(GeminiBatchAdapter, "_initialize", unexpected)
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_explanations")
    data = json.loads(config.read_bytes())
    data["prompt"]["output_order"] = order
    if effort is not None:
        data["generation"]["reasoning"] = {"effort": effort}
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ["--store", str(store), "--run", "001"]
    prepared, _ = control(
        ["batch", "prepare", "--enable-remote", "--config", str(config), *selection]
    )
    seal = prepared["data"]["source_manifest_sha256"]
    for action in (
        [
            "approve-gemini-submit",
            "--manifest-sha256",
            seal,
            "--credential-selector",
            "provider=gemini",
        ],
        ["submit", "--gemini-keyring-seal", seal],
    ):
        result, _ = control(["batch", *action, *selection], 2)
        assert result["error"]["category"] == "unsupported_capability"
        assert "configured credential seal" in result["error"]["message"]
    run = Path(prepared["artifacts"]["manifest"]).parent
    assert not list((run / "batch/operations").glob("*.json"))
    assert not (run / "batch/gemini-keyring-grant.json").exists()


@pytest.mark.parametrize("order", ["together", "scores_first"])
def test_reverse_exemplar_keys_keep_public_v16_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    from judgmentllm import native_prompts
    from judgmentllm.prompts import _exemplar_text  # pyright: ignore[reportPrivateUsage]

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("legacy Batch reached keyring or SDK admission")

    monkeypatch.setattr(_gemini_batch_keyring, "_gemini_batch_key", unexpected)
    monkeypatch.setattr(GeminiBatchAdapter, "_initialize", unexpected)
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_explanations")
    data = json.loads(config.read_bytes())
    data["prompt"]["output_order"] = order
    traits = sorted(
        (trait["trait_id"] for trait in data["rubric"]["traits"]), reverse=True
    )
    data["exemplars"] = [
        {
            "schema_version": 1,
            "exemplar_id": "001",
            "text": "A synthetic scored reference.",
            "scores": {trait: "1" for trait in traits[:2]},
        }
    ]
    template = tmp_path / "references.txt"
    original = Path(data["prompt"]["file"]).read_text(encoding="utf-8")
    template.write_text(
        original.replace("## Output Format", "{{ exemplars }}\n\n## Output Format"),
        encoding="utf-8",
    )
    data["prompt"]["file"] = str(template)
    config.write_text(json.dumps(data), encoding="utf-8")
    spec = load_run_spec(config)
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ["--store", str(store), "--run", "001"]
    with monkeypatch.context() as historical:
        historical.setattr(native_prompts, "render_generative_exemplar", _exemplar_text)
        prepared = _prepare_batch(
            config,
            store=store,
            run_id="001",
            enable_remote=True,
            _legacy_gemini_fixture=True,
        )
    seal = prepared.source_manifest_sha256
    assert seal is not None
    with open_prepared_run("001", store=store, spec=spec) as frozen:
        assert frozen.manifest.schema_version == 16
        frozen_spec = frozen.store.read(frozen.manifest.specification)
        keys = list(json.loads(frozen_spec)["exemplars"][0]["scores"])
        if order == "together":
            assert frozen_spec == canonical_bytes(spec)
            assert keys == sorted(traits[:2])
        else:
            assert keys == traits[:2]
    with open_prepared_run("001", store=store) as reopened:
        expected = sorted(traits[:2]) if order == "together" else traits[:2]
        assert list(reopened.spec.exemplars[0].scores) == expected
        assert reopened.manifest_sha256 == seal
    for action in (
        [
            "approve-gemini-submit",
            "--manifest-sha256",
            seal,
            "--credential-selector",
            "provider=gemini",
        ],
        ["submit", "--gemini-keyring-seal", seal],
    ):
        if order == "together":
            result, _ = control(["batch", *action, *selection], 1)
            assert result["error"]["category"] == "execution"
            assert (
                result["error"]["message"]
                == "durable run integrity or storage operation failed"
            )
        else:
            result, _ = control(["batch", *action, *selection], 2)
            assert result["error"]["category"] == "unsupported_capability"
            assert "offline only" in result["error"]["message"]
    manifest_path = prepared.artifacts["manifest"]
    assert manifest_path is not None
    run = Path(manifest_path).parent
    assert not list((run / "batch/operations").glob("*.json"))
    assert not (run / "batch/gemini-keyring-grant.json").exists()
