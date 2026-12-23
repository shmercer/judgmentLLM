"""Installed CLI inspection against independent, credential-free preparations."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO, Any, Literal

import pytest
import yaml
from gemini_fixture import batch_preparation_case
from test_decisions_contracts import pair_spec, presentation
from test_decisions_lifecycle import native_spec

from judgmentllm import cache_advisory
from judgmentllm.config import (
    GenerationSpec,
    RunSpecification,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
    load_run_spec,
)
from judgmentllm.decisions.records import project_presentation
from judgmentllm.io import read_pairs, write_jsonl
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ResponseItem
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.preparation import open_prepared_run, prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards, reconstruct
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV16,
    ExecutableRunManifestV20,
)
from judgmentllm.prepared_preview import (
    PreparedRequestEntry,
    preview_prepared_request,
    private_preview_content,
)
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.reasoning import ReasoningSpec

_DECISIONS = (
    ("openai", "decisions", "gpt-6-luna"),
    ("typesafe", "systemone", "jev-1.14.0"),
    ("gemini", "decisions", "gemini-decision-1"),
)
_TERRA_ITEM = "essay_demo_001"
_TERRA_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "examples/study-native/sources/rubric/configs"
    / "gpt_6_1_terra__all_12_score_explanation.yaml"
)


def _config(directory: Path, spec: RunSpecification) -> Path:
    config = directory / "run.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    return config


def _console(
    directory: Path, *args: str, run_home: Path | None = None
) -> subprocess.CompletedProcess[str]:
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL")
        if key in os.environ
    }
    home = directory / "empty-home"
    home.mkdir(exist_ok=True)
    if run_home is not None:
        env["JUDGMENTLLM_RUN_HOME"] = str(run_home)
    return subprocess.run(
        [str(console), *args],
        cwd=directory,
        env=env
        | dict.fromkeys(("HOME", "USERPROFILE"), str(home))
        | dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(directory)),
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


def _cli(
    directory: Path,
    *args: str,
    status: int = 0,
    private: str | None = None,
    run_home: Path | None = None,
) -> dict[str, Any]:
    completed = _console(directory, *args, "--json", run_home=run_home)
    assert completed.returncode == status, (completed.stdout, completed.stderr)
    assert len(completed.stdout.splitlines()) == 1
    report = json.loads(completed.stdout)
    assert report["schema_version"] == 1
    assert str(directory) not in completed.stderr
    for line in completed.stderr.splitlines():
        assert json.loads(line)["event"] in {"progress", "diagnostic"}
    if private is not None:
        assert private not in completed.stderr
        assert private not in json.dumps(report, ensure_ascii=False)
    return report


def _preview(
    config: Path,
    *selector: str,
    rendered: bool = False,
    status: int = 0,
    private: str | None = None,
) -> dict[str, Any]:
    report = _cli(
        config.parent,
        "templates",
        "preview",
        "--config",
        str(config),
        *(() if rendered else ("--prepared",)),
        *selector,
        status=status,
        private=private,
    )
    assert report["command"] == "templates preview"
    assert report["artifacts"] == {} and report["run_id"] is None
    data = report["data"].copy()
    if (estimate := data.pop("storage_estimate", None)) is not None:
        assert estimate["scope"] == "selection"
        assert Path(estimate["location"]) == load_run_spec(config).output_path.resolve()
    assert str(config.parent) not in json.dumps(
        report | {"data": data}, ensure_ascii=False
    )
    return report


@pytest.mark.parametrize("choice", ["config", "environment", "explicit"])
def test_offline_storage_forecast_uses_intended_store(
    tmp_path: Path, choice: str
) -> None:
    spec = _provider(native_spec(tmp_path, traits=2, maximum=None), *_DECISIONS[0])
    config = _config(tmp_path, spec)
    configured = load_run_spec(config).output_path.resolve()
    environment = tmp_path / "environment-volume" / "study"
    explicit = tmp_path / "explicit-volume" / "study"
    run_home = None if choice == "config" else environment
    store_args = ("--store", str(explicit)) if choice == "explicit" else ()
    expected = {"config": configured, "environment": environment, "explicit": explicit}

    for command, options in (
        (("templates", "preview"), ("--prepared", "--item-id", "000")),
        (("plan",), ()),
    ):
        report = _cli(
            tmp_path,
            *command,
            "--config",
            str(config),
            *options,
            *store_args,
            run_home=run_home,
        )
        estimate = report["data"]["storage_estimate"]
        assert Path(estimate["location"]) == expected[choice].resolve()
        assert estimate["available_bytes"] is not None
    assert not any(path.exists() for path in expected.values())


def _native_batch(directory: Path) -> RunSpecV3:
    spec = batch_preparation_case(directory)
    return spec.model_copy(
        update=dict(
            model="gemini-3.5-flash-lite",
            prompt=spec.prompt.model_copy(
                update=dict(
                    structured_output="native",
                    output_order="together",
                    native_mechanism="gemini.generate_content.response_json_schema",
                )
            ),
            generation=GenerationSpec(max_output_tokens=128),
        )
    )


def _native_batch_choices(
    directory: Path, generation: GenerationSpec | None = None
) -> RunSpecV3:
    spec = batch_preparation_case(directory, pairwise=True)
    assert spec.pairs is not None
    (reverse,) = read_pairs(spec.pairs)
    forward = reverse.model_copy(
        update={
            "pair_uid": "000-forward",
            "presented_order": reverse.original_order,
            "is_reversal": False,
            "source_pair_uid": "000-source",
        }
    )
    reverse = reverse.model_copy(
        update={"pair_uid": "000-reverse", "source_pair_uid": "000-source"}
    )
    write_jsonl(spec.pairs.path, (forward, reverse))
    spec.input.path.write_text(
        '{"item_id":"001","text":"First synthetic essay: snow 雪."}\n'
        '{"item_id":"002","text":"Second synthetic essay: sun."}\n',
        encoding="utf-8",
    )
    return spec.model_copy(
        update={
            "model": "gemini-3.5-flash-lite",
            "capture": "full",
            "prompt": spec.prompt.model_copy(
                update={
                    "structured_output": "native",
                    "native_mechanism": "gemini.generate_content.response_json_schema",
                }
            ),
        }
        | ({"generation": generation} if generation is not None else {})
    )


def _provider(spec: RunSpecV4, provider: str, endpoint: str, model: str) -> RunSpecV4:
    return RunSpecV4.model_validate(
        spec.model_dump(exclude_unset=True)
        | dict(provider=provider, endpoint=endpoint, model=model)
    )


def _terra_spec(directory: Path) -> RunSpecV3:
    directory.mkdir(exist_ok=True)
    source = load_run_spec(_TERRA_SOURCE)
    assert isinstance(source, RunSpecV3) and source.prompt.file is not None
    original = source.prompt.file.read_text(encoding="utf-8")
    template = directory / "prompt.txt"
    template.write_text(
        original.replace(
            "{{ rubric }}", "{{ rubric }}\n\n## Scored Exemplars\n\n{{ exemplars }}"
        ),
        encoding="utf-8",
    )
    data = source.model_dump(mode="json")
    data["prompt"].update(
        file=str(template),
        structured_output="native",
        native_mechanism="openai.responses.text.format",
        output_order="explanations_first",
    )
    data["execution"]["mode"] = "batch_native"
    data["capture"] = "full"
    data["generation"] = {"max_output_tokens": 8192}
    data["exemplars"] = [
        {
            "schema_version": 1,
            "exemplar_id": "001",
            "text": "Synthetic scored example with a clear introduction. 雪",
            "scores": {"introductory_sentence": "2"},
            "rationales": {
                "introductory_sentence": "It introduces the topic directly."
            },
        },
        {
            "schema_version": 1,
            "exemplar_id": "002",
            "text": "Synthetic scored example with no introduction.",
            "scores": {"introductory_sentence": "0"},
        },
    ]
    return RunSpecV3.model_validate(data)


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6-luna"])
def test_installed_openai_preview_matches_sealed_batch(
    tmp_path: Path, model: str
) -> None:
    spec = _terra_spec(tmp_path).model_copy(update={"model": model})
    assert spec.rubric is not None
    config = _config(tmp_path, spec)
    selector = ("--item-id", _TERRA_ITEM, "--trait", "introductory_sentence")
    report = _preview(config, *selector)["data"]
    (entry,) = report["requests"]
    assert report["prepared_request_preview_version"] == 1
    assert report["preparation_run_id"] == "preview"
    assert report["availability"] == "exact"
    assert report["wire_format"] == "openai-native-batch-v1"
    assert report["model"] == model
    assert report["task_kind"] == "rubric" and report["mode"] == "batch_native"
    assert report["endpoint"] == "responses" and report["provider"] == "openai"
    assert entry["decisions"] is None
    assert entry["output_format"] == "native_json_schema"
    assert entry["exemplar_ids"] == ["001", "002"]
    traits = [trait.trait_id for trait in spec.rubric.traits]
    assert len(traits) == 12 and [task["trait_id"] for task in entry["tasks"]] == traits
    assert {task["item_id"] for task in entry["tasks"]} == {_TERRA_ITEM}
    run_id = report["preparation_run_id"]
    store = tmp_path / "independent"
    _cli(
        tmp_path,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        run_id,
    )
    with open_prepared_run(run_id, store=store) as frozen:
        assert isinstance(frozen.manifest, ExecutableRunManifestV13)
        ((shard, (member,)),) = iter_verified_batch_shards(
            frozen.repository, frozen.manifest
        )
        assert entry["batch_member"] == member.model_dump(
            include={"shard_id", "member_key", "position", "row_sha256", "row_bytes"}
        )
        for field in (
            "request_uid",
            "attempt_id",
            "dependency_sha256",
            "membership_sha256",
        ):
            assert entry[field] == getattr(member, field)
        dep = frozen.dependency_for_request(member.request_uid)
        assert entry["response_sha256"] == dep.response_sha256
        assert entry["tasks"] == [
            task.model_dump(mode="json") for task in dep.request.tasks
        ]
        row = frozen.store.read(shard.input)
        assert (bytes_digest(row), len(row)) == (member.row_sha256, member.row_bytes)
        for name, identity in (("prompt", member.prompt), ("payload", member.payload)):
            raw = frozen.store.read(identity)
            assert entry[name] == {"sha256": bytes_digest(raw), "byte_length": len(raw)}
            assert entry[f"{name}_text"].encode("utf-8") == raw
        assert row.endswith(
            b',"body":' + entry["payload_text"].encode("utf-8") + b"}\n"
        )
        wire = json.loads(row)
        assert (wire["custom_id"], wire["method"], wire["url"]) == (
            member.member_key,
            "POST",
            "/v1/responses",
        )
    body = wire["body"]
    assert body["model"] == model
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    (message,) = body["input"]
    (content,) = message["content"]
    assert "prompt_cache_breakpoint" not in content
    prompt = entry["prompt_text"]
    assert content["text"] == prompt
    assert prompt == _preview(config, *selector, rendered=True)["data"]["text"]
    assert "The internet makes traveling unnecessary." in prompt
    assert prompt.index(spec.exemplars[0].text) < prompt.index(spec.exemplars[1].text)
    assert 'Scores: {"introductory_sentence": "2"}' in prompt
    assert 'Scores: {"introductory_sentence": "0"}' in prompt
    assert (
        'Rationales: {"introductory_sentence": "It introduces the topic directly."}'
        in prompt
    )
    assert "Rationales: {}" in prompt
    assert body["max_output_tokens"] == 8192
    assert not {"reasoning", "temperature", "top_p", "authorization"} & body.keys()
    response_format = body["text"]["format"]
    assert (
        response_format["type"] == "json_schema" and response_format["strict"] is True
    )
    schema = response_format["schema"]
    assert list(schema["properties"]) == ["explanations", "scores"]
    choices = schema["properties"]["scores"]["items"]["anyOf"]
    assert [c["properties"]["trait_id"]["enum"][0] for c in choices] == traits
    assert all(
        c["properties"]["category_label"]["enum"] == ["0", "1", "2"] for c in choices
    )
    absent = _preview(config, "--item-id", "missing", status=2)
    assert absent["error"]["category"] == "not_found" and absent["data"] == {}


@pytest.mark.parametrize(
    "change,value",
    [
        ("model", "gpt-6-luna-latest"),
        ("endpoint", "chat.completions"),
    ],
)
def test_terra_preview_rejects_other_batch_routes_before_references(
    tmp_path: Path, change: str, value: str
) -> None:
    spec = _terra_spec(tmp_path).model_dump(mode="json")
    spec[change] = value
    spec["rubric"] = "missing-rubric.yaml"
    config = tmp_path / "run.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    report = _preview(config, "--item-id", _TERRA_ITEM, status=2)
    assert report["error"]["category"] == "unsupported_capability"
    assert report["data"] == {}


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6-luna"])
@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("root", "provider", "anthropic"),
        ("execution", "mode", "live"),
        ("execution", "tier", "flex"),
        ("execution", "cache_policy", "explicit"),
        ("execution", "bulk_limits", {"requests_per_minute": 1}),
        ("prompt", "structured_output", "text"),
        ("prompt", "native_mechanism", None),
        ("prompt", "advanced", True),
        ("prompt", "cache_breakpoints", [{"after": "output_instructions"}]),
    ],
)
def test_prepared_preview_admits_root_before_opening_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    section: str,
    field: str,
    value: Any,
) -> None:
    spec = _terra_spec(tmp_path).model_dump(mode="json")
    spec["model"] = model
    if section == "root":
        spec[field] = value
        spec.update(endpoint="messages", model="claude-sonnet-4-6")
        spec["prompt"]["native_mechanism"] = "anthropic.messages.output_config.format"
    else:
        spec[section][field] = value
    spec["rubric"] = "missing-rubric.yaml"
    spec["exemplars"] = "outside-scope.yaml"
    (tmp_path / spec["exemplars"]).write_text(
        "not an exemplars document", encoding="utf-8"
    )
    config = tmp_path / "run.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    original_open = Path.open
    origin = config.resolve()

    def root_only(path: Path, mode: Literal["rb"]) -> IO[bytes]:
        assert path == origin
        return original_open(path, mode)

    monkeypatch.setattr(Path, "open", root_only)
    with pytest.raises(LifecycleError) as error:
        preview_prepared_request(config, item_id=_TERRA_ITEM)
    assert error.value.category == "unsupported_capability"


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6-luna"])
@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_openai_batch_preview_withholds_content_and_commitments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: str, model: str
) -> None:
    spec = _terra_spec(tmp_path)
    private = "sk-synthetic-batch-preview-secret"
    exemplar = spec.exemplars[0].model_copy(update={"text": private})
    config = _config(
        tmp_path,
        spec.model_copy(
            update={
                "model": model,
                "capture": capture,
                "exemplars": [exemplar, spec.exemplars[1]],
            }
        ),
    )
    data = _preview(config, "--item-id", _TERRA_ITEM, private=private)["data"]
    assert data == {
        "prepared_request_preview_version": 1,
        "availability": "withheld",
        "preparation_run_id": None,
        "provider": None,
        "endpoint": None,
        "model": None,
        "mode": None,
        "task_kind": None,
        "wire_format": None,
        "requests": [],
    }

    def reject_store(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Batch preview attempted to create or write a temporary store")

    monkeypatch.setattr(
        "judgmentllm.prepared_preview.tempfile.TemporaryDirectory", reject_store
    )
    monkeypatch.setattr(ArtifactStore, "staged_stream", reject_store)
    monkeypatch.setattr(ArtifactStore, "put", reject_store)
    result = preview_prepared_request(config, item_id=_TERRA_ITEM)
    assert result.availability == "withheld" and result.requests == ()


@pytest.mark.parametrize(
    "value",
    [r"location:C:\Synthetic\essay.txt", r"location:\\Synthetic\share\essay.txt"],
)
def test_private_preview_paths_after_colon_are_screened(value: str) -> None:
    assert private_preview_content(value)
    assert private_preview_content({"outer": [{"text": value}]})
    assert private_preview_content({"outer": [{value: "synthetic"}]})
    assert not private_preview_content("Reference:https://example.com/essay")


def test_terra_preview_withholds_a_colon_delimited_path_in_a_template(
    tmp_path: Path,
) -> None:
    spec = _terra_spec(tmp_path)
    assert spec.prompt.file is not None
    with spec.prompt.file.open("a", encoding="utf-8") as stream:
        stream.write("\n" + r"location:\\Synthetic\share\essay.txt" + "\n")
    data = preview_prepared_request(_config(tmp_path, spec), item_id=_TERRA_ITEM)
    assert data.availability == "withheld"
    assert data.preparation_run_id is None and data.requests == ()


def test_installed_terra_preview_accepts_long_hyphenated_text(tmp_path: Path) -> None:
    spec = _terra_spec(tmp_path)
    path = tmp_path / "responses.jsonl"
    path.write_text(
        json.dumps({"item_id": _TERRA_ITEM, "text": "ordinary-compound-text-" * 12_000})
        + "\n",
        encoding="utf-8",
    )
    config = _config(
        tmp_path,
        spec.model_copy(
            update={
                "input": spec.input.model_copy(update={"path": path, "format": "jsonl"})
            }
        ),
    )
    data = _preview(config, "--item-id", _TERRA_ITEM)["data"]
    assert data["availability"] == "exact"
    assert "ordinary-compound-text-" * 12_000 in data["requests"][0]["prompt_text"]


def test_terra_preview_screen_exhaustion_has_no_commitments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, _terra_spec(tmp_path))
    monkeypatch.setattr("judgmentllm.prepared_preview._PRIVACY_CHAR_LIMIT", 64)
    data = preview_prepared_request(config, item_id=_TERRA_ITEM)
    assert data.availability == "withheld"
    assert data.preparation_run_id is None and data.requests == ()


@pytest.mark.parametrize("large_source", [True, False])
def test_terra_preview_bounds_preparation_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large_source: bool
) -> None:
    spec = _terra_spec(tmp_path)
    source = tmp_path / "responses.jsonl"
    if large_source:
        with source.open("wb") as stream:
            stream.truncate(1024 * 1024 + 1)
    else:
        source.write_text(
            "".join(
                json.dumps({"item_id": f"{i:03d}", "text": "Synthetic input."}) + "\n"
                for i in range(65)
            ),
            encoding="utf-8",
        )
    config = _config(
        tmp_path,
        spec.model_copy(
            update={
                "input": spec.input.model_copy(
                    update={"path": source, "format": "jsonl"}
                )
            }
        ),
    )

    def reject_render(*args: Any, **kwargs: Any) -> None:
        pytest.fail("oversized preview reached the Batch renderer")

    monkeypatch.setattr(
        "judgmentllm.openai_batch_transport.render_request", reject_render
    )
    with pytest.raises(LifecycleError) as error:
        preview_prepared_request(config, item_id="000")
    assert error.value.category == "validation"
    assert ("byte bound" if large_source else "64 requests") in str(error.value)


def test_terra_preview_bounds_selected_body_before_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _terra_spec(tmp_path)
    path = tmp_path / "responses.jsonl"
    path.write_text(
        json.dumps({"item_id": _TERRA_ITEM, "text": "x" * 20_000}) + "\n",
        encoding="utf-8",
    )
    config = _config(
        tmp_path,
        spec.model_copy(
            update={
                "input": spec.input.model_copy(update={"path": path, "format": "jsonl"})
            }
        ),
    )
    assert config.stat().st_size < 100_000
    monkeypatch.setattr("judgmentllm.prepared_preview._PREVIEW_BYTE_LIMIT", 100_000)

    def reject_body(*args: Any, **kwargs: Any) -> None:
        pytest.fail("over-budget selection reached body compilation")

    monkeypatch.setattr(
        "judgmentllm.openai_batch_transport.compile_request", reject_body
    )
    with pytest.raises(LifecycleError, match="report read and output budget"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)


def test_terra_preview_rejects_repeated_item_ids_before_report_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _terra_spec(tmp_path)
    assert spec.rubric is not None
    data = spec.model_dump(mode="json")
    traits = data["rubric"]["traits"]
    traits.extend(
        traits[0] | {"trait_id": f"extra_{index:03d}"}
        for index in range(192 - len(traits))
    )
    item_id = "x" * (96 * 1024)
    path = tmp_path / "responses.jsonl"
    path.write_text(
        json.dumps({"item_id": item_id, "text": "Synthetic input."}) + "\n",
        encoding="utf-8",
    )
    data["input"] = {"path": str(path), "format": "jsonl"}
    config = _config(tmp_path, RunSpecV3.model_validate(data))

    def reject_dump(*args: Any, **kwargs: Any) -> None:
        pytest.fail(
            "oversized repeated identities reached report metadata serialization"
        )

    monkeypatch.setattr(
        "judgmentllm.prepared_preview.PreparedRequestEntry.model_dump", reject_dump
    )
    with pytest.raises(LifecycleError, match="report read and output budget"):
        preview_prepared_request(config, item_id=item_id)


def test_terra_preview_bounds_aliased_levels_before_neutral_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _terra_spec(tmp_path).model_dump(mode="json")
    levels = [
        {"label": "0", "description": "Low", "numeric_value": 0},
        {"label": "x" * (96 * 1024), "description": "Middle", "numeric_value": 1},
        {"label": "2", "description": "High", "numeric_value": 2},
    ]
    for trait in data["rubric"]["traits"]:
        # The shared list produces a YAML alias for a label that appears in
        # all twelve alternatives once the neutral schema is expanded.
        trait["levels"] = levels
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    assert config.stat().st_size < 1024 * 1024

    def reject_serialization(*args: Any, **kwargs: Any) -> None:
        pytest.fail("oversized schema reached neutral schema serialization")

    monkeypatch.setattr(
        "judgmentllm.openai_batch_transport.serialize_output_schema",
        reject_serialization,
    )
    with pytest.raises(LifecycleError, match="neutral schema byte allowance"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)


def test_terra_preview_clean_minimal_capture_has_no_commitments(tmp_path: Path) -> None:
    spec = _terra_spec(tmp_path).model_copy(update={"capture": "minimal"})
    config = _config(tmp_path, spec)
    data = preview_prepared_request(config, item_id=_TERRA_ITEM)
    assert data.availability == "minimal_capture"
    assert data.requests == () and data.preparation_run_id is None
    assert data.model is None and data.wire_format is None


def test_terra_preview_rejects_unbudgeted_batch_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, _terra_spec(tmp_path))
    monkeypatch.setattr("judgmentllm.prepared_preview._BATCH_ARTIFACT_LIMIT", 1)

    def reject_render(*args: Any, **kwargs: Any) -> None:
        pytest.fail("an exhausted allowance reached prompt rendering")

    monkeypatch.setattr(
        "judgmentllm.openai_batch_transport.render_request", reject_render
    )
    with pytest.raises(LifecycleError, match="Batch artifact budget"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)


def test_terra_preview_stops_body_encoding_at_remaining_batch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import production_transport
    from judgmentllm.output_commitments import WireByteLimitError

    config = _config(tmp_path, _terra_spec(tmp_path))
    (entry,) = preview_prepared_request(config, item_id=_TERRA_ITEM).requests
    assert entry.batch_member is not None
    total = (
        entry.prompt.byte_length
        + entry.payload.byte_length
        + entry.batch_member.row_bytes
    )
    # The body and its framed occurrence are both charged, so losing one
    # cumulative byte leaves the shared body encoder exactly one byte short.
    monkeypatch.setattr("judgmentllm.prepared_preview._BATCH_ARTIFACT_LIMIT", total - 1)
    encode = production_transport.ordered_json_bytes
    exhausted: list[int] = []

    def observe_encoding(value: object, *, byte_limit: int | None = None) -> bytes:
        try:
            return encode(value, byte_limit=byte_limit)
        except WireByteLimitError:
            assert byte_limit is not None
            exhausted.append(byte_limit)
            raise

    monkeypatch.setattr(production_transport, "ordered_json_bytes", observe_encoding)
    with pytest.raises(LifecycleError, match="Batch artifact budget"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)
    assert exhausted == [entry.payload.byte_length - 1]


def test_terra_preview_bounds_rendered_output_before_body_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _terra_spec(tmp_path)
    assert spec.prompt.file is not None
    with spec.prompt.file.open("a", encoding="utf-8") as stream:
        stream.write("\n" + "{{ response }}\n" * 100)
    config = _config(tmp_path, spec)
    monkeypatch.setattr("judgmentllm.prepared_preview._BATCH_ARTIFACT_LIMIT", 60_000)

    def reject_body(*args: Any, **kwargs: Any) -> None:
        pytest.fail("oversized prompt reached body compilation")

    monkeypatch.setattr(
        "judgmentllm.openai_batch_transport.compile_request", reject_body
    )
    with pytest.raises(LifecycleError, match="render within"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)


def test_terra_preview_charges_references_cumulatively_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _terra_spec(tmp_path)
    assert spec.rubric is not None
    rubric = tmp_path / "rubric.json"
    rubric.write_text(spec.rubric.model_dump_json() + " " * 600_000, encoding="utf-8")
    examples = tmp_path / "examples.json"
    examples.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exemplars": [
                    example.model_dump(mode="json") for example in spec.exemplars
                ],
            }
        )
        + " " * 600_000,
        encoding="utf-8",
    )
    config = tmp_path / "run.json"
    config.write_text(
        json.dumps(
            spec.model_dump(mode="json")
            | {"rubric": rubric.name, "exemplars": examples.name}
        ),
        encoding="utf-8",
    )
    original_open = Path.open
    admitted = (config.resolve(), rubric.resolve())

    def only_admitted(path: Path, mode: Literal["rb"]) -> IO[bytes]:
        assert path in admitted
        return original_open(path, mode)

    monkeypatch.setattr(Path, "open", only_admitted)
    with pytest.raises(LifecycleError, match="byte bound"):
        preview_prepared_request(config, item_id=_TERRA_ITEM)


def test_terra_preview_resolves_relative_template_symlink(tmp_path: Path) -> None:
    spec = _terra_spec(tmp_path)
    absolute = _config(tmp_path, spec)
    report = preview_prepared_request(absolute, item_id=_TERRA_ITEM)
    link = tmp_path / "template-link.txt"
    assert spec.prompt.file is not None
    try:
        link.symlink_to(spec.prompt.file.name)
    except OSError:
        pytest.skip("local filesystem does not permit symlinks")
    data = spec.model_dump(mode="json")
    data["prompt"]["file"] = link.name
    relative = tmp_path / "relative.json"
    relative.write_text(json.dumps(data), encoding="utf-8")
    assert report.availability == "exact"
    preview = preview_prepared_request(relative, item_id=_TERRA_ITEM)
    assert preview.storage_estimate is not None
    assert report.storage_estimate is not None
    assert preview.storage_estimate.estimated_peak_additional_bytes == (
        report.storage_estimate.estimated_peak_additional_bytes
    )
    assert preview.model_copy(update={"storage_estimate": None}) == report.model_copy(
        update={"storage_estimate": None}
    )


@pytest.mark.parametrize("pairwise", [False, True])
def test_installed_gemini_batch_rendered_preview_matches_preparation(
    tmp_path: Path, pairwise: bool
) -> None:
    if pairwise:
        spec = batch_preparation_case(tmp_path, pairwise=True).model_copy(
            update={"capture": "full"}
        )
        assert spec.pairs is not None
        (pair,) = read_pairs(spec.pairs)
        selector = ("--pair-uid", pair.pair_uid)
    else:
        spec = _native_batch(tmp_path)
        selector = ("--item-id", "001", "--trait", "02")
    config = _config(tmp_path, spec)
    rendered = _preview(config, *selector, rendered=True)["data"]
    assert rendered["gemini_batch_preview_version"] == 1
    assert set(rendered) == {"gemini_batch_preview_version", "text", "availability"}
    assert rendered["availability"] == "exact"
    if pairwise:
        disabled = _preview(config, *selector, status=2)
        assert disabled["error"]["category"] == "unsupported_capability"
        assert disabled["data"] == {}
        exact = None
    else:
        (exact,) = _preview(config, *selector)["data"]["requests"]
        assert exact["prompt_text"] == rendered["text"]

    run_id = "preview"
    store = tmp_path / "independent"
    _cli(
        tmp_path,
        "batch",
        "prepare",
        *(() if pairwise else ("--enable-remote",)),
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        run_id,
    )
    with open_prepared_run(run_id, store=store) as frozen:
        assert isinstance(frozen.manifest, ExecutableRunManifestV15)
        assert isinstance(frozen.manifest, ExecutableRunManifestV16) is (not pairwise)
        prompt = rendered["text"].encode("utf-8")
        prompt_digest = bytes_digest(prompt)
        ((shard, member),) = [
            (shard, member)
            for shard, members in iter_verified_batch_shards(
                frozen.repository, frozen.manifest
            )
            for member in members
            if member.prompt.sha256 == prompt_digest
        ]
        assert prompt == frozen.store.read(member.prompt)
        actual = frozen.store.read(member.payload)
        body = json.loads(actual)
        assert body["contents"][0]["parts"][0]["text"] == rendered["text"]
        dep = frozen.dependency_for_request(member.request_uid)
        if pairwise:
            assert "responseJsonSchema" not in body.get("generationConfig", {})
            assert dep.request.pair is not None
            assert dep.request.pair.original_order == ["001", "002"]
            assert dep.request.pair.presented_order == ["002", "001"]
        else:
            assert [task.trait_id for task in dep.request.tasks] == ["01", "02"]
            assert all(task.item_id == "001" for task in dep.request.tasks)
            generation = body["generationConfig"]
            assert generation["responseMimeType"] == "application/json"
            assert generation["maxOutputTokens"] == 128
            assert "temperature" not in generation and "topP" not in generation
            assert "low 雪" in json.dumps(
                generation["responseJsonSchema"], ensure_ascii=False
            )
        (row,) = [
            line
            for line in frozen.store.read(shard.input).splitlines(keepends=True)
            if json.loads(line)["key"] == member.member_key
        ]
        assert (bytes_digest(row), len(row)) == (member.row_sha256, member.row_bytes)
        if exact is not None:
            assert exact["payload_text"].encode("utf-8") == actual
            assert exact["batch_member"]["member_key"] == member.member_key
            assert exact["batch_member"]["row_sha256"] == member.row_sha256
            assert exact["batch_member"]["row_bytes"] == member.row_bytes
            assert [task["trait_id"] for task in exact["tasks"]] == ["01", "02"]
        assert (
            row
            == b'{"key":"'
            + member.member_key.encode()
            + b'","request":'
            + actual
            + b"}\n"
        )


def test_gemini_prepared_rubric_preview_respects_native_execution_scope(
    tmp_path: Path,
) -> None:
    spec = _native_batch(tmp_path)
    changed = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"concurrency": 2})}
    )
    config = _config(tmp_path, changed)
    report = _preview(config, "--item-id", "001", status=2)
    assert report["error"]["category"] == "validation"
    assert report["data"] == {}


def test_installed_gemini_rubric_preview_rejects_oversized_input_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _native_batch(tmp_path)
    assert spec.capture == "full"
    size = 16 * 1024 * 1024
    spec.input.path.write_text(
        '{"item_id":"001","text":"synthetic-oversized-source ' + "x" * size + '"}\n',
        encoding="utf-8",
    )
    assert spec.input.path.stat().st_size > size
    rubric = tmp_path / "rubric.json"
    assert spec.rubric is not None
    rubric.write_text(spec.rubric.model_dump_json(), encoding="utf-8")
    config = tmp_path / "run.json"
    config.write_text(
        json.dumps(
            spec.model_dump(mode="json", exclude_unset=True) | {"rubric": str(rubric)}
        ),
        encoding="utf-8",
    )
    report = _preview(
        config, "--item-id", "001", status=2, private="synthetic-oversized-source"
    )
    assert report["error"]["category"] == "validation"
    message = report["error"]["message"]
    assert "Source exceeds its byte bound" in message
    assert report["data"] == {}

    path_open = Path.open
    assert spec.prompt.file is not None
    permitted = {config.resolve(), rubric.resolve(), spec.prompt.file.resolve()}

    def open_small_sources_only(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        assert path in permitted
        return path_open(path, mode, buffering, encoding, errors, newline)

    def reject_artifact_access(*args: Any, **kwargs: Any) -> None:
        pytest.fail("oversized Gemini Batch preview attempted to access an artifact")

    monkeypatch.setattr(Path, "open", open_small_sources_only)
    monkeypatch.setattr(ArtifactStore, "verify", reject_artifact_access)
    monkeypatch.setattr(ArtifactStore, "read", reject_artifact_access)
    with pytest.raises(LifecycleError) as error:
        preview_prepared_request(config, item_id="001")
    assert (error.value.category, str(error.value)) == (
        "validation",
        message,
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_installed_gemini_native_choice_preview_matches_sealed_batch(
    tmp_path: Path, explicit: bool
) -> None:
    generation = (
        GenerationSpec(max_output_tokens=113, reasoning=ReasoningSpec(effort="minimal"))
        if explicit
        else None
    )
    spec = _native_batch_choices(tmp_path, generation)
    if not explicit:
        spec = spec.model_copy(update={"model": "gemini-3.8-flash"})
    config = _config(tmp_path, spec)
    if not explicit:
        document = json.loads(config.read_bytes())
        document.pop("generation", None)
        config.write_text(json.dumps(document), encoding="utf-8")
    snapshot = {
        path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()
    }
    reports = [
        _preview(config, "--pair-uid", uid)["data"]
        for uid in ("000-forward", "000-reverse")
    ]
    assert {
        path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()
    } == snapshot
    assert {path.name for path in tmp_path.iterdir() if path.is_dir()} == {"empty-home"}
    assert not list((tmp_path / "empty-home").iterdir())
    missing = _preview(config, "--pair-uid", "000-source", status=2)
    assert missing["error"]["category"] == "not_found"

    store = tmp_path / "independent"
    prepared = _cli(
        tmp_path,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        "preview",
    )
    assert prepared["data"]["batch"]["accepted_jobs"] == 0
    crosswalk = _cli(
        tmp_path, "batch", "crosswalk", "--store", str(store), "--run", "preview"
    )["data"]["rows"]
    with open_prepared_run("preview", store=store) as frozen:
        assert isinstance(frozen.manifest, ExecutableRunManifestV20)
        assert frozen.manifest.native_comparative
        ((shard, members),) = iter_verified_batch_shards(
            frozen.repository, frozen.manifest
        )
        sealed_rows = frozen.store.read(shard.input).splitlines(keepends=True)
        for index, (report, member, row, link) in enumerate(
            zip(reports, members, sealed_rows, crosswalk, strict=True)
        ):
            assert report["availability"] == "exact"
            assert report["wire_format"] == "gemini-developer-batch-preparation-v1"
            (entry,) = report["requests"]
            assert entry["output_format"] == "native_json_schema"
            assert entry["decisions"] is None
            prompt = frozen.store.read(member.prompt)
            body = frozen.store.read(member.payload)
            assert entry["prompt_text"].encode() == prompt
            assert entry["payload_text"].encode() == body
            for artifact, raw in (("prompt", prompt), ("payload", body)):
                assert entry[artifact] == {
                    "sha256": bytes_digest(raw),
                    "byte_length": len(raw),
                }
            for name in (
                "request_uid",
                "attempt_id",
                "dependency_sha256",
                "membership_sha256",
            ):
                assert entry[name] == getattr(member, name)
            assert entry["tasks"][0]["pair_uid"] == link["pair_uid"]
            assert entry["tasks"][0]["task_id"] == link["task_id"]
            order = ["001", "002"] if index == 0 else ["002", "001"]
            assert entry["batch_choice"] == {
                "original_order": ["001", "002"],
                "presented_order": order,
                "choice_aliases": ["essay_01", "essay_02"],
            }
            assert link["presented_order"] == order
            assert entry["batch_member"] == {
                "shard_id": link["shard_id"],
                "member_key": link["member_key"],
                "position": index,
                "row_sha256": bytes_digest(row),
                "row_bytes": len(row),
            }
            assert json.loads(row) == {
                "key": link["member_key"],
                "request": json.loads(body),
            }
            wire = json.loads(body)
            assert set(wire) == {"contents", "generationConfig"}
            assert wire["contents"] == [
                {"role": "user", "parts": [{"text": prompt.decode()}]}
            ]
            first, second = ("First", "Second") if index == 0 else ("Second", "First")
            assert prompt.index(f"{first} synthetic essay".encode()) < prompt.index(
                f"{second} synthetic essay".encode()
            )
            assert b"Required JSON schema:" not in prompt
            assert wire["generationConfig"] == {
                "candidateCount": 1,
                "responseMimeType": "application/json",
                "responseJsonSchema": {
                    "type": "object",
                    "properties": {
                        "winner_id": {
                            "type": "string",
                            "enum": ["essay_01", "essay_02"],
                        }
                    },
                    "required": ["winner_id"],
                    "additionalProperties": False,
                    "propertyOrdering": ["winner_id"],
                },
            } | (
                {"maxOutputTokens": 113, "thinkingConfig": {"thinkingLevel": "MINIMAL"}}
                if explicit
                else {}
            )


def test_installed_gemini_choice_preview_capture_and_unsupported_settings(
    tmp_path: Path,
) -> None:
    spec = _native_batch_choices(tmp_path).model_copy(update={"capture": "minimal"})
    config = _config(tmp_path, spec)
    selector = ("--pair-uid", "000-forward")
    minimal = _preview(config, *selector)["data"]
    assert minimal["availability"] == "minimal_capture"
    assert minimal["requests"] == [] and minimal["model"] is None
    for generation in (
        GenerationSpec(temperature=0),
        GenerationSpec(top_p=1),
        GenerationSpec(reasoning=ReasoningSpec(effort="xhigh")),
    ):
        config = _config(tmp_path, spec.model_copy(update={"generation": generation}))
        preview = _preview(config, *selector, status=2)
        prepared = _cli(
            tmp_path,
            "batch",
            "prepare",
            "--config",
            str(config),
            "--store",
            str(tmp_path / "should-not-exist"),
            "--run",
            "preview",
            status=2,
        )
        assert (
            preview["error"]["category"]
            == prepared["error"]["category"]
            == "validation"
        )
        assert preview["data"] == prepared["data"] == {}
        assert not (tmp_path / "should-not-exist").exists()

    config = _config(tmp_path, spec)
    assert spec.pairs is not None
    forward, reverse = read_pairs(spec.pairs)
    private = "PROHIBITED_SYNTHETIC_MARKER"
    reverse = reverse.model_copy(update={"metadata": {"note": private}})
    write_jsonl(spec.pairs.path, (forward, reverse))
    withheld = _preview(config, *selector, private=private)["data"]
    assert withheld["availability"] == "withheld"
    assert withheld["requests"] == [] and withheld["model"] is None


def test_installed_gemini_choice_preview_bounds_the_unselected_source(
    tmp_path: Path,
) -> None:
    spec = _native_batch_choices(tmp_path)
    with spec.input.path.open("a", encoding="utf-8") as stream:
        stream.write('{"item_id":"003","text":"' + "x" * (1024 * 1024) + '"}\n')
    report = _preview(_config(tmp_path, spec), "--pair-uid", "000-forward", status=2)
    assert report["error"]["category"] == "validation"
    assert "source exceeds its byte bound" in report["error"]["message"].lower()
    assert report["data"] == {}


def _check_decisions_artifacts(
    config: Path, preview: dict[str, Any], store: Path
) -> None:
    run_id = preview["preparation_run_id"]
    with prepare_run(config, store=store, run_id=run_id) as frozen:
        assert isinstance(frozen, DecisionsPreparedRun)
        assert preview["wire_format"] == frozen.context().protocol
        for entry in preview["requests"]:
            attempt_id = entry["attempt_id"]
            receipt = frozen.transport_for_attempt(attempt_id)
            assert entry["request_uid"] == receipt.identity.request_uid
            assert entry["dependency_sha256"] == receipt.dependency_sha256
            assert entry["membership_sha256"] == receipt.membership_sha256
            assert entry["batch_member"] is None
            assert entry["output_format"] == "native_questions"
            assert entry["decisions"]["commitment_sha256"] == receipt.commitment_sha256
            assert entry["decisions"]["questions"] == [
                question.model_dump(mode="json") for question in receipt.questions
            ]
            assert entry["decisions"]["shared_input"] == {
                "sha256": receipt.shared_input_sha256,
                "byte_length": receipt.shared_input_byte_length,
            }
            for name in ("prompt", "payload"):
                artifact = frozen.repository.get_artifact(
                    run_id, getattr(receipt, f"{name}_sha256")
                )
                raw = frozen.store.read(artifact)
                assert entry[name] == {
                    "sha256": bytes_digest(raw),
                    "byte_length": len(raw),
                }
                assert entry[f"{name}_text"].encode("utf-8") == raw


@pytest.mark.parametrize("provider,endpoint,model", _DECISIONS)
def test_installed_decisions_maps_actual_ordinal_and_choice_partitions(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    rubric = _provider(
        native_spec(tmp_path / "rubric", maximum=2), provider, endpoint, model
    )
    config = _config(tmp_path / "rubric", rubric)
    preview = _preview(config, "--item-id", "000")["data"]
    assert preview["availability"] == "exact" and preview["provider"] == provider
    assert [
        [task["trait_id"] for task in entry["tasks"]] for entry in preview["requests"]
    ] == [["00", "01"], ["02"]]
    for entry in preview["requests"]:
        for question in entry["decisions"]["questions"]:
            assert question["scale_mapping"] == [
                {"label": "00", "numeric_value": 1},
                {"label": "01", "numeric_value": 2},
                {"label": "02", "numeric_value": 7},
            ]
            assert question["pair"] is None
        assert entry["decisions"]["choice_aliases"] is None
    by_trait = _preview(config, "--item-id", "000", "--trait", "02")["data"]
    assert by_trait["requests"] == [preview["requests"][1]]
    _check_decisions_artifacts(config, preview, tmp_path / "rubric-store")

    spec = _provider(pair_spec(tmp_path / "cj", maximum=2), provider, endpoint, model)
    spec = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": "bulk_live"})}
    )
    config = _config(tmp_path / "cj", spec)
    comparison_reports: list[dict[str, Any]] = []
    orders: set[tuple[str, ...]] = set()
    for scheduled in list(project_presentation(presentation()))[:2]:
        selector = scheduled.members[1]
        comparison = _preview(config, "--pair-uid", selector.pair_uid)["data"]
        comparison_reports.append(comparison)
        assert comparison["mode"] == "bulk_live"
        (entry,) = comparison["requests"]
        info = entry["decisions"]
        assert info["source_presentation_id"] == scheduled.source_presentation_id
        assert info["presentation_id"] == scheduled.presentation_id
        assert [q["trait_id"] for q in info["questions"]] == ["01", "02"]
        assert all(
            q["pair"]["presented_order"] == selector.presented_order
            for q in info["questions"]
        )
        orders.add(tuple(selector.presented_order))
        assert all(
            q["pair"]["original_order"] == ["001", "002"] for q in info["questions"]
        )
        assert info["choice_aliases"] == ["essay_01", "essay_02"]
        body = json.loads(entry["payload_text"])
        first = info["questions"][0]["key"]
        choices = (
            [choice["value"] for choice in body["questions"][0]["choices"]]
            if provider == "openai"
            else list(body["questions"][first]["criteria"])
        )
        assert choices == info["choice_aliases"]
        assert all(q["scale_mapping"] == [] for q in info["questions"])
    assert orders == {("001", "002"), ("002", "001")}
    _check_decisions_artifacts(
        config,
        comparison_reports[0]
        | {"requests": [report["requests"][0] for report in comparison_reports]},
        tmp_path / "pair-store",
    )


def test_installed_independent_bulk_live_preview_exposes_retained_prompt(
    tmp_path: Path,
) -> None:
    instruction = "  Évaluez ce critère.\r\nKeep {{ text }} literal. 雪  "
    spec = _provider(native_spec(tmp_path, traits=2, maximum=None), *_DECISIONS[0])
    spec = RunSpecV4.model_validate(
        spec.model_dump(exclude_unset=True)
        | {
            "execution": {"mode": "bulk_live"},
            "prompt": {"output_instructions": instruction},
        }
    )
    config = _config(tmp_path, spec)
    preview = _preview(config, "--item-id", "000")["data"]
    assert preview["prepared_request_preview_version"] == 1
    assert preview["availability"] == "exact" and preview["mode"] == "bulk_live"
    first, second = preview["requests"]
    assert [entry["tasks"][0]["trait_id"] for entry in (first, second)] == ["00", "01"]
    assert _preview(config, "--item-id", "000", "--trait", "01")["data"][
        "requests"
    ] == [second]

    # The rendered command returns the first partition's display.
    rendered = _preview(config, "--item-id", "000", rendered=True)["data"]
    assert rendered["decisions_preview_version"] == 1
    assert "Assess criterion 0." in rendered["text"]
    assert "Assess criterion 1." not in rendered["text"]

    for ordinal, entry in enumerate((first, second)):
        body = json.loads(entry["payload_text"])
        assert body["model"] == "gpt-6-luna"
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert body["input"] == "Synthetic source 0."
        (wire_question,) = body["questions"]
        (commitment,) = entry["decisions"]["questions"]
        assert wire_question["type"] == commitment["kind"] == "score"
        assert wire_question["name"] == commitment["key"]
        assert [level["label"] for level in wire_question["levels"]] == [
            "00",
            "01",
            "02",
        ]
        assert commitment["scale_mapping"] == [
            {"label": "00", "numeric_value": 1},
            {"label": "01", "numeric_value": 2},
            {"label": "02", "numeric_value": 7},
        ]
        assert f"Assess criterion {ordinal}." in wire_question["instructions"]
        assert wire_question["instructions"].endswith(instruction)
    _check_decisions_artifacts(config, preview, tmp_path / "retained")

    assert first["prompt_text"] == rendered["text"]
    body = json.loads(second["payload_text"])
    assert (
        second["prompt_text"]
        == body["input"] + "\n\n" + body["questions"][0]["instructions"]
    )


@pytest.mark.parametrize(
    "marker",
    [
        "sk-syntheticpreviewmarker",
        "AIzaSyntheticPreviewMarker",
        "api_key=synthetic-preview-sentinel",
        "GEMINI_API_KEY=synthetic-preview-sentinel",
        "/tmp/synthetic path/user.txt",
        r"C:\Users\private\synthetic.txt",
        r"\\private\share\synthetic.txt",
        "//private/share/synthetic.txt",
    ],
)
def test_gemini_batch_rendered_preview_withholds_private_text(
    tmp_path: Path, marker: str
) -> None:
    spec = _native_batch(tmp_path)
    spec.input.path.write_text(
        json.dumps({"item_id": "001", "text": f"Synthetic input {marker}"}) + "\n",
        encoding="utf-8",
    )
    config = _config(tmp_path, spec)
    display = _preview(config, "--item-id", "001", rendered=True, private=marker)
    assert display["data"]["availability"] == "withheld"
    assert display["data"]["text"] == "[withheld]"


@pytest.mark.parametrize(
    "marker",
    [
        "`/synthetic/fixture/essay.txt`",
        r"`C:\Synthetic\Fixture\essay.txt`",
        "“/synthetic/fixture/essay.txt”",
        r"‘\\synthetic\fixture\essay.txt’",
    ],
)
def test_installed_preview_withholds_delimited_paths_and_exact_commitments(
    tmp_path: Path, marker: str
) -> None:
    batch_dir = tmp_path / "batch"
    batch = batch_preparation_case(batch_dir)
    spec = _provider(native_spec(tmp_path, traits=1), *_DECISIONS[2])
    record = json.dumps({"item_id": "001", "text": f"Synthetic input {marker}"}) + "\n"
    for path in (batch.input.path, spec.input.path):
        path.write_text(record, encoding="utf-8")
    config = _config(tmp_path, spec)
    with prepare_run(spec, store=tmp_path / "independent", run_id="preview") as frozen:
        assert isinstance(frozen, DecisionsPreparedRun)
        (dependency,) = frozen.iter_request_dependencies()
        attempt = frozen.repository.get_attempt_for_request(
            "preview", dependency.request.request_uid, attempt_number=1
        )
        assert attempt is not None
        receipt = frozen.transport_for_attempt(attempt.attempt_id)
        payload = frozen.repository.get_artifact("preview", receipt.payload_sha256)
        raw = frozen.store.read(payload).decode("utf-8")
        assert marker in json.loads(raw)["input"]

    report = _preview(config, "--item-id", "001", private=marker)
    assert report["data"]["availability"] == "withheld"
    assert report["data"]["requests"] == []
    serialized = json.dumps(report, ensure_ascii=False)
    assert "prompt_text" not in serialized and "payload_text" not in serialized
    assert json.dumps(raw) not in serialized
    for commitment in (
        receipt.prompt_sha256,
        receipt.payload_sha256,
        receipt.dependency_sha256,
        receipt.membership_sha256,
        receipt.commitment_sha256,
        receipt.shared_input_sha256,
    ):
        assert commitment not in serialized
    rendered = _preview(
        _config(batch_dir, batch), "--item-id", "001", rendered=True, private=marker
    )
    assert rendered["data"]["availability"] == "withheld"
    assert rendered["data"]["text"] == "[withheld]"


def test_installed_rendered_preview_rejects_gemini_v2_batch(tmp_path: Path) -> None:
    spec = batch_preparation_case(tmp_path)
    legacy = RunSpecV2.model_validate(
        spec.model_dump(exclude={"prompt", "account_scope"}) | {"schema_version": 2}
    )
    config = _config(tmp_path, legacy)
    report = _preview(config, "--item-id", "001", rendered=True, status=2)
    human = _console(
        tmp_path, "templates", "preview", "--config", str(config), "--item-id", "001"
    )
    assert report["error"]["category"] == "unsupported_capability"
    assert report["data"] == {}
    assert human.returncode == 2 and not human.stdout
    assert human.stderr.strip() == f"Error: {report['error']['message']}"


@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize(
    "field", ["strict_capabilities", "execution.tier", "rubric.traits.levels"]
)
def test_installed_openai_preview_rejects_local_incompatibilities(
    tmp_path: Path, rendered: bool, field: str
) -> None:
    spec = _provider(native_spec(tmp_path), *_DECISIONS[0]).model_dump()
    sentinel = "synthetic-preview-selection-value"
    if field == "strict_capabilities":
        spec[field] = True
    elif field == "execution.tier":
        spec["execution"]["tier"] = sentinel
    else:
        spec["rubric"]["traits"][0]["levels"] = [
            dict(label=f"{i:02d}", description=sentinel, numeric_value=i)
            for i in range(11)
        ]
    config = _config(tmp_path, RunSpecV4.model_validate(spec))
    report = _preview(
        config, "--item-id", "000", rendered=rendered, status=2, private=sentinel
    )
    assert report["error"]["category"] == "validation"
    assert field in report["error"]["message"]
    assert report["data"] == {}
    if rendered and field == "strict_capabilities":
        human = _console(
            tmp_path,
            "templates",
            "preview",
            "--config",
            str(config),
            "--item-id",
            "000",
        )
        assert human.returncode == 2 and not human.stdout
        assert human.stderr.strip() == f"Error: {report['error']['message']}"


def test_installed_prepared_preview_bounds_selection_before_body_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This selection fits the former budget that only displayed the payload.
    spec = _provider(native_spec(tmp_path, traits=5, maximum=None), *_DECISIONS[2])
    text = "Synthetic wide selection. " + "x" * 210_000 + "雪"
    spec.input.path.write_text(
        json.dumps({"item_id": "000", "text": text}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    config = _config(tmp_path, spec)
    report = _preview(config, "--item-id", "000", status=2, private=text[:100])
    assert report["error"]["category"] == "validation"
    assert "--trait" in report["error"]["message"] and report["data"] == {}

    narrow = _preview(config, "--item-id", "000", "--trait", "00")["data"]
    assert narrow["availability"] == "exact"
    (entry,) = narrow["requests"]
    assert [task["trait_id"] for task in entry["tasks"]] == ["00"]
    assert (
        bytes_digest(entry["payload_text"].encode("utf-8"))
        == entry["payload"]["sha256"]
    )

    selected_digests = {entry[name]["sha256"] for name in ("prompt", "payload")}
    read = ArtifactStore.read

    def reject_body_read(
        store: ArtifactStore,
        identity: ArtifactIdentity,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        assert identity.sha256 not in selected_digests
        return read(store, identity, max_bytes=max_bytes)

    monkeypatch.setattr(ArtifactStore, "read", reject_body_read)
    with pytest.raises(LifecycleError, match="--trait"):
        preview_prepared_request(config, item_id="000")


def test_minimal_capture_missing_selector_and_unsupported_route(tmp_path: Path) -> None:
    minimal = pair_spec(tmp_path, maximum=2).model_copy(update={"capture": "minimal"})
    config = _config(tmp_path, _provider(minimal, *_DECISIONS[2]))
    pair = next(iter(project_presentation(presentation()))).members[0]
    report = _preview(config, "--pair-uid", pair.pair_uid)["data"]
    assert report["availability"] == "minimal_capture" and report["requests"] == []
    missing = _preview(config, "--pair-uid", "/private/synthetic-missing", status=2)
    assert missing["error"]["category"] == "not_found"
    assert "/private/synthetic-missing" not in json.dumps(missing)
    assert (
        _preview(config, "--item-id", "001", status=2)["error"]["category"]
        == "validation"
    )

    mock = native_spec(tmp_path / "mock")
    report = _preview(_config(tmp_path / "mock", mock), "--item-id", "000", status=2)
    assert (
        report["error"]["category"] == "unsupported_capability" and report["data"] == {}
    )
    spec = _native_batch(tmp_path / "live")
    live = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": "live"})}
    )
    report = _preview(_config(tmp_path / "live", live), "--item-id", "001", status=2)
    assert (
        report["error"]["category"] == "unsupported_capability" and report["data"] == {}
    )


def _explicit_config(
    directory: Path, *, provider: str = "anthropic", ttl: str | None = "1h"
) -> Path:
    spec = _terra_spec(directory)
    data = spec.model_dump(mode="json")
    if provider == "anthropic":
        data.update(
            provider="anthropic", endpoint="messages", model="claude-sonnet-5-5"
        )
        data["prompt"].update(
            native_mechanism="anthropic.messages.output_config.format",
            anthropic_cache_ttl=ttl,
        )
    inputs = directory / "essays.jsonl"
    write_jsonl(
        inputs,
        [
            ResponseItem(item_id="001", text="A neighbor cared for a small garden. 雪"),
            ResponseItem(
                item_id="002", text="My draft argued for a local library, with reasons."
            ),
        ],
    )
    data["input"] = {"path": str(inputs), "format": "jsonl"}
    data["execution"]["cache_policy"] = "explicit"
    data["exemplars"][0]["metadata"] = {"z": "first field", "a": "second field"}
    data["prompt"]["cache_breakpoints"] = [
        {"after": "assessment"},
        {"after": "exemplar", "exemplar_id": "001"},
        {"after": "exemplar", "exemplar_id": "002"},
        {"after": "output_instructions"},
    ]
    config = directory / "explicit.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


@pytest.mark.parametrize(
    ("provider", "ttl"), [("openai", None), ("anthropic", None), ("anthropic", "1h")]
)
def test_explicit_batch_preview_matches_each_sealed_row(
    tmp_path: Path, provider: str, ttl: str | None
) -> None:
    config = _explicit_config(tmp_path, provider=provider, ttl=ttl)
    reports = [_preview(config, "--item-id", item)["data"] for item in ("001", "002")]
    entries = [report["requests"][0] for report in reports]
    assert entries[0]["cache"] == entries[1]["cache"]
    assert entries[0]["prompt_text"] != entries[1]["prompt_text"]
    for entry in entries:
        cache = entry["cache"]
        assert cache["version"] == 1 and cache["qualification"] == "offline_candidate"
        assert cache["provider_reference_tokens"] == (
            512 if provider == "anthropic" else 1024
        )
        assert cache["effective_ttl"] == (
            ttl or ("5m" if provider == "anthropic" else "30m")
        )
        assert len(cache["prefixes"]) == 4
        assert {mark["matching_requests"] for mark in cache["prefixes"]} == {2}
        body = json.loads(entry["payload_text"])
        if provider == "anthropic":
            blocks = body["messages"][0]["content"]
            assert all(
                block["cache_control"] == {"type": "ephemeral", "ttl": ttl or "5m"}
                for block in blocks[:-1]
            )
            assert "cache_control" not in blocks[-1] and "cache_control" not in body
            assert body["output_config"]["format"]["type"] == "json_schema"
        else:
            blocks = body["input"][0]["content"]
            assert all(
                block["prompt_cache_breakpoint"] == {"mode": "explicit"}
                for block in blocks[:-1]
            )
            assert "prompt_cache_breakpoint" not in blocks[-1]
        assert "".join(block["text"] for block in blocks) == entry["prompt_text"]
        for marker, end in zip(cache["prefixes"], range(1, 5), strict=True):
            prefix = "".join(block["text"] for block in blocks[:end]).encode()
            assert marker["prefix"] == {
                "sha256": bytes_digest(prefix),
                "byte_length": len(prefix),
            }
            assert b"neighbor cared" not in prefix and b"My draft argued" not in prefix

    store = tmp_path / "sealed"
    _cli(
        tmp_path,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        "preview",
    )
    with open_prepared_run("preview", store=store) as frozen:
        manifest = frozen.manifest
        assert isinstance(
            manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
        )
        assert manifest.cache_policy_version == 3
        ((_, members),) = iter_verified_batch_shards(frozen.repository, manifest)
        if isinstance(manifest, ExecutableRunManifestV13):
            adapter = OpenAIBatchAdapter(manifest.batch_context)
        else:
            adapter = AnthropicBatchAdapter(manifest.batch_context)
        for entry, member in zip(entries, members, strict=True):
            _, reopened = reconstruct(frozen, adapter, member)
            assert reopened.payload == entry["payload_text"].encode()
            assert entry["batch_member"]["row_sha256"] == member.row_sha256
            assert entry["batch_member"]["row_bytes"] == member.row_bytes
            assert entry["payload_text"].encode() == frozen.store.read(member.payload)
    rejected = _cli(
        tmp_path, "batch", "submit", "--store", str(store), "--run", "preview", status=2
    )
    assert rejected["error"]["category"] == "unsupported_capability"


def test_anthropic_cohort_commits_reasoning_controls(tmp_path: Path) -> None:
    config = _explicit_config(tmp_path)
    baseline = _preview(config, "--item-id", "001")["data"]["requests"][0]["cache"]
    data = json.loads(config.read_text(encoding="utf-8"))
    data["generation"]["reasoning"] = {"mode": "adaptive", "effort": "low"}
    config.write_text(json.dumps(data), encoding="utf-8")
    changed = _preview(config, "--item-id", "001")["data"]["requests"][0]["cache"]
    for old, new in zip(baseline["prefixes"], changed["prefixes"], strict=True):
        assert old["prefix"] == new["prefix"]
        assert old["cohort_sha256"] != new["cohort_sha256"]


def test_openai_batch_preview_reports_token_estimates_that_straddle_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _explicit_config(tmp_path, provider="openai")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["prompt"]["cache_breakpoints"] = data["prompt"]["cache_breakpoints"][:2]
    config.write_text(json.dumps(data), encoding="utf-8")
    (original,) = preview_prepared_request(config, item_id="001").requests
    first, second, _ = json.loads(original.payload_text)["input"][0]["content"]
    # Joining two wire blocks can change BPE merges at their boundary.
    counts: dict[str, int] = {
        first["text"]: 500,
        second["text"]: 524,
        first["text"] + second["text"]: 1023,
    }
    monkeypatch.setattr(
        cache_advisory, "_estimator", lambda: ("ready", counts.__getitem__)
    )

    (preview,) = preview_prepared_request(config, item_id="001").requests
    assert preview.payload_text == original.payload_text
    assert preview.cache is not None
    first_marker, second_marker = preview.cache.prefixes
    assert first_marker.warnings == ("below_minimum",)
    assert second_marker.warnings == ("near_minimum", "disagreement")
    assert second_marker.estimated_tokens == 1023
    assert second_marker.wire_block_estimated_tokens == 1024


def test_explicit_batch_preview_bounds_logical_tasks_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _explicit_config(tmp_path, provider="openai")
    data = json.loads(config.read_text(encoding="utf-8"))
    traits = data["rubric"]["traits"]
    traits.append({**traits[-1], "trait_id": "additional_trait"})
    config.write_text(json.dumps(data), encoding="utf-8")
    write_jsonl(
        Path(data["input"]["path"]),
        [
            ResponseItem(item_id=f"{index:03}", text=f"Synthetic essay {index}.")
            for index in range(60)
        ],
    )

    def unexpected_render(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An over-budget rubric plan reached rendering.")

    monkeypatch.setattr(
        "judgmentllm.prepared_preview.render_batch_request", unexpected_render
    )
    with pytest.raises(LifecycleError, match="768 rubric tasks") as error:
        preview_prepared_request(config, item_id="000")
    assert error.value.category == "validation"


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_explicit_batch_preview_bounds_repeated_ids_without_dumping_whole_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: str
) -> None:
    config = _explicit_config(tmp_path, provider="openai")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["capture"] = capture
    config.write_text(json.dumps(data), encoding="utf-8")
    item_id = "😀" * 150_000
    write_jsonl(
        Path(data["input"]["path"]),
        [ResponseItem(item_id=item_id, text="Synthetic essay.")],
    )

    model_dump = PreparedRequestEntry.model_dump

    def only_bounded_metadata(
        entry: PreparedRequestEntry, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        assert capture == "full", "minimal capture built a report entry"
        assert {"tasks", "prompt_text", "payload_text"} <= kwargs.get("exclude", set())
        return model_dump(entry, *args, **kwargs)

    monkeypatch.setattr(PreparedRequestEntry, "model_dump", only_bounded_metadata)
    if capture == "full":
        with pytest.raises(LifecycleError, match="report read and output budget"):
            preview_prepared_request(config, item_id=item_id)
    else:
        preview = preview_prepared_request(config, item_id=item_id)
        assert preview.availability == "minimal_capture"
        assert preview.requests == () and preview.preparation_run_id is None


def _explicit_choice_config(directory: Path, provider: str) -> Path:
    spec = _native_batch_choices(directory)
    data = spec.model_dump(mode="json")
    if provider == "anthropic":
        data.update(provider="anthropic", endpoint="messages", model="claude-haiku-5-5")
        data["prompt"]["native_mechanism"] = "anthropic.messages.output_config.format"
    else:
        data.update(provider="openai", endpoint="responses", model="gpt-6-luna")
        data["prompt"]["native_mechanism"] = "openai.responses.text.format"
    data["execution"]["cache_policy"] = "explicit"
    data["prompt"]["cache_breakpoints"] = [{"after": "assessment"}]
    config = directory / "choices.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


@pytest.mark.parametrize(
    ("provider", "pairwise"),
    [("anthropic", False), ("anthropic", True), ("openai", True)],
)
def test_ordinary_batch_preview_matches_new_sealed_paths(
    tmp_path: Path, provider: str, pairwise: bool
) -> None:
    config = (
        _explicit_choice_config(tmp_path, provider=provider)
        if pairwise
        else _explicit_config(tmp_path, provider=provider)
    )
    cfg = json.loads(config.read_text(encoding="utf-8"))
    cfg["execution"]["cache_policy"] = "off"
    cfg["prompt"].pop("cache_breakpoints")
    cfg["prompt"].pop("anthropic_cache_ttl", None)
    config.write_text(json.dumps(cfg), encoding="utf-8")
    selector = ("--pair-uid", "000-reverse") if pairwise else ("--item-id", "001")
    (entry,) = _preview(config, *selector)["data"]["requests"]
    assert "cache" not in entry
    body = json.loads(entry["payload_text"])
    if provider == "openai":
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in body["input"][0]["content"][0]
    else:
        assert "cache_control" not in body
        assert "cache_control" not in body["messages"][0]["content"][0]
    if pairwise:
        assert entry["batch_choice"]["presented_order"] == ["002", "001"]
    store = tmp_path / "sealed"
    _cli(
        tmp_path,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        "preview",
    )
    with open_prepared_run("preview", store=store) as frozen:
        manifest = frozen.manifest
        assert isinstance(
            manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
        )
        shards = iter_verified_batch_shards(frozen.repository, manifest)
        (member,) = [
            member
            for _, members in shards
            for member in members
            if member.member_key == entry["batch_member"]["member_key"]
        ]
        assert entry["payload_text"].encode("utf-8") == frozen.store.read(
            member.payload
        )
        assert entry["prompt_text"].encode("utf-8") == frozen.store.read(member.prompt)
        assert entry["batch_member"]["row_sha256"] == member.row_sha256
        assert entry["batch_member"]["row_bytes"] == member.row_bytes


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_explicit_batch_preview_preserves_comparative_reversal(
    tmp_path: Path, provider: str
) -> None:
    config = _explicit_choice_config(tmp_path, provider)
    forward, reverse = [
        _preview(config, "--pair-uid", pair)["data"]["requests"][0]
        for pair in ("000-forward", "000-reverse")
    ]
    assert forward["cache"] == reverse["cache"]
    assert reverse["cache"]["prefixes"][0]["matching_requests"] == 2
    assert forward["batch_choice"]["presented_order"] == ["001", "002"]
    assert reverse["batch_choice"]["presented_order"] == ["002", "001"]
    for entry, original_writing in [
        (forward, "First synthetic essay"),
        (reverse, "Second synthetic essay"),
    ]:
        assert original_writing == (
            "First synthetic essay"
            if entry["prompt_text"].index("First synthetic essay")
            < entry["prompt_text"].index("Second synthetic essay")
            else "Second synthetic essay"
        )
        body = json.loads(entry["payload_text"])
        if provider == "anthropic":
            schema = body["output_config"]["format"]["schema"]
        else:
            schema = body["text"]["format"]["schema"]
        assert schema["properties"]["winner_id"]["enum"] == ["essay_01", "essay_02"]


def test_explicit_batch_preview_rejects_unstable_placement_and_distinguishes_cohorts(
    tmp_path: Path,
) -> None:
    config = _explicit_config(tmp_path, provider="openai")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["execution"]["grouping"] = "independent"
    data["prompt"]["cache_breakpoints"] = [{"after": "assessment"}]
    config.write_text(json.dumps(data), encoding="utf-8")
    report = _preview(config, "--item-id", "001")["data"]
    marks = [entry["cache"]["prefixes"][0] for entry in report["requests"]]
    assert len({mark["cohort_sha256"] for mark in marks}) == len(marks) == 12
    assert {mark["matching_requests"] for mark in marks} == {2}
    assert all("multiple_cohorts" in mark["warnings"] for mark in marks)
    data["prompt"]["cache_breakpoints"] = [
        {"after": "output_instructions"},
        {"after": "assessment"},
    ]
    config.write_text(json.dumps(data), encoding="utf-8")
    rejected = _preview(config, "--item-id", "001", status=2)
    assert "out of order" in rejected["error"]["message"]


@pytest.mark.r_interop
def test_r_reads_installed_prepared_requests(tmp_path: Path) -> None:
    gemini = tmp_path / "batch"
    rubric = tmp_path / "rubric"
    cj = tmp_path / "cj"
    batch_report = _preview(_config(gemini, _native_batch(gemini)), "--item-id", "001")
    rubric_report = _preview(
        _config(rubric, _provider(native_spec(rubric, maximum=2), *_DECISIONS[0])),
        "--item-id",
        "000",
    )
    reversed_pair = next(
        p.members[0]
        for p in project_presentation(presentation())
        if p.members[0].presented_order == ["002", "001"]
    )
    pair_report = _preview(
        _config(cj, _provider(pair_spec(cj, maximum=2), *_DECISIONS[2])),
        "--pair-uid",
        reversed_pair.pair_uid,
    )
    terra = tmp_path / "terra"
    terra_report = _preview(
        _config(terra, _terra_spec(terra)), "--item-id", _TERRA_ITEM
    )
    choice = tmp_path / "gemini-choice"
    choice_report = _preview(
        _config(choice, _native_batch_choices(choice)), "--pair-uid", "000-reverse"
    )
    explicit_report = _preview(
        _explicit_config(tmp_path / "explicit"), "--item-id", "001"
    )
    explicit_choice = _preview(
        _explicit_choice_config(tmp_path / "explicit-choice", "openai"),
        "--pair-uid",
        "000-reverse",
    )
    bundle = tmp_path / "previews.json"
    bundle.write_text(
        json.dumps(
            [
                batch_report,
                rubric_report,
                pair_report,
                terra_report,
                choice_report,
                explicit_report,
                explicit_choice,
            ]
        ),
        encoding="utf-8",
    )
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required local Rscript is unavailable"
    consumed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            reports <- jsonlite::fromJSON(commandArgs(TRUE)[[1]], simplifyVector = FALSE)
            batch <- reports[[1]]$data$requests[[1]]
            body <- jsonlite::fromJSON(batch$payload_text, simplifyVector = FALSE)
            stopifnot(identical(vapply(batch$tasks, `[[`, "", "item_id"), c("001", "001")),
                      identical(vapply(batch$tasks, `[[`, "", "trait_id"), c("01", "02")),
                      identical(body$contents[[1]]$parts[[1]]$text, batch$prompt_text),
                      identical(body$generationConfig$responseMimeType, "application/json"),
                      identical(body$generationConfig$responseJsonSchema$type, "object"))
            for (report in reports) {
                stopifnot(identical(report$schema_version, 1L),
                          identical(report$status, "ok"),
                          identical(report$data$prepared_request_preview_version, 1L),
                          identical(report$data$availability, "exact"))
                for (request in report$data$requests) {
                    stopifnot(nchar(enc2utf8(request$payload_text), type = "bytes")
                              == request$payload$byte_length)
                }
            }
            rubric <- reports[[2]]$data$requests
            for (request in rubric) {
                body <- jsonlite::fromJSON(request$payload_text, simplifyVector = FALSE)
                display <- paste(c(body$input, vapply(body$questions, `[[`, "", "instructions")),
                                 collapse = "\\n\\n")
                stopifnot(identical(request$prompt_text, display),
                          nchar(enc2utf8(request$prompt_text), type = "bytes")
                            == request$prompt$byte_length)
            }
            scale <- rubric[[1]]$decisions$questions[[1]]$scale_mapping
            stopifnot(identical(length(rubric), 2L),
                      identical(rubric[[2]]$tasks[[1]]$item_id, "000"),
                      identical(rubric[[2]]$tasks[[1]]$trait_id, "02"),
                      identical(vapply(scale, `[[`, "", "label"), c("00", "01", "02")),
                      identical(vapply(scale, `[[`, 0.0, "numeric_value"), c(1, 2, 7)))
            cj <- reports[[3]]$data$requests[[1]]$decisions
            pair <- cj$questions[[1]]$pair
            stopifnot(identical(unlist(cj$choice_aliases), c("essay_01", "essay_02")),
                      identical(unlist(pair$original_order), c("001", "002")),
                      identical(unlist(pair$presented_order), c("002", "001")),
                      identical(length(cj$questions), 2L))
            terra <- reports[[4]]$data$requests[[1]]
            wire <- jsonlite::fromJSON(terra$payload_text, simplifyVector = FALSE)
            schema <- wire$text$format$schema
            stopifnot(identical(terra$exemplar_ids, list("001", "002")),
                      identical(names(schema$properties), c("explanations", "scores")),
                      identical(length(terra$tasks), 12L),
                      identical(terra$tasks[[1]]$item_id, "essay_demo_001"),
                      is.character(terra$attempt_id),
                      is.character(terra$batch_member$member_key),
                      is.null(terra$decisions), is.null(wire$reasoning),
                      identical(terra$prompt_text, wire$input[[1]]$content[[1]]$text),
                      nchar(enc2utf8(terra$prompt_text), type = "bytes")
                        == terra$prompt$byte_length)
            batch_choice <- reports[[5]]$data$requests[[1]]
            body <- jsonlite::fromJSON(batch_choice$payload_text, simplifyVector = FALSE)
            stopifnot(identical(batch_choice$tasks[[1]]$pair_uid, "000-reverse"),
                      identical(batch_choice$batch_choice$original_order, list("001", "002")),
                      identical(batch_choice$batch_choice$presented_order, list("002", "001")),
                      identical(batch_choice$batch_choice$choice_aliases,
                                body$generationConfig$responseJsonSchema$properties$winner_id$enum),
                      identical(body$contents[[1]]$role, "user"),
                      identical(body$contents[[1]]$parts[[1]]$text, batch_choice$prompt_text),
                      is.null(body$generationConfig$maxOutputTokens),
                      is.null(body$generationConfig$thinkingConfig))
            explicit <- reports[[6]]$data$requests[[1]]
            marks <- explicit$cache$prefixes
            stopifnot(identical(explicit$tasks[[1]]$item_id, "001"),
                      identical(explicit$cache$effective_ttl, "1h"),
                      identical(explicit$cache$qualification, "offline_candidate"),
                      length(marks) == 4L,
                      all(vapply(marks, `[[`, 0L, "matching_requests") == 2L),
                      all(vapply(marks, function(mark) is.null(mark$estimated_tokens), TRUE)))
            cached_choice <- reports[[7]]$data$requests[[1]]
            stopifnot(identical(cached_choice$batch_choice$presented_order, list("002", "001")),
                      identical(cached_choice$tasks[[1]]$pair_uid, "000-reverse"),
                      identical(cached_choice$cache$prefixes[[1]]$matching_requests, 2L))

            """,
            str(bundle),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert consumed.returncode == 0, (consumed.stdout, consumed.stderr)
