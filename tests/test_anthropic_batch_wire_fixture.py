"""Private parity probe for the locked Batch wire and historical V14 bytes."""

import json
from pathlib import Path
from typing import Literal

import httpx2
import pytest
from anthropic import __version__ as anthropic_version
from anthropic._base_client import AsyncAPIClient
from anthropic.resources.messages.batches import AsyncBatches
from anthropic_fixture import case
from pydantic import ValidationError

from judgmentllm import anthropic_batch_transport as transport
from judgmentllm import load_run_spec, prepare_batch
from judgmentllm.anthropic_batch_transport import AnthropicBatchWireFixture
from judgmentllm.anthropic_transport import OutputCommitmentV5
from judgmentllm.batch_models import AnthropicBatchShardV1
from judgmentllm.config import ExecutionSpec, GenerationSpec, RunSpecV3
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.native_batch import rows
from judgmentllm.planning import PlannedRequest
from judgmentllm.preparation import open_prepared_run, prepare_run
from judgmentllm.preparation.batch import members_for, reconstruct
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.reasoning import ReasoningSpec
from scripts.anthropic_batch_fixture import write_case

PROMPT = "Synthetic rubric input. 雪"


def _candidate(
    tmp_path: Path,
    *,
    model: str = "claude-sonnet-4-6",
    cache: Literal["explicit"] | None = None,
    generation: GenerationSpec | None = None,
) -> tuple[RunSpecV3, PlannedRequest]:
    spec, dependency, _ = case(tmp_path, policy="native")
    execution = ExecutionSpec.model_validate(
        dict(spec.execution) | {"mode": "batch_native", "cache_policy": cache}
    )
    return (
        RunSpecV3.model_validate(
            dict(spec)
            | {
                "account_scope": None,
                "execution": execution,
                "generation": generation,
                "model": model,
            }
        ),
        dependency.request,
    )


async def assert_sdk_post(body: bytes) -> None:
    captured: list[httpx2.Request] = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msgbatch_wire_fixture",
                "type": "message_batch",
                "processing_status": "in_progress",
                "created_at": "2026-11-01T00:00:00Z",
                "expires_at": "2026-11-02T00:00:00Z",
                "request_counts": {
                    "processing": 1,
                    "succeeded": 0,
                    "errored": 0,
                    "canceled": 0,
                    "expired": 0,
                },
            },
        )

    # Use the actual SDK resource and request encoder without the credential client.
    async with AsyncAPIClient(
        version=anthropic_version,
        base_url=transport.BATCH_ORIGIN,
        _strict_response_validation=True,
        max_retries=0,
        open_telemetry=False,
        custom_headers={"anthropic-version": "2026-10-21"},
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(receive), trust_env=False
        ),
    ) as client:
        await AsyncBatches(client).create(requests=json.loads(body)["requests"])

    (sent,) = captured
    assert sent.method == "POST"
    assert str(sent.url) == transport.BATCH_ORIGIN + transport.BATCH_PATH
    assert sent.headers["anthropic-version"] == "2026-10-21"
    assert "authorization" not in sent.headers
    assert "x-api-key" not in sent.headers
    assert sent.content == body


async def _assert_fixture_post(wire: AnthropicBatchWireFixture) -> None:
    assert wire.scope.api_version == "2026-10-21"
    await assert_sdk_post(
        b'{"requests":[{"custom_id":"wire_fixture","params":' + wire.params + b"}]}"
    )


@pytest.mark.asyncio
async def test_native_format_and_effort_share_batch_output_config(
    tmp_path: Path,
) -> None:
    generation = GenerationSpec(
        max_output_tokens=512, reasoning=ReasoningSpec(effort="low", mode="adaptive")
    )
    spec, request = _candidate(
        tmp_path, model="claude-sonnet-5-5", generation=generation
    )
    wire = AnthropicBatchWireFixture.compile(spec, request, prompt=PROMPT)
    assert wire.reasoning_policy is not None
    assert wire.reasoning_policy.requested == generation.reasoning
    assert wire.request_policy.service_tier is None
    assert wire.request_policy.cache == "off"
    params = json.loads(wire.params)
    output_config = params.pop("output_config")
    assert set(output_config) == {"format", "effort"}
    assert output_config["effort"] == "low"
    native = output_config["format"]
    assert native["type"] == "json_schema"
    assert native["schema"]["required"] == ["scores"]
    assert native["schema"]["additionalProperties"] is False
    assert params == {
        "max_tokens": 512,
        "messages": [{"role": "user", "content": PROMPT}],
        "model": "claude-sonnet-5-5",
        "stream": False,
        "thinking": {"type": "adaptive"},
    }
    await _assert_fixture_post(wire)
    with pytest.raises(ValueError, match="limited to offline preparation"):
        transport.require_anthropic_batch(spec, for_dispatch=True)


@pytest.mark.asyncio
async def test_batch_cache_requires_explicit_policy_and_exact_fixture_scope(
    tmp_path: Path,
) -> None:
    off, request = _candidate(tmp_path)
    uncached = AnthropicBatchWireFixture.compile(
        off, request, prompt=PROMPT, allow_explicit_cache=True
    )
    assert uncached.request_policy.cache == "off"
    assert json.loads(uncached.params)["messages"] == [
        {"role": "user", "content": PROMPT}
    ]
    assert uncached.request_policy.effective_max_tokens == 4096

    explicit, _ = _candidate(tmp_path, cache="explicit")
    with pytest.raises(ValueError, match="exact Anthropic Batch fixture scope"):
        AnthropicBatchWireFixture.compile(explicit, request, prompt=PROMPT)
    other, _ = _candidate(tmp_path, cache="explicit", model="claude-sonnet-5-5")
    with pytest.raises(ValueError, match="exact Anthropic Batch fixture scope"):
        AnthropicBatchWireFixture.compile(
            other, request, prompt=PROMPT, allow_explicit_cache=True
        )
    cached = AnthropicBatchWireFixture.compile(
        explicit, request, prompt=PROMPT, allow_explicit_cache=True
    )
    assert cached.request_policy.cache == "explicit_whole_text_5m"
    params = json.loads(cached.params)
    assert params.pop("messages") == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": PROMPT,
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                }
            ],
        }
    ]
    baseline = json.loads(uncached.params)
    del baseline["messages"]
    assert params == baseline
    await _assert_fixture_post(uncached)
    await _assert_fixture_post(cached)


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_batch_wire_rejects_configured_sampling_before_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    def unexpected_sdk() -> None:
        pytest.fail("unsupported sampling reached SDK readiness")

    monkeypatch.setattr(transport, "require_sdk", unexpected_sdk)
    spec, request = _candidate(
        tmp_path, generation=GenerationSpec.model_validate({field: 1})
    )
    preflight = "Anthropic Batch fixture preflight (API 2026-10-21) failed. "
    with pytest.raises(ValueError) as sampling:
        AnthropicBatchWireFixture.compile(spec, request, prompt=PROMPT)
    assert str(sampling.value) == (
        f"{preflight}generation.{field} is unsupported for this provider, "
        "endpoint, and model"
    )

    unverified, request = _candidate(
        tmp_path, generation=GenerationSpec(reasoning=ReasoningSpec(effort="low"))
    )
    with pytest.raises(ValueError) as reasoning:
        AnthropicBatchWireFixture.compile(unverified, request, prompt=PROMPT)
    assert str(reasoning.value) == (
        f"{preflight}generation.reasoning requires exact "
        "provider/endpoint/model/SDK control evidence"
    )


def test_batch_wire_requires_native_format_before_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, request = _candidate(tmp_path)
    text = RunSpecV3.model_validate(
        dict(spec) | {"prompt": {"structured_output": "text"}}
    )

    def unexpected_sdk() -> None:
        pytest.fail("out-of-scope wire fixture reached SDK readiness")

    monkeypatch.setattr(transport, "require_sdk", unexpected_sdk)
    with pytest.raises(ValueError) as raised:
        AnthropicBatchWireFixture.compile(text, request, prompt=PROMPT)
    assert raised.value.args == (
        "Anthropic Batch wire fixture requires V3 native Messages",
    )


@pytest.mark.parametrize(
    "explicit_reasoning", [False, True], ids=["omitted", "adaptive"]
)
def test_batch_output_commitment_requires_agreeing_identities(
    tmp_path: Path, explicit_reasoning: bool
) -> None:
    generation = (
        GenerationSpec(reasoning=ReasoningSpec(mode="adaptive"))
        if explicit_reasoning
        else None
    )
    spec, request = _candidate(
        tmp_path, model="claude-haiku-5-5", generation=generation
    )
    output = transport._output(spec, request)  # pyright: ignore[reportPrivateUsage]
    authority = transport.batch_authority_sha256(spec.model)
    assert output.context_sha256 == output.selection.authority_sha256 == authority
    assert OutputCommitmentV5.model_validate(dict(output)) == output

    other = "0" * 64
    for context, selection in ((authority, other), (other, authority)):
        with pytest.raises(ValidationError, match="evidence_invalid"):
            OutputCommitmentV5.model_validate(
                dict(output)
                | {
                    "context_sha256": context,
                    "selection": dict(output.selection)
                    | {"authority_sha256": selection},
                }
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ttl, control",
    [
        ("5m", "default"),
        ("1h", "default"),
        ("5m", "reasoning"),
        ("5m", "output"),
        (None, "output"),
    ],
)
async def test_semantic_markers_survive_pinned_batch_sdk(
    tmp_path: Path, ttl: str | None, control: str
) -> None:
    config = write_case(tmp_path, capture="full", count=2)
    data = load_run_spec(config).model_dump(mode="json")
    data["model"] = "claude-sonnet-5-5" if control == "default" else "claude-sonnet-5-6"
    if control == "reasoning":
        data["generation"] = {
            "max_output_tokens": 256,
            "reasoning": {"effort": "medium", "mode": "adaptive"},
        }
    elif control == "output":
        data["generation"] = {"max_output_tokens": 256}
    data["execution"]["cache_policy"] = "explicit" if ttl is not None else "off"
    data["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
        cache_breakpoints=[{"after": "assessment"}] if ttl is not None else None,
        anthropic_cache_ttl=ttl,
    )
    config = tmp_path / "cache.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    spec = load_run_spec(config)
    adapter = AnthropicBatchAdapter(transport.batch_context(spec))
    capabilities = adapter.capabilities(spec)
    if control == "output":
        # Exercise the same compiler on both policies without invoking the
        # exact-model authority gate for earlier unmanaged original waves.
        with prepare_run(
            config,
            store=store,
            run_id="001",
            capabilities=capabilities,
            exhaustive_rendering=True,
            _batch_adapter=adapter,
        ):
            pass
    else:
        prepare_batch(config, store=store, run_id="001")
    with open_prepared_run(
        "001", store=store, spec=spec, capabilities=capabilities
    ) as prepared:
        (shard,) = rows(
            prepared.repository, "batch_preparations", "001", AnthropicBatchShardV1
        )
        sealed = prepared.store.read(shard.input)
        for member in members_for(prepared, shard.shard_id):
            _, wire = reconstruct(prepared, adapter, member)
            assert isinstance(wire, transport.PreparedAnthropicBatchRequest)
            assert wire.output_commitment.request_policy.cache_ttl == ttl
            if control == "reasoning":
                policy = wire.output_commitment.reasoning_policy
                assert policy is not None and policy.capabilities.sdk_shape_only
                assert policy.capabilities.documented_default_effort is None
            assert wire.payload == prepared.store.read(member.payload)
    parsed = json.loads(sealed)["requests"]
    if control == "reasoning":
        for row in parsed:
            params = row["params"]
            assert params["model"] == "claude-sonnet-5-6"
            assert params["thinking"] == {"type": "adaptive"}
            assert params["output_config"]["effort"] == "medium"
        with pytest.raises(ValueError, match="limited to offline Batch preparation"):
            transport.require_anthropic_batch(spec, for_dispatch=True)
        data["model"] = "claude-sonnet-5-5"
        data["generation"] = {
            "max_output_tokens": 256,
            "reasoning": {"effort": "medium", "mode": "between_tools"},
        }
        config.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="reasoning"):
            transport.require_anthropic_batch(load_run_spec(config))
    if control == "output":
        for row in parsed:
            params = row["params"]
            assert params["model"] == "claude-sonnet-5-6"
            assert params["max_tokens"] == 256
            assert "thinking" not in params and "effort" not in params["output_config"]
            assert "format" in params["output_config"]
        caps = transport.batch_capabilities(spec).generation
        assert caps is not None and caps.max_output_tokens.supported is True
        assert caps.max_output_tokens.maximum is None
        for sampling in ("temperature", "top_p"):
            data["generation"] = {"max_output_tokens": 256, sampling: 0.25}
            config.write_text(json.dumps(data), encoding="utf-8")
            with pytest.raises(
                ValueError, match="requires temperature and top_p to be omitted"
            ):
                transport.require_anthropic_batch(load_run_spec(config))
    blocks = [row["params"]["messages"][0]["content"] for row in parsed]
    if ttl is not None:
        assert blocks[0][0] == blocks[1][0]
        assert blocks[0][-1]["text"] != blocks[1][-1]["text"]
        assert blocks[0][0]["cache_control"] == {"type": "ephemeral", "ttl": ttl}
        assert all("cache_control" not in row[-1] for row in blocks)
    else:
        assert all("cache_control" not in block for row in blocks for block in row)
    await assert_sdk_post(sealed)


def test_historical_v14_reconstructs_original_batch_bytes(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="full", count=1)
    store = tmp_path / "store"
    prepared_status = prepare_batch(config, store=store, run_id="001")
    manifest_path = prepared_status.artifacts["manifest"]
    assert manifest_path is not None
    manifest_bytes = Path(manifest_path).read_bytes()
    spec = load_run_spec(config)
    adapter = AnthropicBatchAdapter(transport.batch_context(spec))

    with open_prepared_run(
        "001", store=store, spec=spec, capabilities=adapter.capabilities(spec)
    ) as prepared:
        assert isinstance(prepared.manifest, ExecutableRunManifestV14)
        assert canonical_bytes(prepared.manifest) == manifest_bytes
        assert prepared.manifest.capabilities is not None
        capability = prepared.manifest.generation.capabilities
        assert capability is not None
        assert prepared.manifest.capabilities.generation == capability
        assert "reasoning" not in capability.model_dump(mode="json")
        (shard,) = rows(
            prepared.repository, "batch_preparations", "001", AnthropicBatchShardV1
        )
        (member,) = members_for(prepared, shard.shard_id)
        _, wire = reconstruct(prepared, adapter, member)
        assert isinstance(wire, transport.PreparedAnthropicBatchRequest)
        assert wire.preparation_version == 11
        assert wire.output_commitment.reasoning_policy is None
        prompt = prepared.store.read(member.prompt).decode("utf-8")
        expected_params = (
            b'{"max_tokens":4096,"messages":[{"role":"user","content":'
            + canonical_bytes(prompt)
            + b'}],"model":"claude-sonnet-4-6","service_tier":"standard_only","stream":false}'
        )
        assert wire.payload == prepared.store.read(member.payload) == expected_params
        assert prepared.store.read(shard.input) == (
            b'{"requests":[{"custom_id":'
            + canonical_bytes(member.member_key)
            + b',"params":'
            + expected_params
            + b"}]}"
        )
