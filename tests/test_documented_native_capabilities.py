"""Ordinary transport admission for reusable native scientific schemas."""

import json
from pathlib import Path
from types import ModuleType
from typing import Literal

import pytest
from assessment_fixture import assessment_case

from judgmentllm import anthropic_transport, gemini_transport, production_transport
from judgmentllm.config import GenerationSpec
from judgmentllm.models import Level, PairTask, ResponseItem
from judgmentllm.native_selection import NativeExecutionScopeUnavailable
from judgmentllm.planning import plan_record
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.providers.anthropic import AnthropicAdapter
from judgmentllm.providers.gemini import GeminiAdapter
from judgmentllm.providers.openai import OpenAIAdapter
from judgmentllm.transport import TransportIntegrityError, physical_identity

_ROUTES = [
    (
        production_transport,
        "openai",
        "responses",
        "gpt-6-luna",
        "openai.responses.text.format",
    ),
    (
        anthropic_transport,
        "anthropic",
        "messages",
        "claude-haiku-5-5",
        "anthropic.messages.output_config.format",
    ),
    (
        gemini_transport,
        "gemini",
        "models.generate_content",
        "gemini-3.5-flash-lite",
        "gemini.generate_content.response_json_schema",
    ),
]


@pytest.mark.parametrize("transport,provider,endpoint,model,mechanism", _ROUTES)
@pytest.mark.parametrize("mode", ("live", "bulk_live"))
@pytest.mark.parametrize("pairwise", (False, True))
def test_ordinary_native_admission_reuses_route_for_new_content(
    tmp_path: Path,
    transport: ModuleType,
    provider: str,
    endpoint: str,
    model: str,
    mechanism: str,
    mode: Literal["live", "bulk_live"],
    pairwise: bool,
) -> None:
    spec, dependency, responses = assessment_case(
        tmp_path,
        provider=provider,
        endpoint=endpoint,
        mechanism=mechanism,
        policy="native",
        layout="together",
        explanations=False,
        grouped=True,
        pairwise=pairwise,
        ties=False,
        generation=GenerationSpec(max_output_tokens=2048),
        strict=False,
    )
    spec.account_scope = None
    spec.model = model
    spec.execution.mode = mode
    spec.execution.cache_policy = "off"
    spec.strict_capabilities = True
    adapter = {
        "openai": OpenAIAdapter,
        "anthropic": AnthropicAdapter,
        "gemini": GeminiAdapter,
    }[provider](endpoint, model)
    adapter.validate_new_run(spec)

    def lookup(kind: str, identity: str) -> ResponseItem | PairTask:
        if kind == "pair":
            assert dependency.request.pair is not None
            return dependency.request.pair
        return responses[identity]

    def prepare():
        return transport.prepare_production_request(
            spec,
            dependency,
            physical_identity("original", dependency.request.request_uid, "attempt-1"),
            transport.production_context(spec),
            lookup=lookup,
        )

    original = prepare()
    assert original.output_commitment.selection.authority_kind == "documented"
    assert original.output_commitment.projection.mechanism == mechanism

    responses["001"] = ResponseItem(
        item_id="001", text="The drummer moved to Montréal."
    )
    if pairwise:
        spec.criteria[0] = spec.criteria[0].model_copy(
            update={
                "description": "Judge how the conclusion follows from the evidence."
            }
        )
        record = dependency.request.pair
        assert record is not None
    else:
        assert spec.rubric is not None
        spec.rubric.traits[0] = spec.rubric.traits[0].model_copy(
            update={
                "description": "Score how the conclusion follows from the evidence.",
                "levels": [Level(label="emergente"), Level(label="développé")],
            }
        )
        record = responses["001"]
    request = next(plan_record(spec, record, capabilities=adapter.capabilities(spec)))
    dependency = RequestDependency(request=request, dependency_sha256="1" * 64)
    changed = prepare()
    assert changed.payload != original.payload
    assert (
        changed.output_commitment.selection.authority_sha256
        == original.output_commitment.selection.authority_sha256
    )
    if not pairwise:
        assert (
            changed.output_commitment.projection
            != original.output_commitment.projection
        )

    spec.strict_capabilities = False
    spec.account_scope = "another-scope"
    with pytest.raises(NativeExecutionScopeUnavailable):
        prepare()
    spec.account_scope = None
    spec.generation = GenerationSpec(top_p=0.8, max_output_tokens=2048)
    if provider == "gemini":
        assert json.loads(prepare().payload)["generationConfig"]["topP"] == 0.8
    else:
        with pytest.raises((TransportIntegrityError, NativeExecutionScopeUnavailable)):
            prepare()
