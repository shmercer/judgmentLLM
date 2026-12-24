"""Additive production output representation using renderer 3's protected text."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

from pydantic import Field, JsonValue, model_validator

from judgmentllm.config import RunSpecV3
from judgmentllm.gemini_transport import OutputCommitmentV6
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_prompts import _render_text_v3
from judgmentllm.output_contracts import generate_output_schema
from judgmentllm.planning import PlannedRequest
from judgmentllm.production_prompts import cache_prefixes
from judgmentllm.production_transport import CachePrefixV1
from judgmentllm.prompts import PromptError, RenderedPrompt, _ProtectedSpan
from judgmentllm.transport import OutputCommitmentV3, _TransportModel

# Shared renderer primitives retain all existing protection and size checks.
# pyright: reportPrivateUsage=false


class RenderedGeminiPromptV1(RenderedPrompt, _TransportModel):
    """Renderer 3 text attached to an independently versioned production output."""

    renderer_version: Literal[3] = 3
    text: str = Field(repr=False)
    output_schema: dict[str, JsonValue] = Field(repr=False)
    output_commitment: OutputCommitmentV6 = Field(repr=False)  # pyright: ignore[reportIncompatibleVariableOverride]
    named_cache_prefix: CachePrefixV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def exact_schema(self) -> RenderedGeminiPromptV1:
        if self.output_schema != generate_output_schema(
            self.output_commitment.contract
        ):
            raise ValueError("production rendered schema differs")
        return self


def render_gemini_request(
    spec: RunSpecV3,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    output_commitment: OutputCommitmentV6,
) -> RenderedGeminiPromptV1:
    """Render independently validated output through the unchanged renderer 3."""
    from judgmentllm.gemini_transport import OutputCommitmentV6

    try:
        output = OutputCommitmentV6.model_validate(dict(output_commitment))
        # The private renderer consumes the common contract/presentation fields;
        # it does not validate or dispatch a synthetic physical transport.
        selector = output.named_cache_boundary
        spans: list[_ProtectedSpan] | None = [] if selector is not None else None
        text = _render_text_v3(
            spec,
            template,
            request,
            lookup,
            cast(OutputCommitmentV3, output),
            protected_spans=spans,
        )
        prefix = None
        if selector is not None:
            if spec.prompt.cache_breakpoints != [selector] or spans is None:
                raise ValueError("Expected an original protected Gemini prefix.")
            (prefix,) = cache_prefixes(text, spans, (selector,))
        return RenderedGeminiPromptV1(
            text=text,
            exemplar_ids=[item.exemplar_id for item in spec.exemplars],
            output_schema=generate_output_schema(output.contract),
            output_commitment=output,
            named_cache_prefix=prefix,
        )
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        raise PromptError(
            "Production prompt does not satisfy its output contract."
        ) from None
