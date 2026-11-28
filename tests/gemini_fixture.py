"""Private deterministic Gemini fixture helpers; no provider authority."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

from assessment_fixture import assessment_case

from judgmentllm.config import GenerationSpec, RunSpecV3
from judgmentllm.gemini_transport import (
    GeminiProductionContext,
    PreparedRequestV6,
    _qualification_context,
    prepare_production_request,
    production_context,
)
from judgmentllm.io import write_jsonl
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.transport import physical_identity


def case(
    tmp_path: Path,
    *,
    endpoint: str = "models.generate_content",
    policy: Literal["auto", "native", "text"] = "text",
    layout: Literal["together", "scores_first", "explanations_first"] = "together",
    explanations: bool = False,
    grouped: bool = True,
    pairwise: bool = False,
    ties: bool = False,
    generation: GenerationSpec | None = None,
    strict: bool = False,
    mechanism: str = "gemini.generate_content.response_json_schema",
) -> tuple[RunSpecV3, RequestDependency, dict[str, ResponseItem]]:
    return assessment_case(
        tmp_path,
        provider="gemini",
        endpoint=endpoint,
        mechanism=mechanism,
        policy=policy,
        layout=layout,
        explanations=explanations,
        grouped=grouped,
        pairwise=pairwise,
        ties=ties,
        generation=generation,
        strict=strict,
    )


def wire_for(
    tmp_path: Path, *, probe: bool = False, **kwargs: Any
) -> tuple[PreparedRequestV6, RunSpecV3, RequestDependency, GeminiProductionContext]:
    spec, dep, records = case(tmp_path, **kwargs)
    context = (
        _qualification_context(spec, source_commit="a" * 40)
        if probe
        else production_context(spec)
    )

    def lookup(kind: str, ident: str) -> ResponseItem | PairTask:
        if kind == "pair":
            assert dep.request.pair is not None
            return dep.request.pair
        return records[ident]

    template = (
        "Compare.\n{{ criterion }}\n{{ first_response }}\n{{ second_response }}\n{{ output_instructions }}"
        if spec.allow_ties
        else None
    )
    wire = prepare_production_request(
        spec,
        dep,
        physical_identity("run-001", dep.request.request_uid, "attempt-001"),
        context,
        lookup=cast(Any, lookup),
        template=template,
    )
    return wire, spec, dep, context


def batch_preparation_case(
    directory: Path, *, pairwise: bool = False, empty: bool = False
) -> RunSpecV3:
    directory.mkdir(parents=True, exist_ok=True)
    spec, dependency, responses = case(
        directory,
        pairwise=pairwise,
        policy="text" if pairwise else "auto",
        explanations=not pairwise,
        layout="together" if pairwise else "scores_first",
        generation=None
        if pairwise
        else GenerationSpec(temperature=0, max_output_tokens=128),
    )
    template = directory / "batch.j2"
    template.write_text(
        "{{ criterion }}\n{{ first_response }}\n{{ second_response }}\n{{ output_instructions }}"
        if pairwise
        else "{{ rubric }}\n{{ response }}\n{{ output_instructions }}",
        encoding="utf-8",
    )
    write_jsonl(spec.input.path, () if empty else responses.values())
    if pairwise:
        assert spec.pairs is not None and dependency.request.pair is not None
        write_jsonl(spec.pairs.path, (dependency.request.pair,))
    return spec.model_copy(
        update={
            "model": "synthetic-batch",
            "account_scope": None,
            "capture": "minimal" if pairwise else "full",
            "prompt": spec.prompt.model_copy(update={"preset": None, "file": template}),
            "execution": spec.execution.model_copy(update={"mode": "batch_native"}),
        }
    )
