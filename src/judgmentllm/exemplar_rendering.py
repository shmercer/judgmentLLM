"""Stable generative exemplar rendering and exact retained-order compatibility."""

from __future__ import annotations

import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from pydantic import JsonValue

from judgmentllm.models import Exemplar
from judgmentllm.persistence.hashing import canonical_bytes

if TYPE_CHECKING:
    from judgmentllm.prompts import _ProtectedSpan  # pyright: ignore[reportPrivateUsage]

exemplar_spans: ContextVar[list[_ProtectedSpan] | None] = ContextVar(
    "generative_exemplar_spans", default=None
)

_LABELS = ("Scores: ", "Rationales: ", "Metadata: ")
_retained_blocks: ContextVar[dict[str, str] | None] = ContextVar(
    "retained_exemplar_blocks", default=None
)


def _heading(exemplar: Exemplar) -> str:
    return f"Exemplar {exemplar.exemplar_id} (reference data):\n{exemplar.text}\n"


def _values(exemplar: Exemplar) -> tuple[dict[str, JsonValue], ...]:
    return dict(exemplar.scores), dict(exemplar.rationales), exemplar.metadata


def request_exemplars(
    exemplars: Sequence[Exemplar], trait_ids: Sequence[str], *, project: bool
) -> Sequence[Exemplar]:
    """Keep the same examples in order and project only their trait annotations."""
    if not project:
        return exemplars
    selected = set(trait_ids)
    return [
        exemplar.model_copy(
            update={
                "scores": {
                    key: value
                    for key, value in exemplar.scores.items()
                    if key in selected
                },
                "rationales": {
                    key: value
                    for key, value in exemplar.rationales.items()
                    if key in selected
                },
            }
        )
        for exemplar in exemplars
    ]


def render_generative_exemplar(exemplar: Exemplar) -> str:
    """Render unordered maps consistently while preserving exemplar sequence."""
    retained = _retained_blocks.get()
    if retained is not None and exemplar.exemplar_id in retained:
        return retained[exemplar.exemplar_id]
    return _heading(exemplar) + "\n".join(
        label + json.dumps(value, ensure_ascii=False, sort_keys=True)
        for label, value in zip(_LABELS, _values(exemplar), strict=True)
    )


def retained_exemplar_blocks(
    exemplars: Sequence[Exemplar],
    verified_prompt: bytes,
    spans: Sequence[_ProtectedSpan],
) -> dict[str, str]:
    """Recover map ordering only within structurally verified exemplar spans."""
    decoder = json.JSONDecoder()
    by_id = {exemplar.exemplar_id: exemplar for exemplar in exemplars}
    blocks: dict[str, str] = {}
    for span in spans:
        exemplar = by_id[span.identifier]
        block = verified_prompt[span.start : span.end].decode("utf-8")
        heading = _heading(exemplar)
        if not block.startswith(heading):
            raise ValueError("Retained exemplar text differs from its specification.")
        end = len(heading)
        for index, (label, expected) in enumerate(
            zip(_LABELS, _values(exemplar), strict=True)
        ):
            if index:
                label = "\n" + label
            if not block.startswith(label, end):
                raise ValueError(
                    "Retained exemplar fields differ from their specification."
                )
            begin = end + len(label)
            actual, end = decoder.raw_decode(block, begin)
            # Re-encoding also rules out duplicate keys and alternate encodings.
            if canonical_bytes(actual) != canonical_bytes(expected) or (
                block[begin:end] != json.dumps(actual, ensure_ascii=False)
            ):
                raise ValueError(
                    "Retained exemplar values differ from their specification."
                )
        if end != len(block):
            raise ValueError("Retained exemplar field count is invalid.")
        blocks[exemplar.exemplar_id] = block
    return blocks


@contextmanager
def capture_exemplar_spans(*, enabled: bool) -> Generator[list[_ProtectedSpan]]:
    spans: list[_ProtectedSpan] = []
    if not enabled:
        yield spans
        return
    token = exemplar_spans.set(spans)
    try:
        yield spans
    finally:
        exemplar_spans.reset(token)


@contextmanager
def use_retained_exemplar_blocks(
    blocks: dict[str, str],
) -> Generator[None]:
    token = _retained_blocks.set(blocks)
    try:
        yield
    finally:
        _retained_blocks.reset(token)
