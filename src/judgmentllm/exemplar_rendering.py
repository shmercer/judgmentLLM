"""Stable generative exemplar rendering and exact retained-order compatibility."""

from __future__ import annotations

import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from pydantic import JsonValue

from judgmentllm.models import Exemplar
from judgmentllm.persistence.hashing import canonical_bytes

_LABELS = ("Scores: ", "Rationales: ", "Metadata: ")
_retained_blocks: ContextVar[dict[str, str] | None] = ContextVar(
    "retained_exemplar_blocks", default=None
)


def _heading(exemplar: Exemplar) -> str:
    return f"Exemplar {exemplar.exemplar_id} (reference data):\n{exemplar.text}\n"


def _values(exemplar: Exemplar) -> tuple[dict[str, JsonValue], ...]:
    return dict(exemplar.scores), dict(exemplar.rationales), exemplar.metadata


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
    exemplars: Sequence[Exemplar], verified_prompt: str
) -> dict[str, str]:
    """Read historical map order from exact, already verified prompt bytes.

    Accept an entire exemplar block only when its heading, text and all map
    values equal the frozen specification. The caller must still reconstruct
    and compare the entire prompt and transport against their commitments.
    """
    decoder = json.JSONDecoder()
    blocks: dict[str, str] = {}
    for exemplar in exemplars:
        heading = _heading(exemplar)
        prefix = heading + _LABELS[0]
        start = verified_prompt.find(prefix)
        while start >= 0:
            end = start + len(heading)
            for index, (label, expected) in enumerate(
                zip(_LABELS, _values(exemplar), strict=True)
            ):
                if index:
                    label = "\n" + label
                if not verified_prompt.startswith(label, end):
                    break
                begin = end + len(label)
                try:
                    actual, end = decoder.raw_decode(verified_prompt, begin)
                    # Re-encoding rules out duplicate keys, non-exemplar suffixes
                    # inside a map and alternate JSON encodings.
                    if canonical_bytes(actual) != canonical_bytes(
                        expected
                    ) or verified_prompt[begin:end] != json.dumps(
                        actual, ensure_ascii=False
                    ):
                        break
                except (ValueError, TypeError, RecursionError):
                    break
            else:
                text = verified_prompt[start:end]
                previous = blocks.setdefault(exemplar.exemplar_id, text)
                if text != previous:
                    raise ValueError("Retained exemplar presentation is ambiguous.")
            start = verified_prompt.find(prefix, start + len(prefix))
    return blocks


@contextmanager
def use_retained_exemplar_blocks(
    blocks: dict[str, str],
) -> Generator[None]:
    token = _retained_blocks.set(blocks)
    try:
        yield
    finally:
        _retained_blocks.reset(token)
