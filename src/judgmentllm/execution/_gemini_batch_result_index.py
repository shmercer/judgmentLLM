"""Paged Gemini member proof for a single immutable result source."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol, Self

from pydantic import Field, model_validator

from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_batch_models import GeminiBatchRowV1
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError

_PAGE_ROWS = 128
_PAGE_BYTES = 65_536


class GeminiBatchIndexPageV1(EvidenceModel):
    first: int = Field(ge=0)
    count: int = Field(gt=0, le=_PAGE_ROWS)
    artifact: ArtifactIdentity
    last_prefix_sha256: SHA256

    @model_validator(mode="after")
    def artifact_shape(self) -> Self:
        if (
            self.artifact.relative_path is None
            or self.artifact.media_type != "application/x-ndjson"
            or not 0 < self.artifact.byte_length <= _PAGE_BYTES
        ):
            raise ValueError("Gemini Batch index page has no bounded retained artifact")
        return self


class GeminiBatchResultIndexV1(EvidenceModel):
    source_id: SHA256
    row_count: int = Field(ge=0)
    pages: tuple[GeminiBatchIndexPageV1, ...]

    @model_validator(mode="after")
    def contiguous(self) -> Self:
        next_position = 0
        for page in self.pages:
            remaining = self.row_count - next_position
            if page.first != next_position or page.count != min(_PAGE_ROWS, remaining):
                raise ValueError("Gemini Batch index pages do not cover their source")
            next_position += page.count
        if next_position != self.row_count:
            raise ValueError("Gemini Batch index rows do not match the page counts")
        return self


class IndexPageReader(Protocol):
    def read(self, identity: ArtifactIdentity, *, max_bytes: int) -> bytes: ...


class IndexPageWriter(Protocol):
    def put_stream(
        self, pieces: Iterable[bytes], media_type: str, /
    ) -> ArtifactIdentity: ...


def _chain(source_id: str, boundary: str | None, row: GeminiBatchRowV1 | None) -> str:
    if boundary is None:
        return semantic_digest("gemini-batch-index-origin-v1", source_id)
    return semantic_digest("gemini-batch-index-prefix-v1", [source_id, boundary, row])


def write_result_index(
    store: IndexPageWriter, source_id: str, rows: Iterable[GeminiBatchRowV1]
) -> GeminiBatchResultIndexV1:
    """Write eligible row proof in bounded pages without changing old EOF records."""
    seen: set[str] = set()
    pages: list[GeminiBatchIndexPageV1] = []
    pending: list[bytes] = []
    position = 0
    prefix = _chain(source_id, None, None)

    def flush() -> None:
        pages.append(
            GeminiBatchIndexPageV1(
                first=position - len(pending),
                count=len(pending),
                artifact=store.put_stream(pending, "application/x-ndjson"),
                last_prefix_sha256=prefix,
            )
        )
        pending.clear()

    for row in rows:
        if row.key in seen:
            raise IntegrityError(
                "Gemini Batch result index contains a duplicate member"
            )
        seen.add(row.key)
        encoded = canonical_bytes(row) + b"\n"
        pending.append(encoded)
        prefix = _chain(source_id, prefix, row)
        position += 1
        if len(pending) == _PAGE_ROWS:
            flush()
    if pending:
        flush()
    return GeminiBatchResultIndexV1(
        source_id=source_id, row_count=position, pages=tuple(pages)
    )


def _read_page(
    store: IndexPageReader, index: GeminiBatchResultIndexV1, ordinal: int
) -> Iterator[tuple[GeminiBatchRowV1, str]]:
    page = index.pages[ordinal]
    initial = (
        index.pages[ordinal - 1].last_prefix_sha256
        if ordinal
        else _chain(index.source_id, None, None)
    )
    raw = store.read(page.artifact, max_bytes=_PAGE_BYTES)
    lines = raw.split(b"\n")
    if len(lines) != page.count + 1 or lines[-1]:
        raise IntegrityError("Gemini Batch index page framing conflicts")
    result: list[tuple[GeminiBatchRowV1, str]] = []
    prefix = initial
    for line in lines[:-1]:
        row = GeminiBatchRowV1.model_validate_json(line)
        if canonical_bytes(row) != line:
            raise IntegrityError("Gemini Batch index row encoding conflicts")
        prefix = _chain(index.source_id, prefix, row)
        result.append((row, prefix))
    if prefix != page.last_prefix_sha256:
        raise IntegrityError("Gemini Batch index page differs from its sealed prefix")
    yield from result


def iter_result_index(
    store: IndexPageReader,
    index: GeminiBatchResultIndexV1,
    *,
    position: int = 0,
    prefix_sha256: str | None = None,
) -> Iterator[tuple[int, GeminiBatchRowV1, str]]:
    """Resume a sealed result index from a saved observation boundary."""
    if not 0 <= position <= index.row_count:
        raise IntegrityError("Gemini Batch result cursor is outside its source")
    if not position:
        if prefix_sha256 is not None and prefix_sha256 != _chain(
            index.source_id, None, None
        ):
            raise IntegrityError(
                "Gemini Batch result cursor differs from its original source"
            )
    elif prefix_sha256 is None:
        raise IntegrityError("Gemini Batch result cursor is missing its sealed prefix")

    ordinal, offset = divmod(position, _PAGE_ROWS)
    if position == index.row_count:
        if index.pages and prefix_sha256 != index.pages[-1].last_prefix_sha256:
            raise IntegrityError(
                "Gemini Batch result cursor differs from its original source"
            )
        return
    if (
        not offset
        and ordinal
        and prefix_sha256 != index.pages[ordinal - 1].last_prefix_sha256
    ):
        raise IntegrityError(
            "Gemini Batch result cursor differs from its original source"
        )
    for current in range(ordinal, len(index.pages)):
        page = index.pages[current]
        for local, (row, next_prefix) in enumerate(_read_page(store, index, current)):
            index_position = page.first + local
            if index_position >= position:
                yield index_position, row, next_prefix
            elif index_position == position - 1 and next_prefix != prefix_sha256:
                raise IntegrityError(
                    "Gemini Batch result cursor differs from its original source"
                )
