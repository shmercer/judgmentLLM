"""Bounded result proof pages and exact cursor replay for streamed Gemini results."""

from __future__ import annotations

from itertools import islice
from pathlib import Path

import pytest

from judgmentllm.execution._gemini_batch_result_index import (
    GeminiBatchResultIndexV1,
    iter_result_index,
    write_result_index,
)
from judgmentllm.gemini_batch_models import GeminiBatchRowV1
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.models import IntegrityError


def _row(number: int) -> GeminiBatchRowV1:
    return GeminiBatchRowV1(
        key=f"{number:064x}",
        screened_sha256=f"{number + 1:064x}",
        original_sha256=None,
    )


def test_gemini_result_index_reopens_from_an_exact_saved_prefix(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    result = write_result_index(store, "e" * 64, (_row(i) for i in range(257)))
    assert [page.count for page in result.pages] == [128, 128, 1]
    first = next(iter_result_index(store, result))
    assert first[:2] == (0, _row(0))
    rows = iter_result_index(store, result)
    position, _, prefix = next(islice(rows, 128, None))
    assert position == 128

    reopened = GeminiBatchResultIndexV1.model_validate_json(result.model_dump_json())
    replay = list(
        iter_result_index(
            ArtifactStore(tmp_path, create=False),
            reopened,
            position=129,
            prefix_sha256=prefix,
        )
    )
    assert [row.key for _, row, _ in replay] == [f"{i:064x}" for i in range(129, 257)]
    last_position, _, last_prefix = replay[-1]
    assert (
        list(
            iter_result_index(
                store, reopened, position=last_position + 1, prefix_sha256=last_prefix
            )
        )
        == []
    )
    with pytest.raises(IntegrityError, match="original source"):
        next(iter_result_index(store, reopened, position=129, prefix_sha256="0" * 64))


def test_gemini_result_index_rejects_duplicates_across_pages_and_changed_bytes(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    source = "d" * 64
    count = 130
    with pytest.raises(IntegrityError, match="duplicate member"):
        write_result_index(store, source, [_row(i) for i in range(count)] + [_row(1)])
    result = write_result_index(store, source, (_row(i) for i in range(count)))
    path = result.pages[0].artifact.relative_path
    assert path
    data = tmp_path / path
    raw = data.read_bytes()
    data.write_bytes(raw.replace(b"screened_sha256", b"screened_shX256", 1))
    with pytest.raises(IntegrityError):
        list(iter_result_index(store, result))
