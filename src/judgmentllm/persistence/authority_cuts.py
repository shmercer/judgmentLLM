"""Immutable authority views. Materializing an export cannot advance a run."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Literal

from pydantic import Field

from judgmentllm.models import ID
from judgmentllm.persistence.authority import ManagedCatalog, ManagedSession
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import (
    SHA256,
    ExecutionModel,
    IntegrityError,
    NotFoundError,
)


class LogicalCutV1(ExecutionModel):
    cut_version: Literal[1] = 1
    role: Literal["decisions", "native_batch"]
    run_id: ID
    manifest_sha256: SHA256
    result_high_water: Annotated[int, Field(ge=0)]
    usage_high_water: Annotated[int, Field(ge=0)]
    event_high_water: Annotated[int, Field(ge=0)]
    batch_fact_high_water: Annotated[int, Field(ge=0)] | None = None

    @property
    def cut_id(self) -> str:
        return semantic_digest("managed-logical-cut-v1", self.model_dump(mode="json"))


def pin_result_cut(
    repository: AuthorityRepository,
    run_id: str,
    *,
    role: Literal["decisions", "native_batch"],
) -> LogicalCutV1:
    """Snapshot a caller-validated projection without touching export storage."""
    with repository.transaction():
        manifest = repository.get_manifest(run_id)
        result, event = repository.connection.execute(
            """
            SELECT
                (SELECT coalesce(max(result_seq),0) FROM results WHERE run_id=?),
                (SELECT coalesce(max(event_seq),0) FROM events
                 WHERE run_id=? AND kind!='artifact_registered')
            """,
            (run_id, run_id),
        ).fetchone()
        batch = None
        if role == "native_batch":
            (batch,) = repository.connection.execute(
                "SELECT coalesce(max(fact_seq),0) FROM batch_facts WHERE run_id=?",
                (run_id,),
            ).fetchone()
        cut = LogicalCutV1(
            run_id=run_id,
            role=role,
            manifest_sha256=manifest.artifact.sha256,
            result_high_water=result,
            usage_high_water=repository.usage_high_water_mark(run_id),
            event_high_water=event,
            batch_fact_high_water=batch,
        )
        encoded = canonical_bytes(cut)
        existing = repository.connection.execute(
            "SELECT cut_json FROM authority_cuts WHERE run_id=? AND cut_id=?",
            (run_id, cut.cut_id),
        ).fetchone()
        if existing is None:
            repository.connection.execute(
                "INSERT INTO authority_cuts VALUES (?,?,?)",
                (run_id, cut.cut_id, encoded.decode()),
            )
        elif existing[0] != encoded.decode():
            raise IntegrityError("Managed result cut identity conflicts.")
    return cut


def read_result_cut(
    repository: AuthorityRepository, run_id: str, cut_id: str
) -> LogicalCutV1:
    row = repository.connection.execute(
        "SELECT cut_json FROM authority_cuts WHERE run_id=? AND cut_id=?",
        (run_id, cut_id),
    ).fetchone()
    if row is None:
        raise NotFoundError("Managed result cut was not found.")
    cut = LogicalCutV1.model_validate_json(row[0])
    if (
        canonical_bytes(cut).decode() != row[0]
        or cut.run_id != run_id
        or cut.cut_id != cut_id
        or cut.manifest_sha256 != repository.get_manifest(run_id).artifact.sha256
    ):
        raise IntegrityError("Managed result cut is inconsistent with its source run.")
    return cut


@contextmanager
def snapshot_result_cut(
    catalog: ManagedCatalog,
    run_id: str,
    *,
    role: Literal["decisions", "native_batch"],
) -> Generator[tuple[LogicalCutV1, AuthorityRepository]]:
    """Freeze a cut and pin its relational state before releasing the writer."""
    selected: LogicalCutV1 | None = None

    def select(session: ManagedSession) -> None:
        nonlocal selected
        selected = pin_result_cut(AuthorityRepository(session), run_id, role=role)

    with catalog.snapshot_session(before_pin=select) as session:
        assert selected is not None
        yield selected, AuthorityRepository(session)
