"""Provider-free, immutable all-attempt exports over a bounded result snapshot."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from judgmentllm.io import Result, export_results_csv, write_results_jsonl
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.authority import ManagedCatalog, directory_uses_authority
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
    RunState,
    utc_now,
)
from judgmentllm.persistence.namespace import native_io_path
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import preflight_run_write  # pyright: ignore[reportPrivateUsage]
from judgmentllm.r_exports import (
    _validate_na,  # pyright: ignore[reportPrivateUsage]
    export_pairwise_r_csv,
    export_rubric_r_csv,
)
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.storage import storage_write

ExportFault = Callable[[str], None]


class ExportReport(ExecutionModel):
    """Published identity plus current lifecycle status; no inferred missing rows."""

    run_id: str
    export_id: str
    format: Literal["jsonl", "csv"]
    view: Literal["canonical", "r"]
    result_high_water_mark: int = Field(ge=0)
    row_count: int = Field(ge=0)
    artifact: ArtifactIdentity
    artifact_path: str
    run_state: RunState
    run_complete: bool


def _chunks(path: Path, max_bytes: int | None) -> Iterator[bytes]:
    with open_regular_file(path, max_bytes=max_bytes) as stream:
        while chunk := stream.read(64 * 1024):
            yield chunk


def _rubric(records: Iterator[Result]) -> Iterator[RubricResult]:
    for record in records:
        if not isinstance(record, RubricResult):
            raise IntegrityError("rubric export encountered a different result kind")
        yield record


def _pairwise(records: Iterator[Result]) -> Iterator[PairwiseResult]:
    for record in records:
        if not isinstance(record, PairwiseResult):
            raise IntegrityError("pairwise export encountered a different result kind")
        yield record


def export_run(
    run_id: str,
    *,
    store: str | Path,
    format: Literal["jsonl", "csv"] = "jsonl",
    view: Literal["canonical", "r"] = "canonical",
    high_water_mark: int | None = None,
    page_size: int = 128,
    na_string: str = "NA",
    fault: ExportFault | None = None,
    max_artifact_bytes: int | None = None,
    decisions_manifest_max_bytes: int | None = None,
) -> ExportReport:
    """Stream a fixed all-attempt snapshot and publish once without provider access.

    Published files live in the existing immutable content-addressed artifact
    store. Only a committed ``exports`` row makes a publication visible. A crash
    may leave an unreferenced object, never a partially published export. The
    returned lifecycle status is current at reporting time, independent of the
    immutable selected result snapshot.
    """
    if format not in {"jsonl", "csv"} or view not in {"canonical", "r"}:
        raise ValueError("unsupported export format or view")
    if format == "jsonl" and view != "canonical":
        raise ValueError("R-compatible export requires CSV")
    if type(page_size) is not int or page_size < 1:
        raise ValueError("page size must be positive")
    if view == "r":
        _validate_na(na_string)
    elif na_string != "NA":
        raise ValueError("na_string applies only to the R-compatible CSV view")

    def checkpoint(stage: str) -> None:
        if fault is not None:
            fault(stage)

    if directory_uses_authority(Path(store)):
        return _export_managed(
            ManagedCatalog(store, wait_for_scope=True),
            run_id,
            format=format,
            view=view,
            high_water_mark=high_water_mark,
            page_size=page_size,
            na_string=na_string,
            checkpoint=checkpoint,
            max_artifact_bytes=max_artifact_bytes,
        )

    with ReadOnlyRepository(store) as inspection:
        preflight_run_write(
            inspection,
            run_id,
            gemini_execution=True,
            decisions_manifest_max_bytes=decisions_manifest_max_bytes,
        )
    with Repository(store) as repository:
        run = repository.get_run(run_id)
        maximum = repository.connection.execute(
            "SELECT COALESCE(MAX(result_seq),0) FROM results WHERE run_id=?",
            (run_id,),
        ).fetchone()
        assert maximum is not None
        selected = cast(int, maximum[0]) if high_water_mark is None else high_water_mark
        if type(selected) is not int or not 0 <= selected <= maximum[0]:
            raise ValueError("high-water mark must select an existing result snapshot")
        export_id = semantic_digest(
            "result-export",
            [run_id, format, view, selected, na_string if view == "r" else None],
        )
        root = repository.run_directory(run_id)
        artifact_store = ArtifactStore(root, bounded_reads=True)
        checkpoint("after_export_snapshot")
        existing = repository.connection.execute(
            "SELECT * FROM exports WHERE run_id=? AND export_id=?",
            (run_id, export_id),
        ).fetchone()
        if existing is None:
            expected = repository.connection.execute(
                "SELECT COUNT(*) FROM results WHERE run_id=? AND result_seq<=?",
                (run_id, selected),
            ).fetchone()
            assert expected is not None

            def records() -> Iterator[Result]:
                for number, record in enumerate(
                    repository.iter_results(
                        run_id, page_size=page_size, high_water_mark=selected
                    )
                ):
                    if number % page_size == 0:
                        checkpoint("during_export_page")
                    yield record

            # Writers use their existing schemas, coding and missing-value rules.
            # Temporary bytes contain only authorized normalized result data.
            with tempfile.TemporaryDirectory(
                prefix=".export-", dir=native_io_path(root)
            ) as temporary:
                path = Path(temporary) / "results"
                count = _serialize(
                    path, records(), format, view, run.task_kind, na_string
                )
                if count != expected[0]:
                    raise IntegrityError(
                        "export row count differs from selected snapshot"
                    )
                # The serializers have closed their writers. Reopen our owned
                # staging file without truncation and synchronize its completed
                # bytes through a writable descriptor; Windows cannot fsync an
                # rb descriptor. Publication still occurs only after success.
                with path.open("r+b") as stream:
                    stream.flush()
                    os.fsync(stream.fileno())
                checkpoint("after_export_serialization")
                artifact = artifact_store.put_stream(
                    _chunks(path, max_artifact_bytes),
                    "application/x-ndjson" if format == "jsonl" else "text/csv",
                )
            checkpoint("after_export_artifact")
            with repository.transaction():
                # Concurrent exporters converge on the same immutable identity.
                registered = repository.connection.execute(
                    "SELECT byte_length FROM artifacts WHERE run_id=? AND sha256=?",
                    (run_id, artifact.sha256),
                ).fetchone()
                if registered is None:
                    # Publication already verified the bytes. Avoid file I/O
                    # inside the short metadata transaction.
                    repository._register_artifact(run_id, artifact)  # pyright: ignore[reportPrivateUsage]
                elif registered["byte_length"] != artifact.byte_length:
                    raise IntegrityError("export hash has conflicting byte length")
                # A source with identical bytes may already have a different
                # media type or hash-only retention. Its metadata stays frozen;
                # export publication independently authorizes normalized bytes.
                prior = repository.connection.execute(
                    "SELECT * FROM exports WHERE run_id=? AND export_id=?",
                    (run_id, export_id),
                ).fetchone()
                if prior is None:
                    repository.connection.execute(
                        "INSERT INTO exports(run_id,export_id,format,view,result_high_water_mark,row_count,artifact_sha256,state,created_at) VALUES (?,?,?,?,?,?,?,'published',?)",
                        (
                            run_id,
                            export_id,
                            format,
                            view,
                            selected,
                            count,
                            artifact.sha256,
                            utc_now(),
                        ),
                    )
                elif (
                    prior["artifact_sha256"] != artifact.sha256
                    or prior["row_count"] != count
                    or prior["format"] != format
                    or prior["view"] != view
                    or prior["result_high_water_mark"] != selected
                    or prior["state"] != "published"
                ):
                    raise IntegrityError(
                        "export identity conflicts with published bytes"
                    )
                checkpoint("during_export_transaction")
            checkpoint("after_export_commit")
            existing = repository.connection.execute(
                "SELECT * FROM exports WHERE run_id=? AND export_id=?",
                (run_id, export_id),
            ).fetchone()
            assert existing is not None
            if (
                existing["artifact_sha256"] != artifact.sha256
                or existing["row_count"] != count
            ):
                raise IntegrityError("export identity conflicts with published bytes")
        if (
            existing["format"] != format
            or existing["view"] != view
            or existing["result_high_water_mark"] != selected
            or existing["state"] != "published"
        ):
            raise IntegrityError("export identity conflicts with published metadata")
        registered = repository.connection.execute(
            "SELECT byte_length FROM artifacts WHERE run_id=? AND sha256=?",
            (run_id, existing["artifact_sha256"]),
        ).fetchone()
        if registered is None:
            raise IntegrityError("published export lacks byte identity metadata")
        digest = existing["artifact_sha256"]
        artifact = ArtifactIdentity(
            sha256=digest,
            byte_length=registered["byte_length"],
            media_type="application/x-ndjson" if format == "jsonl" else "text/csv",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        if max_artifact_bytes is not None and artifact.byte_length > max_artifact_bytes:
            raise IntegrityError(
                "canonical result export exceeds its handoff byte limit"
            )
        path = artifact_store.verify(artifact)
        if path is None:
            raise IntegrityError("published export requires retained bytes")
        current = repository.summary(run_id)
        return ExportReport(
            run_id=run_id,
            export_id=export_id,
            format=format,
            view=view,
            result_high_water_mark=selected,
            row_count=existing["row_count"],
            artifact=artifact,
            artifact_path=str(path),
            run_state=current.state,
            run_complete=current.state == "completed"
            and not current.unresolved_submissions,
        )


def _serialize(
    path: Path,
    records: Iterator[Result],
    format: str,
    view: str,
    task_kind: str,
    na_string: str,
) -> int:
    if format == "jsonl":
        return write_results_jsonl(path, records)
    if view == "canonical":
        return export_results_csv(path, records)
    if task_kind == "rubric":
        return export_rubric_r_csv(path, _rubric(records), na_string=na_string)
    return export_pairwise_r_csv(path, _pairwise(records), na_string=na_string)


def _export_managed(
    catalog: ManagedCatalog,
    run_id: str,
    *,
    format: Literal["jsonl", "csv"],
    view: Literal["canonical", "r"],
    high_water_mark: int | None,
    page_size: int,
    na_string: str,
    checkpoint: ExportFault,
    max_artifact_bytes: int | None,
) -> ExportReport:
    """Publish normalized bytes from one pinned read without acquiring execution authority."""
    with catalog.snapshot_session() as scoped:
        reader = AuthorityRepository(scoped)
        generation = reader.original_generation
        run = reader.get_run(run_id)
        total, maximum = reader.connection.execute(
            "SELECT COUNT(*),COALESCE(MAX(result_seq),0) FROM results WHERE run_id=?",
            (run_id,),
        ).fetchone()
        selected = maximum if high_water_mark is None else high_water_mark
        if type(selected) is not int or not 0 <= selected <= maximum:
            raise ValueError("high-water mark must select an existing result snapshot")
        expected = (
            total
            if selected == maximum
            else reader.connection.execute(
                "SELECT COUNT(*) FROM results WHERE run_id=? AND result_seq<=?",
                (run_id, selected),
            ).fetchone()[0]
        )
        export_id = semantic_digest(
            "result-export",
            [run_id, format, view, selected, na_string if view == "r" else None],
        )
        projection = ArtifactStore(reader.run_directory(run_id), bounded_reads=True)
        media = "application/x-ndjson" if format == "jsonl" else "text/csv"
        checkpoint("after_export_snapshot")
        published = reader.connection.execute(
            "SELECT artifact_sha256,row_count,format,view,result_high_water_mark,state "
            "FROM exports WHERE run_id=? AND export_id=?",
            (run_id, export_id),
        ).fetchone()
        if published is None:

            def records() -> Iterator[Result]:
                for index, row in enumerate(
                    reader.iter_results(
                        run_id, page_size=page_size, high_water_mark=selected
                    )
                ):
                    if index % page_size == 0:
                        checkpoint("during_export_page")
                    yield row

            with (
                storage_write("staging the managed result export", projection.root),
                tempfile.TemporaryDirectory(
                    prefix=".export-", dir=native_io_path(projection.root)
                ) as staging,
            ):
                path = Path(staging) / "results"
                if (
                    _serialize(path, records(), format, view, run.task_kind, na_string)
                    != expected
                ):
                    raise IntegrityError(
                        "export row count differs from selected snapshot"
                    )
                checkpoint("after_export_serialization")
                with storage_write(
                    "publishing the managed result export",
                    projection.root,
                    required_bytes=path.stat().st_size,
                ):
                    artifact = projection.put_stream(
                        _chunks(path, max_artifact_bytes), media
                    )
        else:
            digest = published[0]
            if tuple(published)[1:] != (expected, format, view, selected, "published"):
                raise IntegrityError("published export differs from selected snapshot")
            registered = reader.get_registered_artifact(run_id, digest)
            artifact = ArtifactIdentity(
                sha256=digest,
                byte_length=registered.byte_length,
                media_type=media,
                relative_path=f"objects/{digest[:2]}/{digest}",
            )
        if max_artifact_bytes is not None and artifact.byte_length > max_artifact_bytes:
            raise IntegrityError(
                "canonical result export exceeds its handoff byte limit"
            )
    verified = projection.verify(artifact)
    if verified is None:
        raise IntegrityError("published export requires retained bytes")
    if published is None:
        checkpoint("after_export_artifact")
        with authority_repository(catalog) as writer, writer.transaction():
            if (
                writer.original_generation != generation
                or writer.get_run(run_id).manifest_sha256 != run.manifest_sha256
            ):
                raise IntegrityError("Managed export differs from its pinned run")
            registered = writer.connection.execute(
                "SELECT byte_length FROM artifacts WHERE run_id=? AND sha256=?",
                (run_id, artifact.sha256),
            ).fetchone()
            if registered is None:
                writer.register_artifact(
                    run_id,
                    ArtifactStore.hash_only(
                        artifact.sha256, artifact.byte_length, media
                    ),
                )
            elif registered[0] != artifact.byte_length:
                raise IntegrityError("export hash has conflicting byte length")
            writer.connection.execute(
                "INSERT INTO exports(run_id,export_id,format,view,result_high_water_mark,row_count,artifact_sha256,state,created_at) "
                "VALUES (?,?,?,?,?,?,?,'published',?) ON CONFLICT(run_id,export_id) DO NOTHING",
                (
                    run_id,
                    export_id,
                    format,
                    view,
                    selected,
                    expected,
                    artifact.sha256,
                    utc_now(),
                ),
            )
            stored = writer.connection.execute(
                "SELECT format,view,result_high_water_mark,row_count,artifact_sha256,state FROM exports WHERE run_id=? AND export_id=?",
                (run_id, export_id),
            ).fetchone()
            if stored is None or tuple(stored) != (
                format,
                view,
                selected,
                expected,
                artifact.sha256,
                "published",
            ):
                raise IntegrityError("export identity conflicts with published bytes")
            checkpoint("during_export_transaction")
        checkpoint("after_export_commit")
    with catalog.snapshot_session() as scoped:
        reader = AuthorityRepository(scoped)
        if reader.original_generation != generation:
            raise IntegrityError("Managed export lost its pinned catalog")
        current = reader.summary(run_id)
    return ExportReport(
        run_id=run_id,
        export_id=export_id,
        format=format,
        view=view,
        result_high_water_mark=selected,
        row_count=expected,
        artifact=artifact,
        artifact_path=str(verified),
        run_state=current.state,
        run_complete=current.state == "completed"
        and not current.unresolved_submissions,
    )
