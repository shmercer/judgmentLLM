"""Explicit store discovery and bounded, source-independent durable inspection."""

from __future__ import annotations

import base64
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import cast

from judgmentllm.config import (
    RunSpecification,
    _load_run_spec,  # pyright: ignore[reportPrivateUsage]
    parse_json,
    read_document,
)
from judgmentllm.lifecycle_models import (
    ArtifactPaths,
    DecisionsBoundPreparationV1,
    DecisionsProgressCountsV1,
    DecisionsRunReferenceV1,
    GenerativeRunReferenceV1,
    LifecycleError,
    RunStatus,
    SubmissionCounts,
)
from judgmentllm.models import VersionedModel
from judgmentllm.persistence.authority import ManagedCatalog, directory_uses_authority
from judgmentllm.persistence.authority_execution import managed_executor_is_active
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import IntegrityError, NotFoundError
from judgmentllm.persistence.namespace import native_io_path
from judgmentllm.persistence.ownership import executor_is_active
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    RegistrySnapshotChanged,
    Repository,
)
from judgmentllm.preparation import _is_gemini_batch_preparation, _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV2,
    ExecutableRunManifestV8,
)
from judgmentllm.preparation.store_identity import original_live_store_digest
from judgmentllm.storage import estimate_manifest_storage


class _Cursor(VersionedModel):
    store: str
    created_at: str
    run_id: str


def discover_store(
    store: str | Path | None,
    spec: RunSpecification | None = None,
    *,
    resolve_path: bool = True,
) -> Path:
    """Explicit argument, environment, configuration, then the local default."""
    environment = os.environ.get("JUDGMENTLLM_RUN_HOME")
    selected = (
        store
        if store is not None
        else environment or (spec.output_path if spec is not None else Path("run-data"))
    )
    path = Path(selected)
    return path.resolve() if resolve_path else path.absolute()


def require_store(store: Path) -> None:
    if not (store / "registry.sqlite3").is_file():
        raise LifecycleError("not_found", "run store was not found", store=str(store))


@contextmanager
def status_repository(root: Path, *, preserve: bool = False) -> Generator[Repository]:
    """Select the reader used for a short, credential-free status query."""
    if directory_uses_authority(root):
        with ManagedCatalog(root, wait_for_scope=True).snapshot_session() as scoped:
            yield AuthorityRepository(scoped)
    else:
        with ReadOnlyRepository(
            root, preserve_files=preserve, allow_wal_appends=preserve
        ) as repository:
            yield repository


def accepted_batch_remote_jobs(run_id: str, store: Path) -> tuple[list[str], bool]:
    """Read a bounded page of accepted provider job IDs for recovery."""
    with status_repository(store, preserve=True) as repository:
        rows = repository.connection.execute(
            "SELECT DISTINCT remote_id FROM submissions WHERE run_id=? "
            "AND batch_uid IS NOT NULL AND certainty='accepted' AND remote_id IS NOT NULL "
            "ORDER BY remote_id LIMIT 101",
            (run_id,),
        ).fetchall()
    return [str(row[0]) for row in rows[:100]], len(rows) > 100


def _directory_id(
    directory: Path,
    root: Path,
    reader: Callable[[Path], ReadOnlyRepository],
    *,
    registered_manifest: bool = False,
) -> str:
    path = directory / "manifest.json"
    if path.is_symlink():
        raise LifecycleError("validation", "run directory manifest is invalid")
    if not registered_manifest and path.is_file():
        data = parse_json(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise LifecycleError("validation", "run directory manifest is invalid")
        fields = cast(dict[str, object], data)
        identifier = fields.get("run_id")
        if not isinstance(identifier, str):
            raise LifecycleError("validation", "run directory manifest is invalid")
        return identifier
    # Unsealed preparations have no manifest. Compare established directory
    # hashes through bounded registry pages, without retaining an ID inventory.
    with reader(root) as repository:
        after = ""
        while True:
            rows = repository.connection.execute(
                "SELECT run_id FROM runs WHERE run_id>? ORDER BY run_id LIMIT 128",
                (after,),
            ).fetchall()
            if not rows:
                raise LifecycleError("not_found", "run directory was not found")
            for row in rows:
                if bytes_digest(str(row[0]).encode("utf-8")) == directory.name:
                    return str(row[0])
            after = str(rows[-1][0])


def resolve_run(
    run_id: str | Path,
    store: str | Path | None,
    spec: RunSpecification | None = None,
    *,
    allow_v12_posix_read: bool = False,
    preserve_files: bool = False,
    scratch_directory: Path | None = None,
) -> tuple[str, Path]:
    identifier, root, _ = _resolve_run(
        run_id,
        store,
        spec,
        allow_v12_posix_read,
        partial(
            ReadOnlyRepository,
            preserve_files=preserve_files,
            scratch_directory=scratch_directory,
        ),
        registered_manifest=scratch_directory is not None,
    )
    return identifier, root


def resolve_control_run(
    run_id: str | Path,
    store: str | Path | None,
    spec: RunSpecification | None = None,
    *,
    allow_v12_posix_read: bool = False,
) -> tuple[str, Path, bool]:
    """Use the immutable registry provider to choose SQLite coordination."""
    reader = partial(ReadOnlyRepository, preserve_files=True, allow_wal_appends=True)
    try:
        identifier, root, provider = _resolve_run(
            run_id, store, spec, allow_v12_posix_read, reader
        )
    except RegistrySnapshotChanged:
        # An unrelated checkpoint can invalidate the first copy.
        identifier, root, provider = _resolve_run(
            run_id, store, spec, allow_v12_posix_read, reader
        )
    # V14 requires an Anthropic run in the registry as well as a V14 manifest.
    return identifier, root, provider not in ("mock", "openai")


def _resolve_run(
    run_id: str | Path,
    store: str | Path | None,
    spec: RunSpecification | None,
    allow_v12_posix_read: bool,
    reader: Callable[[Path], ReadOnlyRepository],
    *,
    registered_manifest: bool = False,
) -> tuple[str, Path, str]:
    # Existing IDs are arbitrary stable strings, including path-like strings.
    # With an explicit store, an exact registry identity takes precedence.
    if store is not None:
        selected = Path(store).resolve()
        require_store(selected)
        with reader(selected) as repository:
            row = repository.connection.execute(
                "SELECT provider FROM runs WHERE run_id=?", (str(run_id),)
            ).fetchone()
            if row is not None:
                return str(run_id), selected, str(row[0])
    reference = Path(run_id)
    if reference.is_absolute():
        directory = reference.resolve()
        if directory.parent.name != "runs":
            raise LifecycleError("not_found", "run directory was not found")
        root = directory.parent.parent
        if store is not None and Path(store).resolve() != root:
            raise LifecycleError("validation", "run directory and store disagree")
        require_store(root)
        identifier = _directory_id(
            directory, root, reader, registered_manifest=registered_manifest
        )
        with reader(root) as repository:
            if repository.run_directory(identifier) != directory:
                raise LifecycleError("validation", "run directory identity disagrees")
            run = repository.get_run(identifier)
            if run.manifest_sha256 is not None:
                _load_manifest(
                    repository,
                    identifier,
                    unsealed=False,
                    allow_v12_posix_read=allow_v12_posix_read,
                    registered_manifest=registered_manifest,
                )
        return identifier, root, run.provider
    root = discover_store(store, spec)
    require_store(root)
    # Resolve only existing, verified identities. Callers that will later export
    # or execute must not reach a write-capable constructor on an unknown run or
    # an uninitialized registry merely to discover that identity.
    with reader(root) as repository:
        try:
            run = repository.get_run(str(run_id))
        except NotFoundError:
            raise LifecycleError(
                "not_found",
                "durable run or resource was not found",
                run_id=str(run_id),
                store=str(root),
            ) from None
    return str(run_id), root, run.provider


def load_resume_spec(
    config: Path, run_id: str | Path, store: str | Path | None
) -> RunSpecification:
    """Read original configuration only under the verified run's sealed policy."""
    try:
        discovery = _load_run_spec(config, document_reader=read_document)
    except ValueError:
        discovery = _load_run_spec(
            config, document_reader=read_document, cache_policy_version=1
        )
    identifier, root, preserve = resolve_control_run(run_id, store, discovery)
    with ReadOnlyRepository(
        root, preserve_files=preserve, allow_wal_appends=preserve
    ) as repository:
        manifest = _load_manifest(repository, identifier, unsealed=False)
    return _load_run_spec(
        config,
        document_reader=read_document,
        cache_policy_version=manifest.cache_policy_version,
    )


def encode_cursor(store: Path, created_at: str, run_id: str) -> str:
    raw = (
        _Cursor(store=str(store), created_at=created_at, run_id=run_id)
        .model_dump_json()
        .encode()
    )
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str, store: Path) -> tuple[str, str]:
    try:
        if len(cursor) > 4096:
            raise ValueError
        raw = base64.b64decode(
            cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True
        )
        value = _Cursor.model_validate_json(raw)
        if value.store != str(store):
            raise ValueError
        return value.created_at, value.run_id
    except (ValueError, UnicodeError):
        raise LifecycleError(
            "usage", "pagination cursor is invalid for this store"
        ) from None


def inspect_run(
    repository: Repository, run_id: str, *, allow_v12_posix_read: bool = False
) -> RunStatus:
    """Read a short WAL snapshot; source files and result payloads stay unopened."""
    managed = isinstance(repository, AuthorityRepository)
    if managed:
        if not repository.connection.in_transaction:
            raise IntegrityError("Managed status requires a checked read snapshot.")
        active = managed_executor_is_active(repository, run_id)
    else:
        active = executor_is_active(repository, run_id)
        repository.connection.execute("BEGIN")
    try:
        run = repository.get_run(run_id)
        manifest = (
            _load_manifest(
                repository,
                run_id,
                unsealed=False,
                allow_v12_posix_read=allow_v12_posix_read,
            )
            if run.manifest_sha256 is not None
            else None
        )
        summary = repository.summary(run_id)
        from judgmentllm.decisions.provenance import decisions_status

        decisions = (
            decisions_status(repository, manifest)
            if isinstance(manifest, ExecutableRunManifestV8)
            else None
        )
        generative_run = None
        if manifest is not None and (
            manifest.original_live_store_sha256 is not None
            or manifest.managed_live_retry is not None
        ):
            if (
                run.manifest_sha256 is None
                or manifest.execution.mode == "batch_native"
                or (
                    manifest.original_live_store_sha256 is not None
                    and manifest.original_live_store_sha256
                    != original_live_store_digest(
                        repository.root,
                        run_id,
                        version=manifest.original_live_store_identity_version,
                    )
                )
            ):
                raise IntegrityError(
                    "original live reference differs from its sealed store"
                )
            generative_run = GenerativeRunReferenceV1(
                run_id=run_id,
                store=str(repository.root),
                mode=manifest.execution.mode,
                source_manifest_sha256=run.manifest_sha256,
                managed_live_retry=manifest.managed_live_retry is not None,
                configuration_file_sha256=next(
                    (
                        source.raw_sha256
                        for source in manifest.sources
                        if source.role == "configuration"
                    ),
                    None,
                ),
            )
        untouched = (
            repository.connection.execute(
                "SELECT COUNT(*) FROM attempts a LEFT JOIN submissions s "
                "ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id "
                "WHERE a.run_id=? AND a.attempt_number=1 "
                "AND a.state IN ('prepared','claimed') "
                "AND (s.submission_id IS NULL OR s.certainty='not_started')",
                (run_id,),
            ).fetchone()[0]
            + repository.local_untouched_requests(run_id)
            if decisions is not None or generative_run is not None
            else None
        )
        from judgmentllm.persistence.native_batch import detail
        from judgmentllm.preparation.manifest import (
            ExecutableRunManifestV15,
            ExecutableRunManifestV16,
            NativeBatchManifest,
        )

        batch = (
            detail(
                repository,
                run_id,
                manifest.batch_shard_count,
                gemini_file_version=(
                    manifest.gemini_file_version
                    if isinstance(manifest, ExecutableRunManifestV16)
                    else 1
                ),
            )
            if isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15)
            else None
        )
        preparation_only = type(manifest) is ExecutableRunManifestV15 or (
            manifest is None
            and run.provider == "gemini"
            and _is_gemini_batch_preparation(repository, run_id)
        )
        row = repository.connection.execute(
            "SELECT (SELECT COUNT(*) FROM requests WHERE run_id=?) requests,"
            "(SELECT COUNT(*) FROM tasks WHERE run_id=? AND state IN ('invalid','refused','errored')) failed,"
            "(SELECT COUNT(*) FROM tasks WHERE run_id=? AND state='cancelled') cancelled,"
            "(SELECT COUNT(*) FROM tasks WHERE run_id=? AND state='blocked') blocked,"
            "(SELECT MAX(occurred_at) FROM events WHERE run_id=?) updated",
            (run_id, run_id, run_id, run_id, run_id),
        ).fetchone()
        assert row is not None
        certainties = {
            str(r[0]): int(r[1])
            for r in repository.connection.execute(
                "SELECT certainty,COUNT(*) FROM submissions WHERE run_id=? GROUP BY certainty",
                (run_id,),
            ).fetchall()
        }
        exports: list[tuple[str, str, str]] = []
        for format, view in (
            ("jsonl", "canonical"),
            ("csv", "canonical"),
            ("csv", "r"),
        ):
            latest = repository.connection.execute(
                "SELECT format,view,artifact_sha256 FROM exports WHERE run_id=? AND format=? AND view=? AND state='published' ORDER BY result_high_water_mark DESC,created_at DESC,export_id DESC LIMIT 1",
                (run_id, format, view),
            ).fetchone()
            if latest is not None:
                exports.append((str(latest[0]), str(latest[1]), str(latest[2])))
    finally:
        if not managed:
            repository.connection.execute("ROLLBACK")
    planned_tasks = planned_requests = None
    if isinstance(manifest, ExecutableRunManifestV8):
        planned_tasks, planned_requests = (
            manifest.logical_task_count,
            manifest.initial_transport_count,
        )
    elif manifest is not None:
        count = next(
            source.record_count
            for source in manifest.sources
            if source.role == ("response" if run.task_kind == "rubric" else "pair")
        )
        planned_tasks = (
            count * len(manifest.traits) if run.task_kind == "rubric" else count
        )
        planned_requests = (
            count * len(manifest.trait_groups) if run.task_kind == "rubric" else count
        )
    directory = repository.run_directory(run_id)
    paths: dict[str, str | None] = {
        "store": str(repository.root),
        "run_directory": str(directory) if native_io_path(directory).is_dir() else None,
        "registry": None if managed else str(repository.root / "registry.sqlite3"),
        "manifest": str(directory / "manifest.json") if manifest is not None else None,
    }
    for format, view, digest in exports:
        name = (
            "results_jsonl"
            if format == "jsonl"
            else ("results_r_csv" if view == "r" else "results_csv")
        )
        path = directory / "objects" / digest[:2] / digest
        native = native_io_path(path)
        if native.is_symlink() or not native.is_file():
            raise LifecycleError(
                "execution",
                "published export bytes are unavailable",
                run_id=run_id,
                store=str(repository.root),
            )
        # Inspection returns a durable reference. export_run independently verifies
        # exact bytes on use; a status query never rehashes whole result exports.
        paths[name] = str(path)
    unfinished = (
        None
        if planned_tasks is None
        else max(
            0,
            planned_tasks
            - summary.logical_completed_tasks
            - int(row["failed"])
            - int(row["cancelled"]),
        )
    )
    preparation = (
        DecisionsBoundPreparationV1(source_manifest_sha256=run.manifest_sha256)
        if run.manifest_sha256 is not None
        and isinstance(manifest, ExecutableRunManifestV8)
        and manifest.bound_start_identity_sha256 is not None
        else None
    )
    storage_estimate = (
        estimate_manifest_storage(
            repository.root,
            manifest,
            requests=planned_requests,
            tasks=planned_tasks,
            pending_requests=(untouched or 0) + summary.unresolved_submissions,
        )
        if manifest is not None
        and planned_requests is not None
        and planned_tasks is not None
        and (decisions is not None or generative_run is not None)
        else None
    )
    from judgmentllm.persistence.native_batch import stopped

    return RunStatus(
        storage_estimate=storage_estimate,
        run_id=run_id,
        run_status=run.state,
        task_kind=run.task_kind,
        provider=run.provider,
        endpoint=run.endpoint,
        model=run.model,
        capture=run.capture,
        created_at=run.created_at,
        updated_at=row["updated"] or run.created_at,
        planned_tasks=planned_tasks,
        planned_requests=planned_requests,
        materialized_tasks=summary.tasks,
        completed_tasks=summary.logical_completed_tasks,
        failed_tasks=row["failed"],
        cancelled_tasks=row["cancelled"],
        blocked_tasks=row["blocked"],
        pending_tasks=unfinished,
        requests=row["requests"],
        attempts=summary.attempts,
        results=summary.results,
        successful_results=summary.successful_results,
        unsuccessful_results=summary.unsuccessful_results,
        unresolved_submissions=summary.unresolved_submissions,
        retry_operations=summary.retry_operations,
        submission_certainty=SubmissionCounts(**certainties),
        executor_active=active,
        local_scheduling_stopped=generative_run is not None
        and stopped(repository, run_id),
        recovery_required=not preparation_only
        and bool(
            summary.unresolved_submissions
            or (batch is not None and batch.recovery_required)
            or (
                generative_run is not None
                and run.state in {"running", "partial", "failed"}
                and untouched
            )
            or (
                active is False
                and (
                    run.state == "running"
                    or preparation is None
                    and run.state in {"created", "submitted"}
                )
            )
        ),
        decisions=decisions,
        generative_run=generative_run,
        untouched_original_requests=untouched if generative_run is not None else None,
        preparation=preparation,
        saved_run=DecisionsRunReferenceV1(
            run_id=run_id,
            store=str(repository.root),
            source_manifest_sha256=run.manifest_sha256,
            mode=manifest.execution.mode,
            continuation="start" if preparation is not None else "resume",
        )
        if isinstance(manifest, ExecutableRunManifestV8)
        and run.manifest_sha256 is not None
        else None,
        decisions_progress=DecisionsProgressCountsV1(
            planned_assessments=planned_tasks,
            planned_requests=planned_requests,
            observed_responses=decisions.observed_responses,
            verified_successes=summary.successful_results,
            terminal_failures=row["failed"],
            unresolved_requests=summary.unresolved_submissions,
            untouched_requests=untouched,
            admitted_results=summary.logical_completed_tasks,
        )
        if decisions is not None
        else None,
        batch=batch,
        artifacts=ArtifactPaths(**paths),
        output_selection=manifest.output_selection
        if isinstance(manifest, ExecutableRunManifestV2)
        else None,
    )
