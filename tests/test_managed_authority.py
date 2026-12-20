"""Production managed connection, storage, and historical isolation tests."""

from __future__ import annotations

import ast
import errno
import hashlib
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from judgmentllm.persistence import authority
from judgmentllm.persistence.authority import (
    AuthorityNotReady,
    ManagedCatalog,
    directory_uses_authority,
)
from judgmentllm.persistence.authority_content import ManagedContent, bind_reference
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.models import (
    ArtifactIntegrityError,
    IntegrityError,
    OwnershipError,
    SchemaVersionError,
)
from judgmentllm.persistence.schema import verify

_RUN_FIELDS = """INSERT INTO runs
    (run_id,task_kind,provider,endpoint,model,capture,state,created_at)
    VALUES (?, 'rubric', 'mock', 'synthetic', 'test', 'full', 'created', '2026-12-20')"""


@pytest.fixture
def managed_parent() -> Iterator[Path]:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed storage requires the exact qualified native runtime")
    with tempfile.TemporaryDirectory(
        prefix=".judgmentllm-authority-", dir=Path.home()
    ) as root:
        yield Path(root)


def test_managed_scope_rejects_raw_writes_and_wrong_schema(
    managed_parent: Path,
) -> None:
    store = ManagedCatalog(managed_parent / "active")
    store.bootstrap()
    assert directory_uses_authority(store.root)
    assert (store.root / "registry.sqlite3").is_dir()
    with store.session() as session:
        with pytest.raises(SchemaVersionError):
            verify(session.connection)
        for command in (
            _RUN_FIELDS,
            "BEGIN",
            "PRAGMA journal_mode=DELETE",
            "PRAGMA wal_checkpoint(TRUNCATE)",
            "ATTACH DATABASE ':memory:' AS other",
            "DROP TABLE _authority_activation",
        ):
            params = ("unauthorized",) if command == _RUN_FIELDS else ()
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                session.connection.execute(command, params)
        with session.transaction() as database:
            database.execute(_RUN_FIELDS, ("checked",))
            for command in ("COMMIT", "ROLLBACK"):
                with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                    database.execute(command)
        # A previously prepared statement cannot bypass the transaction gate.
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            session.connection.execute(_RUN_FIELDS, ("unchecked",))
    with store.snapshot() as reader:
        assert [row[0] for row in reader.execute("SELECT run_id FROM runs")] == [
            "checked"
        ]
        with pytest.raises(OwnershipError, match="already has"):
            with store.session():
                pytest.fail("A duplicate same-process handle was allowed")


def test_activation_requires_checked_marker_namespace(
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ManagedCatalog(managed_parent / "active")
    sync_directory = authority.sync_directory_path

    def fail_after_marker(path: Path) -> None:
        if path == store.root and (path / "authority-v1.json").is_file():
            raise OSError(errno.EIO, "fixture directory barrier")
        sync_directory(path)

    with monkeypatch.context() as faults:
        faults.setattr(authority, "sync_directory_path", fail_after_marker)
        with pytest.raises(AuthorityNotReady, match="durably activated"):
            store.bootstrap()
    assert directory_uses_authority(store.root)
    with pytest.raises(
        AuthorityNotReady, match="activation was not durably established"
    ):
        with store.session():
            pytest.fail("Visible unchecked activation authorized a connection")


def test_uncertain_commit_poisoned_until_checked_reopen(
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ManagedCatalog(managed_parent / "active")
    store.bootstrap()

    def failed_barrier(fd: int) -> None:
        raise OSError(errno.EIO, "fixture file barrier")

    with store.session() as session:
        with monkeypatch.context() as faults:
            faults.setattr(authority, "sync_file", failed_barrier)
            with pytest.raises(AuthorityNotReady, match="transaction storage barrier"):
                with session.transaction() as database:
                    database.execute(_RUN_FIELDS, ("locally-visible",))
            with pytest.raises(OwnershipError, match="closed"):
                _ = session.connection
    with monkeypatch.context() as faults:
        faults.setattr(authority, "sync_file", failed_barrier)
        with pytest.raises(AuthorityNotReady, match="snapshot storage barrier"):
            with store.snapshot():
                pytest.fail("An unchecked reopen returned state")
    with store.snapshot() as reader:
        assert (
            reader.execute("SELECT run_id FROM runs").fetchone()[0] == "locally-visible"
        )


def test_retained_wal_generation_moved_store_and_missing_names(
    managed_parent: Path,
) -> None:
    store = ManagedCatalog(managed_parent / "original")
    store.bootstrap()
    wal = store.root / "authority.sqlite3-wal"
    original = wal.stat().st_ino
    with store.session() as session:
        with session.transaction() as database:
            database.execute(_RUN_FIELDS, ("immutable",))
        busy, written, copied = session.checkpoint("RESTART")
        assert busy == 0 and written == copied > 0
    assert wal.stat().st_ino == original
    (store.root / "authority.sqlite3-shm").unlink(missing_ok=True)
    with store.snapshot() as reader:
        assert reader.execute("SELECT run_id FROM runs").fetchone()[0] == "immutable"
    moved = managed_parent / "moved"
    store.root.rename(moved)
    with pytest.raises(AuthorityNotReady, match="original store"):
        with ManagedCatalog(moved).session():
            pytest.fail("A moved store was accepted")
    moved.rename(store.root)
    backup = managed_parent / "retained-wal"
    wal.rename(backup)
    with pytest.raises(AuthorityNotReady, match="missing required files"):
        with store.session():
            pytest.fail("Missing WAL was accepted")
    wal.write_bytes(backup.read_bytes())
    with pytest.raises(AuthorityNotReady, match="original store"):
        with store.session():
            pytest.fail("Same-byte replacement WAL was accepted")


def test_checkpoint_process_exit_recovers_the_retained_generation(
    managed_parent: Path,
) -> None:
    catalog = ManagedCatalog(managed_parent / "original")
    catalog.bootstrap()
    wal = catalog.root / "authority.sqlite3-wal"
    generation = wal.stat().st_ino
    with catalog.session() as session, session.transaction() as database:
        database.execute(_RUN_FIELDS, ("accepted",))
    child = r"""
import os
import sys
from judgmentllm.persistence import authority

real_barrier = authority.sync_file
with authority.ManagedCatalog(sys.argv[1]).session() as session:
    count = 0
    def stop_before_database_barrier(fd):
        global count
        count += 1
        if count == 2:
            os._exit(90)
        real_barrier(fd)
    authority.sync_file = stop_before_database_barrier
    session.checkpoint("RESTART")
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(catalog.root)],
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 90, result.stderr
    assert wal.stat().st_ino == generation
    with catalog.session() as session:
        assert (
            session.connection.execute("SELECT run_id FROM runs").fetchone()[0]
            == "accepted"
        )
        busy, frames, copied = session.checkpoint("RESTART")
        assert busy == 0 and frames == copied
        with session.transaction() as database:
            database.execute(_RUN_FIELDS, ("next",))
    assert wal.stat().st_ino == generation


def test_managed_bytes_are_bounded_sealed_and_reopenable(
    managed_parent: Path,
) -> None:
    store = ManagedCatalog(managed_parent / "active")
    store.bootstrap()
    with store.session() as session, session.transaction() as database:
        database.execute(_RUN_FIELDS, ("run",))
    content = ManagedContent(store)
    chunks = (b"a" * (256 * 1024 + 3), b"tail")
    exact = b"".join(chunks)
    identity = content.put_stream(
        iter(chunks),
        "application/octet-stream",
        max_bytes=len(exact),
        expected_sha256=hashlib.sha256(exact).hexdigest(),
        expected_length=len(exact),
    )
    assert (
        content.put_stream(chunks, identity.media_type, max_bytes=len(exact))
        == identity
    )
    with pytest.raises(ArtifactIntegrityError, match="byte limit"):
        content.read(identity, max_bytes=len(exact) - 1)
    with pytest.raises(ArtifactIntegrityError, match="expected identity"):
        content.put_stream(
            chunks, identity.media_type, max_bytes=len(exact), expected_sha256="0" * 64
        )
    with store.session() as session, session.transaction() as database:
        bind_reference(database, "run", "receipts/response.json", identity)
        bind_reference(database, "run", "receipts/response.json", identity)
        assert (
            database.execute("SELECT count(*) FROM authority_references").fetchone()[0]
            == 1
        )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            database.execute("UPDATE authority_objects SET byte_length=0")
    assert (
        ManagedContent(ManagedCatalog(store.root)).read(identity, max_bytes=len(exact))
        == exact
    )
    assert not (store.root / "objects").exists()


def test_provider_modules_cannot_open_managed_catalogs() -> None:
    source = Path(__file__).parents[1] / "src" / "judgmentllm"
    established_mock_ledgers = {"batch_mock.py", "ledger.py"}
    for path in (source / "providers").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in {
                    "judgmentllm.persistence.authority",
                    "judgmentllm.persistence.authority_runtime",
                    "judgmentllm.persistence.authority_content",
                }, path
                if node.module == "sqlite3":
                    assert path.name in established_mock_ledgers, path
            if isinstance(node, ast.Import) and any(
                alias.name == "sqlite3" for alias in node.names
            ):
                assert path.name in established_mock_ledgers, path


def test_pinned_reader_blocks_new_work_but_preserves_reserved_evidence(
    managed_parent: Path,
) -> None:
    import time

    from judgmentllm.persistence.authority import (
        AuthorityBackpressure,
        ReservedEvidence,
    )
    from judgmentllm.persistence.authority_capacity import reserve_evidence_capacity
    from judgmentllm.persistence.authority_content import ReservedCapture

    store = ManagedCatalog(managed_parent / "active", wal_threshold=64 * 1024)
    store.bootstrap()
    with store.session() as session:
        with session.transaction() as database:
            database.execute(_RUN_FIELDS, ("original",))
            reserve_evidence_capacity(
                database,
                store.root,
                "original",
                "attempt-1",
                byte_limit=128 * 1024,
                admission_limit=128 * 1024,
                free_space_floor=0,
            )
        session.checkpoint("RESTART")
    marker = managed_parent / "reader"
    child_source = """
import sys
from pathlib import Path
from judgmentllm.persistence.authority import ManagedCatalog
with ManagedCatalog(sys.argv[1]).snapshot() as snapshot:
    assert snapshot.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
    Path(sys.argv[2]).touch()
    sys.stdin.read()
    assert snapshot.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
"""
    reader = subprocess.Popen(
        [sys.executable, "-c", child_source, str(store.root), str(marker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not marker.exists():
            assert reader.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        with store.session() as session:
            # Repeated local intent-sized transactions reach the soft limit.
            with pytest.raises(AuthorityBackpressure, match="saved-result reader"):
                for index in range(80):
                    with session.transaction() as database:
                        database.execute(
                            "INSERT INTO authority_content_stages(stage_id) VALUES (?)",
                            (f"stage-{index}",),
                        )
                        database.execute(
                            "INSERT INTO authority_content_chunks VALUES (?,0,?)",
                            (f"stage-{index}", b"bounded synthetic bytes" * 200),
                        )
            held = ReservedEvidence("original", "attempt-1", "a" * 64, 32 * 1024)

            def accept_evidence(database: sqlite3.Connection) -> None:
                database.execute(_RUN_FIELDS, ("accepted-evidence",))

            assert session.record_reserved_evidence(held, accept_evidence)
            assert not session.record_reserved_evidence(
                held,
                lambda _database: pytest.fail("Repeated evidence was written twice"),
            )
            assert (
                session.connection.execute(
                    "SELECT remaining FROM authority_reservations"
                ).fetchone()[0]
                == 96 * 1024
            )
        content = ManagedContent(store)
        response = b"accepted synthetic response" * 800
        capture = ReservedCapture("original", "attempt-1", "response")
        artifact = content.put_stream(
            (response,),
            "application/octet-stream",
            max_bytes=24 * 1024,
            reserved=capture,
        )
        assert (
            content.put_stream(
                (response[:100], response[100:]),
                "application/octet-stream",
                max_bytes=24 * 1024,
                reserved=capture,
            )
            == artifact
        )
        with store.session(read_only=True) as session:
            assert (
                session.connection.execute(
                    "SELECT count(*) FROM authority_reservation_charges"
                ).fetchone()[0]
                == 4
            )
        assert content.read(artifact, max_bytes=24 * 1024) == response
    finally:
        _, error = reader.communicate(timeout=12)
        assert reader.returncode == 0, error
    with store.session() as session:
        busy, log, backed_up = session.checkpoint("RESTART")
        assert busy == 0 and log == backed_up
        assert (
            session.connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 2
        )


def test_managed_evidence_usage_and_batch_facts_reopen_without_files(
    managed_parent: Path,
) -> None:
    from test_evidence_persistence import seed_evidence

    from judgmentllm.batch_models import BatchStopV1
    from judgmentllm.persistence import native_batch
    from judgmentllm.persistence.authority_cuts import pin_result_cut, read_result_cut
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.ownership import ExecutorOwnership
    from judgmentllm.persistence.repository import ReadOnlyRepository, Repository

    store = ManagedCatalog(managed_parent / "active")
    store.bootstrap()
    with authority_repository(store.root) as repository:
        with repository.transaction():
            receipt = seed_evidence(repository)
        with ExecutorOwnership(repository, "r") as lease:
            assert lease.owner is not None
            repository.record_evidence(receipt, owner_token=lease.owner.token)
            repository.record_evidence(receipt, owner_token=lease.owner.token)
            stop = BatchStopV1(run_id="r", kind="stop")
            digest = native_batch.fact(
                repository,
                "r",
                lease.owner.token,
                "stop",
                "r",
                stop,
                reference="batch/stop.json",
            )
        cut = pin_result_cut(repository, "r", role="native_batch")
        assert cut == pin_result_cut(repository, "r", role="native_batch")
    with pytest.raises(AuthorityNotReady):
        Repository(store.root)
    with pytest.raises(AuthorityNotReady):
        ReadOnlyRepository(store.root)
    with authority_repository(store.root, read_only=True) as repository:
        assert repository.get_evidence_for_submission("r", "s") == receipt
        assert repository.get_evidence_for_observation("r", "o") == receipt
        assert repository.authoritative_usage("r", "s") == receipt.usage
        assert len(list(repository.usage_revision_history("r", "s"))) == 1
        assert read_result_cut(repository, "r", cut.cut_id) == cut
        assert (
            native_batch.read_reference(
                repository, "r", "batch/stop.json", BatchStopV1, registered=True
            )
            == stop
        )
        assert native_batch.read_registered_metadata(repository, "r", digest)
        assert not (repository.run_directory("r") / "objects").exists()
        assert not (repository.run_directory("r") / "manifest.json").exists()


@pytest.mark.parametrize("barrier_fails", [True, False])
def test_only_checked_live_intent_can_issue_one_permit(
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch, barrier_fails: bool
) -> None:
    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with authority_repository(catalog.root) as repository:
        with repository.transaction():
            _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")
    capacity = {
        "evidence_bytes": 128 * 1024,
        "admission_limit": 128 * 1024,
        "free_space_floor": 0,
    }
    sync_file = authority.sync_file
    calls = 0

    def fail_scoring_barrier(fd: int) -> None:
        nonlocal calls
        calls += 1
        # The scoring scope checks the retained WAL and DB before BEGIN.
        if calls == 3:
            raise OSError(errno.EIO, "fixture scoring barrier")
        sync_file(fd)

    with managed_executor(catalog.root, "r") as executor:
        with pytest.raises(OwnershipError, match="busy"):
            with managed_executor(catalog.root, "r"):
                pytest.fail("Same-run owner acquired a second lock")
        if barrier_fails:
            with monkeypatch.context() as faults:
                faults.setattr(authority, "sync_file", fail_scoring_barrier)
                with pytest.raises(
                    AuthorityNotReady, match="transaction storage barrier"
                ):
                    executor.commit_scoring_intent(prepared, **capacity)
            assert calls == 3
        else:
            permit = executor.commit_scoring_intent(prepared, **capacity)
            permit.consume(prepared.submission_id)
            with pytest.raises(OwnershipError, match="spent"):
                permit.consume(prepared.submission_id)
    with managed_executor(catalog.root, "r") as successor:
        with successor.repository(read_only=True) as repository:
            current = repository.get_submission("r", "s")
            assert current.state == "submitting"
            assert len(list(repository.iter_attempts("r"))) == 1
        for submission in (current, prepared):
            with pytest.raises(IntegrityError, match="differs"):
                successor.commit_scoring_intent(submission, **capacity)


def test_managed_executor_cannot_follow_a_replaced_lock(managed_parent: Path) -> None:
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.repository import run_directory_path

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with catalog.session() as session, session.transaction() as database:
        database.execute(_RUN_FIELDS, ("original",))
    with managed_executor(catalog.root, "original"):
        pass
    lock = run_directory_path(catalog.root, "original") / "executor.lock"
    lock.rename(lock.with_suffix(".old"))
    lock.write_bytes(b"\0")
    with pytest.raises(OwnershipError, match="original executor lock"):
        with managed_executor(catalog.root, "original"):
            pytest.fail("A replacement executor lock acquired authority")


def test_decisions_preflight_uses_the_managed_seal(
    managed_parent: Path, tmp_path: Path
) -> None:
    from test_decisions_lifecycle import native_spec

    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.hashing import canonical_bytes
    from judgmentllm.persistence.models import ManifestReference
    from judgmentllm.preparation import preflight_run_write, prepare_run

    spec = native_spec(tmp_path)
    with prepare_run(spec, store=tmp_path / "legacy-fixture", run_id="r") as fixture:
        manifest = fixture.manifest
        run = fixture.repository.get_run("r")
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with authority_repository(catalog.root) as repository, repository.transaction():
        repository.create_run(
            run.model_copy(update={"state": "created", "manifest_sha256": None}),
            decisions_version=4,
        )
        store = repository.receipt_store("r")
        assert (
            store.put(canonical_bytes(spec), manifest.specification.media_type)
            == manifest.specification
        )
        artifact = store.put(canonical_bytes(manifest), "application/json")
        repository.seal_run(
            "r", ManifestReference(artifact=artifact), decisions_spec=spec
        )
    with authority_repository(catalog.root, read_only=True) as repository:
        assert not (repository.run_directory("r") / "manifest.json").exists()
        preflight_run_write(repository, "r", decisions_manifest_max_bytes=4 * 1024**2)
        with pytest.raises(ArtifactIntegrityError, match="limit"):
            preflight_run_write(
                repository, "r", decisions_manifest_max_bytes=artifact.byte_length - 1
            )
