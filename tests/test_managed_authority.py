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


def test_runtime_rejection_cannot_initialize_managed_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "untouched"
    require_authority_runtime.cache_clear()
    try:
        with monkeypatch.context() as wrong_runtime:
            wrong_runtime.setattr(sqlite3, "sqlite_version", "0.0.0")
            with pytest.raises(AuthorityRuntimeError, match="qualified"):
                ManagedCatalog(root).bootstrap()
    finally:
        require_authority_runtime.cache_clear()
    assert not root.exists()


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
    from judgmentllm.persistence.authority_repository import authority_repository

    with authority_repository(store.root, read_only=True) as repository:
        with repository.open_retained_artifact(
            "run", identity, max_bytes=len(exact)
        ) as stream:
            stream.seek(256 * 1024 - 2)
            assert stream.read(6) == b"aaaaat"
            stream.seek(-4, 2)
            assert stream.read() == b"tail"
            stream.seek(0)
            assert stream.read(3) == b"aaa"
    assert not (store.root / "objects").exists()


def test_provider_modules_cannot_open_managed_catalogs() -> None:
    source = Path(__file__).parents[1] / "src" / "judgmentllm"
    established_mock_ledgers = {"batch_mock.py", "ledger.py"}
    forbidden = ("persistence.authority", "persistence._authority_io")
    for path in (source / "providers").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "sqlite3":
                    assert path.name in established_mock_ledgers, path
                prefix = f"{node.module}." if node.module else ""
                names = (prefix + alias.name for alias in node.names)
                assert all(
                    not any(part in name for part in forbidden) for name in names
                ), path
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(part in alias.name for part in forbidden), path
                    if alias.name == "sqlite3" or alias.name.startswith("sqlite3."):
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
        assert (
            native_batch.latest(
                repository, "r", "stop", "r", BatchStopV1, require_retained=True
            )
            == stop
        )
        assert (
            native_batch.latest(
                repository, "r", "stop", "r", BatchStopV1, through_fact=0
            )
            is None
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
    from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
    from judgmentllm.persistence.receipts import (
        AcknowledgmentReceipt,
        apply_acknowledgment,
        publish_acknowledgment,
        read_acknowledgment,
    )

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
        if barrier_fails:
            return
        # An independently established acceptance can be recovered without
        # receiving another send permit or adding another physical attempt.
        identity = AcknowledgmentReceipt(
            run_id="r",
            attempt_id="a",
            submission_id="s",
            correlation_id=current.correlation_id,
            payload_sha256=current.payload_sha256,
            remote_id="synthetic-remote",
            observation_key="synthetic-observation",
        )
        with successor.repository() as repository:

            def accept() -> None:
                publish_acknowledgment(repository.receipt_store("r"), identity)
                apply_acknowledgment(
                    repository, identity, owner_token=successor.owner.token
                )

            fact = authority.ReservedEvidence(
                "r", "s", bytes_digest(canonical_bytes(identity)), 64 * 1024
            )
            assert repository.record_reserved_fact(fact, successor.owner.token, accept)
            assert not repository.record_reserved_fact(
                fact, successor.owner.token, lambda: pytest.fail("Repeated acceptance")
            )
    with authority_repository(catalog.root, read_only=True) as repository:
        assert read_acknowledgment(repository.receipt_store("r"), "s") == identity
        assert repository.get_submission("r", "s").state == "acknowledged"
        assert len(list(repository.iter_attempts("r"))) == 1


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


@pytest.mark.parametrize("case", ["rubric_full", "rubric_minimal", "pairwise_full"])
def test_decisions_preflight_uses_the_managed_seal(
    managed_parent: Path, tmp_path: Path, case: str
) -> None:
    from test_decisions_contracts import pair_spec
    from test_decisions_lifecycle import native_spec

    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.preparation import (
        _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
        preflight_run_write,
        prepare_run,
    )
    from judgmentllm.preparation.decisions import (
        DecisionsPreparedRun,
        prepare_managed_decisions_run,
    )

    spec = (
        pair_spec(tmp_path)
        if case.startswith("pairwise")
        else native_spec(
            tmp_path, capture="minimal" if case.endswith("minimal") else "full"
        )
    )
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with prepare_run(spec, store=managed_parent / "legacy", run_id="r") as fixture:
        assert isinstance(fixture, DecisionsPreparedRun)
        attempts = tuple(fixture.repository.iter_attempts("r"))
        commitments = tuple(
            fixture.transport_for_attempt(a.attempt_id) for a in attempts
        )
        expected = fixture.get_response("000")
        dependencies = tuple(fixture.iter_request_dependencies())
        seal = fixture.manifest_sha256
        context = fixture.context()
    with prepare_managed_decisions_run(
        spec, store=catalog.root, run_id="r", context=context
    ) as prepared:
        artifact = prepared.repository.get_manifest("r").artifact
        assert artifact.sha256 == seal
        assert prepared.get_response("000") == expected
        assert (
            tuple(prepared.transport_for_attempt(a.attempt_id) for a in attempts)
            == commitments
        )
        assert not (prepared.repository.run_directory("r") / "objects").exists()
        if spec.capture == "minimal":
            assert all(s.snapshot is None for s in prepared.manifest.sources)
            assert (
                prepared.repository.connection.execute(
                    "SELECT 1 FROM authority_content_chunks WHERE instr(body,?)>0",
                    (b"Synthetic source 0.",),
                ).fetchone()
                is None
            )
    with authority_repository(catalog.root, read_only=True) as repository:
        assert not (repository.run_directory("r") / "manifest.json").exists()
        preflight_run_write(repository, "r", decisions_manifest_max_bytes=4 * 1024**2)
        with pytest.raises(ArtifactIntegrityError, match="limit"):
            preflight_run_write(
                repository, "r", decisions_manifest_max_bytes=artifact.byte_length - 1
            )
        with _reopen_prepared_run(repository, "r", scope=None, spec=spec) as reopened:
            assert isinstance(reopened, DecisionsPreparedRun)
            assert reopened.manifest_sha256 == artifact.sha256
            assert reopened.get_response("000") == expected
            assert tuple(reopened.iter_request_dependencies()) == dependencies
            assert (
                tuple(reopened.transport_for_attempt(a.attempt_id) for a in attempts)
                == commitments
            )
    spec.input.path.write_text('{"item_id":"000","text":"changed"}\n')
    with authority_repository(catalog.root, read_only=True) as repository:
        from judgmentllm.preparation import PreparationError

        with pytest.raises(PreparationError, match="original sources changed"):
            _reopen_prepared_run(repository, "r", scope=None, spec=spec)


def test_managed_bound_preparation_uses_its_original_catalog(
    managed_parent: Path, tmp_path: Path
) -> None:
    from test_decisions_lifecycle import native_spec

    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.preparation import preflight_run_write
    from judgmentllm.preparation.decisions import prepare_managed_decisions_run
    from judgmentllm.preparation.store_identity import new_preparation_identity

    spec = native_spec(tmp_path)
    configuration = tmp_path / "run.json"
    configuration.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    binding = new_preparation_identity(catalog.root, "bound")
    with prepare_managed_decisions_run(
        configuration,
        store=catalog.root,
        run_id="bound",
        bound_start=True,
        preparation_identity=binding,
    ) as prepared:
        assert (
            prepared.repository.get_manifest("bound").artifact.sha256
            == prepared.manifest_sha256
        )
    with authority_repository(catalog.root, read_only=True) as repository:
        preflight_run_write(
            repository, "bound", decisions_manifest_max_bytes=4 * 1024**2
        )
    moved = managed_parent / "moved"
    catalog.root.rename(moved)
    with pytest.raises(AuthorityNotReady, match="original store"):
        with authority_repository(moved, read_only=True):
            pytest.fail("The bound preparation was opened in a different store")
