"""Production managed connection, storage, and historical isolation tests."""

from __future__ import annotations

import ast
import asyncio
import errno
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from judgmentllm.persistence import authority, authority_runtime
from judgmentllm.persistence.authority import (
    AuthorityBackpressure,
    AuthorityNotReady,
    ManagedCatalog,
    directory_uses_authority,
)
from judgmentllm.persistence.authority_content import ManagedContent, bind_reference
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntime,
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ArtifactIntegrityError,
    IntegrityError,
    OwnershipError,
    SchemaVersionError,
)
from judgmentllm.persistence.schema import verify

_RUN_FIELDS = """INSERT INTO runs
    (run_id,task_kind,provider,endpoint,model,capture,state,created_at)
    VALUES (?, 'rubric', 'mock', 'synthetic', 'test', 'full', 'created', '2026-12-20')"""


@pytest.mark.serial
def test_managed_runtime_profiles_reopen_original_store_in_both_directions(
    managed_parent: Path,
) -> None:
    peer = os.environ.get("JUDGMENTLLM_MANAGED_PEER_PYTHON")
    if not peer:
        pytest.skip("Cross-profile qualification needs a second vetted runtime")
    peer = str(Path(peer).absolute())
    program = """
import json, os, sys
from judgmentllm.installed_identity import read_managed_installation
from judgmentllm.persistence.authority import ManagedCatalog

action, target, insert = sys.argv[1:]
if action == "identity":
    print(read_managed_installation().model_dump_json())
    sys.exit()
catalog = ManagedCatalog(target)
if action == "bootstrap":
    catalog.bootstrap()
if action == "read":
    with catalog.snapshot() as database:
        print(json.dumps([row[0] for row in database.execute(
            "SELECT run_id FROM runs ORDER BY run_id"
        )]))
else:
    with catalog.session() as session, session.transaction() as database:
        database.execute(insert, (action,))
        if action == "uncommitted":
            os._exit(77)
"""

    def invoke(python: str, action: str, store: Path, code: int = 0) -> str:
        child = subprocess.run(
            [python, "-IB", "-c", program, action, str(store), _RUN_FIELDS],
            env={"PATH": os.defpath, "HOME": str(managed_parent)},
            cwd=managed_parent,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert child.returncode == code, child.stderr
        return child.stdout

    local = sys.executable
    identities = [
        json.loads(invoke(python, "identity", managed_parent))
        for python in (local, peer)
    ]
    assert {item["managed_installation_version"] for item in identities} == {1, 2}
    assert len({item["package_payload_sha256"] for item in identities}) == 1

    for index, (producer, successor) in enumerate(((local, peer), (peer, local))):
        store = managed_parent / f"original-{index}"
        invoke(producer, "bootstrap", store)
        retained = ["authority.sqlite3", "authority.sqlite3-wal"]
        before_read = [(store / name).read_bytes() for name in retained]
        assert json.loads(invoke(successor, "read", store)) == ["bootstrap"]
        assert [(store / name).read_bytes() for name in retained] == before_read

        invoke(producer, "uncommitted", store, code=77)
        invoke(successor, "continued", store)
        assert json.loads(invoke(producer, "read", store)) == ["bootstrap", "continued"]


@pytest.fixture
def managed_parent() -> Iterator[Path]:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed storage requires a qualified native runtime")
    with tempfile.TemporaryDirectory(
        prefix=".judgmentllm-authority-", dir=Path.home()
    ) as root:
        yield Path(root)


@pytest.mark.parametrize("windows_origin", [False, True])
def test_managed_runtime_provenance_follows_original_epochs(
    managed_parent: Path,
    monkeypatch: pytest.MonkeyPatch,
    windows_origin: bool,
) -> None:
    from test_native_batch import batch_spec, mock_fixture

    from judgmentllm.installed_identity import read_managed_installation
    from judgmentllm.lifecycle_models import LifecycleError
    from judgmentllm.persistence import runtime_provenance
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import (
        AuthorityRepository,
        authority_repository,
    )
    from judgmentllm.preparation import prepare_managed_batch_run
    from judgmentllm.providers.batch_mock import MockBatchAdapter

    spec = batch_spec(managed_parent, responses=1)
    adapter = MockBatchAdapter(
        managed_parent / "service.sqlite3", mock_fixture(managed_parent), create=True
    )
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    native_profile = require_authority_runtime()
    origin_profile = native_profile
    if windows_origin:
        origin_profile = authority_runtime._PROFILES["win32"]  # pyright: ignore[reportPrivateUsage]
    with monkeypatch.context() as origin:
        if windows_origin:
            # Simulate only the already-qualified provenance inputs. The catalog
            # and receipt writer still use the actual local runtime and filesystem.
            origin.setattr(
                runtime_provenance, "require_authority_runtime", lambda: origin_profile
            )
            origin.setattr(
                runtime_provenance,
                "sys",
                SimpleNamespace(platform="win32", implementation=sys.implementation),
            )
            origin.setattr(
                runtime_provenance,
                "platform",
                SimpleNamespace(machine=lambda: "", python_version=lambda: "3.12.16"),
            )
        with prepare_managed_batch_run(
            spec, store=catalog.root, run_id="r", adapter=adapter
        ) as prepared:
            original_seal = prepared.manifest_sha256

    with managed_executor(catalog, "r") as resumed:
        owner = resumed.owner.token
        with (
            resumed.repository() as repository,
            repository.execution_transaction("r", owner),
        ):
            repository.transition("run", "r", "r", "running")

    def blocked(_: AuthorityRepository) -> None:
        raise AuthorityBackpressure("Synthetic optional provenance backpressure.")

    with monkeypatch.context() as pressure:
        pressure.setattr(runtime_provenance, "_current", blocked)
        with (
            managed_executor(catalog, "r") as recovered,
            recovered.repository() as repository,
        ):
            with repository.execution_transaction("r", recovered.owner.token):
                repository.transition("run", "r", "r", "partial")

    try:
        payload = read_managed_installation().package_payload_sha256
    except LifecycleError:
        payload = None
    paths = (catalog.root / "authority.sqlite3", catalog.root / "authority.sqlite3-wal")
    before = tuple(path.read_bytes() for path in paths)
    with authority_repository(catalog, read_only=True) as repository:
        epochs = tuple(
            runtime_provenance.iter_managed_runtime_provenance(repository, "r")
        )
        assert [kind for _, kind, _ in epochs] == [
            "created",
            "owner_acquired",
            "owner_acquired",
            "owner_acquired",
        ]
        assert epochs[-1][2] is None
        assert repository.get_manifest("r").artifact.sha256 == original_seal
        assert repository.get_run("r").state == "partial"
        version, source = repository.connection.execute(
            "SELECT sqlite_version(), sqlite_source_id()"
        ).fetchone()
        for index, (_, _, receipt) in enumerate(epochs[:-1]):
            assert receipt is not None
            assert receipt.package_payload_sha256 == payload
            profile = origin_profile if index < 2 else native_profile
            assert receipt.runtime_profile_id == profile.profile_id
            if index < 2 and windows_origin:
                assert isinstance(profile, AuthorityRuntime)
                assert receipt.runtime_platform == "win32"
                assert receipt.runtime_architecture == "amd64"
                assert receipt.runtime_archive_sha256 == profile.archive_sha256
                assert receipt.filesystem == "ntfs"
            else:
                assert receipt.runtime_architecture == platform.machine().lower()
            assert receipt.sqlite_version == version
            assert receipt.sqlite_source_id == source
        (recorded_owner,) = repository.connection.execute(
            "SELECT owner_token FROM events WHERE run_id='r' AND event_seq=?",
            (epochs[2][0],),
        ).fetchone()
        assert recorded_owner == owner
        assert (
            repository.connection.execute(
                "SELECT owner_token FROM events WHERE run_id='r' AND kind='transition' "
                "AND entity_kind='run' AND new_state='running'"
            ).fetchone()[0]
            == owner
        )
    assert tuple(path.read_bytes() for path in paths) == before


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


@pytest.mark.parametrize(
    "component", ["sqlite_extension_sha256", "sqlite_compile_options_sha256"]
)
def test_managed_runtime_rejects_unqualified_loaded_sqlite(
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    profile = require_authority_runtime()
    if not isinstance(profile, AuthorityRuntime):
        pytest.skip("This assertion is specific to the exact fallback binary checks")
    assert len(profile.profile_id) == 64
    unqualified = replace(profile, **{component: "0" * 64})
    assert unqualified.profile_id != profile.profile_id
    root = managed_parent / "untouched"
    require_authority_runtime.cache_clear()
    try:
        with monkeypatch.context() as wrong_runtime:
            wrong_runtime.setitem(
                authority_runtime._PROFILES,  # pyright: ignore[reportPrivateUsage]
                sys.platform,
                unqualified,
            )
            with pytest.raises(
                AuthorityRuntimeError, match="SQLite.*qualified profile"
            ):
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
        connection = session.connection
        read = "SELECT run_id FROM runs"
        assert connection.execute(read).fetchone() is None
        with monkeypatch.context() as faults:
            faults.setattr(authority, "sync_file", failed_barrier)
            with pytest.raises(AuthorityNotReady, match="transaction storage barrier"):
                with session.transaction() as database:
                    database.execute(_RUN_FIELDS, ("locally-visible",))
            with pytest.raises(OwnershipError, match="closed"):
                _ = session.connection
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                connection.execute(read)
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
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority import AuthorityBackpressure
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.receipts import AcknowledgmentReceipt

    store = ManagedCatalog(managed_parent / "active", wal_threshold=64 * 1024)
    store.bootstrap()
    with authority_repository(store) as repository, repository.transaction():
        _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")
    capacity = {
        "evidence_bytes": 128 * 1024,
        "admission_limit": 512 * 1024,
    }
    send_and_exit = r"""
import json
import os
import sys
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor

with managed_executor(ManagedCatalog(sys.argv[1], wal_threshold=65536), "r") as executor:
    with executor.repository(read_only=True) as repository:
        prepared = repository.get_submission("r", "s")
    permit = executor.commit_scoring_intent(prepared, **json.loads(sys.argv[2]))
    permit.consume("s")
    os._exit(91)
"""
    sender = subprocess.run(
        [sys.executable, "-c", send_and_exit, str(store.root), json.dumps(capacity)],
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert sender.returncode == 91, sender.stderr
    with authority_repository(store, read_only=True) as repository:
        old = repository.get_owner("r")
        assert old is not None
    with store.session() as session:
        session.checkpoint("RESTART")
    marker = managed_parent / "reader"
    child_source = """
import sys
from pathlib import Path
from judgmentllm.persistence.authority import ManagedCatalog
with ManagedCatalog(sys.argv[1]).snapshot() as snapshot:
    assert snapshot.execute("SELECT state FROM submissions").fetchone()[0] == "submitting"
    Path(sys.argv[2]).touch()
    sys.stdin.read()
    assert snapshot.execute("SELECT state FROM submissions").fetchone()[0] == "submitting"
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
        with pytest.raises(AuthorityBackpressure, match="saved-result reader"):
            with managed_executor(store, "r"):
                pytest.fail("A regular dispatch owner acquired under reader pressure")
        with managed_executor(store, "r", recovery_operation="s") as recovery:
            assert recovery.owner.token != old.token
            with pytest.raises(OwnershipError, match="cannot authorize new dispatch"):
                recovery.commit_scoring_intent(prepared, **capacity)
            acknowledgment = AcknowledgmentReceipt(
                run_id="r",
                submission_id="s",
                attempt_id="a",
                correlation_id=prepared.correlation_id,
                payload_sha256=prepared.payload_sha256,
                remote_id="accepted",
                observation_key="accepted",
            )
            with recovery.repository() as repository:
                assert repository.commit_accepted_acknowledgment(
                    acknowledgment,
                    owner_token=recovery.owner.token,
                    capacity_charge=32 * 1024,
                )

                def unexpected_flush(_descriptor: int) -> None:
                    pytest.fail("read-only replay performed a flush")

                with monkeypatch.context() as replay:
                    replay.setattr(authority, "sync_file", unexpected_flush)
                    assert not repository.commit_accepted_acknowledgment(
                        acknowledgment,
                        owner_token=recovery.owner.token,
                        capacity_charge=32 * 1024,
                    )
                repository.checkpoint_batch_collection()
        content = ManagedContent(store)
        response = b"accepted synthetic response" * 800
        digest = hashlib.sha256(response).hexdigest()
        artifact = ArtifactIdentity(
            sha256=digest,
            byte_length=len(response),
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        with managed_executor(store, "r", recovery_operation="s") as recovery:
            assert (
                recovery.stage_retained_evidence("s", "response", artifact, (response,))
                == artifact
            )
            assert (
                recovery.stage_retained_evidence(
                    "s", "response", artifact, (response[:100], response[100:])
                )
                == artifact
            )
        with pytest.raises(
            AuthorityBackpressure, match="Let the saved-result reader finish"
        ):
            with managed_executor(store, "r", recovery_operation="s"):
                pytest.fail("A third recovery owner exceeded its reservation")
        with store.session(read_only=True) as session:
            assert (
                session.connection.execute(
                    "SELECT count(*) FROM authority_reservation_charges"
                ).fetchone()[0]
                == 6
            )
        assert content.read(artifact, max_bytes=24 * 1024) == response
    finally:
        _, error = reader.communicate(timeout=12)
        assert reader.returncode == 0, error
    with store.session() as session:
        busy, log, backed_up = session.checkpoint("RESTART")
        assert busy == 0 and log == backed_up
        assert (
            session.connection.execute("SELECT state FROM submissions").fetchone()[0]
            == "acknowledged"
        )
    with managed_executor(store, "r", recovery_operation="s") as recovery:
        assert (
            recovery.stage_retained_evidence("s", "response", artifact, (response,))
            == artifact
        )


def test_grouped_reserved_members_preserve_only_the_checked_prefix(
    managed_parent: Path,
) -> None:
    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority import ReservedEvidence
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with authority_repository(catalog) as repository, repository.transaction():
        _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")

    def evidence(name: str) -> ReservedEvidence:
        return ReservedEvidence(
            "r", "s", hashlib.sha256(name.encode()).hexdigest(), 4096
        )

    with managed_executor(catalog, "r") as executor:
        permit = executor.commit_scoring_intent(
            prepared,
            evidence_bytes=128 * 1024,
            admission_limit=512 * 1024,
        )
        permit.consume("s")
        with executor.repository() as repository:

            def stage(name: str) -> None:
                repository.connection.execute(
                    "INSERT INTO authority_content_stages(stage_id) VALUES (?)", (name,)
                )

            def conflict() -> None:
                stage("second")
                raise IntegrityError("synthetic member conflict")

            def unexpected() -> None:
                pytest.fail("A rejected member must stop admission of later rows.")

            count, failure = repository.record_reserved_batch_members(
                [
                    (evidence("first"), lambda: stage("first")),
                    (evidence("second"), conflict),
                    (evidence("third"), unexpected),
                ],
                executor.owner.token,
            )
            assert count == 1
            assert isinstance(failure, IntegrityError)
            assert str(failure) == "synthetic member conflict"

        with executor.repository() as repository:
            assert [
                row[0]
                for row in repository.connection.execute(
                    "SELECT stage_id FROM authority_content_stages "
                    "WHERE stage_id IN ('first','second','third') ORDER BY stage_id"
                )
            ] == ["first"]
            assert repository.record_reserved_batch_members(
                [
                    (evidence("second"), lambda: stage("second")),
                    (evidence("third"), unexpected),
                ],
                executor.owner.token,
                deadline=0,
            ) == (1, None)
            count, failure = repository.record_reserved_batch_members(
                [
                    (evidence("first"), unexpected),
                    (evidence("second"), unexpected),
                    (evidence("third"), lambda: stage("third")),
                ],
                executor.owner.token,
            )
            assert (count, failure) == (3, None)
        with executor.repository(read_only=True) as repository:
            assert [
                row[0]
                for row in repository.connection.execute(
                    "SELECT stage_id FROM authority_content_stages "
                    "WHERE stage_id IN ('first','second','third') ORDER BY stage_id"
                )
            ] == ["first", "second", "third"]
            assert (
                repository.connection.execute(
                    "SELECT remaining FROM authority_reservations WHERE run_id='r' AND operation_id='s'"
                ).fetchone()[0]
                == 128 * 1024 - 3 * 4096
            )


def test_grouped_reserved_members_recycle_the_original_wal(
    managed_parent: Path,
) -> None:
    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority import ReservedEvidence
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository

    catalog = ManagedCatalog(managed_parent / "active", wal_threshold=64 * 1024)
    catalog.bootstrap()
    wal = catalog.root / "authority.sqlite3-wal"
    original = wal.stat().st_ino
    with authority_repository(catalog) as repository, repository.transaction():
        _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")

    def record(number: int, size: int) -> int:
        identifier = f"member-{number}"
        evidence = ReservedEvidence(
            "r", "s", hashlib.sha256(identifier.encode()).hexdigest(), size + 4096
        )
        with executor.repository() as repository:

            def retain() -> None:
                repository.connection.execute(
                    "INSERT INTO authority_content_stages(stage_id) VALUES (?)",
                    (identifier,),
                )
                repository.connection.execute(
                    "INSERT INTO authority_content_chunks VALUES (?, 0, ?)",
                    (identifier, b"x" * size),
                )

            assert repository.record_reserved_batch_members(
                [(evidence, retain)], executor.owner.token
            ) == (1, None)
            return int(
                repository.connection.execute(
                    "PRAGMA main.wal_checkpoint(NOOP)"
                ).fetchone()[1]
            )

    with managed_executor(catalog, "r") as executor:
        permit = executor.commit_scoring_intent(
            prepared,
            evidence_bytes=512 * 1024,
            admission_limit=1024 * 1024,
        )
        permit.consume("s")
        expanded = record(1, 256 * 1024)
        recycled = record(2, 64)
        assert 0 < recycled < expanded

    assert wal.stat().st_ino == original
    with authority_repository(catalog, read_only=True) as repository:
        assert [
            row[0]
            for row in repository.connection.execute(
                "SELECT length(body) FROM authority_content_chunks "
                "WHERE stage_id IN ('member-1','member-2') ORDER BY stage_id"
            )
        ] == [256 * 1024, 64]


@pytest.mark.parametrize("interruption", ["before_commit", "after_commit"])
def test_grouped_reserved_members_reopen_after_process_termination(
    managed_parent: Path, interruption: str
) -> None:
    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with authority_repository(catalog) as repository, repository.transaction():
        _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")
    with managed_executor(catalog, "r") as executor:
        permit = executor.commit_scoring_intent(
            prepared,
            evidence_bytes=128 * 1024,
            admission_limit=512 * 1024,
        )
        permit.consume("s")

    child = """
import hashlib
import os
import sys
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_execution import managed_executor

with managed_executor(sys.argv[1], "r") as executor:
    with executor.repository() as repository:
        def stage(number):
            repository.connection.execute(
                "INSERT INTO authority_content_stages(stage_id) VALUES (?)", (str(number),)
            )
            if number == 2 and sys.argv[2] == "before_commit":
                os._exit(73)

        entries = [
            (ReservedEvidence("r", "s", hashlib.sha256(bytes([number])).hexdigest(), 4096),
             lambda number=number: stage(number))
            for number in (1, 2)
        ]
        assert repository.record_reserved_batch_members(entries, executor.owner.token) == (2, None)
        os._exit(73)
"""
    process = subprocess.run(
        [sys.executable, "-c", child, str(catalog.root), interruption],
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert process.returncode == 73, process.stderr
    with authority_repository(catalog, read_only=True) as repository:
        expected = 2 if interruption == "after_commit" else 0
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM authority_content_stages WHERE stage_id IN ('1','2')"
            ).fetchone()[0]
            == expected
        )
        assert (
            repository.connection.execute(
                "SELECT remaining FROM authority_reservations WHERE run_id='r' AND operation_id='s'"
            ).fetchone()[0]
            == 128 * 1024 - expected * 4096
        )


def test_managed_evidence_usage_and_batch_facts_reopen_without_files(
    managed_parent: Path,
) -> None:
    from test_evidence_persistence import seed_evidence

    from judgmentllm.batch_models import BatchStopV1
    from judgmentllm.models import ResolvedLevel
    from judgmentllm.persistence import native_batch
    from judgmentllm.persistence.authority_capacity import reserve_evidence_capacity
    from judgmentllm.persistence.authority_cuts import (
        pin_result_cut,
        read_result_cut,
        snapshot_result_cut,
    )
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.hashing import semantic_digest
    from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
    from judgmentllm.results import RubricResult

    store = ManagedCatalog(managed_parent / "active")
    store.bootstrap()
    with authority_repository(store.root) as repository:
        with repository.transaction():
            receipt = seed_evidence(repository, save_observation=False)
            # Model a fixture's capacity reservation independently of the
            # scoring admission test.
            reserve_evidence_capacity(
                repository.connection,
                "r",
                "s",
                byte_limit=128 * 1024,
                admission_limit=128 * 1024,
            )
    with managed_executor(store.root, "r") as lease:
        with lease.repository() as repository:
            assert repository.get_observation_for_submission("r", "s") is None
            assert repository.commit_received_evidence(
                receipt, owner_token=lease.owner.token, capacity_charge=64 * 1024
            )
            assert not repository.commit_received_evidence(
                receipt, owner_token=lease.owner.token, capacity_charge=64 * 1024
            )
            result = RubricResult(
                run_id="r",
                attempt_id="a",
                request_uid="q",
                task_id="t",
                item_id="001",
                trait_id="quality",
                status="invalid",
                error_kind="invalid_output",
                resolved_levels=[
                    ResolvedLevel(label="low", numeric_value=1),
                    ResolvedLevel(label="high", numeric_value=2),
                ],
            )
            with repository.execution_transaction("r", lease.owner.token):
                repository.transition("request", "r", "q", "active")
                repository.transition("task", "r", "t", "active")
            before = pin_result_cut(repository, "r", role="native_batch")

            def admit_result() -> None:
                assert repository.commit_results(
                    "r", "a", (result,), observation_id=receipt.identity.observation_id
                )

            result_charge = authority.ReservedEvidence(
                "r", "s", semantic_digest("fixture-result-v1", result), 64 * 1024
            )
            assert repository.record_reserved_fact(
                result_charge, lease.owner.token, admit_result
            )
            assert not repository.record_reserved_fact(
                result_charge, lease.owner.token, admit_result
            )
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
        assert repository.get_attempt("r", "a").state == "normalized"
        assert repository.get_results_for_attempt("r", "a") == (result,)
        assert len(list(repository.usage_revision_history("r", "s"))) == 1
        assert (
            repository.connection.execute(
                "SELECT remaining FROM authority_reservations WHERE run_id='r' AND operation_id='s'"
            ).fetchone()[0]
            == 0
        )
        assert read_result_cut(repository, "r", before.cut_id).result_high_water == 0
        assert cut.result_high_water > before.result_high_water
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
    with snapshot_result_cut(store, "r", role="native_batch") as (
        selection,
        projection,
    ):
        database = projection.connection
        assert selection.result_high_water == cut.result_high_water
        assert selection.usage_high_water == cut.usage_high_water
        assert selection.batch_fact_high_water == cut.batch_fact_high_water
        assert selection.event_high_water >= cut.event_high_water
        assert tuple(
            projection.iter_results("r", high_water_mark=selection.result_high_water)
        ) == (result,)
        assert (
            tuple(
                projection.iter_results("r", high_water_mark=before.result_high_water)
            )
            == ()
        )
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            database.execute(_RUN_FIELDS, ("unapproved",))
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            database.execute("ROLLBACK")
        writer = """
import sys
from judgmentllm.persistence.authority import ManagedCatalog
with ManagedCatalog(sys.argv[1]).session() as session, session.transaction() as database:
    database.execute(sys.argv[2], ("concurrent",))
"""
        completed = subprocess.run(
            [sys.executable, "-c", writer, str(store.root), _RUN_FIELDS],
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert database.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
    with store.snapshot() as database:
        assert database.execute("SELECT count(*) FROM runs").fetchone()[0] == 2


@pytest.mark.parametrize("barrier_fails", [True, False])
def test_only_checked_live_intent_can_issue_one_permit(
    managed_parent: Path, monkeypatch: pytest.MonkeyPatch, barrier_fails: bool
) -> None:
    from test_evidence_persistence import seed_physical_attempt

    from judgmentllm.persistence.authority import AuthorityBackpressure
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.receipts import (
        AcknowledgmentReceipt,
        read_acknowledgment,
    )

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with authority_repository(catalog.root) as repository:
        with repository.transaction():
            _, _, prepared = seed_physical_attempt(repository, "mock", "judgments")
    capacity = {
        "evidence_bytes": 128 * 1024,
        "admission_limit": 512 * 1024,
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
        with pytest.raises(AuthorityBackpressure, match="accepted evidence"):
            executor.commit_scoring_intent(
                prepared,
                evidence_bytes=capacity["evidence_bytes"],
                admission_limit=256 * 1024,
            )
        with executor.repository(read_only=True) as repository:
            assert repository.get_submission("r", "s") == prepared
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM authority_reservations"
                ).fetchone()[0]
                == 0
            )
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
            assert repository.commit_accepted_acknowledgment(
                identity, owner_token=successor.owner.token, capacity_charge=64 * 1024
            )
            assert not repository.commit_accepted_acknowledgment(
                identity, owner_token=successor.owner.token, capacity_charge=64 * 1024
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


def test_managed_batch_intent_cannot_reopen_as_a_new_permit(
    managed_parent: Path,
) -> None:
    from judgmentllm.batch_models import (
        BatchMockOptions,
        BatchOperationIntentV1,
        BatchShardV1,
    )
    from judgmentllm.execution.native_batch import commit_managed_operation_receipt
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
    from judgmentllm.persistence.models import ManifestReference
    from judgmentllm.persistence.native_batch import put
    from judgmentllm.providers.batch_mock import MockBatchAdapter

    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    fixture = managed_parent / "mock-batch.sqlite3"
    adapter = MockBatchAdapter(fixture, BatchMockOptions(), create=True)
    logical = semantic_digest(
        "batch-logical-operation-v1", ["batch", "shard", "upload", None]
    )
    instance = semantic_digest("batch-operation-instance-v1", [logical, 1])
    with authority_repository(catalog) as repository, repository.transaction():
        repository.connection.execute(_RUN_FIELDS, ("batch",))
        store = repository.receipt_store("batch")
        manifest = store.put(b"synthetic Batch seal")
        body = store.put(b'{"synthetic":"batch-row"}\n', "application/x-ndjson")
        repository.seal_run("batch", ManifestReference(artifact=manifest))
        shard = BatchShardV1(
            run_id="batch",
            shard_id="shard",
            ordinal=0,
            member_count=1,
            membership_sha256="a" * 64,
            input=body,
            context=adapter.context(),
        )
        artifact = put(repository, "batch", shard)
        repository.register_artifact("batch", artifact)
        repository.connection.execute(
            "INSERT INTO batches (run_id,batch_uid,provider,mode,membership_sha256,created_at) "
            "VALUES ('batch','shard','mock','batch_native',?,?)",
            (shard.membership_sha256, "2026-12-20"),
        )
        repository.connection.execute(
            "INSERT INTO batch_preparations VALUES ('batch','shard',0,?,?)",
            (artifact.sha256, canonical_bytes(shard).decode()),
        )
        second_shard = shard.model_copy(update={"shard_id": "other", "ordinal": 1})
        second_artifact = put(repository, "batch", second_shard)
        repository.register_artifact("batch", second_artifact)
        repository.connection.execute(
            "INSERT INTO batches (run_id,batch_uid,provider,mode,membership_sha256,created_at) "
            "VALUES ('batch','other','mock','batch_native',?,?)",
            (second_shard.membership_sha256, "2026-12-20"),
        )
        repository.connection.execute(
            "INSERT INTO batch_preparations VALUES ('batch','other',1,?,?)",
            (second_artifact.sha256, canonical_bytes(second_shard).decode()),
        )
    second_logical = semantic_digest(
        "batch-logical-operation-v1", ["batch", "other", "upload", None]
    )
    second_instance = semantic_digest(
        "batch-operation-instance-v1", [second_logical, 1]
    )
    payload = b"synthetic retained batch output row\n" * 180_000
    digest = hashlib.sha256(payload).hexdigest()
    captured = ArtifactIdentity(
        sha256=digest,
        byte_length=len(payload),
        media_type="application/x-ndjson",
        relative_path=f"objects/{digest[:2]}/{digest}",
    )

    async def input_body() -> AsyncIterator[bytes]:
        yield b'{"synthetic":"batch-row"}\n'

    with managed_executor(catalog, "batch") as executor:
        intent = BatchOperationIntentV1(
            run_id="batch",
            shard_id="shard",
            logical_id=logical,
            instance_id=instance,
            sequence=1,
            kind="upload",
            service_id=adapter.identity,
            manifest_sha256=manifest.sha256,
            payload_sha256=body.sha256,
            owner_token=executor.owner.token,
        )
        permit = executor.commit_batch_intent(
            intent,
            body,
            evidence_bytes=16 * 1024**2,
            admission_limit=20 * 1024**2,
            bind=lambda _repository, _intent: None,
        )
        asyncio.run(
            adapter.invoke(intent, input_body(), lambda: permit.consume(instance))
        )
        with pytest.raises(OwnershipError, match="spent"):
            permit.consume(instance)
        second_intent = intent.model_copy(
            update={
                "shard_id": "other",
                "logical_id": second_logical,
                "instance_id": second_instance,
            }
        )
        second_permit = executor.commit_batch_intent(
            second_intent,
            body,
            evidence_bytes=128 * 1024,
            admission_limit=20 * 1024**2,
            bind=lambda _repository, _intent: None,
        )
        asyncio.run(
            adapter.invoke(
                second_intent,
                input_body(),
                lambda: second_permit.consume(second_instance),
            )
        )
        with pytest.raises(AuthorityBackpressure, match="reserved run capacity"):
            executor.stage_retained_evidence(
                second_instance, "output", captured, (payload,)
            )
    with managed_executor(catalog, "batch", recovery_operation=instance) as recovery:
        with pytest.raises(ArtifactIntegrityError, match="expected identity"):
            recovery.stage_retained_evidence(
                instance, "output", captured, (payload[: 3 * 1024**2 + 7],)
            )
        with pytest.raises(OwnershipError, match="cannot authorize new dispatch"):
            recovery.commit_batch_intent(
                intent.model_copy(update={"owner_token": recovery.owner.token}),
                body,
                evidence_bytes=128 * 1024,
                admission_limit=512 * 1024,
                bind=lambda _repository, _intent: pytest.fail(
                    "recovery reached a send binding"
                ),
            )
    with managed_executor(catalog, "batch", recovery_operation=instance) as recovery:
        with pytest.raises(ArtifactIntegrityError, match="expected identity"):
            recovery.stage_retained_evidence(
                instance, "output", captured, (payload[: 5 * 1024**2 + 9],)
            )
    with managed_executor(catalog, "batch", recovery_operation=instance) as recovery:
        assert (
            recovery.stage_retained_evidence(instance, "output", captured, (payload,))
            == captured
        )
        assert (
            recovery.stage_retained_evidence(instance, "output", captured, (payload,))
            == captured
        )
        with recovery.repository(read_only=True) as repository:
            assert (
                repository.read_retained_artifact(
                    "batch", captured, max_bytes=len(payload)
                )
                == payload
            )
            charges = repository.connection.execute(
                "SELECT count(*) FROM authority_reservation_charges "
                "WHERE run_id='batch' AND operation_id=?",
                (instance,),
            ).fetchone()[0]
            assert charges == 2 + (len(payload) + 2 * 1024**2 - 1) // (2 * 1024**2)
        original_service = MockBatchAdapter(fixture, BatchMockOptions())
        raw = asyncio.run(original_service.reconcile_operation(intent))
        assert raw is not None
        receipt = original_service.decode_receipt(raw, intent)
        assert commit_managed_operation_receipt(
            recovery, original_service, intent, receipt
        )
        assert not commit_managed_operation_receipt(
            recovery, original_service, intent, receipt
        )
        with closing(original_service.connect()) as connection:
            (forwards,) = connection.execute(
                "SELECT sum(forwards) FROM operations"
            ).fetchone()
            assert forwards == 2
    with managed_executor(catalog, "batch") as successor:
        with pytest.raises(IntegrityError, match="constraint rejected"):
            successor.commit_batch_intent(
                intent.model_copy(update={"owner_token": successor.owner.token}),
                body,
                evidence_bytes=16 * 1024**2,
                admission_limit=20 * 1024**2,
                bind=lambda _repository, _intent: pytest.fail(
                    "duplicate intent reached binding"
                ),
            )
        with successor.repository(read_only=True) as repository:
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM batch_operations"
                ).fetchone()[0]
                == 2
            )


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_managed_native_batch_preparation_preserves_exact_members(
    managed_parent: Path, capture: str
) -> None:
    from test_native_batch import batch_spec, mock_fixture

    from judgmentllm.batch_models import (
        BatchControlOptionsV1,
        BatchMemberReceiptV1,
        BatchMemberV1,
        BatchOperationIntentV1,
    )
    from judgmentllm.execution.managed_batch_results import (
        commit_managed_batch_member,
        finish_managed_batch_source,
        reopen_managed_batch_source,
        retain_managed_batch_source,
    )
    from judgmentllm.execution.native_batch import (
        InvocationBudget,
        commit_managed_operation_receipt,
        invoke_managed_batch_operation,
    )
    from judgmentllm.lifecycle import get_run
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.authority_execution import managed_executor
    from judgmentllm.persistence.hashing import semantic_digest
    from judgmentllm.preparation import prepare_managed_batch_run, prepare_run
    from judgmentllm.preparation.batch import (
        encode_row,
        frame_shard,
        iter_verified_batch_shards,
        reconstruct,
    )
    from judgmentllm.preparation.manifest import ExecutableRunManifestV12
    from judgmentllm.preparation.session import RequestDependency
    from judgmentllm.providers.batch_mock import MockBatchAdapter
    from judgmentllm.providers.protocol import PreparedRequestV2

    spec = batch_spec(managed_parent, capture=capture, grouped=True, traits=2)
    options = mock_fixture(managed_parent, input_tokens=7, output_tokens=3)
    adapter = MockBatchAdapter(managed_parent / "service.sqlite3", options, create=True)
    with prepare_run(
        spec,
        store=managed_parent / "historical",
        run_id="batch",
        capabilities=adapter.capabilities(spec),
        _batch_adapter=adapter,
    ) as historical:
        baseline = historical.manifest
        assert isinstance(baseline, ExecutableRunManifestV12)
        members = tuple(iter_verified_batch_shards(historical.repository, baseline))
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    with prepare_managed_batch_run(
        spec, store=catalog.root, run_id="batch", adapter=adapter
    ) as managed:
        manifest = managed.manifest
        assert isinstance(manifest, ExecutableRunManifestV12) and manifest == baseline
        assert (
            tuple(iter_verified_batch_shards(managed.repository, manifest)) == members
        )
        assert sum(len(group) for _, group in members) == 2
        ((shard, group),) = members
        compiled: dict[
            str, tuple[BatchMemberV1, RequestDependency, PreparedRequestV2]
        ] = {}
        for member in group:
            dependency, request = reconstruct(managed, adapter, member)
            assert isinstance(request, PreparedRequestV2)
            compiled[member.member_key] = (member, dependency, request)
        payload, _ = frame_shard(
            shard.context,
            (encode_row(key, request) for key, (_, _, request) in compiled.items()),
        )
        manifest_sha256 = managed.manifest_sha256
    with closing(adapter.connect()) as connection:
        assert connection.execute("SELECT count(*) FROM operations").fetchone()[0] == 0

    def lose_receipt(_stage: str, _identity: str) -> None:
        raise TimeoutError("synthetic interruption after accepted create")

    async def submit_original() -> BatchOperationIntentV1:
        with managed_executor(catalog, "batch") as executor:
            budget = InvocationBudget(BatchControlOptionsV1())
            logical = semantic_digest(
                "batch-logical-operation-v1", ["batch", shard.shard_id, "upload", None]
            )
            upload = BatchOperationIntentV1(
                run_id="batch",
                shard_id=shard.shard_id,
                logical_id=logical,
                instance_id=semantic_digest(
                    "batch-operation-instance-v1", [logical, 1]
                ),
                sequence=1,
                kind="upload",
                service_id=adapter.identity,
                manifest_sha256=manifest_sha256,
                payload_sha256=shard.input.sha256,
                owner_token=executor.owner.token,
            )
            uploaded = await invoke_managed_batch_operation(
                executor,
                adapter,
                budget,
                upload,
                shard.input,
                payload,
                bind=lambda _repository, _intent: None,
                evidence_bytes=1024**2,
                admission_limit=4 * 1024**2,
            )
            assert uploaded is not None and uploaded.outcome == "accepted"
            assert uploaded.remote_id is not None
            create_payload = adapter.create_payload(manifest_sha256, shard, uploaded)
            if capture == "full":
                with executor.repository() as repository, repository.transaction():
                    body = repository.receipt_store("batch").put(
                        create_payload, "application/json"
                    )
            else:
                body = ArtifactStore.hash_only(
                    hashlib.sha256(create_payload).hexdigest(),
                    len(create_payload),
                    "application/json",
                )
            logical = semantic_digest(
                "batch-logical-operation-v1",
                ["batch", shard.shard_id, "create", uploaded.remote_id],
            )
            create = upload.model_copy(
                update={
                    "logical_id": logical,
                    "instance_id": semantic_digest(
                        "batch-operation-instance-v1", [logical, 1]
                    ),
                    "kind": "create",
                    "payload_sha256": body.sha256,
                    "remote_id": uploaded.remote_id,
                }
            )
            assert (
                await invoke_managed_batch_operation(
                    executor,
                    adapter,
                    budget,
                    create,
                    body,
                    create_payload,
                    bind=lambda _repository, _intent: None,
                    fault=lose_receipt,
                    evidence_bytes=1024**2,
                    admission_limit=4 * 1024**2,
                )
                is None
            )
            return create

    create = asyncio.run(submit_original())
    with managed_executor(
        catalog, "batch", recovery_operation=create.instance_id
    ) as recovery:
        original = MockBatchAdapter(managed_parent / "service.sqlite3", options)
        raw = asyncio.run(original.reconcile_operation(create))
        assert raw is not None
        receipt = original.decode_receipt(raw, create)
        assert commit_managed_operation_receipt(recovery, original, create, receipt)
        with recovery.repository(read_only=True) as repository:
            assert (
                repository.get_submission("batch", create.instance_id).certainty
                == "accepted"
            )
            assert all(
                attempt.state == "acknowledged"
                for attempt in repository.iter_attempts("batch")
            )
        remote_id = receipt.remote_id
        assert remote_id is not None

        async def collect_original() -> None:
            status = await original.status(create.instance_id, remote_id)
            assert status.state == "completed"
            requests = [
                (key, member.position, request)
                for key, (member, _, request) in compiled.items()
            ]
            expected = {key: request for key, (_, _, request) in compiled.items()}
            for label in ("output", "error"):
                assert (
                    reopen_managed_batch_source(
                        recovery, shard, create.instance_id, label
                    )
                    is None
                )
                proof, raw_index = await original.result_index(
                    create.instance_id, remote_id, label, requests
                )
                source = retain_managed_batch_source(
                    recovery, shard, status, label, proof, raw_index
                )
                reopened = reopen_managed_batch_source(
                    recovery, shard, create.instance_id, label
                )
                assert reopened is not None
                reopened_source, cursor = reopened
                assert reopened_source == source and cursor.position == 0
                raw_rows = b"".join(
                    [
                        chunk
                        async for chunk in original.results(
                            create.instance_id, remote_id, label, requests, cursor
                        )
                    ]
                ).splitlines()
                for position, raw_row in enumerate(raw_rows):
                    screened = original.screen_result(raw_row, expected)
                    assert screened is not None
                    member, dependency, request = compiled[screened[0]]
                    assert commit_managed_batch_member(
                        recovery,
                        manifest,
                        spec,
                        original,
                        member,
                        dependency,
                        request,
                        source,
                        position,
                        raw_row,
                    )
                    assert not commit_managed_batch_member(
                        recovery,
                        manifest,
                        spec,
                        original,
                        member,
                        dependency,
                        request,
                        source,
                        position,
                        raw_row,
                    )
                    reopened = reopen_managed_batch_source(
                        recovery, shard, create.instance_id, label
                    )
                    assert reopened is not None
                    source, cursor = reopened
                    assert cursor.position == position + 1 and not cursor.exhausted
                assert finish_managed_batch_source(recovery, shard, source)
                assert not finish_managed_batch_source(recovery, shard, source)

        asyncio.run(collect_original())
        status = get_run("batch", store=catalog.root)
        assert status.executor_active and status.run_status == "completed"
        assert status.batch is not None and not status.batch.recovery_required
        with recovery.repository(read_only=True) as repository:
            results = tuple(repository.iter_results("batch"))
            assert len(results) == 4 and {row.status for row in results} == {"complete"}
            receipts = [
                BatchMemberReceiptV1.model_validate_json(row[0])
                for row in repository.connection.execute(
                    "SELECT record_json FROM batch_member_receipts"
                )
            ]
            assert len(receipts) == 2
            assert sum(row.usage.input_tokens or 0 for row in receipts) == 14
            assert sum(row.usage.output_tokens or 0 for row in receipts) == 6
            assert (
                repository.connection.execute(
                    "SELECT remaining FROM authority_reservations WHERE operation_id=?",
                    (create.instance_id,),
                ).fetchone()[0]
                == 0
            )
    with managed_executor(catalog, "batch") as reopened:
        for label in ("output", "error"):
            terminal = reopen_managed_batch_source(
                reopened, shard, create.instance_id, label
            )
            assert terminal is not None
            _, cursor = terminal
            assert cursor.exhausted and cursor.position == (
                2 if label == "output" else 0
            )
    with closing(adapter.connect()) as connection:
        assert (
            connection.execute("SELECT sum(forwards) FROM operations").fetchone()[0]
            == 2
        )
        assert connection.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1


@pytest.mark.parametrize("case", ["rubric_full", "rubric_minimal", "pairwise_full"])
def test_decisions_preflight_uses_the_managed_seal(
    managed_parent: Path, tmp_path: Path, case: str
) -> None:
    from test_decisions_contracts import pair_spec
    from test_decisions_lifecycle import native_spec

    from judgmentllm.decisions.managed_cuts import (
        freeze_decisions_cut,
        materialize_decisions_cut,
    )
    from judgmentllm.decisions.provenance import (
        export_decisions_provenance,
        project_managed_decisions_provenance,
    )
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.authority_cuts import snapshot_result_cut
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
    from judgmentllm.preparation.manifest import ExecutableRunManifestV8

    spec = (
        pair_spec(tmp_path)
        if case.startswith("pairwise")
        else native_spec(
            tmp_path, capture="minimal" if case.endswith("minimal") else "full"
        )
    )
    catalog = ManagedCatalog(managed_parent / "active")
    catalog.bootstrap()
    legacy_store = managed_parent / "legacy"
    with prepare_run(spec, store=legacy_store, run_id="r") as fixture:
        assert isinstance(fixture, DecisionsPreparedRun)
        attempts = tuple(fixture.repository.iter_attempts("r"))
        commitments = tuple(
            fixture.transport_for_attempt(a.attempt_id) for a in attempts
        )
        expected = fixture.get_response("000")
        dependencies = tuple(fixture.iter_request_dependencies())
        seal = fixture.manifest_sha256
        context = fixture.context()
        manifest = fixture.manifest
        assert isinstance(manifest, ExecutableRunManifestV8)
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
    expected_provenance = export_decisions_provenance(
        "r", store=legacy_store, include_occurrences=spec.pair_presentations is not None
    ).manifest
    projection_store = ArtifactStore(managed_parent / "projection")
    with snapshot_result_cut(catalog, "r", role="decisions") as (cut, repository):

        def interrupt(stage: str) -> None:
            if stage == "after_provenance_serialization":
                raise OSError("synthetic projection interruption")

        with pytest.raises(OSError, match="synthetic projection interruption"):
            project_managed_decisions_provenance(
                repository,
                manifest,
                projection_store,
                cut,
                max_companion_bytes=1024**2,
                fault=interrupt,
            )
        projected = project_managed_decisions_provenance(
            repository, manifest, projection_store, cut, max_companion_bytes=1024**2
        )
        assert (
            projected.source_manifest_sha256
            == expected_provenance.source_manifest_sha256
        )
        assert projected.totals == expected_provenance.totals
        assert projected.files == expected_provenance.files
        for companion in projected.files:
            assert projection_store.verify(companion.artifact) is not None
        assert tuple(repository.iter_attempts("r")) == attempts
        assert tuple(repository.iter_submissions("r")) == ()
    frozen = freeze_decisions_cut(catalog, "r", max_companion_bytes=1024**2)
    regenerated, regenerated_provenance = materialize_decisions_cut(
        catalog,
        "r",
        frozen.selection.cut_id,
        ArtifactStore(managed_parent / "regenerated"),
        max_companion_bytes=1024**2,
    )
    assert regenerated == frozen
    assert regenerated_provenance == projected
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
