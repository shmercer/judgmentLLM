"""Versioned managed-WAL storage. Only the backend opens active catalogs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Literal, TypeAlias, cast

from judgmentllm.lifecycle_errors import StorageIdentityReason
from judgmentllm.persistence._authority_io import (
    FileIdentity,
    apfs_directory_volume,
    catalog_lock,
    checked_apfs_generation,
    identity,
    named_identity,
    qualify_volume,
    sync_file,
    verified_descriptor,
)
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntime,
    CompatibleAuthorityRuntime,
    configure_connection_controls,
    require_authority_runtime,
)
from judgmentllm.persistence.models import (
    IntegrityError,
    OwnershipError,
    PersistenceError,
)
from judgmentllm.persistence.namespace import (
    ORDINARY_PROJECT_CLAIM,
    STANDALONE_MANAGED_CLAIM,
    sync_directory_path,
)
from judgmentllm.persistence.schema import (
    initialize_authority_schema,
    verify_authority_schema,
)
from judgmentllm.storage import StorageWriteError, is_storage_full

_DATABASE = "authority.sqlite3"
_WAL = _DATABASE + "-wal"
_LOCK = "authority.lock"
_BINDING = "authority-v1.json"
_LEGACY = "registry.sqlite3"
_FILES = (_DATABASE, _WAL, _LOCK)
_FORMAT = "judgmentllm-managed-authority-v1"
_APFS_FORMAT = "judgmentllm-managed-authority-apfs-v2"
_CATALOG_SCOPE_WAIT_SECONDS = 0.5
_CHECKPOINTS = {
    "PASSIVE": "PRAGMA main.wal_checkpoint(PASSIVE)",
    "RESTART": "PRAGMA main.wal_checkpoint(RESTART)",
}
_ACTIVE: dict[tuple[int, FileIdentity], int] = {}
_ACTIVE_LOCK = threading.Condition()

Checkpoint: TypeAlias = tuple[int, int, int]
ConnectionMode: TypeAlias = Literal["ro", "rw", "rwc"]
CheckpointMode: TypeAlias = Literal["PASSIVE", "RESTART"]


class AuthorityBackpressure(PersistenceError):
    """Further local writes would exceed the managed WAL admission threshold."""


class ReservedCapacityExhausted(AuthorityBackpressure):
    """The admitted physical operation exhausted its reserved allowance."""


class AuthorityNotReady(IntegrityError):
    """The original store and its checked activation were not established."""


class AuthorityIdentityError(AuthorityNotReady):
    """The original managed filesystem identity could not be established."""

    def __init__(self, reason: StorageIdentityReason, message: str) -> None:
        super().__init__(message)
        self.reason: StorageIdentityReason = reason


def _new_binding_format() -> str:
    return _APFS_FORMAT if sys.platform == "darwin" else _FORMAT


def binding_apfs_volume(binding: bytes) -> str | None:
    """Select the executor identity encoding from a checked activation."""
    record = json.loads(binding)
    return record["volume"] if record["format"] == _APFS_FORMAT else None


@dataclass(frozen=True)
class ReservedEvidence:
    """A bounded local write attributable to an already registered operation."""

    run_id: str
    operation_id: str
    sha256: str
    charge: int

    def __post_init__(self) -> None:
        if (
            not self.run_id
            or not self.operation_id
            or len(self.sha256) != 64
            or any(digit not in "0123456789abcdef" for digit in self.sha256)
            or type(self.charge) is not int
            or not 0 < self.charge <= 2**63 - 1
        ):
            raise ValueError(
                "An evidence charge requires an exact operation, digest and size."
            )

    def already_recorded(self, connection: sqlite3.Connection) -> bool:
        prior = connection.execute(
            "SELECT charge FROM authority_reservation_charges "
            "WHERE run_id=? AND operation_id=? AND fact_sha256=?",
            (self.run_id, self.operation_id, self.sha256),
        ).fetchone()
        if prior is None:
            return False
        if prior[0] != self.charge:
            raise IntegrityError("Recorded evidence has a different capacity charge.")
        return True

    def debit(self, connection: sqlite3.Connection) -> None:
        key = (self.run_id, self.operation_id)
        changed = connection.execute(
            "UPDATE authority_reservations SET remaining=remaining-? "
            "WHERE run_id=? AND operation_id=? AND remaining>=?",
            (self.charge, *key, self.charge),
        )
        if changed.rowcount != 1:
            raise ReservedCapacityExhausted(
                "Accepted evidence has insufficient reserved run capacity. "
                "Keep the original store and accepted evidence, then resolve the "
                "operation's capacity hold before resuming. Do not resubmit."
            )
        connection.execute(
            "INSERT INTO authority_reservation_charges VALUES (?,?,?,?)",
            (*key, self.sha256, self.charge),
        )


def directory_uses_authority(root: Path) -> bool:
    """Recognize incomplete stores too, so legacy opening cannot fall through."""
    return any(
        os.path.lexists(root / name) for name in (_BINDING, _LOCK, _DATABASE, _WAL)
    )


def _authorize(
    action: int,
    first: str | None,
    second: str | None,
    _database: str | None,
    _origin: str | None,
    *,
    write: bool = False,
    snapshot: bool = False,
) -> int:
    if action == sqlite3.SQLITE_PRAGMA:
        if (second is not None and (first, second) != ("wal_checkpoint", "NOOP")) or (
            first == "wal_checkpoint" and second != "NOOP"
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action in {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_SAVEPOINT and write:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_TRANSACTION and snapshot:
        return sqlite3.SQLITE_OK
    if (
        write
        and first != "_authority_activation"
        and action
        in {
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_DELETE,
        }
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _deny_access(*_: object) -> int:
    return sqlite3.SQLITE_DENY


@contextmanager
def _process_slot(
    generation: FileIdentity, *, wait_seconds: float = 0
) -> Generator[None]:
    # SQLite's POSIX locks can disappear if this process closes an unrelated
    # descriptor for the same inode. A local snapshot excludes a second open.
    key = (os.getpid(), generation)
    thread = threading.get_ident()
    deadline = monotonic() + wait_seconds
    with _ACTIVE_LOCK:
        while key in _ACTIVE:
            remaining = deadline - monotonic()
            if _ACTIVE[key] == thread or remaining <= 0:
                raise OwnershipError(
                    "This process already has a managed store connection."
                )
            _ACTIVE_LOCK.wait(remaining)
        _ACTIVE[key] = thread
    try:
        yield
    finally:
        if key[0] == os.getpid():
            with _ACTIVE_LOCK:
                del _ACTIVE[key]
                _ACTIVE_LOCK.notify_all()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ManagedCatalog:
    """The one qualified connection factory for new authoritative stores."""

    def __init__(
        self,
        root: str | Path,
        *,
        wal_threshold: int = 16 * 1024**2,
        busy_timeout_ms: int = 100,
        wait_for_scope: bool = False,
    ) -> None:
        if type(wal_threshold) is not int or wal_threshold < 4096:
            raise ValueError("WAL admission threshold must be at least one page")
        if type(busy_timeout_ms) is not int or not 0 <= busy_timeout_ms <= 5000:
            raise ValueError("managed store busy timeout must be between 0 and 5000 ms")
        self.root = Path(root).absolute()
        self.wal_threshold = wal_threshold
        self._timeout = busy_timeout_ms / 1000
        self._scope_wait = (
            max(self._timeout, _CATALOG_SCOPE_WAIT_SECONDS) if wait_for_scope else 0
        )
        self._database = self.root / _DATABASE

    def _connect(
        self,
        runtime: AuthorityRuntime | CompatibleAuthorityRuntime,
        mode: ConnectionMode,
    ) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database.as_uri() + f"?mode={mode}&vfs={runtime.vfs}",
            isolation_level=None,
            timeout=self._timeout,
            uri=True,
        )
        try:
            configure_connection_controls(connection)
            connection.execute("PRAGMA wal_autocheckpoint=0")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA cache_size=-4096")
            checks = {"wal_autocheckpoint": 0, "synchronous": 2, "foreign_keys": 1}
            if runtime.platform == "darwin":
                for name in ("fullfsync", "checkpoint_fullfsync"):
                    connection.execute(f"PRAGMA {name}=ON")
                    checks[name] = 1
            for name, expected in checks.items():
                if connection.execute(f"PRAGMA {name}").fetchone() != (expected,):
                    raise AuthorityNotReady(
                        "Could not establish the managed SQLite profile."
                    )
            mode_sql = (
                "PRAGMA journal_mode=WAL" if mode == "rwc" else "PRAGMA journal_mode"
            )
            if connection.execute(mode_sql).fetchone() != ("wal",):
                raise AuthorityNotReady("Managed catalog requires WAL mode.")
            connection.row_factory = sqlite3.Row
            return connection
        except BaseException:
            connection.close()
            raise

    def _binding(self, format_name: str) -> bytes:
        root_identity = named_identity(self.root)
        files = {name: named_identity(self.root / name) for name in (*_FILES, _LEGACY)}
        directory = root_identity
        volume = {}
        if format_name == _APFS_FORMAT:
            if any(current[0] != root_identity[0] for current in files.values()):
                raise AuthorityIdentityError(
                    "original_storage_changed",
                    "Managed run requires its original store and files on one volume.",
                )
            volume = {"volume": apfs_directory_volume(self.root, root_identity)}
            directory = checked_apfs_generation(self.root, root_identity)
            files = {
                name: checked_apfs_generation(self.root / name, current)
                for name, current in files.items()
            }
        return json.dumps(
            {
                "format": format_name,
                "original_path": os.path.normcase(str(self.root.resolve(strict=True))),
                "directory": directory,
                "files": files,
                **volume,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def _read_binding(self) -> bytes:
        try:
            with verified_descriptor(self.root / _BINDING, writable=False) as fd:
                limit = 64 * 1024
                binding = os.read(fd, limit + 1)
                if os.fstat(fd).st_size != len(binding) or len(binding) > limit:
                    raise AuthorityIdentityError(
                        "original_storage_changed",
                        "Managed catalog activation marker is invalid.",
                    )
                if named_identity(self.root / _BINDING) != identity(os.fstat(fd)):
                    raise AuthorityIdentityError(
                        "original_storage_changed",
                        "Managed catalog activation marker changed.",
                    )
            try:
                record = json.loads(binding)
            except (UnicodeError, ValueError):
                record = None
            format_name = (
                cast(dict[str, object], record).get("format")
                if isinstance(record, dict)
                else None
            )
            if not isinstance(format_name, str) or format_name not in (
                _FORMAT,
                _new_binding_format(),
            ):
                raise AuthorityIdentityError(
                    "original_storage_unavailable",
                    "Managed catalog activation format is unavailable on this installation.",
                )
            if binding != self._binding(format_name):
                if format_name == _FORMAT and _new_binding_format() == _APFS_FORMAT:
                    raise AuthorityIdentityError(
                        "original_storage_legacy_binding",
                        "This older APFS binding cannot verify the original store.",
                    )
                raise AuthorityIdentityError(
                    "original_storage_changed",
                    "Managed run requires its original store and files.",
                )
            return binding
        except AuthorityIdentityError:
            raise
        except IntegrityError as exc:
            raise AuthorityIdentityError(
                "original_storage_changed",
                "Managed run requires its original store and files.",
            ) from exc
        except OSError as exc:
            raise AuthorityIdentityError(
                "original_storage_unavailable",
                "Managed run store is inaccessible, missing required files, or cannot verify volume identity.",
            ) from exc

    def require_original_generation(self, binding: bytes) -> None:
        """Reject a change of store generation between checked local steps."""
        if self._read_binding() != binding:
            raise AuthorityNotReady("Managed execution requires the original store.")

    def generation_digest(self) -> str:
        """Identify the named store for binding records without granting execution."""
        return _digest(self._read_binding())

    def bootstrap(self, *, standalone: bool = False) -> None:
        """Create an explicitly selected fresh store and establish checked activation.

        Incomplete stores are recognizable and never implicitly initialized.
        """
        runtime = require_authority_runtime()
        qualify_volume(self.root.parent)
        self.root.mkdir(mode=0o700, exist_ok=True)
        qualify_volume(self.root)
        expected: set[str] = {ORDINARY_PROJECT_CLAIM} if standalone else set()
        if {entry.name for entry in self.root.iterdir()} != expected:
            raise AuthorityNotReady(
                "Choose an empty local directory for a new managed store."
            )
        path = self.root / _LOCK
        try:
            if standalone:
                with verified_descriptor(
                    self.root / ORDINARY_PROJECT_CLAIM, writable=False
                ) as claim_fd:
                    if (
                        os.read(claim_fd, len(STANDALONE_MANAGED_CLAIM) + 1)
                        != STANDALONE_MANAGED_CLAIM
                    ):
                        raise AuthorityNotReady(
                            "Managed store destination changed during creation."
                        )
                # Fence earlier SQLite readers before publishing any managed
                # activation files at the original public store address.
                (self.root / _LEGACY).mkdir(mode=0o700)
                sync_directory_path(self.root)
                expected.add(_LEGACY)
            with path.open("xb") as lock:
                lock.write(b"\0")
                lock.flush()
                sync_file(lock.fileno())
            with verified_descriptor(path) as lock_fd, catalog_lock(lock_fd):
                if {entry.name for entry in self.root.iterdir()} != expected | {_LOCK}:
                    raise AuthorityNotReady(
                        "Managed store destination changed during creation."
                    )
                # Historical clients use this SQLite filename. A directory keeps
                # an older executable from creating an independent registry here.
                if not standalone:
                    (self.root / _LEGACY).mkdir(mode=0o700)
                with closing(self._connect(runtime, "rwc")) as connection:
                    connection.execute(
                        "CREATE TABLE _authority_activation(digest TEXT PRIMARY KEY) STRICT"
                    )
                    initialize_authority_schema(connection)
                    if connection.in_transaction:
                        raise AuthorityNotReady(
                            "Managed initialization left an open transaction."
                        )
                with (
                    verified_descriptor(self._database) as database,
                    verified_descriptor(self.root / _WAL) as wal,
                ):
                    sync_file(wal)
                    sync_file(database)
                sync_directory_path(self.root / _LEGACY)
                sync_directory_path(self.root)
                sync_directory_path(self.root.parent)
                binding = self._binding(_new_binding_format())
                with (self.root / _BINDING).open("xb") as marker:
                    marker.write(binding)
                    marker.flush()
                    sync_file(marker.fileno())
                sync_directory_path(self.root)
                # An ordinary reopen seeing an unconfirmed name cannot see an
                # activation row written before this directory barrier.
                with (
                    verified_descriptor(self._database),
                    verified_descriptor(self.root / _WAL) as wal,
                    closing(self._connect(runtime, "rw")) as connection,
                ):
                    connection.execute(
                        "INSERT INTO _authority_activation(digest) VALUES (?)",
                        (_digest(binding),),
                    )
                    sync_file(wal)
        except OSError as exc:
            if is_storage_full(exc):
                raise StorageWriteError(
                    "initializing the managed catalog", self.root
                ) from exc
            raise AuthorityNotReady(
                "Managed catalog could not be durably activated."
            ) from exc

    @contextmanager
    def session(self, *, read_only: bool = False) -> Generator[ManagedSession]:
        """Open a checked active scope. Callers release it before provider I/O."""
        runtime = require_authority_runtime()
        qualify_volume(self.root)
        binding = self._read_binding()
        initial = named_identity(self._database)
        with (
            _process_slot(initial, wait_seconds=self._scope_wait),
            verified_descriptor(self.root / _LOCK) as lock,
            catalog_lock(lock, wait_seconds=self._scope_wait),
            verified_descriptor(self._database, initial) as database,
            verified_descriptor(self.root / _WAL) as wal,
        ):
            self.require_open_names(binding, lock, database, wal)
            try:
                sync_file(wal)
                sync_file(database)
            except OSError as exc:
                if is_storage_full(exc):
                    raise StorageWriteError(
                        "opening the original managed catalog", self.root
                    ) from exc
                raise AuthorityNotReady(
                    "Managed recovery storage barrier failed."
                ) from exc
            with closing(
                self._connect(runtime, "ro" if read_only else "rw")
            ) as connection:
                connection.execute("BEGIN")
                self._require_activation(connection, binding)
                connection.execute("ROLLBACK")
                connection.set_authorizer(_authorize)
                session = ManagedSession(
                    self, connection, binding, lock, database, wal, read_only
                )
                try:
                    yield session
                finally:
                    session.close()

    @staticmethod
    def _require_activation(connection: sqlite3.Connection, binding: bytes) -> None:
        verify_authority_schema(connection)
        records = connection.execute(
            "SELECT digest FROM _authority_activation"
        ).fetchall()
        if [tuple(row) for row in records] != [(_digest(binding),)]:
            raise AuthorityNotReady(
                "Managed catalog activation was not durably established."
            )

    @contextmanager
    def snapshot(
        self, *, before_pin: Callable[[ManagedSession], None] | None = None
    ) -> Generator[sqlite3.Connection]:
        with self.snapshot_session(before_pin=before_pin) as session:
            yield session.connection

    @contextmanager
    def snapshot_session(
        self, *, before_pin: Callable[[ManagedSession], None] | None = None
    ) -> Generator[ManagedSession]:
        """Pin checked read state, then release the writer fence for other processes."""
        runtime = require_authority_runtime()
        qualify_volume(self.root)
        binding = self._read_binding()
        initial = named_identity(self._database)
        with (
            _process_slot(initial, wait_seconds=self._scope_wait),
            ExitStack() as opened,
        ):
            lock = opened.enter_context(verified_descriptor(self.root / _LOCK))
            with catalog_lock(lock, wait_seconds=self._scope_wait):
                database = opened.enter_context(
                    verified_descriptor(self._database, initial)
                )
                wal = opened.enter_context(verified_descriptor(self.root / _WAL))
                self.require_open_names(binding, lock, database, wal)
                try:
                    sync_file(wal)
                    sync_file(database)
                except OSError as exc:
                    if is_storage_full(exc):
                        raise StorageWriteError(
                            "opening the original managed snapshot", self.root
                        ) from exc
                    raise AuthorityNotReady(
                        "Managed snapshot storage barrier failed."
                    ) from exc
                connection = opened.enter_context(
                    closing(
                        self._connect(runtime, "ro" if before_pin is None else "rw")
                    )
                )
                connection.execute("BEGIN")
                self._require_activation(connection, binding)
                if before_pin is not None:
                    connection.execute("ROLLBACK")
                    connection.set_authorizer(_authorize)
                    session = ManagedSession(
                        self, connection, binding, lock, database, wal, False
                    )
                    try:
                        before_pin(session)
                        if session.binding != binding:
                            raise AuthorityNotReady(
                                "Managed cut binding changed during selection."
                            )
                    finally:
                        session.close()
                    connection.set_authorizer(None)
                    connection.execute("PRAGMA query_only=ON")
                    # Start the read transaction before another writer can
                    # change state used by the selected projection.
                    connection.execute("BEGIN")
                    self._require_activation(connection, binding)
                connection.set_authorizer(_authorize)
            view = ManagedSession(self, connection, binding, lock, database, wal, True)
            try:
                yield view
            finally:
                view.close()

    def require_open_names(
        self, binding: bytes, lock: int, database: int, wal: int
    ) -> None:
        if binding != self._read_binding() or any(
            named_identity(self.root / name) != identity(os.fstat(descriptor))
            for name, descriptor in zip(
                (_LOCK, _DATABASE, _WAL), (lock, database, wal), strict=True
            )
        ):
            raise AuthorityNotReady("Managed run requires the original open store.")


class ManagedSession:
    """Short store scope with checked transaction and checkpoint boundaries."""

    def __init__(
        self,
        catalog: ManagedCatalog,
        connection: sqlite3.Connection,
        binding: bytes,
        lock: int,
        database: int,
        wal: int,
        read_only: bool,
    ) -> None:
        self._catalog = catalog
        self._connection = connection
        self._binding = binding
        self._lock = lock
        self._database = database
        self._wal = wal
        self._read_only = read_only
        self._active = True
        self._pid = os.getpid()

    def close(self) -> None:
        """Invalidate access when the owning catalog scope closes."""
        self._active = False
        self._connection.set_authorizer(_deny_access)

    @property
    def root(self) -> Path:
        return self._catalog.root

    @property
    def binding(self) -> bytes:
        """Encode the original catalog generation verified by this scope."""
        self._require_active()
        return self._binding

    @property
    def connection(self) -> sqlite3.Connection:
        """Internal query connection. Managed writes use transaction()."""
        self._require_active()
        return self._connection

    def _require_active(self) -> None:
        if not self._active or self._pid != os.getpid():
            raise OwnershipError(
                "Managed store session is closed or belongs to another process."
            )

    def _check_names(self) -> None:
        self._catalog.require_open_names(
            self._binding, self._lock, self._database, self._wal
        )

    def storage_file_lengths(self) -> tuple[int, int]:
        """Measure the catalog and WAL through the verified descriptors."""
        self._require_active()
        self._check_names()
        return os.fstat(self._database).st_size, os.fstat(self._wal).st_size

    def checkpoint(
        self, mode: CheckpointMode = "PASSIVE", *, wait_for_readers: bool = True
    ) -> Checkpoint:
        self._require_active()
        if self._read_only or self._connection.in_transaction:
            raise OwnershipError("Managed checkpoint requires an idle writer.")
        try:
            self._check_names()
            sync_file(self._wal)
            self._connection.set_authorizer(None)
            timeout_ms = None
            try:
                if not wait_for_readers:
                    timeout_ms = int(
                        self._connection.execute("PRAGMA busy_timeout").fetchone()[0]
                    )
                    self._connection.execute("PRAGMA busy_timeout=0")
                result = tuple(self._connection.execute(_CHECKPOINTS[mode]).fetchone())
            finally:
                try:
                    if timeout_ms is not None:
                        self._connection.execute(f"PRAGMA busy_timeout={timeout_ms}")
                finally:
                    self._connection.set_authorizer(_authorize)
            sync_file(self._database)
            self._check_names()
            return cast(Checkpoint, result)
        except (OSError, sqlite3.Error) as exc:
            self.close()
            if is_storage_full(exc):
                raise StorageWriteError(
                    "checkpointing the managed catalog", self._catalog.root
                ) from exc
            if isinstance(exc, OSError):
                raise AuthorityNotReady(
                    "Managed checkpoint storage barrier failed."
                ) from exc
            raise
        except BaseException:
            self.close()
            raise

    def _checkpoint_needed(self, threshold: int) -> bool:
        if os.fstat(self._wal).st_size < threshold:
            return False
        _, frames, _ = self._connection.execute(
            "PRAGMA main.wal_checkpoint(NOOP)"
        ).fetchone()
        if frames < 0:
            raise AuthorityNotReady("Managed WAL frame accounting is unavailable.")
        page_size = self._connection.execute("PRAGMA page_size").fetchone()[0]
        return 32 + frames * (page_size + 24) >= threshold

    def checkpoint_batch_collection(self) -> None:
        """Allow the next reserved write on this connection to recycle the WAL."""
        self._require_active()
        # Backfill before the admission limit so short snapshots can overlap
        # collection without immediately applying new-work backpressure.
        if self._checkpoint_needed(max(4096, self._catalog.wal_threshold // 2)):
            self.checkpoint("RESTART", wait_for_readers=False)

    def _admit_write(self) -> None:
        if not self._checkpoint_needed(self._catalog.wal_threshold):
            return
        busy, live, copied = self.checkpoint("RESTART")
        if busy or live < 0 or live != copied:
            raise AuthorityBackpressure(
                "Managed run storage is busy with a saved-result reader."
            )

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection]:
        """Return only after commit, checked WAL flush and identity validation."""
        with self._transaction(reserved=False) as connection:
            yield connection

    def record_reserved_evidence(
        self,
        evidence: ReservedEvidence,
        record: Callable[[sqlite3.Connection], None],
    ) -> bool:
        """Consume an existing reservation even while new dispatch is blocked.

        The digest identifies one immutable local write. Replaying the same
        charge does not rerun the callback or provide unmetered write capacity.
        """
        self._require_active()
        if self._read_only or self._connection.in_transaction:
            raise OwnershipError("Managed transaction requires an idle writer.")
        try:
            if evidence.already_recorded(self._connection):
                # The catalog lock still fences the checked opening and each
                # checked write in this scope. A replay has no writes to flush.
                self._check_names()
                return False
        except BaseException:
            self.close()
            raise
        with self._transaction(reserved=True) as connection:
            evidence.debit(connection)
            record(connection)
        return True

    def record_reserved_batch_members(
        self,
        entries: Sequence[tuple[ReservedEvidence, Callable[[], None]]],
        *,
        deadline: float | None = None,
    ) -> tuple[int, IntegrityError | ReservedCapacityExhausted | None]:
        """Admit a checked prefix within one durable reserved transaction."""
        committed = 0
        failure = None
        self.checkpoint_batch_collection()
        with self._transaction(reserved=True) as connection:
            for evidence, record in entries:
                if committed and deadline is not None and monotonic() >= deadline:
                    break
                connection.execute("SAVEPOINT batch_member")
                try:
                    if not evidence.already_recorded(connection):
                        evidence.debit(connection)
                        record()
                except (IntegrityError, ReservedCapacityExhausted) as exc:
                    connection.execute("ROLLBACK TO batch_member")
                    failure = exc
                connection.execute("RELEASE batch_member")
                if failure is not None:
                    break
                committed += 1
        return committed, failure

    @contextmanager
    def _transaction(self, *, reserved: bool) -> Generator[sqlite3.Connection]:
        self._require_active()
        if self._read_only or self._connection.in_transaction:
            raise OwnershipError("Managed transaction requires an idle writer.")
        try:
            self._check_names()
        except BaseException:
            self.close()
            raise
        if not reserved:
            self._admit_write()
        try:
            self._connection.set_authorizer(partial(_authorize, snapshot=True))
            self._connection.execute("BEGIN IMMEDIATE")
            self._connection.set_authorizer(partial(_authorize, write=True))
            yield self._connection
            self._connection.set_authorizer(partial(_authorize, snapshot=True))
            self._connection.execute("COMMIT")
            sync_file(self._wal)
            self._check_names()
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.set_authorizer(partial(_authorize, snapshot=True))
                try:
                    self._connection.execute("ROLLBACK")
                finally:
                    self.close()
            else:
                self.close()
            if is_storage_full(exc):
                raise StorageWriteError(
                    "committing the managed catalog", self._catalog.root
                ) from exc
            if isinstance(exc, OSError):
                raise AuthorityNotReady(
                    "Managed transaction storage barrier failed."
                ) from exc
            raise
        finally:
            if self._active:
                self._connection.set_authorizer(_authorize)
