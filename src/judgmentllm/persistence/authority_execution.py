"""Process-lifetime execution fencing with short managed storage scopes."""

from __future__ import annotations

import os
import socket
import threading
import uuid
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, contextmanager
from pathlib import Path

from judgmentllm.batch_models import BatchOperationIntentV1
from judgmentllm.persistence._authority_io import (
    FileIdentity,
    catalog_lock,
    checked_apfs_generation,
    identity,
    named_identity,
    sync_file,
    verified_descriptor,
    verify_trusted_directory,
)
from judgmentllm.persistence.authority import (
    AuthorityBackpressure,
    AuthorityIdentityError,
    AuthorityNotReady,
    ManagedCatalog,
    binding_apfs_volume,
)
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    ManagedBatchDispatchV1,
    require_current_batch_approval,
)
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.bulk import BulkReservation
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    OwnerInfo,
    OwnershipError,
    SubmissionRecord,
    utc_now,
)
from judgmentllm.persistence.namespace import sync_directory_path
from judgmentllm.persistence.native_batch import record_stop
from judgmentllm.persistence.repository import run_directory_path
from judgmentllm.persistence.runtime_provenance import record_managed_runtime_provenance
from judgmentllm.storage import StorageWriteError, storage_write


class ExecutorLockIdentityError(AuthorityIdentityError, OwnershipError):
    """The saved executor fence could not be verified."""


def _require_lock(path: Path, descriptor: int, generation: FileIdentity) -> None:
    verify_trusted_directory(path.parent)
    if (
        named_identity(path) != generation
        or identity(os.fstat(descriptor)) != generation
    ):
        raise ExecutorLockIdentityError(
            "original_executor_lock_changed",
            "Managed run requires its original executor lock.",
        )


@contextmanager
def _open_executor_lock(
    path: Path, expected: FileIdentity | None = None
) -> Generator[int]:
    with ExitStack() as resources:
        try:
            descriptor = resources.enter_context(verified_descriptor(path, expected))
        except OSError as exc:
            raise ExecutorLockIdentityError(
                "original_storage_unavailable",
                "The original executor lock could not be opened.",
            ) from exc
        except IntegrityError as exc:
            raise ExecutorLockIdentityError(
                "original_executor_lock_changed",
                "Managed run requires its original executor lock.",
            ) from exc
        yield descriptor


def _executor_record(
    repository: AuthorityRepository, path: Path, generation: FileIdentity
) -> tuple[str, str]:
    volume = binding_apfs_volume(repository.original_generation)
    if volume is None:
        return str(generation[0]), str(generation[1])
    try:
        if generation[0] != named_identity(repository.root)[0]:
            raise IntegrityError("Executor lock is on a different volume.")
        link, birth = checked_apfs_generation(path, generation)
    except OSError as exc:
        raise ExecutorLockIdentityError(
            "original_storage_unavailable",
            "The original executor lock identity could not be read.",
        ) from exc
    except IntegrityError as exc:
        raise ExecutorLockIdentityError(
            "original_executor_lock_changed",
            "Managed run requires its original executor lock.",
        ) from exc
    # The activation format selects the encoding of these immutable TEXT
    # fields. Existing numeric device/inode rows retain their original meaning.
    return f"apfs-v2:{volume}", f"{link}:{birth}"


def _require_executor_record(
    recorded: tuple[object, ...], current: tuple[str, str]
) -> None:
    if recorded != current:
        raise ExecutorLockIdentityError(
            "original_executor_lock_changed",
            "Managed run requires its original executor lock.",
        )


def managed_executor_is_active(repository: AuthorityRepository, run_id: str) -> bool:
    """Probe the original executor lock without changing run ownership."""
    recorded = repository.connection.execute(
        "SELECT device,inode FROM authority_executor_locks WHERE run_id=?", (run_id,)
    ).fetchone()
    if recorded is None:
        return False
    path = run_directory_path(repository.root, run_id) / "executor.lock"
    with _open_executor_lock(path) as descriptor:
        generation = identity(os.fstat(descriptor))
        _require_lock(path, descriptor, generation)
        _require_executor_record(
            tuple(recorded), _executor_record(repository, path, generation)
        )
        try:
            with catalog_lock(descriptor):
                return False
        except OwnershipError:
            return True


class _DispatchPermit:
    """One live crossing of the committed provider scoring boundary."""

    def __init__(
        self,
        lease: ManagedExecutor,
        submission_id: str,
        approval: ManagedBatchApprovalV1 | None = None,
        *,
        stop_checked: bool = False,
    ) -> None:
        self._stop_checked = stop_checked
        self._lease = lease
        self._submission_id = submission_id
        self._spent = False
        self._lock = threading.Lock()
        self._approval = approval

    def consume(self, submission_id: str) -> None:
        with self._lock:
            if self._spent or submission_id != self._submission_id:
                raise OwnershipError(
                    "Managed send permit is spent or differs from the work."
                )
            # A failed crossing also consumes the original capability.
            self._spent = True
        self._lease.require_live()
        if self._approval is not None:
            require_current_batch_approval(self._approval)
        if self._stop_checked:
            with self._lease.repository() as repository:
                repository.admit_managed_forward(
                    self._lease.run_id,
                    submission_id,
                    self._lease.owner.token,
                    batch=self._approval is not None,
                )


def stop_managed_scheduling(root: Path, run_id: str, seal: str) -> None:
    """Commit a local stop without taking ownership of the active executor."""
    from judgmentllm.lifecycle_models import LifecycleError
    from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
    from judgmentllm.preparation.manifest import (
        ExecutableRunManifestV13,
        ExecutableRunManifestV14,
        ExecutableRunManifestV20,
    )

    with (
        storage_write("recording the local scheduling stop", root),
        authority_repository(ManagedCatalog(root, wait_for_scope=True)) as repository,
    ):
        run = repository.get_run(run_id)
        if run.manifest_sha256 != seal:
            raise LifecycleError(
                "validation", "Local stop requires the original saved run seal."
            )
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if (
            isinstance(
                manifest,
                (
                    ExecutableRunManifestV13,
                    ExecutableRunManifestV14,
                    ExecutableRunManifestV20,
                ),
            )
            or manifest.managed_live_retry is not None
        ):
            record_stop(repository, run_id, None, remote=False)
        else:
            raise LifecycleError(
                "unsupported_capability",
                "Active local stop requires a managed generative run.",
            )


class ManagedExecutor:
    """A live run lock that can be held across remote interaction."""

    def __init__(
        self,
        catalog: ManagedCatalog,
        run_id: str,
        owner: OwnerInfo,
        path: Path,
        descriptor: int,
        generation: FileIdentity,
        binding: bytes,
        recovery_only: bool,
    ) -> None:
        self.root = catalog.root
        self._catalog = catalog
        self.run_id = run_id
        self.owner = owner
        self._path = path
        self._descriptor = descriptor
        self._generation = generation
        self._binding = binding
        self._recovery_only = recovery_only
        self._active = True

    def require_live(self) -> None:
        if not self._active or self.owner.pid != os.getpid():
            raise OwnershipError("Managed execution ownership was lost.")
        _require_lock(self._path, self._descriptor, self._generation)
        self._catalog.require_original_generation(self._binding)

    @contextmanager
    def repository(self, *, read_only: bool = False) -> Generator[AuthorityRepository]:
        """Borrow the checked registry for a bounded local step."""
        self.require_live()
        with authority_repository(self._catalog, read_only=read_only) as repository:
            if repository.original_generation != self._binding:
                raise AuthorityNotReady(
                    "Managed execution requires the original store."
                )
            repository.require_owner(self.run_id, self.owner.token)
            yield repository

    @contextmanager
    def snapshot_repository(self) -> Generator[AuthorityRepository]:
        """Read the owned run from its original checked snapshot without blocking writers."""
        self.require_live()
        with self._catalog.snapshot_session() as session:
            repository = AuthorityRepository(session)
            if repository.original_generation != self._binding:
                raise AuthorityNotReady(
                    "Managed execution requires the original store."
                )
            repository.require_owner(self.run_id, self.owner.token)
            yield repository
        self.require_live()

    def commit_scoring_intent(
        self,
        prepared: SubmissionRecord,
        bulk_reservation: BulkReservation | None = None,
        check_budget: Callable[[], None] | None = None,
        /,
        *,
        evidence_bytes: int,
        admission_limit: int,
    ) -> _DispatchPermit:
        return self._commit_scoring(
            prepared,
            bulk_reservation,
            check_budget,
            evidence_bytes=evidence_bytes,
            admission_limit=admission_limit,
            stop_checked=False,
        )

    def commit_generative_intent(
        self,
        prepared: SubmissionRecord,
        bulk_reservation: BulkReservation | None,
        *,
        evidence_bytes: int,
        admission_limit: int,
    ) -> _DispatchPermit:
        return self._commit_scoring(
            prepared,
            bulk_reservation,
            None,
            evidence_bytes=evidence_bytes,
            admission_limit=admission_limit,
            stop_checked=True,
        )

    def _commit_scoring(
        self,
        prepared: SubmissionRecord,
        bulk_reservation: BulkReservation | None = None,
        check_budget: Callable[[], None] | None = None,
        /,
        *,
        evidence_bytes: int,
        admission_limit: int,
        stop_checked: bool = False,
    ) -> _DispatchPermit:
        """Issue a live permit only after reserving capacity and checking commit."""
        self.require_dispatch_scope()
        if prepared.run_id != self.run_id:
            raise OwnershipError("Managed scoring intent belongs to another run.")
        with (
            storage_write("recording the checked scoring intent", self.root),
            self.repository() as repository,
        ):
            repository._commit_scoring_intent(  # pyright: ignore[reportPrivateUsage]
                prepared,
                owner_token=self.owner.token,
                evidence_bytes=evidence_bytes,
                admission_limit=admission_limit,
                bulk_reservation=bulk_reservation,
                check_budget=check_budget,
                stop_checked=stop_checked,
            )
        self.require_live()
        return _DispatchPermit(self, prepared.submission_id, stop_checked=stop_checked)

    def rearm_interrupted_scoring(
        self, prepared: SubmissionRecord, check_budget: Callable[[], None]
    ) -> _DispatchPermit:
        """Reissue a live permit only for a checked local no-forward fact."""
        self.require_dispatch_scope()
        if prepared.run_id != self.run_id:
            raise OwnershipError("Managed scoring intent belongs to another run.")
        with self.repository() as repository:
            with repository.execution_transaction(self.run_id, self.owner.token):
                if repository.get_submission(
                    self.run_id, prepared.submission_id
                ) != prepared or not repository.record_local_forwarding(
                    self.run_id, prepared.submission_id, rearm=True
                ):
                    raise OwnershipError(
                        "Managed scoring has no checked local no-forward fact."
                    )
                check_budget()
        self.require_live()
        return _DispatchPermit(self, prepared.submission_id)

    def commit_batch_intent(
        self,
        intent: BatchOperationIntentV1,
        body: ArtifactIdentity,
        *,
        evidence_bytes: int,
        admission_limit: int,
        bind: Callable[[AuthorityRepository, BatchOperationIntentV1], None],
        dispatch: ManagedBatchDispatchV1 | None = None,
    ) -> _DispatchPermit:
        """Issue one checked permit for an existing controller's Batch admission."""
        self.require_dispatch_scope()
        if intent.run_id != self.run_id:
            raise OwnershipError("Managed Batch intent belongs to another run.")
        with (
            storage_write("recording the checked Batch intent", self.root),
            self.repository() as repository,
        ):
            repository._commit_batch_intent(  # pyright: ignore[reportPrivateUsage]
                intent,
                body,
                owner_token=self.owner.token,
                evidence_bytes=evidence_bytes,
                admission_limit=admission_limit,
                bind=bind,
                dispatch=dispatch,
            )
        self.require_live()
        return _DispatchPermit(
            self,
            intent.instance_id,
            dispatch.approval if dispatch else None,
            stop_checked=dispatch is not None and dispatch.action != "cancel",
        )

    def require_dispatch_scope(self) -> None:
        if self._recovery_only:
            raise OwnershipError("A recovery owner cannot authorize new dispatch.")

    def stage_retained_evidence(
        self,
        operation_id: str,
        component: str,
        identity: ArtifactIdentity,
        pieces: Iterable[bytes],
    ) -> ArtifactIdentity:
        """Retain an already approved local capture using its operation's reserve."""
        with (
            storage_write("retaining received evidence", self.root),
            self.repository() as repository,
        ):
            return repository.stage_reserved_content(
                self.run_id,
                operation_id,
                component,
                identity,
                pieces,
                owner_token=self.owner.token,
            )

    def close(self) -> None:
        if not self._active:
            return
        try:
            self.require_live()
        finally:
            self._active = False
        try:
            with authority_repository(self._catalog) as repository:
                repository.clear_owner(self.run_id, self.owner.token)
        except (AuthorityBackpressure, StorageWriteError):
            # Owner metadata is diagnostic once the physical lock releases.
            # Preserve the journal headroom for accepted evidence.
            pass


@contextmanager
def managed_executor(
    root: str | Path | ManagedCatalog,
    run_id: str,
    *,
    admit: Callable[[AuthorityRepository], None] | None = None,
    recovery_operation: str | None = None,
) -> Generator[ManagedExecutor]:
    """Bind the permanent run-lock name before committing an owner epoch."""
    catalog = root if isinstance(root, ManagedCatalog) else ManagedCatalog(root)
    root = catalog.root
    path = run_directory_path(root, run_id) / "executor.lock"
    with authority_repository(catalog) as repository:
        repository.get_run(run_id)
        prior = repository.connection.execute(
            "SELECT device,inode FROM authority_executor_locks WHERE run_id=?",
            (run_id,),
        ).fetchone()
        if prior is None:
            if recovery_operation is not None:
                raise OwnershipError("Recovery requires its original executor lock.")
            for parent in (path.parent.parent, path.parent):
                parent.mkdir(mode=0o700, exist_ok=True)
                verify_trusted_directory(parent)
            try:
                with path.open("xb") as stream:
                    stream.write(b"\0")
            except FileExistsError:
                # A failed first acquisition may leave an unbound lock. No
                # earlier owner was committed against it.
                pass
        else:
            verify_trusted_directory(path.parent)
        with _open_executor_lock(path) as descriptor:
            generation = identity(os.fstat(descriptor))
            if prior is not None:
                _require_executor_record(
                    tuple(prior), _executor_record(repository, path, generation)
                )
    # Always acquire the per-run fence before returning to the catalog. Holding
    # the catalog fence while waiting for another executor would invert locks.
    with _open_executor_lock(path, generation) as descriptor, catalog_lock(descriptor):
        with authority_repository(catalog) as repository:
            _require_lock(path, descriptor, generation)
            bound = repository.connection.execute(
                "SELECT device,inode FROM authority_executor_locks WHERE run_id=?",
                (run_id,),
            ).fetchone()
            record = _executor_record(repository, path, generation)
            if bound is not None:
                _require_executor_record(tuple(bound), record)
            if admit is not None:
                admit(repository)
            if bound is None:
                sync_file(descriptor)
                for directory in (path.parent, path.parent.parent, root):
                    sync_directory_path(directory)
            now = utc_now()
            owner = OwnerInfo(
                token=uuid.uuid4().hex,
                pid=os.getpid(),
                host=socket.gethostname(),
                acquired_at=now,
                heartbeat_at=now,
            )
            if recovery_operation is not None:
                repository.record_recovery_owner(run_id, recovery_operation, owner)
            else:
                with repository.transaction():
                    if bound is None:
                        repository.connection.execute(
                            "INSERT INTO authority_executor_locks VALUES (?,?,?)",
                            (run_id, *record),
                        )
                    repository.set_owner(run_id, owner)
            binding = repository.original_generation
        executor = ManagedExecutor(
            catalog,
            run_id,
            owner,
            path,
            descriptor,
            generation,
            binding,
            recovery_only=recovery_operation is not None,
        )
        try:
            record_managed_runtime_provenance(
                catalog, run_id, binding, owner_token=owner.token
            )
            yield executor
        finally:
            executor.close()
