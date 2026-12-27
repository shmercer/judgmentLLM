"""Immutable content-addressed byte storage; no source or prompt ingestion."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import tempfile
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager
from io import BufferedReader
from pathlib import Path

# Shared M1 validation also rejects mutations of frozen model copies.
from judgmentllm.io import _revalidate_record  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ArtifactIntegrityError,
    PersistenceError,
)
from judgmentllm.persistence.namespace import sync_directory_path
from judgmentllm.storage import StorageWriteError, is_storage_full, storage_write


def _fsync_directory(path: Path) -> None:
    """Flush directory entries on platforms supporting directory descriptors."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(descriptor)


def _io_path(path: Path) -> Path:
    """Keep canonical artifact references separate from Win32 I/O spelling."""
    if os.name != "nt" or not path.is_absolute():
        return path
    name = str(path)
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def _file_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    length = 0
    with _io_path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            length += len(chunk)
    return digest.hexdigest(), length


def _file_generation(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@contextmanager
def open_regular_file(
    path: Path, *, byte_length: int | None = None, max_bytes: int | None = None
) -> Generator[BufferedReader]:
    """Check regular-file type and length before reading any content."""

    def check(info: os.stat_result) -> None:
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactIntegrityError("retained input must be a regular file")
        if byte_length is not None and info.st_size != byte_length:
            raise ArtifactIntegrityError(
                "retained input differs from its committed byte length"
            )
        if max_bytes is not None and info.st_size > max_bytes:
            raise ArtifactIntegrityError("retained input exceeds its byte limit")

    def opener(name: str, flags: int) -> int:
        return os.open(
            name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        )

    native = _io_path(path)
    before = native.lstat()
    check(before)
    with open(native, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        check(opened)
        if opened.st_size != before.st_size or (
            before.st_ino and not os.path.samestat(before, opened)
        ):
            raise ArtifactIntegrityError("retained input changed while opening")
        yield stream


class StagedArtifact:
    """Private verified bytes; publication remains explicit until context exit."""

    def __init__(self, store: ArtifactStore, path: Path, identity: ArtifactIdentity):
        self.store = store
        self.path = path
        self.identity = identity

    def verify(self) -> Path:
        """Reread the exact staging bytes without materializing the file."""
        if self.store.bounded_reads:
            self.store._verify_at(self.path, self.identity)  # pyright: ignore[reportPrivateUsage]
            return self.path
        try:
            if _file_digest(self.path) != (
                self.identity.sha256,
                self.identity.byte_length,
            ):
                raise ArtifactIntegrityError(
                    "temporary artifact failed content verification"
                )
        except OSError:
            raise ArtifactIntegrityError("temporary artifact is unavailable") from None
        return self.path

    def publish(self) -> ArtifactIdentity:
        """Link a verified staging file into its immutable object location."""
        self.verify()
        destination = self.store._path(self.identity)  # pyright: ignore[reportPrivateUsage]
        assert destination is not None
        try:
            _io_path(destination.parent).mkdir(parents=True, exist_ok=True)
            self.store._path(self.identity)  # pyright: ignore[reportPrivateUsage]
            self.store._sync_directory(destination.parent.parent)  # pyright: ignore[reportPrivateUsage]
            self.store._sync_directory(self.store.root)  # pyright: ignore[reportPrivateUsage]
            try:
                os.link(_io_path(self.path), _io_path(destination))
            except FileExistsError:
                self.store.verify(self.identity)
            self.store._sync_directory(destination.parent)  # pyright: ignore[reportPrivateUsage]
            self.store.verify(self.identity)
            return self.identity
        except OSError as error:
            if is_storage_full(error):
                raise StorageWriteError(
                    "publishing retained bytes", self.store.root
                ) from error
            raise PersistenceError("artifact could not be durably published") from None


class ArtifactStore:
    """Retain exact bytes by digest without replacing published objects.

    A successful publication is flushed before its identity is returned for a
    later SQLite transaction. A process death may leave an unreferenced object
    or temporary file, never a deliberately overwritten earlier object.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        create: bool = True,
        bounded_reads: bool = False,
        require_namespace_sync: bool = False,
        verify_open: Callable[[Path, int], AbstractContextManager[BufferedReader]]
        | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.bounded_reads = bounded_reads
        self._require_namespace_sync = require_namespace_sync
        self._verify_open = verify_open
        if not create:
            try:
                if not self.root.is_dir():
                    raise OSError
                self._root_identity = self.root.stat()
            except OSError:
                raise PersistenceError("artifact store could not be opened") from None
            return
        try:
            missing: list[Path] = []
            parent = self.root
            while not parent.exists():
                missing.append(parent)
                parent = parent.parent
            self.root.mkdir(parents=True, exist_ok=True)
            for created in reversed(missing):
                self._sync_directory(created.parent)
            self._root_identity = self.root.stat()
        except OSError as error:
            if is_storage_full(error):
                raise StorageWriteError(
                    "opening an artifact destination", self.root
                ) from error
            raise PersistenceError("artifact store could not be opened") from None

    def _sync_directory(self, directory: Path) -> None:
        if self._require_namespace_sync:
            sync_directory_path(directory)
        else:
            _fsync_directory(directory)

    @staticmethod
    def hash_only(
        sha256: str,
        byte_length: int,
        media_type: str = "application/octet-stream",
    ) -> ArtifactIdentity:
        """Describe intentionally unretained bytes without creating a file."""
        return ArtifactIdentity(
            sha256=sha256, byte_length=byte_length, media_type=media_type
        )

    def _path(self, identity: ArtifactIdentity) -> Path | None:
        try:
            current = _revalidate_record(identity)
        except ValueError:
            raise ArtifactIntegrityError("artifact identity is invalid") from None
        if current.relative_path is None:
            return None
        expected = f"objects/{current.sha256[:2]}/{current.sha256}"
        if current.relative_path != expected:
            raise ArtifactIntegrityError("artifact location does not match its digest")
        candidate = self.root / expected
        # The leaf is a validated digest. Check its directory without depending
        # on final-name spelling while other publishers create hard links.
        if _io_path(candidate).is_symlink() or not self._contains(candidate.parent):
            raise ArtifactIntegrityError("artifact location is outside its store")
        return candidate

    def _contains(self, parent: Path) -> bool:
        """Accept equivalent directory spellings, never a replaced store root."""
        try:
            if not os.path.samestat(self.root.stat(), self._root_identity):
                return False
            resolved = parent.resolve()
            if resolved.is_relative_to(self.root):
                return True
            # Windows can spell the same directory with different path prefixes.
            # Uncreated components are expected before first publication.
            for ancestor in (resolved, *resolved.parents):
                try:
                    if os.path.samestat(ancestor.stat(), self._root_identity):
                        return True
                except FileNotFoundError:
                    continue
        except OSError:
            return False
        return False

    def verify(self, identity: ArtifactIdentity) -> Path | None:
        """Verify retained content; hash-only identities intentionally return None."""
        path = self._path(identity)
        if path is None:
            return None
        self._verify_at(path, identity)
        return path

    def _verify_at(self, path: Path, identity: ArtifactIdentity) -> None:
        try:
            digest = hashlib.sha256()
            length = 0
            if self._verify_open is not None:
                reader = self._verify_open(path, identity.byte_length)
            elif self.bounded_reads:
                reader = open_regular_file(path, byte_length=identity.byte_length)
            else:
                reader = _io_path(path).open("rb")
            with reader as stream:
                while chunk := stream.read(
                    min(1024 * 1024, identity.byte_length - length + 1)
                ):
                    length += len(chunk)
                    if length > identity.byte_length:
                        raise ArtifactIntegrityError(
                            "retained artifact exceeds its committed byte length"
                        )
                    digest.update(chunk)
        except OSError:
            raise ArtifactIntegrityError(
                "retained artifact is missing or unreadable"
            ) from None
        if digest.hexdigest() != identity.sha256 or length != identity.byte_length:
            raise ArtifactIntegrityError(
                "retained artifact failed content verification"
            )

    def read(
        self, identity: ArtifactIdentity, *, max_bytes: int | None = None
    ) -> bytes:
        """Read verified retained bytes; hash-only content cannot be reconstructed."""
        if max_bytes is not None and identity.byte_length > max_bytes:
            raise ArtifactIntegrityError("retained input exceeds its byte limit")
        path = self._path(identity)
        if path is None:
            raise ArtifactIntegrityError(
                "artifact bytes were intentionally not retained"
            )
        try:
            named = _io_path(path).lstat()
            if stat.S_ISREG(named.st_mode) and named.st_size != identity.byte_length:
                raise ArtifactIntegrityError(
                    "retained artifact failed content verification"
                )
            with (
                self._verify_open(path, identity.byte_length)
                if self._verify_open is not None
                else open_regular_file(path, byte_length=identity.byte_length)
            ) as stream:
                opened = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(named.st_mode)
                    or not stat.S_ISREG(opened.st_mode)
                    or not named.st_ino
                    or not os.path.samestat(named, opened)
                    or named.st_size != opened.st_size
                ):
                    raise ArtifactIntegrityError(
                        "retained artifact changed while being read"
                    )
                data = stream.read(identity.byte_length + 1)
                if _file_generation(opened) != _file_generation(
                    os.fstat(stream.fileno())
                ):
                    raise ArtifactIntegrityError(
                        "retained artifact changed while being read"
                    )
            if _file_generation(named) != _file_generation(
                _io_path(path).lstat()
            ) or not self._contains(path.parent):
                raise ArtifactIntegrityError(
                    "retained artifact changed while being read"
                )
        except OSError:
            raise ArtifactIntegrityError(
                "retained artifact is missing or unreadable"
            ) from None
        # The digest covers the exact bytes returned from the same open file.
        if len(data) != identity.byte_length or bytes_digest(data) != identity.sha256:
            raise ArtifactIntegrityError("retained artifact changed while being read")
        return data

    @contextmanager
    def staged_stream(
        self,
        chunks: Iterable[bytes],
        media_type: str = "application/octet-stream",
        *,
        expected_sha256: str | None = None,
        expected_length: int | None = None,
    ) -> Generator[StagedArtifact]:
        """Hash and stage bounded writes without publishing any content.

        The context removes only its own temporary file. Crash leftovers remain
        inert, unreferenced private files; they are never promoted by discovery.
        No source text is staged by privacy-minimal preparation.
        """
        temporary: Path | None = None
        try:
            if not self._contains(self.root):
                raise ArtifactIntegrityError("artifact location is outside its store")
            descriptor, name = tempfile.mkstemp(prefix=".pending-", dir=self.root)
            temporary = Path(name)
            digest = hashlib.sha256()
            length = 0
            with os.fdopen(descriptor, "wb") as stream:
                for chunk in chunks:
                    if type(chunk) is not bytes:
                        raise TypeError("artifact chunks must be bytes")
                    digest.update(chunk)
                    length += len(chunk)
                    view = memoryview(chunk)
                    for start in range(0, len(view), 1024 * 1024):
                        stream.write(view[start : start + 1024 * 1024])
                stream.flush()
                os.fsync(stream.fileno())
            sha256 = digest.hexdigest()
            if (expected_sha256 is not None and sha256 != expected_sha256) or (
                expected_length is not None and length != expected_length
            ):
                raise ArtifactIntegrityError(
                    "streamed artifact differs from expected identity"
                )
            identity = ArtifactIdentity(
                sha256=sha256,
                byte_length=length,
                media_type=media_type,
                relative_path=f"objects/{sha256[:2]}/{sha256}",
            )
            staged = StagedArtifact(self, temporary, identity)
            staged.verify()
            yield staged
        except OSError as error:
            if is_storage_full(error):
                raise StorageWriteError(
                    "staging retained bytes", self.root, expected_length
                ) from error
            raise PersistenceError("artifact could not be durably staged") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    raise PersistenceError(
                        "temporary artifact could not be removed"
                    ) from None

    def put_stream(
        self,
        chunks: Iterable[bytes],
        media_type: str = "application/octet-stream",
        *,
        expected_sha256: str | None = None,
        expected_length: int | None = None,
    ) -> ArtifactIdentity:
        """Stage, verify and atomically publish a stream of exact bytes."""
        with self.staged_stream(
            chunks,
            media_type,
            expected_sha256=expected_sha256,
            expected_length=expected_length,
        ) as staged:
            return staged.publish()

    def put(
        self, data: bytes, media_type: str = "application/octet-stream"
    ) -> ArtifactIdentity:
        """Publish existing in-memory bytes using the same streaming protocol."""
        if type(data) is not bytes:
            raise TypeError("exact byte storage requires bytes")
        return self.put_stream((data,), media_type)

    def put_expected_stream(
        self, chunks: Iterable[bytes], identity: ArtifactIdentity, *, phase: str
    ) -> ArtifactIdentity:
        """Reuse a verified object when the caller already knows the exact bytes."""
        with storage_write(phase, self.root):
            if not self.reuse_expected(identity):
                with storage_write(
                    phase, self.root, required_bytes=identity.byte_length
                ):
                    return self.put_stream(
                        chunks,
                        identity.media_type,
                        expected_sha256=identity.sha256,
                        expected_length=identity.byte_length,
                    )
        return identity

    def reuse_expected(self, identity: ArtifactIdentity) -> bool:
        """Verify and sync a present immutable object before reusing it."""
        path = self._path(identity)
        if path is None:
            raise ArtifactIntegrityError("expected artifact bytes must be retained")
        try:
            _io_path(path).lstat()
        except FileNotFoundError:
            return False
        self.verify(identity)
        self._sync_directory(path.parent.parent)
        self._sync_directory(self.root)
        self._sync_directory(path.parent)
        return True

    def publish_manifest(self, identity: ArtifactIdentity) -> Path:
        """Publish the fixed manifest name without replacing an earlier file."""
        source = self.verify(identity)
        if source is None:
            raise ArtifactIntegrityError("manifest bytes must be retained")
        target = self.root / "manifest.json"
        try:
            if _io_path(target).is_symlink():
                raise ArtifactIntegrityError("fixed manifest must not be a symlink")
            try:
                os.link(_io_path(source), _io_path(target))
            except FileExistsError:
                if _file_digest(target) != (identity.sha256, identity.byte_length):
                    raise ArtifactIntegrityError(
                        "fixed manifest already has different content"
                    ) from None
            self._sync_directory(self.root)
            if _file_digest(target) != (identity.sha256, identity.byte_length):
                raise ArtifactIntegrityError(
                    "fixed manifest failed content verification"
                )
        except OSError as error:
            if is_storage_full(error):
                raise StorageWriteError(
                    "publishing the sealed manifest", self.root
                ) from error
            raise PersistenceError(
                "fixed manifest could not be durably published"
            ) from None
        return target

    def reference_path(self, relative_path: str) -> Path:
        """Resolve a safe immutable metadata reference inside this store.

        Named references identify durable receipts before SQLite binds their
        objects. They never permit symlink indirection, even within the store.
        """
        try:
            ArtifactIdentity.safe_path(relative_path)
        except ValueError:
            raise ArtifactIntegrityError("reference location is invalid") from None
        target = self.root / relative_path
        if not self._contains(target.parent):
            raise ArtifactIntegrityError("reference location is outside its store")
        current = target
        while current != self.root:
            if _io_path(current).is_symlink():
                raise ArtifactIntegrityError("reference location must not be a symlink")
            current = current.parent
        return target

    def read_reference(self, name: str, *, max_bytes: int) -> bytes:
        """Read bounded legacy reference bytes for the typed receipt validators."""
        with open_regular_file(
            self.reference_path(name), max_bytes=max_bytes
        ) as stream:
            return stream.read(max_bytes + 1)

    def publish_reference(self, identity: ArtifactIdentity, relative_path: str) -> Path:
        """Atomically publish a named verified object without replacing evidence."""
        source = self.verify(identity)
        if source is None:
            raise ArtifactIntegrityError("reference requires retained metadata bytes")
        target = self.reference_path(relative_path)
        try:
            _io_path(target.parent).mkdir(parents=True, exist_ok=True)
            target = self.reference_path(relative_path)
            if not self._require_namespace_sync:
                self._sync_directory(target.parent.parent)
            try:
                os.link(_io_path(source), _io_path(target))
            except FileExistsError:
                try:
                    self._verify_at(target, identity)
                except ArtifactIntegrityError:
                    raise ArtifactIntegrityError(
                        "reference already has conflicting content"
                    ) from None
            self._sync_directory(target.parent)
            if self._require_namespace_sync:
                # A concurrently created reference directory also needs its
                # entry persisted before the named receipt can be acknowledged.
                parent = target.parent
                while parent != self.root:
                    parent = parent.parent
                    self._sync_directory(parent)
            self._verify_at(target, identity)
        except OSError as error:
            if is_storage_full(error):
                raise StorageWriteError(
                    "publishing an artifact reference", self.root
                ) from error
            raise PersistenceError("reference could not be durably published") from None
        return target
