"""Exact retained bytes are immutable and independently verifiable."""

import errno
import os
import shutil
import stat
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BufferedReader
from pathlib import Path
from typing import Any

import pytest

from judgmentllm.persistence import artifacts
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import (
    ArtifactIntegrityError,
    PersistenceError,
)
from judgmentllm.persistence.namespace import native_io_path, rename_directory_exclusive


def test_publish_reopen_read_and_reuse_exact_bytes(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    data = "Synthetic é\r\n".encode() + b"\x00\xff"
    identity = store.put(data, "application/octet-stream")
    assert identity.sha256 == bytes_digest(data)
    assert identity.byte_length == len(data)
    assert identity.relative_path == f"objects/{identity.sha256[:2]}/{identity.sha256}"
    path = store.verify(identity)
    assert path is not None
    assert path.read_bytes() == data
    assert ArtifactStore(tmp_path).read(identity) == data
    assert store.put(data) == identity
    assert list(tmp_path.rglob(".pending-*")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Legacy Windows path limits")
def test_stage_publish_and_remove_long_windows_paths(tmp_path: Path) -> None:
    # The store itself fits in an ordinary Win32 path. Its temporary filename
    # and content-addressed object both cross that boundary.
    base = tmp_path.resolve()
    root = base / ("s" * (249 - len(str(base)) - 1))
    assert len(str(root)) == 249
    native_io_path(root).mkdir()
    try:
        store = ArtifactStore(root, create=False, bounded_reads=True)
        data = b"synthetic durable bytes"
        with store.staged_stream((data,)) as staged:
            temporary = staged.verify()
            assert len(str(temporary)) >= 260
            identity = staged.publish()
        assert not native_io_path(temporary).exists()
        assert store.read(identity) == data
        assert ArtifactStore(root, create=False).read(identity) == data
    finally:
        shutil.rmtree(native_io_path(root))


def test_empty_artifact_and_distinct_newlines(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    assert store.read(store.put(b"")) == b""
    assert store.put(b"\n").sha256 != store.put(b"\r\n").sha256


def test_store_creation_failure_has_safe_error(tmp_path: Path) -> None:
    target = tmp_path / "private-sentinel"
    target.write_bytes(b"existing file")
    with pytest.raises(PersistenceError, match="could not be opened") as error:
        ArtifactStore(target)
    assert "private-sentinel" not in str(error.value)
    assert target.read_bytes() == b"existing file"


def test_hash_only_retains_no_bytes(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.hash_only(
        bytes_digest(b"private-sentinel"), len(b"private-sentinel")
    )
    assert identity.relative_path is None
    assert store.verify(identity) is None
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ArtifactIntegrityError, match="not retained"):
        store.read(identity)


def test_missing_corrupt_length_and_existing_objects_are_not_replaced(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")
    path = store.verify(identity)
    assert path is not None
    bad_length = identity.model_copy(update={"byte_length": 999})
    with pytest.raises(ArtifactIntegrityError, match="verification"):
        store.verify(bad_length)
    path.write_bytes(b"damaged")
    with pytest.raises(ArtifactIntegrityError, match="verification"):
        store.put(b"original")
    assert path.read_bytes() == b"damaged"
    assert list(tmp_path.rglob(".pending-*")) == []
    path.unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        store.verify(identity)


@pytest.mark.parametrize(
    "update",
    [
        {"relative_path": "../private"},
        {"sha256": "bad"},
        {"byte_length": -1},
        {"unknown": "secret-sentinel"},
        {"relative_path": "other/location"},
    ],
)
def test_copied_invalid_identities_rejected(
    tmp_path: Path, update: dict[str, object]
) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original").model_copy(update=update)
    with pytest.raises(ArtifactIntegrityError) as error:
        store.verify(identity)
    assert "secret-sentinel" not in str(error.value)


def test_symlink_cannot_redirect_artifact(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    identity = store.put(b"original")
    path = store.verify(identity)
    assert path is not None
    outside = tmp_path / "outside"
    outside.write_bytes(b"original")
    path.unlink()
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ArtifactIntegrityError, match="outside"):
        store.verify(identity)
    with pytest.raises(ArtifactIntegrityError, match="outside"):
        store.put(b"original")
    assert outside.read_bytes() == b"original"


def test_simultaneous_publication_preserves_one_complete_object(tmp_path: Path) -> None:
    data = b"synthetic" * 8192

    def publish(_: int) -> artifacts.ArtifactIdentity:
        store = ArtifactStore(tmp_path)
        try:
            return store.put(data)
        except ArtifactIntegrityError as error:
            candidate = (
                store.root / "objects" / bytes_digest(data)[:2] / bytes_digest(data)
            )
            error.add_note(
                f"Synthetic publication: root={store.root!s}, "
                f"parent={candidate.parent.resolve()!s}, symlink={candidate.is_symlink()}"
            )
            raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        identities = list(pool.map(publish, range(8)))
    assert all(identity == identities[0] for identity in identities)
    assert ArtifactStore(tmp_path).read(identities[0]) == data
    assert list(tmp_path.rglob(".pending-*")) == []


def test_containment_does_not_resolve_concurrently_published_leaf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path / "store")
    data = b"synthetic"
    digest = bytes_digest(data)
    original = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        # Windows final-name resolution can spell a changing leaf differently.
        # Only the resolved directory and the validated digest locate this file.
        if path.name == digest:
            return tmp_path / "alternate-spelling" / digest
        return original(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    identity = store.put(data)
    assert store.read(identity) == data
    assert store.put(data) == identity


def test_parent_symlink_cannot_redirect_artifact(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (store.root / "objects").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ArtifactIntegrityError, match="outside"):
        store.put(b"original")
    assert list(outside.iterdir()) == []


def test_equivalent_root_spelling_uses_directory_identity(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(store.root, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    # Exercise the same directory with a spelling unlike its resolved parents.
    store.root = alias
    identity = store.put(b"synthetic")
    assert store.read(identity) == b"synthetic"


def test_replaced_or_missing_root_is_not_a_valid_alias(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    identity = store.put(b"original")
    store.root.rename(tmp_path / "original-store")
    with pytest.raises(ArtifactIntegrityError, match="outside"):
        store.verify(identity)
    store.root.mkdir()
    with pytest.raises(ArtifactIntegrityError, match="outside"):
        store.put(b"original")
    assert list(store.root.iterdir()) == []


def test_interrupted_publication_has_no_partial_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    data = b"private-sentinel"

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EIO, "private-sentinel")

    monkeypatch.setattr(os, "link", interrupt)
    with pytest.raises(PersistenceError) as error:
        store.put(data)
    assert "private-sentinel" not in str(error.value)
    assert list(tmp_path.rglob(bytes_digest(data))) == []
    assert list(tmp_path.rglob(".pending-*")) == []


def test_temporary_corruption_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    original = artifacts._file_digest  # pyright: ignore[reportPrivateUsage]

    def corrupt(path: Path) -> tuple[str, int]:
        return (
            (bytes_digest(b"corrupt"), 7)
            if path.name.startswith(".pending-")
            else original(path)
        )

    monkeypatch.setattr(artifacts, "_file_digest", corrupt)
    with pytest.raises(ArtifactIntegrityError, match="temporary"):
        store.put(b"original")
    assert list(tmp_path.rglob(bytes_digest(b"original"))) == []


def test_same_length_change_before_open_is_detected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")
    target = store.verify(identity)
    assert target is not None and store.read(identity) == b"original"
    changes: list[Path] = []

    def change_before_open(path: Path, length: int) -> Any:
        assert path == target
        assert path.write_bytes(b"modified") == length
        changes.append(path)
        return artifacts.open_regular_file(path, byte_length=length)

    reader = ArtifactStore(tmp_path, create=False, verify_open=change_before_open)
    with pytest.raises(ArtifactIntegrityError, match="changed while being read"):
        reader.read(identity)
    assert changes == [target] and target.read_bytes() == b"modified"


def test_disappearance_before_open_is_detected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")
    target = store.verify(identity)
    assert target is not None and store.read(identity) == b"original"
    removals: list[Path] = []

    def remove_before_open(path: Path, length: int) -> Any:
        assert path == target
        path.unlink()
        removals.append(path)
        return artifacts.open_regular_file(path, byte_length=length)

    reader = ArtifactStore(tmp_path, create=False, verify_open=remove_before_open)
    with pytest.raises(ArtifactIntegrityError, match="unreadable") as error:
        reader.read(identity)
    assert removals == [target] and not target.exists()
    cause = error.value.__context__
    assert isinstance(cause, FileNotFoundError) and cause.filename == str(target)
    assert str(error.value) == "retained artifact is missing or unreadable"


def test_read_rejects_same_bytes_at_replaced_name(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")
    replacement = tmp_path / "another-file"
    replacement.write_bytes(b"original")

    @contextmanager
    def replace_after_read(path: Path, length: int) -> Generator[BufferedReader]:
        with artifacts.open_regular_file(path, byte_length=length) as stream:
            yield stream
        replacement.replace(path)

    reader = ArtifactStore(tmp_path, create=False, verify_open=replace_after_read)
    with pytest.raises(ArtifactIntegrityError, match="changed while being read"):
        reader.read(identity)


def test_read_rejects_other_file_with_same_bytes_from_custom_reader(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")
    alternate = tmp_path / "another-file"
    alternate.write_bytes(b"original")
    events: list[str] = []

    @contextmanager
    def other_file(path: Path, length: int) -> Generator[BufferedReader]:
        assert path == store.root / identity.relative_path  # type: ignore[operator]
        assert length == identity.byte_length
        events.append("enter")
        try:
            with alternate.open("rb") as stream:
                yield stream
        finally:
            events.append("exit")

    reader = ArtifactStore(tmp_path, create=False, verify_open=other_file)
    with pytest.raises(ArtifactIntegrityError, match="changed while being read"):
        reader.read(identity)
    assert events == ["enter", "exit"]
    assert store.read(identity) == b"original"


def test_read_keeps_custom_readers_post_read_verification(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b"original")

    @contextmanager
    def verified_reader(path: Path, length: int) -> Generator[BufferedReader]:
        with artifacts.open_regular_file(path, byte_length=length) as stream:
            yield stream
        raise ArtifactIntegrityError("custom proof failed")

    reader = ArtifactStore(tmp_path, create=False, verify_open=verified_reader)
    with pytest.raises(ArtifactIntegrityError, match="custom proof failed"):
        reader.read(identity)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux strict directory sync")
def test_strict_reference_reports_sync_failure_after_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path, require_namespace_sync=True)
    identity = store.put(b"original")
    reference = "receipts/attempt.json"
    target = tmp_path / reference
    original_sync = os.fsync

    def fail_after_publication(descriptor: int) -> None:
        if target.exists() and stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError(errno.ENOTSUP, "directory sync unavailable")
        original_sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, "fsync", fail_after_publication)
        with pytest.raises(PersistenceError, match="could not be durably published"):
            store.publish_reference(identity, reference)
    assert target.read_bytes() == b"original"
    assert store.publish_reference(identity, reference) == target


@pytest.mark.skipif(sys.platform != "linux", reason="Linux strict directory sync")
def test_strict_reference_syncs_entire_namespace_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path, require_namespace_sync=True)
    identity = store.put(b"original")
    reference = "receipts/group/part/attempt.json"
    expected = store.root / reference
    synced: list[Path] = []
    real_sync = artifacts.sync_directory_path

    def observe(directory: Path) -> None:
        assert expected.read_bytes() == b"original"
        real_sync(directory)
        synced.append(directory)

    monkeypatch.setattr(artifacts, "sync_directory_path", observe)
    assert store.publish_reference(identity, reference) == expected
    assert synced == list(expected.parents)[:4]


@pytest.mark.skipif(
    sys.platform not in {"linux", "darwin"}, reason="native exclusive directory rename"
)
def test_exclusive_directory_rename_does_not_replace_empty_target(
    tmp_path: Path,
) -> None:
    source = tmp_path / "staged"
    source.mkdir()
    (source / "receipt").write_bytes(b"original")
    (tmp_path / "existing").mkdir()
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FileExistsError):
            rename_directory_exclusive(parent, "staged", "existing")
        assert list((tmp_path / "existing").iterdir()) == []
        rename_directory_exclusive(parent, "staged", "cut")
        assert (tmp_path / "cut" / "receipt").read_bytes() == b"original"
    finally:
        os.close(parent)


def test_cleanup_failure_is_safe_and_published_object_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)

    def unavailable(_: Path, *, missing_ok: bool = False) -> None:
        raise OSError("private-sentinel")

    monkeypatch.setattr(Path, "unlink", unavailable)
    with pytest.raises(PersistenceError, match="could not be removed") as error:
        store.put(b"original")
    assert "private-sentinel" not in str(error.value)
    identity = store.hash_only(bytes_digest(b"original"), len(b"original"))
    retained = identity.model_copy(
        update={"relative_path": f"objects/{identity.sha256[:2]}/{identity.sha256}"}
    )
    assert store.read(retained) == b"original"


def test_directory_fsync_unsupported_and_real_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        artifacts._fsync_directory(tmp_path)  # pyright: ignore[reportPrivateUsage]
        return

    def unsupported(_: int) -> None:
        raise OSError(errno.EINVAL, "unsupported")

    monkeypatch.setattr(os, "fsync", unsupported)
    artifacts._fsync_directory(tmp_path)  # pyright: ignore[reportPrivateUsage]

    def broken(_: int) -> None:
        raise OSError(errno.EIO, "failure")

    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(OSError):
        artifacts._fsync_directory(tmp_path)  # pyright: ignore[reportPrivateUsage]


def test_streaming_stage_defers_publication_and_cleans_private_file(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    data = b"source-sentinel" * 200
    digest = bytes_digest(data)
    with store.staged_stream(
        (data[:100], data[100:]), expected_sha256=digest, expected_length=len(data)
    ) as stage:
        assert stage.path.read_bytes() == data
        assert stage.path.stat().st_mode & 0o077 == 0 if os.name != "nt" else True
        assert not (store.root / stage.identity.relative_path).exists()  # type: ignore[arg-type]
        identity = stage.publish()
        assert store.read(identity) == data
    assert not stage.path.exists()
    assert store.put_stream((data,)) == identity


def test_streaming_large_file_uses_bounded_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tracemalloc

    store = ArtifactStore(tmp_path)
    chunk = b"synthetic-source" * 4096

    def forbidden(_: Path) -> bytes:
        raise AssertionError("streaming publication must not call read_bytes")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    tracemalloc.start()
    try:
        identity = store.put_stream(chunk for _ in range(512))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert identity.byte_length == len(chunk) * 512
    assert peak < 6 * 1024 * 1024
    assert store.verify(identity) is not None


@pytest.mark.parametrize(
    "expected", [{"expected_sha256": "0" * 64}, {"expected_length": 2}]
)
def test_streaming_expected_identity_failure_removes_stage(
    tmp_path: Path, expected: dict[str, Any]
) -> None:
    store = ArtifactStore(tmp_path)
    with pytest.raises(ArtifactIntegrityError, match="expected"):
        store.put_stream((b"secret",), **expected)
    assert list(tmp_path.rglob(".pending-*")) == []
    assert list(tmp_path.rglob("objects")) == []


def test_streaming_exception_and_invalid_chunks_remove_stage(tmp_path: Path) -> None:
    from collections.abc import Iterator

    store = ArtifactStore(tmp_path)

    def interrupted() -> Iterator[bytes]:
        yield b"secret"
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        store.put_stream(interrupted())
    with pytest.raises(TypeError, match="bytes"):
        store.put_stream(("secret",))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes"):
        store.put("secret")  # type: ignore[arg-type]
    assert list(tmp_path.rglob(".pending-*")) == []


def test_stage_cannot_publish_modified_or_removed_bytes(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    with store.staged_stream((b"original",)) as stage:
        stage.path.write_bytes(b"modified")
        with pytest.raises(ArtifactIntegrityError, match="temporary"):
            stage.publish()
        stage.path.unlink()
        with pytest.raises(ArtifactIntegrityError, match="unavailable"):
            stage.publish()
    assert list(tmp_path.rglob("objects")) == []


def test_fixed_manifest_is_no_overwrite_and_verifies_existing_content(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    identity = store.put(b'{"kind":"executable"}', "application/json")
    fixed = store.publish_manifest(identity)
    assert fixed.read_bytes() == store.read(identity)
    assert store.publish_manifest(identity) == fixed
    other = store.put(b"different", "application/json")
    with pytest.raises(ArtifactIntegrityError, match="different"):
        store.publish_manifest(other)
    assert fixed.read_bytes() == store.read(identity)
    with pytest.raises(ArtifactIntegrityError, match="retained"):
        store.publish_manifest(store.hash_only(bytes_digest(b"missing"), 7))


def test_fixed_manifest_rejects_symlink(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    identity = store.put(b"original")
    outside = tmp_path / "outside"
    outside.write_bytes(b"original")
    try:
        (store.root / "manifest.json").symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ArtifactIntegrityError, match="symlink"):
        store.publish_manifest(identity)


def test_orphan_staging_file_is_never_automatically_published(tmp_path: Path) -> None:
    import subprocess
    import sys

    script = """
import os, sys
from judgmentllm.persistence.artifacts import ArtifactStore
store = ArtifactStore(sys.argv[1])
with store.staged_stream((b'private-orphan',)):
    os._exit(71)
"""
    outcome = subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=False)
    assert outcome.returncode == 71
    orphans = list(tmp_path.glob(".pending-*"))
    assert len(orphans) == 1
    store = ArtifactStore(tmp_path)
    store.put_stream((b"other",))
    assert list(tmp_path.glob(".pending-*")) == orphans
    assert not (
        tmp_path
        / "objects"
        / bytes_digest(b"private-orphan")[:2]
        / bytes_digest(b"private-orphan")
    ).exists()
