"""The APFS binding identifies original run files across mount assignments."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

import pytest

from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.preparation import freezing, store_identity


def test_apfs_binding_excludes_transient_device_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = 10

    def legacy_generation(_root: Path) -> list[list[int]]:
        return [[device, 21, 31], [device, 22, 32]]

    def apfs_generation(_root: Path) -> tuple[str, list[list[int]]]:
        return "a" * 32, [[21, 31], [22, 32]]

    monkeypatch.setattr(store_identity, "_registry_generation", legacy_generation)
    monkeypatch.setattr(store_identity, "_apfs_registry_generation", apfs_generation)
    legacy = store_identity.original_live_store_digest(tmp_path, "original")
    committed = store_identity.original_live_store_digest(
        tmp_path, "original", version=2
    )
    device = 11
    assert store_identity.original_live_store_digest(tmp_path, "original") != legacy
    assert (
        store_identity.original_live_store_digest(tmp_path, "original", version=2)
        == committed
    )
    assert (
        store_identity.original_live_store_digest(tmp_path, "different", version=2)
        != committed
    )


def test_apfs_source_preserves_generation_and_bytes_across_mount_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "inputs.txt"
    raw = b"original synthetic writing"
    source.write_bytes(raw)
    mounted = freezing.signature(source)
    device = mounted.device
    metadata_change = mounted.ctime_ns
    volume = "a" * 32

    def observed(
        _source: Path, _stream: BinaryIO | None = None
    ) -> freezing.FileSignature:
        return mounted.model_copy(
            update={"device": device, "ctime_ns": metadata_change}
        )

    def local_apfs(_descriptor: int, *, writable: bool) -> bool:
        return not writable

    def volume_uuid(_descriptor: int) -> str:
        return volume

    monkeypatch.setattr(freezing, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(freezing, "signature", observed)
    monkeypatch.setattr(freezing, "is_local_apfs", local_apfs)
    monkeypatch.setattr(freezing, "apfs_volume_uuid", volume_uuid)
    committed = freezing.apfs_source_signature(source)
    device += 1
    freezing.verify_original(source, committed, bytes_digest(raw), len(raw))
    metadata_change += 1
    with pytest.raises(freezing.PreparationError, match="generation changed"):
        freezing.verify_original(source, committed, bytes_digest(raw), len(raw))
    metadata_change -= 1
    volume = "b" * 32
    with pytest.raises(freezing.PreparationError, match="generation changed"):
        freezing.verify_original(source, committed, bytes_digest(raw), len(raw))
    volume = "a" * 32
    source.write_bytes(b"changed! synthetic writing")
    with pytest.raises(freezing.PreparationError, match="content differs"):
        freezing.verify_original(source, committed, bytes_digest(raw), len(raw))
    if hasattr(os, "mkfifo"):
        source.unlink()
        os.mkfifo(source)
        with pytest.raises(freezing.PreparationError, match="missing or unreadable"):
            freezing.apfs_source_signature(source)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires native local APFS")
def test_apfs_binding_refuses_replaced_registry_at_same_path(tmp_path: Path) -> None:
    registry = tmp_path / "registry.sqlite3"
    registry.write_bytes(b"identical contents")
    assert store_identity.new_original_live_store_identity_version() == 2
    original = store_identity.original_live_store_digest(
        tmp_path, "original", version=2
    )
    assert (
        store_identity.original_live_store_digest(tmp_path, "original", version=2)
        == original
    )
    replacement = tmp_path / "replacement.sqlite3"
    replacement.write_bytes(registry.read_bytes())
    replacement.replace(registry)
    assert (
        store_identity.original_live_store_digest(tmp_path, "original", version=2)
        != original
    )
