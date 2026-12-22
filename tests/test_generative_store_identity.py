"""The APFS binding identifies original run files across mount assignments."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from judgmentllm.preparation import store_identity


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
