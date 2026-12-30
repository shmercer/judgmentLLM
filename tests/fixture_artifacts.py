"""Byte-immutable synthetic fixture artifacts shared by verified readers."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from judgmentllm.persistence import project_namespace
from judgmentllm.persistence.namespace import native_io_path


@contextmanager
def windows_fixture_home() -> Generator[Path]:
    """Model a provisioned Windows account base with an explicit owner ACL."""
    root = project_namespace.default_base() / f".cut-{uuid4().hex[:12]}"
    project_namespace.create_private_boundary(root)
    try:
        yield root
    finally:
        shutil.rmtree(native_io_path(root))


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@contextmanager
def immutable_exports(root: Path, generate: Callable[[Path], None]) -> Generator[Path]:
    """Share only artifacts whose readers leave the complete tree unchanged."""
    generate(root)
    before = snapshot(root)
    try:
        yield root
    finally:
        assert snapshot(root) == before, "A reader mutated shared R fixture artifacts"
