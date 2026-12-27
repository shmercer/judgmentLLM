"""Offline boundaries for the shared protected project registry."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from judgmentllm import project_storage

pytestmark = pytest.mark.skipif(
    not project_storage.supported(),
    reason="checked project publication uses native dir-fd operations",
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(home))
    project = tmp_path / "shared"
    project.mkdir(mode=0o700)
    project.chmod(0o775)
    return project / "run"


def test_reservation_does_not_require_trusted_project_ancestry(project: Path) -> None:
    first = project_storage.reserve(project, "alpha")
    again = project_storage.reserve(project, "alpha")
    second = project_storage.reserve(project, "beta")
    assert first == again
    assert first.original != second.original
    assert first.state == "reserved"
    assert not project.exists()
    assert not Path(first.workspace).exists()
    assert project_storage.lookup(project, "alpha") == first
    assert {row.original for row in project_storage.inventory(project)} == {
        first.original,
        second.original,
    }


def test_stale_profile_never_allocates_a_new_root(project: Path) -> None:
    first = project_storage.reserve(project, "alpha")
    profile = Path(first.workspace).parents[2]
    unrelated = profile.with_name("different-storage")
    profile.rename(unrelated)
    with pytest.raises(project_storage.ProjectStorageError) as failure:
        project_storage.reserve(project, "alpha")
    assert failure.value.project_code == "project_authority_unavailable"
    assert not profile.exists()
    assert unrelated.exists()


def test_registered_alias_cannot_retarget_a_slot(project: Path) -> None:
    alias = project.parent.parent / "alias"
    alias.symlink_to(project.parent, target_is_directory=True)
    first = project_storage.reserve(alias / "run", "alpha")
    assert project_storage.lookup(project, "alpha") == first
    second_target = project.parent.parent / "other"
    second_target.mkdir()
    alias.unlink()
    alias.symlink_to(second_target, target_is_directory=True)
    with pytest.raises(project_storage.ProjectStorageError) as mismatch:
        project_storage.reserve(alias / "run", "alpha")
    assert mismatch.value.project_code == "project_binding_conflict"
    assert not (second_target / "run").exists()


def test_publication_recovers_missing_locator_but_rejects_replacement(
    project: Path,
) -> None:
    reference = project.parent / "comparison.json"
    original = project_storage.reserve(project, "alpha", reference=reference)
    root = Path(original.workspace)
    root.mkdir(mode=0o700)
    seal, generation = "a" * 64, "b" * 64
    published = project_storage.confirm_catalog(
        project, "alpha", root, "alpha", seal, generation
    )
    assert published.state == "published"
    assert json.loads(reference.read_text()) == {
        "version": 1,
        "reference": original.original,
    }
    assert (project / "registry.sqlite3").is_dir()
    assert (project / "authority" / "registry.sqlite3").is_dir()
    marker = next((project / project_storage.PROJECT_MARKER).iterdir())
    marker.unlink()
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.select_catalog(project, "alpha")
    assert (
        project_storage.confirm_catalog(
            project, "alpha", root, "alpha", seal, generation
        )
        == published
    )
    marker.write_text(json.dumps({"version": 1, "reference": "other"}))
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.select_catalog(project, "alpha")
    assert json.loads(marker.read_text())["reference"] == "other"


def test_publication_does_not_follow_a_reference_symlink(project: Path) -> None:
    reference = project.parent / "comparison.json"
    external = project.parent.parent / "external"
    external.write_text("unrelated")
    reference.symlink_to(external)
    original = project_storage.reserve(project, "alpha", reference=reference)
    root = Path(original.workspace)
    os.mkdir(root)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.confirm_catalog(
            project, "alpha", root, "alpha", "a" * 64, "b" * 64
        )
    assert external.read_text() == "unrelated"


def test_explicit_attachment_distinguishes_a_move_from_a_copy(project: Path) -> None:
    original = project_storage.reserve(project, "alpha")
    root = Path(original.workspace)
    root.mkdir(mode=0o700)
    seal = "a" * 64
    project_storage.confirm_catalog(project, "alpha", root, "alpha", seal, "b" * 64)
    copied = project.with_name("copied")
    shutil.copytree(project, copied)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.attach(original.original, copied, "alpha", expected_seal=seal)
    moved = project.with_name("moved")
    project.rename(moved)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.select_catalog(moved, "alpha")
    attached = project_storage.attach(
        original.original, moved, "alpha", expected_seal=seal
    )
    assert attached.original == original.original
    assert attached.workspace == original.workspace
    assert attached.seal == seal
    selected = project_storage.select_catalog(moved, "alpha")
    assert selected is not None and selected[1] == root


def test_missing_nested_guard_requires_same_original_repair(project: Path) -> None:
    original = project_storage.reserve(project, "alpha")
    root = Path(original.workspace)
    root.mkdir(mode=0o700)
    seal, generation = "a" * 64, "b" * 64
    original = project_storage.confirm_catalog(
        project, "alpha", root, "alpha", seal, generation
    )
    (project / "authority" / "registry.sqlite3").rmdir()
    with pytest.raises(project_storage.ProjectStorageError) as error:
        project_storage.select_catalog(project, "alpha")
    assert error.value.project_code == "project_reference_missing"
    assert (
        project_storage.confirm_catalog(
            project, "alpha", root, "alpha", seal, generation
        )
        == original
    )


@pytest.mark.parametrize("marker", ["registry.sqlite3", ".judgmentllm-project-v999"])
def test_unbound_legacy_guard_and_unknown_marker_cannot_allocate(
    project: Path, marker: str
) -> None:
    project.mkdir()
    (project / marker).mkdir()
    with pytest.raises(project_storage.ProjectStorageError) as error:
        project_storage.reserve(project, "alpha")
    assert error.value.project_code == "project_binding_conflict"
    assert not project_storage.inventory()


def test_legacy_managed_guard_does_not_mask_its_catalog(project: Path) -> None:
    project.mkdir()
    (project / "registry.sqlite3").mkdir()
    (project / "authority.sqlite3").write_bytes(b"existing catalog")
    assert project_storage.select_catalog(project, "legacy") is None
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "legacy")


def test_acknowledgement_loss_recovers_the_same_published_seal(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = project_storage.reserve(project, "alpha")
    workspace = Path(original.workspace)
    workspace.mkdir(mode=0o700)
    seal, generation = "a" * 64, "b" * 64
    save_binding = project_storage._save_binding  # pyright: ignore[reportPrivateUsage]

    def interrupt_after_publication(
        path: Path, binding: project_storage.Binding, *, replace: bool = True
    ) -> None:
        if binding.published:
            raise OSError("synthetic acknowledgement interruption")
        save_binding(path, binding, replace=replace)

    with monkeypatch.context() as patch:
        patch.setattr(project_storage, "_save_binding", interrupt_after_publication)
        with pytest.raises(project_storage.ProjectStorageError):
            project_storage.confirm_catalog(
                project, "alpha", workspace, "alpha", seal, generation
            )

    recovery = project_storage.inventory(project)
    assert len(recovery) == 1
    assert recovery[0].state == "sealed"
    assert recovery[0].seal == seal
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.select_catalog(project, "alpha")
    recovered = project_storage.confirm_catalog(
        project, "alpha", workspace, "alpha", seal, generation
    )
    assert recovered.original == original.original
    assert recovered.workspace == original.workspace
    assert recovered.state == "published"
