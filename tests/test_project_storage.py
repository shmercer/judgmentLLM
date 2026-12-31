"""Offline boundaries for the shared protected project registry."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event

import pytest
from fixture_artifacts import windows_fixture_home
from typer.testing import CliRunner

from judgmentllm import batch_job_plan, project_runs, project_storage
from judgmentllm.cli import app
from judgmentllm.lifecycle import initialize_managed_store
from judgmentllm.persistence import project_namespace
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.namespace import (
    ORDINARY_PROJECT_CLAIM,
    STANDALONE_MANAGED_CLAIM,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository

pytestmark = pytest.mark.skipif(
    not project_storage.supported(),
    reason="checked project publication uses native dir-fd operations",
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    project = tmp_path / "shared"
    project.mkdir(mode=0o700)
    project.chmod(0o775)
    home = tmp_path / "home"
    if sys.platform != "win32":
        home.mkdir(mode=0o700)
    authority = windows_fixture_home() if sys.platform == "win32" else nullcontext(home)
    with authority as base:
        monkeypatch.setattr(project_namespace, "default_base", lambda: base)
        yield project / "run"


def test_reservation_does_not_require_trusted_project_ancestry(project: Path) -> None:
    first = project_storage.reserve(project, "alpha")
    again = project_storage.reserve(project, "alpha")
    second = project_storage.reserve(project, "beta")
    assert first == again
    assert first.original != second.original
    assert first.state == "reserved"
    assert (project / "registry.sqlite3").is_dir()
    assert (project / "authority.lock").is_dir()
    assert not Path(first.workspace).exists()
    assert project_storage.lookup(project, "alpha") == first
    assert {row.original for row in project_storage.inventory(project)} == {
        first.original,
        second.original,
    }


def test_pending_comparisons_share_one_sidecar_claim(project: Path) -> None:
    reference = project.with_suffix(".live.json")
    other = project.with_name("second")

    def claim(store: Path) -> project_storage.ProjectLocation | str:
        try:
            return project_storage.reserve(
                store, "pairwise", reference=reference, owner="pairwise"
            )
        except project_storage.ProjectStorageError as error:
            return error.project_code

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(claim, (project, other)))
    (original,) = [
        row for row in outcomes if isinstance(row, project_storage.ProjectLocation)
    ]
    assert "project_binding_conflict" in outcomes
    displaced = other if Path(original.project) == project else project
    assert not displaced.exists()
    assert project_storage.lookup_reference(reference, preparing=True) == original
    assert claim(Path(original.project)) == original


@pytest.mark.parametrize("ordinary_first", [True, False])
def test_ordinary_and_managed_preparations_share_a_claim(
    project: Path, monkeypatch: pytest.MonkeyPatch, ordinary_first: bool
) -> None:
    ordinary_ready = Event()
    write_ordinary = Event()
    ordinary_written = Event()
    original_write = project_storage._write  # pyright: ignore[reportPrivateUsage]
    original_guard = project_storage._guard  # pyright: ignore[reportPrivateUsage]

    def write(directory: int, name: str, data: bytes, *, replace: bool = False) -> None:
        if name == ".judgmentllm-ordinary-claim-v1":
            ordinary_ready.set()
            assert write_ordinary.wait(10)
        original_write(directory, name, data, replace=replace)
        if name == ".judgmentllm-ordinary-claim-v1":
            ordinary_written.set()

    def guard(directory: int) -> None:
        if ordinary_first:
            write_ordinary.set()
            assert ordinary_written.wait(10)
        original_guard(directory)

    def claim_ordinary() -> Path | str:
        try:
            return project_storage.claim_ordinary_store(project, "alpha")
        except project_storage.ProjectStorageError as error:
            return error.project_code

    monkeypatch.setattr(project_storage, "_write", write)
    monkeypatch.setattr(project_storage, "_guard", guard)
    managed = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        ordinary = worker.submit(claim_ordinary)
        try:
            assert ordinary_ready.wait(10)
            if ordinary_first:
                with pytest.raises(project_storage.ProjectStorageError) as failure:
                    project_storage.reserve(project, "alpha")
                assert failure.value.project_code == "project_binding_conflict"
            else:
                managed = project_storage.reserve(project, "alpha")
        finally:
            write_ordinary.set()
        direct = ordinary.result(timeout=10)

    if ordinary_first:
        assert direct == project
        assert (project / ".judgmentllm-ordinary-claim-v1").is_file()
        assert not (project / "registry.sqlite3").exists()
        assert project_storage.inventory(project) == ()
    else:
        assert managed is not None
        assert direct == "project_binding_conflict"
        assert (project / "registry.sqlite3").is_dir()
        assert [item.original for item in project_storage.inventory(project)] == [
            managed.original
        ]


def test_managed_claim_interruption_preserves_one_reservation(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    materialize = project_storage._insert_binding  # pyright: ignore[reportPrivateUsage]

    def interrupted(path: Path, binding: project_storage.Binding) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(project_storage, "_insert_binding", interrupted)
    with pytest.raises(KeyboardInterrupt):
        project_storage.reserve(project, "alpha")
    (pending,) = project_storage.inventory(project)
    assert pending.state == "reserved"
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.claim_ordinary_store(project, "alpha")
    monkeypatch.setattr(project_storage, "_insert_binding", materialize)
    assert project_storage.reserve(project, "alpha").original == pending.original
    assert (project / "registry.sqlite3").is_dir()


@pytest.mark.parametrize("ordinary_first", [True, False])
@pytest.mark.parametrize("run_id", ["standalone-managed", "another-run"])
def test_direct_modes_exclude_each_other_before_catalog_activation(
    project: Path, monkeypatch: pytest.MonkeyPatch, ordinary_first: bool, run_id: str
) -> None:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError as error:
        pytest.skip(str(error))
    project.parent.chmod(0o700)
    choice = Event()
    complete = Event()
    refused = Event()
    return_error = Event()
    original_write = project_storage._write  # pyright: ignore[reportPrivateUsage]
    selected = b"" if ordinary_first else STANDALONE_MANAGED_CLAIM

    def write(directory: int, name: str, data: bytes, *, replace: bool = False) -> None:
        original_write(directory, name, data, replace=replace)
        if name == ORDINARY_PROJECT_CLAIM and data == selected:
            choice.set()
            assert complete.wait(10)

    def ordinary() -> None:
        with (
            project_runs.ordinary_preparation_store(project, run_id),
            Repository(project),
        ):
            pass

    def managed() -> None:
        initialize_managed_store(store=project)

    def lose() -> None:
        with pytest.raises(project_storage.ProjectStorageError):
            (managed if ordinary_first else ordinary)()
        refused.set()
        assert return_error.wait(10)

    monkeypatch.setattr(project_storage, "_write", write)
    with ThreadPoolExecutor(max_workers=2) as workers:
        winner = workers.submit(ordinary if ordinary_first else managed)
        try:
            assert choice.wait(10)
            loser = workers.submit(lose)
            assert refused.wait(10)
            complete.set()
            winner.result(timeout=10)
            if ordinary_first:
                with ReadOnlyRepository(project) as original:
                    assert original.schema_version > 0
                assert not (project / "authority.lock").exists()
            else:
                assert ManagedCatalog(project).generation_digest()
                assert (project / "registry.sqlite3").is_dir()
        finally:
            complete.set()
            return_error.set()
        loser.result(timeout=10)


def test_interrupted_standalone_activation_blocks_other_modes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError as error:
        pytest.skip(str(error))
    project.parent.chmod(0o700)

    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ManagedCatalog, "_connect", interrupted)
    with pytest.raises(KeyboardInterrupt):
        initialize_managed_store(store=project)
    assert (project / "authority.lock").is_file()
    assert (project / "registry.sqlite3").is_dir()
    assert not (project / "authority-v1.json").exists()
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.claim_ordinary_store(project, "other")
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "other")
    assert project_storage.inventory() == ()


@pytest.mark.parametrize("standalone_first", [True, False])
def test_standalone_and_protected_project_use_one_destination_choice(
    project: Path, standalone_first: bool
) -> None:
    if standalone_first:
        project_storage.claim_standalone_managed_store(project)
        with pytest.raises(project_storage.ProjectStorageError):
            project_storage.reserve(project, "different-slot")
        assert project_storage.inventory() == ()
        assert not (project / "authority.lock").exists()
    else:
        binding = project_storage.reserve(project, "alpha")
        with pytest.raises(project_storage.ProjectStorageError):
            project_storage.claim_standalone_managed_store(project)
        assert project_storage.lookup(project, "alpha") == binding
        assert (project / "authority.lock").is_dir()


def test_existing_only_cannot_create_project_intent(project: Path) -> None:
    with pytest.raises(project_storage.ProjectStorageError) as absent:
        project_runs.reserve_preparation(
            project, "alpha", reference=None, owner="cli", existing_only=True
        )
    assert absent.value.project_code == "project_no_saved_original"
    assert not project.exists()
    assert project_storage.inventory() == ()


def test_ordinary_claim_interruption_does_not_grant_managed_preparation(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_check = project_storage.require_standalone_initialization

    def interrupted(path: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        project_storage, "require_standalone_initialization", interrupted
    )
    with pytest.raises(KeyboardInterrupt):
        project_storage.claim_ordinary_store(project, "alpha")
    assert (project / ".judgmentllm-ordinary-claim-v1").is_file()
    assert not (project / "registry.sqlite3").exists()
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "alpha")
    monkeypatch.setattr(
        project_storage, "require_standalone_initialization", original_check
    )
    assert project_storage.claim_ordinary_store(project, "alpha") == project
    assert project_storage.inventory(project) == ()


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


def test_prepare_identity_refuses_missing_sealed_catalog(project: Path) -> None:
    original = project_storage.reserve(project, "alpha")
    catalog = Path(original.workspace) / "catalog"
    catalog.mkdir(mode=0o700, parents=True)
    project_storage.confirm_catalog(
        project, "alpha", catalog, "alpha", "a" * 64, "b" * 64
    )
    catalog.rmdir()

    for store in (project, catalog):
        reply = CliRunner().invoke(
            app,
            [
                "runs",
                "prepare-identity",
                "--run",
                "alpha",
                "--store",
                str(store),
                "--json",
            ],
        )
        assert reply.exit_code != 0
        assert json.loads(reply.stdout)["data"]["project_storage"]["code"] == (
            "project_authority_unavailable"
        )
        assert not catalog.exists()


def test_standalone_initializer_refuses_registered_project_addresses(
    project: Path,
) -> None:
    project_storage.reserve(project, "alpha")
    moved = project.with_name("moved")
    project.rename(moved)

    for store, code in (
        (project, "project_run_selection_required"),
        (moved, "project_moved"),
    ):
        reply = CliRunner().invoke(
            app, ["runs", "init", "--store", str(store), "--json"]
        )
        assert reply.exit_code != 0
        assert json.loads(reply.stdout)["data"]["project_storage"]["code"] == code
        assert not (store / "authority.sqlite3").exists()

    # A surviving unknown reference also blocks initialization after the
    # account registers a different project.
    unknown = project.with_name("unknown-reference")
    unknown.mkdir()
    (unknown / ".judgmentllm-project-v999").mkdir()
    reply = CliRunner().invoke(app, ["runs", "init", "--store", str(unknown), "--json"])
    assert reply.exit_code != 0
    assert json.loads(reply.stdout)["data"]["project_storage"]["code"] == (
        "project_authority_unavailable"
    )
    assert not (unknown / "authority.sqlite3").exists()


def test_ordinary_claim_reports_refusal_at_a_former_project_address(
    project: Path,
) -> None:
    project_storage.reserve(project, "alpha")
    project.rename(project.with_name("moved"))
    args = [
        "runs",
        "project-claim-ordinary",
        "--store",
        str(project),
        "--run",
        "alpha",
        "--json",
    ]
    reply = CliRunner().invoke(app, args)
    assert reply.exit_code != 0
    response = json.loads(reply.stdout)
    assert response["command"] == "runs project-claim-ordinary"
    assert (
        response["data"]["project_storage"]["code"] == "project_run_selection_required"
    )
    assert not project.exists()


def _directory_alias(alias: Path, target: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        alias.symlink_to(target, target_is_directory=True)


def test_registered_alias_cannot_retarget_a_slot(project: Path) -> None:
    alias = project.parent.parent / "alias"
    _directory_alias(alias, project.parent)
    first = project_storage.reserve(alias / "run", "alpha")
    assert project_storage.lookup(project, "alpha") == first
    second_target = project.parent.parent / "other"
    second_target.mkdir()
    if sys.platform == "win32":
        alias.rmdir()
    else:
        alias.unlink()
    _directory_alias(alias, second_target)
    with pytest.raises(project_storage.ProjectStorageError) as mismatch:
        project_storage.reserve(alias / "run", "alpha")
    assert mismatch.value.project_code == "project_binding_conflict"
    assert not (second_target / "run").exists()


@pytest.mark.parametrize("explicit_store", [True, False])
def test_batch_planner_rejects_retargeted_alias_to_another_sealed_original(
    project: Path, monkeypatch: pytest.MonkeyPatch, explicit_store: bool
) -> None:
    alias = project.parent.parent / "alias"
    _directory_alias(alias, project.parent)
    supplied = alias / project.name
    other_parent = project.parent.with_name("other")
    other_parent.mkdir()
    other = other_parent / project.name
    run_id = "same-id"
    originals: dict[Path, tuple[str, str]] = {}
    for address, seal in ((supplied, "a" * 64), (other, "c" * 64)):
        reservation = project_storage.reserve(address, run_id)
        catalog = Path(reservation.workspace) / "catalog"
        catalog.mkdir(mode=0o700, parents=True)
        originals[catalog] = seal, "b" * 64
        project_storage.confirm_catalog(
            address, run_id, catalog, run_id, *originals[catalog]
        )
    first, second = originals

    def verified_identity(root: Path, _identifier: str) -> tuple[str, str]:
        return originals[root]

    monkeypatch.setattr(project_runs, "_verified_identity", verified_identity)
    monkeypatch.setattr(
        batch_job_plan, "directory_uses_authority", originals.__contains__
    )
    monkeypatch.setattr(batch_job_plan, "status_repository", nullcontext)
    if not explicit_store:
        monkeypatch.setenv("JUDGMENTLLM_RUN_HOME", str(supplied))
    plan_from = batch_job_plan._planning_repository  # pyright: ignore[reportPrivateUsage]
    store = supplied if explicit_store else None
    with plan_from(run_id, store, None) as selected:
        assert selected == (run_id, first)
    if sys.platform == "win32":
        alias.rmdir()
    else:
        alias.unlink()
    _directory_alias(alias, other_parent)
    try:
        with plan_from(run_id, other, None) as selected:
            assert selected == (run_id, second)
        with pytest.raises(project_storage.ProjectStorageError) as mismatch:
            with plan_from(run_id, store, None):
                pytest.fail(
                    "The planner opened a different original through the old alias."
                )
        assert mismatch.value.project_code == "project_binding_conflict"
    finally:
        if sys.platform == "win32":
            alias.rmdir()
        else:
            alias.unlink()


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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Standard Windows testing uses the ordinary junction case above.",
)
def test_publication_does_not_follow_a_reference_symlink(project: Path) -> None:
    reference = project.parent / "comparison.json"
    external = project.parent.parent / "external"
    external.write_text("unrelated")
    reference.symlink_to(external)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "alpha", reference=reference)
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
    assert error.value.project_code == "project_authority_unavailable"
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


def test_plain_folder_move_without_locators_preserves_its_original(
    project: Path,
) -> None:
    original = project_storage.reserve(project, "alpha")
    catalog = Path(original.workspace)
    catalog.mkdir(mode=0o700)
    project_storage.confirm_catalog(
        project, "alpha", catalog, "alpha", "a" * 64, "b" * 64
    )
    moved = project.with_name("moved")
    project.rename(moved)
    for name in (
        project_storage.PROJECT_MARKER,
        "authority",
        "registry.sqlite3",
        "authority.lock",
    ):
        shutil.rmtree(moved / name)
    with pytest.raises(project_storage.ProjectStorageError) as error:
        project_storage.reserve(moved, "alpha")
    assert error.value.project_code == "project_moved"
    assert [row.original for row in project_storage.inventory()] == [original.original]


def test_discovery_ignores_launcher_home_settings(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = project_storage.reserve(project, "alpha")
    monkeypatch.setenv("HOME", str(project.parent / "other-home"))
    monkeypatch.setenv(
        "JUDGMENTLLM_PROJECT_HOME", str(project.parent / "different-home")
    )
    monkeypatch.setenv("LOCALAPPDATA", str(project.parent / "other-local-data"))
    after = project_storage.reserve(project, "alpha")
    assert after == before


def test_missing_slot_keeps_its_occupied_reservation(project: Path) -> None:
    original = project_storage.reserve(project, "alpha")
    slot = Path(original.workspace).parent
    slot.rename(slot.parents[2] / "retained-slot")
    shutil.rmtree(project)
    with pytest.raises(project_storage.ProjectStorageError) as error:
        project_storage.reserve(project, "alpha")
    assert error.value.project_code == "project_authority_unavailable"
    assert [(row.original, row.state) for row in project_storage.inventory()] == [
        (original.original, "unavailable")
    ]


def test_public_sidecar_and_explicit_recovery_have_distinct_contracts(
    project: Path,
) -> None:
    reference = project.parent / "comparison.json"
    original = project_storage.reserve(project, "alpha", reference=reference)
    root = Path(original.workspace)
    root.mkdir(mode=0o700)
    seal = "a" * 64
    project_storage.confirm_catalog(project, "alpha", root, "alpha", seal, "b" * 64)
    reference.unlink()
    with pytest.raises(project_storage.ProjectStorageError) as error:
        project_storage.lookup(project, "alpha", verified=True)
    assert error.value.project_code == "project_reference_missing"
    rows = project_storage.inventory(project)
    assert rows[0].run_id == "alpha" and rows[0].recovery_path == original.workspace
    assert project_storage.find_original(original.original)[2] == root


def test_retirement_can_finish_cleanup_and_deliberately_renew(project: Path) -> None:
    original = project_storage.reserve(project, "alpha")
    root = Path(original.workspace)
    root.mkdir(mode=0o700)
    (root / "retained.txt").write_text("invented", encoding="ascii")
    seal = "a" * 64
    project_storage.confirm_catalog(project, "alpha", root, "alpha", seal, "b" * 64)
    project_storage.retire_original(original.original, expected_seal=seal)
    project_storage.retire_original(original.original, expected_seal=seal)
    assert not root.exists()
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "alpha")
    marker = next((project / project_storage.PROJECT_MARKER).iterdir())
    marker.unlink()
    updated = project_storage.renew_retired_slot(original.original, seal)
    assert updated.original != original.original and updated.state == "reserved"
    assert project_storage.renew_retired_slot(original.original, seal) == updated
    assert project_storage.reserve(project, "alpha").original == updated.original


def test_reattachment_publishes_the_requested_comparison_reference(
    project: Path,
) -> None:
    reference = project.parent / "comparison.live.json"
    original = project_storage.reserve(
        project, "pairwise", reference=reference, owner="pairwise"
    )
    catalog = Path(original.workspace)
    catalog.mkdir(mode=0o700)
    seal = "a" * 64
    project_storage.confirm_catalog(
        project, "pairwise", catalog, "alpha", seal, "b" * 64
    )
    moved = project.with_name("moved")
    project.rename(moved)
    locator = moved.with_suffix(".live.json")
    attached = project_storage.attach(
        original.original,
        moved,
        "pairwise",
        expected_seal=seal,
        reference=locator,
    )
    assert attached.reference == str(locator)
    assert attached.original == original.original
    assert project_storage.lookup_reference(locator) == attached


def test_project_pages_keep_scope_and_continue_across_slots(project: Path) -> None:
    for name in ("alpha", "beta", "gamma"):
        project_storage.reserve(project, name)
    rows = project_storage.inventory(project)
    first, token = project_storage.page(rows, project, 2, None)
    assert [row.slot for row in first] == ["alpha", "beta"]
    assert token is not None
    second, end = project_storage.page(rows, project, 2, token)
    assert [row.slot for row in second] == ["gamma"]
    assert end is None
    with pytest.raises(project_storage.LifecycleError, match="cursor"):
        project_storage.page(rows, project.parent, 2, token)


@pytest.mark.skipif(sys.platform != "linux", reason="Optional Linux ext4 evidence")
@pytest.mark.parametrize("mode", ["reserve", "ordinary", "standalone"])
def test_recycled_project_key_is_distinct_only_with_allocation_evidence(
    project: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    birth = (1, 100)

    def read_birth(fd: int, key: tuple[int, int]) -> tuple[int, int] | None:
        return birth

    monkeypatch.setattr(project_namespace, "ext4_birth", read_birth)
    saved = project_storage.reserve(project, "alpha")
    candidate = project.with_name("new-project")
    project.rename(candidate)
    for entry in candidate.iterdir():
        shutil.rmtree(entry)

    def claim() -> object:
        if mode == "reserve":
            return project_storage.reserve(candidate, "alpha")
        if mode == "ordinary":
            return project_storage.claim_ordinary_store(candidate, "alpha")
        return project_storage.claim_standalone_managed_store(candidate)

    with pytest.raises(project_storage.ProjectStorageError, match="saved run list"):
        claim()
    assert not list(candidate.iterdir())
    birth = (1, 101)
    claim()
    rows = project_storage.inventory()
    assert saved.original in {r.original for r in rows}
    if mode == "reserve":
        assert len({r.original for r in rows}) == 2
    else:
        assert len(rows) == 1 and (candidate / ORDINARY_PROJECT_CLAIM).is_file()


@pytest.mark.skipif(sys.platform != "linux", reason="Optional Linux ext4 evidence")
@pytest.mark.parametrize(
    "change", ["legacy", "corrupt", "wrong-view", "orphan", "unavailable", "tie"]
)
def test_missing_or_inconsistent_evidence_cannot_clear_collision(
    project: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    birth: tuple[int, int] | None = (1, 100)

    def read_birth(fd: int, key: tuple[int, int]) -> tuple[int, int] | None:
        return birth

    monkeypatch.setattr(project_namespace, "ext4_birth", read_birth)
    saved = project_storage.reserve(project, "alpha")
    root = Path(saved.workspace).parents[2]
    (evidence,) = root.glob("allocation-*")
    if change == "legacy":
        evidence.unlink()
        assert project_storage.reserve(project, "alpha") == saved
        assert not evidence.exists()
    elif change == "corrupt":
        payload = json.loads(evidence.read_bytes())
        payload["allocation"]["nanos"] = 1
        evidence.write_text(json.dumps(payload))
    elif change == "wrong-view":
        other = project.with_name("other")
        project_storage.reserve(other, "alpha")
        (unrelated,) = set(root.glob("allocation-*")) - {evidence}
        evidence.write_bytes(unrelated.read_bytes())
    elif change == "orphan":
        (slot,) = (root / "slots").iterdir()
        shutil.rmtree(slot)
    candidate = project.with_name("new-project")
    project.rename(candidate)
    for entry in candidate.iterdir():
        shutil.rmtree(entry)
    if change != "tie":
        birth = None if change == "unavailable" else (2, 200)
    for claim in (project_storage.reserve, project_storage.claim_ordinary_store):
        with pytest.raises(project_storage.ProjectStorageError):
            claim(candidate, "alpha")
    assert not list(candidate.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="Optional Linux ext4 evidence")
def test_distinct_allocation_never_replaces_same_slot(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    birth = (1, 100)

    def read_birth(fd: int, key: tuple[int, int]) -> tuple[int, int] | None:
        return birth

    monkeypatch.setattr(project_namespace, "ext4_birth", read_birth)
    saved = project_storage.reserve(project, "alpha")
    catalog = Path(saved.workspace)
    catalog.mkdir()
    project_storage.confirm_catalog(
        project, "alpha", catalog, "alpha", "a" * 64, "b" * 64
    )
    birth = (2, 100)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.reserve(project, "alpha")
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.select_catalog(project, "alpha")
    moved = project.with_name("copy")
    project.rename(moved)
    with pytest.raises(project_storage.ProjectStorageError):
        project_storage.attach(saved.original, moved, "alpha", expected_seal="a" * 64)
    assert [r.original for r in project_storage.inventory()] == [saved.original]


@pytest.mark.skipif(sys.platform != "linux", reason="Optional Linux ext4 evidence")
@pytest.mark.parametrize("mode", ["reserve", "ordinary"])
def test_missing_at_entry_checks_the_open_child_before_claim(
    project: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    moved = project.with_name("moved")
    project_storage.reserve(project, "alpha")
    for entry in project.iterdir():
        shutil.rmtree(entry)
    make = project_namespace.make_directory

    def substitute(fd: int, name: str) -> bool:
        if name == moved.name:
            project.rename(moved)
            return False
        return make(fd, name)

    monkeypatch.setattr(project_namespace, "make_directory", substitute)
    claim = (
        project_storage.reserve
        if mode == "reserve"
        else project_storage.claim_ordinary_store
    )
    with pytest.raises(project_storage.ProjectStorageError, match="saved run list"):
        claim(moved, "alpha")
    assert not list(moved.iterdir())
    assert len(project_storage.inventory()) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="Optional Linux ext4 evidence")
@pytest.mark.parametrize(
    "point", ["companion", "acknowledgement", "attachment", "roster", "renewal", "view"]
)
def test_interrupted_directory_claim_requires_logged_identity_before_writes(
    project: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    birth: tuple[int, int] | None = None if point == "roster" else (1, 100)

    def read_birth(fd: int, key: tuple[int, int]) -> tuple[int, int] | None:
        return birth

    monkeypatch.setattr(project_namespace, "ext4_birth", read_birth)
    seal = "a" * 64
    identifier = ""
    if point == "view":
        project.mkdir()
    if point in {"attachment", "roster", "renewal", "view"}:
        first = project if point == "renewal" else project.with_name("source")
        original = project_storage.reserve(first, "alpha")
        identifier = original.original
        catalog = Path(original.workspace)
        catalog.mkdir(mode=0o700)
        project_storage.confirm_catalog(
            first, "alpha", catalog, "alpha", seal, "b" * 64
        )
        if point == "renewal":
            project_storage.retire_original(identifier, expected_seal=seal)
            next((project / project_storage.PROJECT_MARKER).iterdir()).unlink()

    def resume() -> project_storage.ProjectLocation:
        if point in {"attachment", "roster", "view"}:
            return project_storage.attach(
                identifier, project, "alpha", expected_seal=seal
            )
        if point == "renewal":
            return project_storage.renew_retired_slot(identifier, seal)
        return project_storage.reserve(project, "alpha")

    save = project_storage._save_reservation  # pyright: ignore[reportPrivateUsage]
    bind = project_storage._save_binding  # pyright: ignore[reportPrivateUsage]

    def stop_reservation(
        path: Path, record: project_storage.Reservation, *, replace: bool = False
    ) -> None:
        if (
            point == "view"
            or replace
            and record.initial.directory is not None
            and (
                point in {"companion", "attachment"}
                or (point == "acknowledgement" and record.materialized)
            )
        ):
            raise KeyboardInterrupt
        save(path, record, replace=replace)

    def stop_binding(
        path: Path, value: project_storage.Binding, *, replace: bool = True
    ) -> None:
        if replace and point in {"roster", "renewal"}:
            raise KeyboardInterrupt
        bind(path, value, replace=replace)

    with monkeypatch.context() as patch:
        patch.setattr(project_storage, "_save_reservation", stop_reservation)
        patch.setattr(project_storage, "_save_binding", stop_binding)
        with pytest.raises(KeyboardInterrupt):
            resume()

    root = project_namespace.default_base() / ".judgmentllm-projects" / "storage"
    records = [
        project_storage.Reservation.model_validate_json(path.read_bytes())
        for path in (root / "reservations").iterdir()
    ]
    claims = [r for r in records if r.initial.project == str(project)]
    if point == "view":
        assert not claims and len(list(root.glob("allocation-*"))) == 2
        expected = identifier
    else:
        (claim,) = claims
        assert (claim.initial.directory is None) == (
            point in {"companion", "attachment"}
        )
        assert claim.materialized == (point in {"attachment", "roster"})
        expected = claim.initial.identifier

    def snapshot() -> dict[Path, tuple[int, int, bytes | None]]:
        return {
            path: (
                path.stat().st_ino,
                path.stat().st_mtime_ns,
                path.read_bytes() if path.is_file() else None,
            )
            for parent in (root, project.parent)
            for path in (parent, *parent.rglob("*"))
        }

    def refused() -> None:
        before = snapshot()
        with pytest.raises(project_storage.ProjectStorageError):
            resume()
        assert snapshot() == before

    saved = project.rename(project.with_name("paused"))
    refused()
    assert not project.exists()
    if point in {"companion", "attachment", "roster"}:
        with pytest.raises(project_storage.ProjectStorageError):
            project_storage.claim_ordinary_store(saved, "alpha")
        assert not list(saved.iterdir())
    project.mkdir()
    birth = None
    refused()
    birth = (1, 100)
    refused()
    project.rmdir()
    saved.rename(project)
    if point != "roster":
        birth = None
        refused()
        birth = (2, 101)
        refused()
        birth = (1, 100)
    recovered = resume()
    assert recovered.original == expected
    assert resume() == recovered
    if point == "roster":
        assert not list(root.glob("allocation-*"))
