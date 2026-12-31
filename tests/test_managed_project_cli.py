"""Public project commands over sealed native catalogs, without provider traffic."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_comparative_batch_cli import study_config
from test_openai_decisions_sdk import spec_for
from test_openai_lifecycle import production_spec
from typer.testing import CliRunner

from judgmentllm import batch_cli, list_runs, project_runs, project_storage
from judgmentllm.cli import app
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import prepare_batch
from judgmentllm.persistence import project_namespace
from judgmentllm.persistence._authority_io import AuthorityVolumeError, qualify_volume
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.project_storage import PROJECT_MARKER


@pytest.fixture
def project(private_directory: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(project_namespace, "default_base", lambda: private_directory)
    shared = private_directory / "Documents"
    shared.mkdir()
    shared.chmod(0o775)
    return shared / "my project"


def control(
    group: str, command: str, *args: str | Path, error: str | None = None
) -> dict[str, Any]:
    result = CliRunner().invoke(app, [group, command, *map(str, args), "--json"])
    expected = 0 if error is None else 1 if error.startswith("project_") else 2
    assert result.exit_code == expected, (result.output, result.exception)
    report = json.loads(result.stdout)
    if error:
        if error.startswith("project_"):
            assert report["data"]["project_storage"]["code"] == error, report
        else:
            assert report["error"]["category"] == error, report
    return report


def runs(command: str, *args: str | Path, error: str | None = None) -> dict[str, Any]:
    return control("runs", command, *args, error=error)["data"]


def live_config(root: Path, *, pairwise: bool = False) -> Path:
    spec = production_spec(
        root / "inputs", pairwise=pairwise, explanations=not pairwise
    )
    config = root / "live.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    return config


def test_batch_validation_uses_existing_qualified_profile_volume(
    private_directory: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.persistence import authority

    anchor = private_directory / ".judgmentllm-projects"
    other = project.with_name("existing")
    original = runs("project-reserve", "--store", other, "--run", "neighbor")

    def qualify(path: Path) -> None:
        if not path.is_relative_to(anchor):
            raise AuthorityVolumeError("The account home is on another filesystem.")
        qualify_volume(path)

    monkeypatch.setattr(project_storage, "qualify_volume", qualify)
    monkeypatch.setattr(authority, "qualify_volume", qualify)
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    selected = ("--store", project, "--run", "candidate", "--config", config)
    config.write_text(json.dumps(valid | {"allow_ties": True}), encoding="utf-8")
    before = snapshot(private_directory)
    control("batch", "prepare", *selected, error="validation")
    assert snapshot(private_directory) == before

    config.write_text(json.dumps(valid), encoding="utf-8")
    prepared = control("batch", "prepare", *selected)["data"]
    reopened = control("batch", "status", "--store", project, "--run", "candidate")
    assert (
        prepared["source_manifest_sha256"] == reopened["data"]["source_manifest_sha256"]
    )
    assert (
        runs("project-list", "--store", other)["runs"][0]["original"]
        == original["original"]
    )
    assert not list(private_directory.glob(".batch-validation-v1-*"))
    assert not list((anchor / "storage").glob(".batch-validation-v1-*"))


@pytest.mark.parametrize("existing_project", [False, True])
@pytest.mark.parametrize("defect", ["ties", "model", "size", "malformed"])
def test_rejected_batch_preparation_leaves_unused_project_slot_available(
    private_directory: Path, project: Path, defect: str, *, existing_project: bool
) -> None:
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    config.write_text(json.dumps(valid), encoding="utf-8")
    selection = ("--store", project)
    if existing_project:
        control("batch", "prepare", *selection, "--run", "baseline", "--config", config)

    selected = ("--config", config, *selection, "--run", "candidate")
    overrides: tuple[str, ...] = ()
    expected_category = "validation"
    if defect == "ties":
        config.write_text(json.dumps(valid | {"allow_ties": True}), encoding="utf-8")
    elif defect == "model":
        config.write_text(
            json.dumps(valid | {"model": "gpt-6-luna-unknown"}), encoding="utf-8"
        )
        expected_category = "unsupported_capability"
    elif defect == "size":
        overrides = ("--max-job-input-bytes", "1")
    else:
        malformed = private_directory / "malformed.jsonl"
        malformed.write_text("{malformed\n", encoding="utf-8")
        config.write_text(
            json.dumps(valid | {"pairs": {"path": str(malformed)}}), encoding="utf-8"
        )

    previous = runs("project-list", *selection)["runs"]
    original_files = snapshot(private_directory)
    control("batch", "prepare", *selected, *overrides, error=expected_category)
    assert runs("project-list", *selection)["runs"] == previous
    assert snapshot(private_directory) == original_files
    assert project.is_dir() == existing_project

    config.write_text(json.dumps(valid), encoding="utf-8")
    prepared = control("batch", "prepare", *selected)["data"]
    assert prepared["batch"]["accepted_jobs"] == 0
    (new,) = [
        row
        for row in runs("project-list", *selection)["runs"]
        if row["slot"] == "candidate"
    ]
    assert (
        new["state"] == "published"
        and new["seal"] == prepared["source_manifest_sha256"]
    )
    reopened = control("batch", "status", *selection, "--run", "candidate")["data"]
    assert reopened["source_manifest_sha256"] == new["seal"]
    assert reopened["batch"]["accepted_jobs"] == 0


@pytest.mark.parametrize("replace_source", [False, True])
def test_batch_precommit_interruption_or_replacement_leaves_no_claim(
    private_directory: Path,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replace_source: bool,
) -> None:
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    pairs = private_directory / "pairs.jsonl"
    pair_data = Path(valid["pairs"]["path"]).read_bytes()
    pairs.write_bytes(pair_data)
    valid["pairs"]["path"] = str(pairs)
    config.write_text(json.dumps(valid), encoding="utf-8")
    expected = snapshot(private_directory)

    def interrupt(*args: Any, **kwargs: Any) -> Any:
        prepared = prepare_batch(*args, **kwargs)
        if not replace_source:
            raise KeyboardInterrupt
        replacement = pairs.with_suffix(".tmp")
        replacement.write_bytes(pair_data)
        replacement.replace(pairs)
        return prepared

    with monkeypatch.context() as patched:
        patched.setattr(batch_cli, "prepare_batch", interrupt)
        result = CliRunner().invoke(
            app,
            [
                "batch",
                "prepare",
                "--store",
                str(project),
                "--config",
                str(config),
                "--json",
            ],
        )
    assert result.exit_code == (2 if replace_source else 130), result.output
    assert json.loads(result.stdout)["error"]["category"] == (
        "validation" if replace_source else "interrupted"
    )
    assert not project.exists()
    assert not runs("project-list", "--store", project)["runs"]
    assert snapshot(private_directory) == expected


def test_batch_default_project_is_bound_to_the_selected_configuration(
    private_directory: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = private_directory / "batch.json"
    other = project.with_name("different project")
    valid = study_config("gpt-6-luna") | {"output_path": str(project)}
    config.write_text(json.dumps(valid), encoding="utf-8")
    use_project = project_runs.uses_project_storage
    monkeypatch.delenv("JUDGMENTLLM_RUN_HOME", raising=False)

    def replace_after_selection(path: Path, *, ordinary_eligible: bool = False) -> bool:
        assert path == project
        config.write_text(
            json.dumps(valid | {"output_path": str(other)}), encoding="utf-8"
        )
        return use_project(path, ordinary_eligible=ordinary_eligible)

    with monkeypatch.context() as patched:
        patched.setattr(project_runs, "uses_project_storage", replace_after_selection)
        control(
            "batch",
            "prepare",
            "--config",
            config,
            "--run",
            "scores",
            error="validation",
        )
    assert not project.exists()
    assert not other.exists()
    assert not runs("project-list")["runs"]

    config.write_text(json.dumps(valid), encoding="utf-8")
    prepared = control("batch", "prepare", "--config", config, "--run", "scores")[
        "data"
    ]
    (accepted,) = runs("project-list", "--store", project)["runs"]
    assert accepted["seal"] == prepared["source_manifest_sha256"]
    assert prepared["batch"]["accepted_jobs"] == 0


def test_batch_does_not_claim_a_destination_created_during_private_staging(
    private_directory: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = private_directory / "batch.json"
    config.write_text(json.dumps(study_config("gpt-6-luna")), encoding="utf-8")
    stage = project_runs._stage_validated_inputs  # pyright: ignore[reportPrivateUsage]
    unrelated = project / "unrelated.txt"

    def add_folder(*args: Any) -> None:
        stage(*args)
        project.mkdir()
        unrelated.write_text("separately created", encoding="utf-8")

    monkeypatch.setattr(project_runs, "_stage_validated_inputs", add_folder)
    control(
        "batch",
        "prepare",
        "--config",
        config,
        "--store",
        project,
        "--run",
        "scores",
        error="project_preparation_conflict",
    )
    assert list(project.iterdir()) == [unrelated]
    assert not runs("project-list", "--store", project)["runs"]
    assert not list(
        private_directory.glob(".judgmentllm-projects/storage/.batch-stage-*")
    )


def test_batch_rejects_source_replacement_during_final_staging(
    private_directory: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    pairs = private_directory / "pairs.jsonl"
    pairs.write_bytes(Path(valid["pairs"]["path"]).read_bytes())
    valid["pairs"]["path"] = str(pairs)
    config.write_text(json.dumps(valid), encoding="utf-8")
    selected = ("--config", config, "--store", project, "--run", "scores")
    stage = project_runs._stage_validated_inputs  # pyright: ignore[reportPrivateUsage]

    def replace_pairs(*args: Any) -> None:
        stage(*args)
        replacement = pairs.with_suffix(".tmp")
        replacement.write_bytes(pairs.read_bytes())
        replacement.replace(pairs)

    with monkeypatch.context() as patched:
        patched.setattr(project_runs, "_stage_validated_inputs", replace_pairs)
        control("batch", "prepare", *selected, error="validation")
    assert not project.exists()
    assert not runs("project-list", "--store", project)["runs"]
    assert not list(
        private_directory.glob(".judgmentllm-projects/storage/.batch-stage-*")
    )

    prepared = control("batch", "prepare", *selected)["data"]
    (original,) = runs("project-list", "--store", project)["runs"]
    assert original["seal"] == prepared["source_manifest_sha256"]
    assert prepared["batch"]["accepted_jobs"] == 0


def test_batch_does_not_adopt_a_foreign_folder_after_roster_commit(
    private_directory: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = private_directory / "batch.json"
    config.write_text(json.dumps(study_config("gpt-6-luna")), encoding="utf-8")
    selected = ("--config", config, "--store", project, "--run", "scores")
    unrelated = project / "unrelated.txt"
    platform = project_storage.windows if sys.platform == "win32" else project_storage
    publish = platform.rename_directory_exclusive

    def create_first(parent: int, source: str, destination: str) -> None:
        project.mkdir()
        unrelated.write_text("separately created", encoding="utf-8")
        publish(parent, source, destination)

    with monkeypatch.context() as patched:
        patched.setattr(platform, "rename_directory_exclusive", create_first)
        control("batch", "prepare", *selected, error="project_preparation_conflict")
    (pending,) = runs("project-list", "--store", project)["runs"]
    assert pending["state"] == "reserved"
    control("batch", "prepare", *selected, error="project_preparation_conflict")
    (preserved,) = runs("project-list", "--store", project)["runs"]
    assert preserved["original"] == pending["original"]
    assert preserved["state"] == "reserved"
    assert list(project.iterdir()) == [unrelated]


def test_batch_roster_interruption_preserves_validated_sources_and_original(
    private_directory: Path, project: Path
) -> None:
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    config.write_text(json.dumps(valid), encoding="utf-8")
    selected = ("--store", project, "--run", "scores")
    crash = """
import os, sys
from pathlib import Path
from judgmentllm import project_storage
from judgmentllm.cli import app
from judgmentllm.persistence import project_namespace
home = Path(sys.argv.pop(1))
project_namespace.default_base = lambda: home
project_storage._complete_reservation = lambda *args: os._exit(73)
app()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            crash,
            private_directory,
            "batch",
            "prepare",
            *selected,
            "--config",
            config,
            "--json",
        ],
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 73, (result.stdout, result.stderr)
    (pending,) = runs("project-list", "--store", project)["runs"]
    assert pending["state"] == "reserved"

    (retained,) = private_directory.glob(
        ".judgmentllm-projects/storage/.batch-stage-*/workspace/sources/config.json"
    )
    original_bytes = retained.read_bytes()
    assert b'"max_output_tokens":2048' in original_bytes
    retained.write_bytes(
        original_bytes.replace(b'"max_output_tokens":2048', b'"max_output_tokens":2047')
    )
    control(
        "batch",
        "prepare",
        *selected,
        "--config",
        config,
        error="project_authority_unavailable",
    )
    (after_tamper,) = runs("project-list", "--store", project)["runs"]
    assert after_tamper["original"] == pending["original"]
    assert after_tamper["state"] == "reserved"
    (Path(after_tamper["workspace"]) / "sources" / "config.json").write_bytes(
        original_bytes
    )

    config.write_text(
        json.dumps(valid | {"generation": {"max_output_tokens": 2047}}),
        encoding="utf-8",
    )
    control(
        "batch",
        "prepare",
        *selected,
        "--config",
        config,
        error="project_preparation_conflict",
    )
    (after_conflict,) = runs("project-list", "--store", project)["runs"]
    assert after_conflict["original"] == pending["original"]
    assert after_conflict["state"] == "reserved"

    config.write_text(json.dumps(valid), encoding="utf-8")
    prepared = control("batch", "prepare", *selected, "--config", config)["data"]
    (recovered,) = runs("project-list", "--store", project)["runs"]
    assert recovered["original"] == pending["original"]
    assert recovered["state"] == "published"
    reopened = control("batch", "status", *selected)["data"]
    assert reopened["source_manifest_sha256"] == prepared["source_manifest_sha256"]
    assert reopened["batch"]["accepted_jobs"] == 0


@pytest.mark.parametrize(
    "cut", ["compiler", "staged", "folder-before-receipt", "folder"]
)
@pytest.mark.parametrize("owner", ["cli", "rubric", "pairwise"])
def test_batch_hard_exit_recovers_its_own_stage(
    private_directory: Path, project: Path, cut: str, owner: str
) -> None:
    config = private_directory / "batch.json"
    spec = study_config("gpt-6-luna")
    config.write_text(json.dumps(spec), encoding="utf-8")
    selected = ("--store", project, "--run", "scores")
    slot = "scores" if owner == "cli" else owner
    options: list[str] = []
    if owner != "cli":
        choice = runs(
            "project-find", "--store", project, "--run", slot, "--for-batch-preparation"
        )
        options.extend(
            (
                "--reserve-project-slot",
                owner,
                "--project-selection",
                choice["selection"],
            )
        )
        if owner == "pairwise":
            options.extend(
                (
                    "--project-pairs-sha256",
                    bytes_digest(Path(spec["pairs"]["path"]).read_bytes()),
                )
            )
    crash = """
import os, sys
from pathlib import Path
from judgmentllm import batch_cli, project_storage
from judgmentllm.cli import app
from judgmentllm.persistence import project_namespace
mode = sys.argv.pop(1)
home = Path(sys.argv.pop(1))
project_namespace.default_base = lambda: home
if mode == "compiler":
    prepare = batch_cli.prepare_batch
    def cut(*args, **kwargs):
        prepare(*args, **kwargs)
        os._exit(73)
    batch_cli.prepare_batch = cut
elif mode == "staged":
    project_storage._save_reservation = lambda *args, **kwargs: os._exit(73)
elif mode == "folder-before-receipt":
    make = project_namespace.make_directory
    def cut(parent, name, *args, **kwargs):
        created = make(parent, name, *args, **kwargs)
        if created and name.startswith(".judgmentllm-stage-"):
            os._exit(73)
        return created
    project_namespace.make_directory = cut
else:
    platform = project_storage.windows if sys.platform == "win32" else project_storage
    publish = platform.rename_directory_exclusive
    def cut(*args, **kwargs):
        publish(*args, **kwargs)
        os._exit(73)
    platform.rename_directory_exclusive = cut
app()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            crash,
            cut,
            private_directory,
            "batch",
            "prepare",
            *selected,
            "--config",
            config,
            *options,
            "--json",
        ],
        capture_output=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 73, (result.stdout, result.stderr)
    before = runs("project-list", "--store", project)["runs"]
    assert len(before) == (1 if cut.startswith("folder") else 0)
    if before:
        (pending,) = private_directory.glob(
            ".judgmentllm-projects/storage/.batch-stage-*"
        )
        held = pending.with_name("held-admission")
        pending.rename(held)
        try:
            if owner == "cli":
                control(
                    "batch",
                    "prepare",
                    *selected,
                    "--config",
                    config,
                    error="project_authority_unavailable",
                )
            else:
                runs(
                    "project-reserve",
                    "--store",
                    project,
                    "--run",
                    slot,
                    "--expected-original",
                    before[0]["original"],
                    error="project_authority_unavailable",
                )
            assert runs("project-list", "--store", project)["runs"] == before
            assert not Path(before[0]["workspace"]).parent.exists()
        finally:
            held.rename(pending)
    admitted_original = None
    if owner == "cli":
        prepared = control("batch", "prepare", *selected, "--config", config)["data"]
    else:
        if before:
            location = runs(
                "project-reserve",
                "--store",
                project,
                "--run",
                slot,
                "--expected-original",
                before[0]["original"],
            )
        else:
            # A new R process repeats the read-only selection. The interrupted
            # first reservation can have initialized the private profile.
            retry = runs(
                "project-find",
                "--store",
                project,
                "--run",
                slot,
                "--for-batch-preparation",
            )
            assert retry["original"] is None
            if retry["selection"] != options[3]:
                control(
                    "batch",
                    "prepare",
                    *selected,
                    "--config",
                    config,
                    *options,
                    error="project_preparation_conflict",
                )
                options[3] = retry["selection"]
            location = control(
                "batch", "prepare", *selected, "--config", config, *options
            )["data"]
        assert location["admitted_run_id"] == "scores"
        admitted_original = location["original"]
        workspace = Path(location["workspace"])
        workspace.mkdir(mode=0o700)
        from judgmentllm.lifecycle import initialize_managed_store

        initialize_managed_store(store=workspace)
        final = ("--store", workspace, "--run", "scores")
        prepared = control("batch", "prepare", *final, "--config", config)["data"]
        reopened = control("batch", "status", *final)["data"]
        assert reopened["source_manifest_sha256"] == prepared["source_manifest_sha256"]
        assert reopened["batch"]["accepted_jobs"] == 0
    (recovered,) = runs("project-list", "--store", project)["runs"]
    if before:
        assert recovered["original"] == before[0]["original"]
    assert recovered["owner"] == owner
    if owner == "cli":
        assert recovered["state"] == "published"
        assert recovered["seal"] == prepared["source_manifest_sha256"]
    else:
        assert recovered["state"] == "reserved"
        assert recovered["original"] == admitted_original
    assert prepared["batch"]["accepted_jobs"] == 0
    assert not list(private_directory.glob(".batch-validation-v1-*"))
    assert not list(
        private_directory.glob(".judgmentllm-projects/storage/.batch-stage-*")
    )
    if cut == "folder-before-receipt":
        (unconfirmed,) = project.parent.glob(".judgmentllm-stage-*")
        assert not list(unconfirmed.iterdir())


@pytest.mark.parametrize("client", ["rubric", "pairwise"])
def test_batch_client_validates_before_acquiring_the_fresh_slot(
    private_directory: Path, project: Path, client: str
) -> None:
    config = private_directory / "batch.json"
    valid = study_config("gpt-6-luna")
    criteria = private_directory / "criteria.json"
    criterion_bytes = json.dumps({"schema_version": 1, "criteria": valid["criteria"]})
    criteria.write_text(criterion_bytes, encoding="utf-8")
    valid["criteria"] = str(criteria)
    config.write_text(
        json.dumps(valid | {"model": "gpt-6-luna-unknown"}), encoding="utf-8"
    )
    target = ("--store", project, "--run", client)
    choice = runs("project-find", *target, "--for-batch-preparation")
    assert choice["original"] is None
    options = []
    if client == "pairwise":
        options = [
            "--project-pairs-sha256",
            bytes_digest(Path(valid["pairs"]["path"]).read_bytes()),
        ]
    reserved = (
        "--store",
        project,
        "--run",
        "requested",
        "--config",
        config,
        "--reserve-project-slot",
        client,
        "--project-selection",
        choice["selection"],
        *options,
    )
    before = snapshot(private_directory)
    control("batch", "prepare", *reserved, error="unsupported_capability")
    assert snapshot(private_directory) == before
    assert not runs("project-list", "--store", project)["runs"]

    config.write_text("{malformed\n", encoding="utf-8")
    invalid_before = snapshot(private_directory)
    control("batch", "prepare", *reserved, error="validation")
    assert snapshot(private_directory) == invalid_before
    config.write_text(json.dumps(valid), encoding="utf-8")
    size_before = snapshot(private_directory)
    control(
        "batch", "prepare", *reserved, "--max-job-input-bytes", "1", error="validation"
    )
    assert snapshot(private_directory) == size_before
    oversized_id = list(reserved)
    oversized_id[oversized_id.index("requested")] = "\u00e9" * 513
    control("batch", "prepare", *oversized_id, error="validation")
    assert snapshot(private_directory) == size_before
    assert not runs("project-list", "--store", project)["runs"]

    location = control("batch", "prepare", *reserved)["data"]
    assert location["owner"] == client
    assert location["admitted_run_id"] == "requested"
    assert runs("project-find", *target, "--for-batch-preparation") == {
        "original": location["original"],
        "selection": None,
    }
    control("batch", "prepare", *reserved, error="project_preparation_conflict")
    workspace = Path(location["workspace"])
    workspace.mkdir(mode=0o700)
    from judgmentllm.lifecycle import initialize_managed_store

    initialize_managed_store(store=workspace)
    final = ("--store", workspace, "--run", "requested", "--config", config)
    (active,) = runs("project-list", "--store", project)["runs"]
    runs("project-reserve", *target, error="project_preparation_conflict")
    authored_live = live_config(private_directory)
    for store, slot in ((project, client), (workspace, "requested")):
        destination = ("--store", store, "--run", slot)
        runs("prepare-identity", *destination, error="project_preparation_conflict")
        runs(
            "prepare",
            *destination,
            "--config",
            authored_live,
            error="project_preparation_conflict",
        )
    with pytest.raises(LifecycleError, match="saved Batch preparation") as rejected:
        prepare_batch(config, store=workspace, run_id="requested")
    assert rejected.value.category == "execution"

    admission = workspace.parent / "batch-admission"
    held = admission.with_name("held-admission")
    admission.rename(held)
    try:
        runs(
            "project-reserve",
            *target,
            "--expected-original",
            location["original"],
            error="project_authority_unavailable",
        )
        control("batch", "prepare", *final, error="project_authority_unavailable")
        (observed,) = runs("project-list", "--store", project)["runs"]
        for field in ("original", "workspace", "state", "run_id", "seal"):
            assert observed[field] == active[field]
        assert not list_runs(store=workspace).runs
    finally:
        held.rename(admission)
    control(
        "batch",
        "prepare",
        "--store",
        workspace,
        "--run",
        "different",
        "--config",
        config,
        error="project_preparation_conflict",
    )
    criteria.write_text(criterion_bytes + "\n", encoding="utf-8")
    control("batch", "prepare", *final, error="project_preparation_conflict")
    criteria.write_text(criterion_bytes, encoding="utf-8")
    config.write_text(
        json.dumps(valid | {"generation": {"max_output_tokens": 2047}}),
        encoding="utf-8",
    )
    control("batch", "prepare", *final, error="project_preparation_conflict")
    config.write_text(json.dumps(valid), encoding="utf-8")
    prepared = control("batch", "prepare", *final)["data"]
    reopened = control("batch", "status", "--store", workspace, "--run", "requested")[
        "data"
    ]
    assert prepared["source_manifest_sha256"] == reopened["source_manifest_sha256"]
    assert reopened["batch"]["accepted_jobs"] == 0


@pytest.mark.parametrize("owner", ["cli", "rubric", "pairwise"])
def test_competing_fresh_batch_cannot_replace_the_winning_original(
    private_directory: Path, project: Path, owner: str
) -> None:
    valid = study_config("gpt-6-luna")
    config = private_directory / "winner.json"
    config.write_text(json.dumps(valid), encoding="utf-8")
    contender = private_directory / "contender.json"
    contender.write_text(
        json.dumps(valid | {"generation": {"max_output_tokens": 2047}}),
        encoding="utf-8",
    )
    ready = private_directory / "ready"
    proceed = private_directory / "proceed"
    selected = ("--store", project, "--run", "scores")
    options: list[str] = []
    if owner != "cli":
        choice = runs(
            "project-find",
            "--store",
            project,
            "--run",
            owner,
            "--for-batch-preparation",
        )
        assert choice["original"] is None
        options.extend(
            (
                "--reserve-project-slot",
                owner,
                "--project-selection",
                choice["selection"],
            )
        )
        if owner == "pairwise":
            schedule = Path(valid["pairs"]["path"])
            options.extend(
                ("--project-pairs-sha256", bytes_digest(schedule.read_bytes()))
            )
    child = """
import sys
from pathlib import Path
from time import monotonic, sleep
from judgmentllm import batch_cli
from judgmentllm.cli import app
from judgmentllm.persistence import project_namespace
home, ready, proceed = map(Path, sys.argv[1:4])
del sys.argv[1:4]
project_namespace.default_base = lambda: home
prepare = batch_cli.prepare_batch
def pause(*args, **kwargs):
    status = prepare(*args, **kwargs)
    ready.touch()
    deadline = monotonic() + 35
    while not proceed.exists():
        if monotonic() >= deadline:
            raise TimeoutError("no competing preparation")
        sleep(0.03)
    return status
batch_cli.prepare_batch = pause
app()
"""
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            child,
            private_directory,
            ready,
            proceed,
            "batch",
            "prepare",
            *selected,
            "--config",
            contender,
            *options,
            "--json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            deadline = monotonic() + 20
            while not ready.exists():
                assert process.poll() is None, process.communicate()
                assert monotonic() < deadline, "contender did not reach pre-commit"
                sleep(0.03)
            prepared = control(
                "batch", "prepare", *selected, "--config", config, *options
            )["data"]
            (winner,) = runs("project-list", "--store", project)["runs"]
            proceed.touch()
            stdout, stderr = process.communicate(timeout=20)
        finally:
            if process.poll() is None:
                process.kill()
    assert process.returncode == 1, (stdout, stderr)
    assert (
        json.loads(stdout)["data"]["project_storage"]["code"]
        == "project_preparation_conflict"
    )
    assert runs("project-list", "--store", project)["runs"] == [winner]
    assert winner["owner"] == owner
    if owner == "cli":
        assert winner["seal"] == prepared["source_manifest_sha256"]
    else:
        assert winner["original"] == prepared["original"]
        assert prepared["admitted_run_id"] == "scores"


def test_seal_survives_process_exit_before_project_publication(
    private_directory: Path, project: Path
) -> None:
    config = live_config(private_directory)
    selected = ("--store", project, "--run", "scores")
    prepare = (*selected, "--config", config)
    # Stop after the catalog transaction, before the registry learns its seal.
    crash = """
import os, sys
from pathlib import Path
from judgmentllm import project_runs
from judgmentllm.cli import app
from judgmentllm.persistence import project_namespace
home = Path(sys.argv.pop(1))
project_namespace.default_base = lambda: home
project_runs.publish_sealed = lambda *args: os._exit(73)
app()
"""
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            crash,
            private_directory,
            "runs",
            "prepare",
            *prepare,
            "--json",
        ],
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert child.returncode == 73, (child.stdout, child.stderr)
    (pending,) = runs("project-list", "--store", project)["runs"]
    assert pending["state"] == "reserved"
    catalog = Path(pending["workspace"]) / "catalog"
    original = runs("status", "--store", catalog, "--run", "scores")
    seal = original["generative_run"]["source_manifest_sha256"]
    runs("prepare", *prepare, "--automatic-retry", error="project_preparation_conflict")
    recovered = runs("prepare", *prepare)
    assert recovered["generative_run"] == original["generative_run"]
    (published,) = runs("project-list", "--store", project)["runs"]
    assert published["state"] == "published"
    assert published["original"] == pending["original"]
    assert published["seal"] == seal
    assert published["authority_bytes"] > 0
    # Reopening uses the staged inputs even after the researcher edits the source.
    preview = (*selected, "--expected-seal", seal, "--item-id", "001")
    exact = runs("preview", *preview)
    (entry,) = exact["requests"]
    assert exact["availability"] == "exact"
    for name in ("prompt", "payload"):
        raw = entry[name + "_text"].encode()
        assert bytes_digest(raw) == entry[name]["sha256"]
        assert len(raw) == entry[name]["byte_length"]
    source = private_directory / "inputs" / "responses.jsonl"
    source.write_text(
        '{"item_id":"001","text":"edited after sealing"}\n', encoding="utf-8"
    )
    runs("prepare", *prepare, error="project_preparation_conflict")
    assert runs("preview", *preview)["requests"] == [entry]
    runs(
        "preview",
        *selected,
        "--expected-seal",
        "0" * 64,
        "--item-id",
        "001",
        error="validation",
    )
    runs("preview", *selected, "--item-id", "absent", error="not_found")
    status = runs("status", *selected)
    assert status["usage"] == original["usage"]
    assert status["results"] == status["unresolved_submissions"] == 0
    assert status["attempts"] == original["attempts"]
    assert status["submission_certainty"] == original["submission_certainty"]


def test_bound_decisions_identity_survives_mismatched_config_and_lost_reference(
    private_directory: Path, project: Path
) -> None:
    config = private_directory / "decisions.json"
    config.write_text(
        spec_for(private_directory / "answers").model_dump_json(), encoding="utf-8"
    )
    selected = ("--store", project, "--run", "decisions")
    saved = runs("prepare-identity", *selected)["preparation_identity"]
    binding = (*selected, "--preparation-identity", saved)
    prepare = (
        *binding,
        "--config",
        config,
        "--expect-provider",
        "openai",
        "--expect-endpoint",
        "decisions",
        "--expect-config-sha256",
    )
    runs("prepare", *prepare, "a" * 64, error="validation")
    (pending,) = runs("project-list", "--store", project)["runs"]
    assert pending["state"] == "reserved"
    assert not (Path(pending["workspace"]) / "sources").exists()
    digest = bytes_digest(config.read_bytes())
    original = runs("prepare", *prepare, digest)
    seal = original["preparation"]["source_manifest_sha256"]
    (locator,) = (project / PROJECT_MARKER).iterdir()
    locator.unlink()
    runs("status", *selected, error="project_reference_missing")
    (missing,) = runs("project-list", "--store", project)["runs"]
    assert missing["state"] == "missing_reference"
    assert missing["recovery_path"] == pending["workspace"]
    restored = runs("prepare", *prepare, digest)
    assert restored["preparation"] == original["preparation"]
    assert (
        runs("project-find", *selected)["location"]["original"] == pending["original"]
    )
    proof = runs("preparation-proof", *binding)
    assert proof["source_manifest_sha256"] == seal
    assert proof["preparation_identity"] == saved
    assert runs("status", *selected)["usage"] == original["usage"]
    runs("prepare-identity", *selected, error="validation")


def test_multiple_slots_require_selection_and_reopen_the_right_catalog(
    private_directory: Path, project: Path
) -> None:
    config = live_config(private_directory)
    address = ("--store", project)
    first = (*address, "--run", "first")
    second = (*address, "--run", "second")
    runs("prepare", *first, "--config", config)
    status = control("runs", "status", *first)
    saved_directory = Path(status["artifacts"]["run_directory"])
    assert runs("storage", *address)["database_bytes"] > 0
    runs("prepare", *second, "--config", config)
    runs("storage", *address, error="project_run_selection_required")
    assert runs("storage", *second)["database_bytes"] > 0
    page = runs("list", *address, "--limit", "1")
    (one,) = page["project_runs"]
    next_page = runs("list", *address, "--limit", "1", "--cursor", page["next_cursor"])
    (two,) = next_page["project_runs"]
    assert next_page["next_cursor"] is None
    assert {one["run_id"], two["run_id"]} == {"first", "second"}
    assert one["original"] != two["original"]
    assert one["workspace"] != two["workspace"]
    assert (
        runs("status", *address, "--run", saved_directory)["generative_run"]
        == status["data"]["generative_run"]
    )
    runs(
        "status",
        "--store",
        project.parent / "other",
        "--run",
        saved_directory,
        error="validation",
    )
    runs(
        "status",
        *address,
        "--run",
        saved_directory.with_name("unknown"),
        error="project_binding_conflict",
    )


def test_detached_backup_and_explicit_retirement_do_not_replace_an_original(
    private_directory: Path, project: Path
) -> None:
    config = live_config(private_directory)
    selected = ("--store", project, "--run", "retained")
    runs("prepare", *selected, "--config", config)
    original = runs("project-find", *selected)["location"]
    identity = ("--original", original["original"], "--expected-seal")
    backup = private_directory / "backup"
    report = runs("backup", "--store", project, "--destination", backup)
    assert report["backup"]["run_count"] == 1
    assert report["backup"]["retained_bytes"] > 0
    runs("project-delete", *identity, "0" * 64, error="project_authority_unavailable")
    assert runs("project-find", *selected)["location"] == original
    runs(
        "project-delete", *identity, original["seal"], error="project_recovery_pending"
    )
    stopped = runs("cancel", *selected)
    assert not stopped["recovery_required"]
    for _ in range(2):
        assert runs("project-delete", *identity, original["seal"])["state"] == "retired"
    assert not Path(original["workspace"]).exists()
    runs("prepare", *selected, "--config", config, error="project_binding_conflict")
    runs(
        "project-renew", *identity, original["seal"], error="project_reference_retired"
    )
    assert (
        runs(
            "verify-backup",
            "--destination",
            backup,
            "--receipt-sha256",
            report["receipt_sha256"],
        )
        == report
    )
    (marker,) = (project / PROJECT_MARKER).iterdir()
    marker.unlink()
    renewed = runs("project-renew", *identity, original["seal"])
    assert renewed["state"] == "reserved"
    assert renewed["original"] != original["original"]
    assert runs("project-renew", *identity, original["seal"]) == renewed


def test_pairwise_publication_requires_both_private_receipts_and_explicit_move(
    private_directory: Path, project: Path
) -> None:
    config = live_config(private_directory, pairwise=True)
    reference = project.with_name(project.name + ".live.json")
    address = ("--store", project, "--run", "pairwise")
    reservation = runs("project-reserve", *address, "--reference", reference)
    workspace = Path(reservation["workspace"])
    catalog = workspace / "catalog"
    workspace.mkdir(mode=0o700)
    private = ("--store", catalog, "--run", "comparison")
    original = runs("prepare", *private, "--config", config)["generative_run"]
    publish = (*address, "--catalog", catalog, "--original-run", "comparison")
    locate = ("--reference", reference)
    assert runs("project-reference", *locate, "--preparing")["location"] == {
        **reservation,
        "run_id": None,
    }
    runs("project-reference", *locate, error="project_authority_unavailable")
    # The CLI checks durability of the R-owned receipts. R verifies their contents.
    receipt = Path(str(workspace) + ".live.json")
    receipt.write_text(json.dumps(original), encoding="utf-8")
    runs("project-publish", *publish, error="project_receipt_pending")
    assert not reference.exists()
    Path(str(receipt) + ".seal.json").write_text(
        json.dumps(original["source_manifest_sha256"]), encoding="utf-8"
    )
    published = runs("project-publish", *publish)
    assert runs("project-reference", *locate)["location"] == {
        **published,
        "run_id": "comparison",
    }
    assert published["seal"] == original["source_manifest_sha256"]
    assert runs("project-reserve", *address, *locate, "--existing-only") == published
    assert json.loads(reference.read_text()) == {
        "version": 1,
        "reference": reservation["original"],
    }
    new = project.rename(project.with_name("moved"))
    attach = ("--store", new, "--original", reservation["original"], "--run")
    runs("project-attach", *attach, "unrelated", error="project_binding_conflict")
    attached = runs("project-attach", *attach, "comparison")
    assert attached["workspace"] == str(workspace)
    assert attached["reference"] == str(new) + ".live.json"
    target = ("--run", "comparison", "--store", new)
    assert runs("status", *target)["generative_run"] == original
    runs("preview", *target, "--item-id", "001", error="validation")
    preview = runs("preview", *target, "--pair-uid", "pair-0001")
    assert preview["availability"] == "exact"
    assert (
        preview["requests"]
        == runs("preview", *private, "--pair-uid", "pair-0001")["requests"]
    )


def test_project_batch_preserves_presentations_and_seal_during_catalog_outage(
    private_directory: Path, project: Path
) -> None:
    from test_prepared_request_preview import _native_batch_choices  # pyright: ignore[reportPrivateUsage]

    from judgmentllm.prepared_preview import preview_prepared_request

    inputs = private_directory / "batch"
    inputs.mkdir()
    spec = _native_batch_choices(inputs)
    config = inputs / "choices.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    pairs = ("000-forward", "000-reverse")
    authored = [preview_prepared_request(config, pair_uid=uid) for uid in pairs]
    assert not project.exists()
    selected = ("--store", project, "--run", "choices")
    prepare = ("batch", "prepare", "--config", config, *selected)
    original = control(*prepare)["data"]
    assert original["batch"]["accepted_jobs"] == 0
    (saved,) = runs("project-list", "--store", project)["runs"]
    assert saved["seal"] == original["source_manifest_sha256"]
    catalog = Path(saved["workspace"]) / "catalog"
    offline = catalog.rename(catalog.with_name("offline"))
    try:
        (unavailable,) = runs("project-list", "--store", project)["runs"]
        assert unavailable["state"] == "unavailable"
        assert unavailable["original"] == saved["original"]
        control(*prepare, error="project_authority_unavailable")
        assert not catalog.exists()
    finally:
        offline.rename(catalog)
    result = control(*prepare)["data"]
    assert result["source_manifest_sha256"] == saved["seal"]
    assert result["batch"] == original["batch"]
    commitment = Path(saved["workspace"]) / "sources" / "commitment"
    held = commitment.rename(commitment.with_name("held-commitment"))
    try:
        control(*prepare, error="project_authority_unavailable")
        current = control("batch", "status", *selected)["data"]
        assert current["source_manifest_sha256"] == saved["seal"]
        assert current["batch"] == original["batch"]
        assert not commitment.exists()
    finally:
        held.rename(commitment)
    assert control(*prepare)["data"]["source_manifest_sha256"] == saved["seal"]
    for index, (uid, report) in enumerate(zip(pairs, authored, strict=True)):
        (request,) = report.requests
        preview = runs(
            "preview", *selected, "--pair-uid", uid, "--expected-seal", saved["seal"]
        )
        (member,) = preview["requests"]
        assert report.availability == preview["availability"] == "exact"
        assert member["batch_member"]["position"] == index
        assert member["tasks"][0]["pair_uid"] == uid
        assert member["prompt_text"] == request.prompt_text
        assert member["payload_text"] == request.payload_text
    runs(
        "preview",
        *selected,
        "--pair-uid",
        pairs[0],
        "--expected-seal",
        "0" * 64,
        error="validation",
    )
    copy = project.with_name("copied")
    shutil.copytree(project, copy)
    attach = ("--original", saved["original"], "--run", "choices")
    runs("project-attach", "--store", copy, *attach, error="project_binding_conflict")
    moved = project.rename(project.with_name("moved"))
    attached = runs("project-attach", "--store", moved, *attach)
    assert attached["original"] == saved["original"]
    assert attached["workspace"] == saved["workspace"]
    assert attached["seal"] == saved["seal"]
    reopened_after_move = control(
        "batch", "status", "--store", moved, "--run", "choices"
    )["data"]
    assert reopened_after_move["source_manifest_sha256"] == saved["seal"]
    assert reopened_after_move["batch"] == original["batch"]
