"""Public project commands over sealed native catalogs, without provider traffic."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_decisions_sdk import spec_for
from test_openai_lifecycle import production_spec
from typer.testing import CliRunner

from judgmentllm.cli import app
from judgmentllm.persistence import project_namespace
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
