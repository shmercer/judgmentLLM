"""Installed CLI evidence for the original SCHED1 schedule at saved-run cuts."""

from __future__ import annotations

import builtins
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_bulk_live_sdk import _console  # pyright: ignore[reportPrivateUsage]
from test_decisions_contracts import pair_spec, presentation
from test_decisions_lifecycle import native_spec
from test_decisions_processes import run_child
from typer.testing import CliRunner

from judgmentllm.cli import app
from judgmentllm.decisions import provenance
from judgmentllm.execution import execute_run
from judgmentllm.execution.exports import export_run
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.presentations import iter_presentations
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import prepare_run
from judgmentllm.preparation.decisions import presentation_index_digest
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV8,
    parse_executable_manifest,
)
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

_PROVENANCE = ("results", "provenance", "--run", "001")
_PUBLISH = ("results", "publish-decisions", "--run", "001")
_ORIGINAL = ["001", "002"]


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _prepare(root: Path, capture: str = "full") -> tuple[Path, Path]:
    spec = pair_spec(root, maximum=2)
    spec = spec.model_copy(
        update={
            "capture": capture,
            "execution": spec.execution.model_copy(update={"concurrency": 1}),
        }
    )
    config = root / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    with prepare_run(config, store=root / "store", run_id="001") as prepared:
        directory = prepared.store.root
    return config, directory


def _read_cut(
    root: Path, directory: Path
) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    response = _console(root, *_PROVENANCE, "--include-occurrences")
    report = response["data"]
    bundle = report["manifest"]
    path = Path(report["manifest_path"])
    assert json.loads(path.read_bytes()) == bundle
    assert response["run_id"] == bundle["run_id"] == "001"
    assert report["bundle_id"] == bundle["bundle_id"]
    assert (
        report["provenance_report_version"]
        == bundle["provenance_manifest_version"]
        == 5
    )
    assert bundle["physical_row_version"] == bundle["question_row_version"] == 1
    assert (
        bundle["source_manifest_sha256"]
        == sha256((directory / "manifest.json").read_bytes()).hexdigest()
    )
    files: dict[str, Path] = {}
    for file in bundle["files"]:
        identity = file["artifact"]
        companion = directory / identity["relative_path"]
        raw = companion.read_bytes()
        assert (len(raw), sha256(raw).hexdigest(), len(raw.splitlines())) == (
            identity["byte_length"],
            identity["sha256"],
            file["rows"] + int(file["name"].endswith(".csv")),
        )
        files[file["name"]] = companion
    assert tuple(files) == (
        "questions.jsonl",
        "questions.csv",
        "physical.jsonl",
        "physical.csv",
        "occurrences.jsonl",
    )
    return bundle, path, files


def _check_schedule(files: dict[str, Path]) -> list[dict[str, Any]]:
    occurrences = _lines(files["occurrences.jsonl"])
    questions = _lines(files["questions.jsonl"])
    physical = _lines(files["physical.jsonl"])
    originals = [row for row in questions if row["parent_commitment_sha256"] is None]
    assert len(occurrences) == len(originals) == 12
    assert len({row["task_id"] for row in occurrences}) == 12
    assert len({row["pair"]["pair_uid"] for row in occurrences}) == 12
    assert len({row["identity"]["attempt_id"] for row in occurrences}) == 8
    for index, (occurrence, question) in enumerate(
        zip(occurrences, originals, strict=True)
    ):
        pair = occurrence["pair"]
        presentation, criterion = divmod(index, 3)
        repetition, reversal = divmod(presentation, 2)
        trait = f"{criterion + 1:02d}"
        assert occurrence["occurrence_version"] == 1
        assert occurrence["identity"] == question["identity"]
        assert sum(row["identity"] == occurrence["identity"] for row in physical) == 1
        assert (
            occurrence["source_presentation_id"]
            == question["source_presentation_id"]
            == "comparison-001"
        )
        assert occurrence["presentation_id"] == question["presentation_id"]
        assert occurrence["task_id"] == question["question"]["task_id"]
        assert occurrence["question_key"] == question["question"]["key"]
        assert pair == question["question"]["pair"]
        assert pair["pair_id"] == "pair-001"
        assert (
            pair["trait_id"] == trait
            and pair["source_pair_uid"] == f"criterion-{trait}"
        )
        assert (pair["repetition_index"], pair["is_reversal"]) == (
            repetition,
            bool(reversal),
        )
        assert pair["original_order"] == _ORIGINAL
        assert pair["presented_order"] == (_ORIGINAL if reversal else _ORIGINAL[::-1])
    assert len({row["presentation_id"] for row in occurrences}) == 4
    assert len({row["pair"]["reversal_group"] for row in occurrences}) == 2
    return occurrences


def _check_cuts(root: Path, capture: str) -> tuple[Path, Path, Path]:
    config, directory = _prepare(root, capture)
    legacy = _console(root, *_PROVENANCE)["data"]["manifest"]
    empty, empty_path, empty_files = _read_cut(root, directory)
    assert legacy["provenance_manifest_version"] == 1
    assert legacy["bundle_id"] != empty["bundle_id"]
    assert legacy["files"] == empty["files"][:4]
    for key in ("source_manifest_sha256", "event_high_water_mark", "totals"):
        assert legacy[key] == empty[key]
    assert empty["result_high_water_mark"] == empty["usage_high_water_mark"] == 0
    assert empty["totals"]["known_invocations"] == 0
    assert all(row["status"] is None for row in _lines(empty_files["questions.jsonl"]))
    assert all(
        row["state"] == "prepared" for row in _lines(empty_files["physical.jsonl"])
    )
    original_schedule = _check_schedule(empty_files)
    empty_bytes = empty_path.read_bytes()

    # The child exits immediately after a physical response's named outcomes commit.
    child = run_child(root / "store", config, "after_result")
    assert child.returncode == 73, (child.stdout, child.stderr)
    partial, _, partial_files = _read_cut(root, directory)
    assert (
        partial["result_high_water_mark"] == 2 and partial["usage_high_water_mark"] == 1
    )
    assert partial["totals"]["known_invocations"] == 1
    assert sorted(
        row["status"]
        for row in _lines(partial_files["questions.jsonl"])
        if row["status"]
    ) == ["complete", "refused"]
    assert _check_schedule(partial_files) == original_schedule

    retry = run_child(root / "store", config, mode="retry")
    assert retry.returncode == 0, (retry.stdout, retry.stderr)
    retry_attempt = json.loads(retry.stdout)["attempt_id"]
    for name in ("run.json", "responses.jsonl", "presentations.jsonl"):
        (root / name).unlink()
    latest, latest_path, latest_files = _read_cut(root, directory)
    assert _read_cut(root, directory)[0] == latest
    assert empty_path.read_bytes() == empty_bytes
    assert (
        empty_files["occurrences.jsonl"]
        == partial_files["occurrences.jsonl"]
        == latest_files["occurrences.jsonl"]
    )
    assert len({empty["bundle_id"], partial["bundle_id"], latest["bundle_id"]}) == 3
    assert latest["event_high_water_mark"] > partial["event_high_water_mark"]
    assert latest["result_high_water_mark"] == partial["result_high_water_mark"]
    assert latest["usage_high_water_mark"] == partial["usage_high_water_mark"]
    assert latest["totals"] == partial["totals"]
    status = _console(root, "runs", "status", "--run", "001")["data"]
    assert Path(status["decisions"]["provenance_manifest"]) == latest_path

    questions = _lines(latest_files["questions.jsonl"])
    (retry_row,) = [
        row for row in questions if row["identity"]["attempt_id"] == retry_attempt
    ]
    (original,) = [
        row
        for row in original_schedule
        if row["task_id"] == retry_row["question"]["task_id"]
    ]
    assert retry_row["parent_commitment_sha256"] is not None
    assert retry_row["identity"]["request_uid"] == original["identity"]["request_uid"]
    assert retry_row["question"]["key"] == original["question_key"]
    assert retry_row["question"]["pair"] == original["pair"]
    assert retry_attempt != original["identity"]["attempt_id"]
    assert retry_row["normalized_result_sha256"] is None

    export = _console(
        root,
        "results",
        "export",
        "--run",
        "001",
        "--high-water-mark",
        str(latest["result_high_water_mark"]),
    )
    result_path = Path(export["data"]["files"][0]["path"])
    results = _lines(result_path)
    for result in results:
        (row,) = [
            q
            for q in questions
            if q["question"]["task_id"] == result["task_id"]
            and q["identity"]["attempt_id"] == result["attempt_id"]
        ]
        record = json.dumps(
            [1, "normalized-result", result],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        assert sha256(record).hexdigest() == row["normalized_result_sha256"]
    (complete,) = [row for row in results if row["status"] == "complete"]
    assert complete["winner_id"] == complete["presented_order"][1] == "001"
    assert (complete["p_left"], complete["p_right"], complete["confidence"]) == (
        0.8,
        0.2,
        0.8,
    )
    return empty_path, latest_path, result_path


def test_installed_decisions_occurrence_cuts(tmp_path: Path) -> None:
    _check_cuts(tmp_path, "full")


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.parametrize("cache", ["current", "occurrences", "physical"])
def test_fresh_comparative_handoff_checks_cached_companions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: str
) -> None:
    _prepare(tmp_path, "minimal")
    store = tmp_path / "store"
    occurrences = provenance._occurrence_rows  # pyright: ignore[reportPrivateUsage]
    physical = provenance.physical_rows

    def reversed_schedule(
        repository: Repository,
        manifest: ExecutableRunManifestV8,
        artifacts: ArtifactStore,
    ) -> Iterator[provenance.DecisionsOccurrenceV1]:
        yield from reversed(list(occurrences(repository, manifest, artifacts)))

    def different_physical_state(
        repository: Repository,
        manifest: ExecutableRunManifestV8,
        usage_high: int,
        *,
        event_cut: int | None = None,
        require_retained_metadata: bool = False,
    ) -> Iterator[provenance.PhysicalProvenanceV1]:
        rows = physical(
            repository,
            manifest,
            usage_high,
            event_cut=event_cut,
            require_retained_metadata=require_retained_metadata,
        )
        yield next(rows).model_copy(update={"state": "resolved"})
        yield from rows

    # The fixture publisher sees a different projection at the same cursor.
    # Reordering or changing a state keeps the companion counts unchanged.
    with monkeypatch.context() as patch:
        if cache == "occurrences":
            patch.setattr(provenance, "_occurrence_rows", reversed_schedule)
        elif cache == "physical":
            patch.setattr(provenance, "physical_rows", different_physical_state)
        cached = provenance.export_decisions_provenance(
            "001", store=store, include_occurrences=True
        )
    reference = Path(cached.manifest_path)
    original = reference.read_bytes()
    reply = CliRunner().invoke(app, [*_PUBLISH, "--store", str(store), "--json"])
    envelope = json.loads(reply.stdout)
    if cache == "current":
        assert reply.exit_code == 0, reply.output
        assert envelope["data"]["handoff_version"] == 2
    else:
        assert isinstance(reply.exception, SystemExit)
        assert envelope["error"]["category"] == "execution"
        assert not envelope.get("artifacts")
        with Repository(store) as repository:
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM exports"
                ).fetchone()[0]
                == 0
            )
    assert reference.read_bytes() == original


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.parametrize(
    "boundary", ["reference", "companion", "export", "metadata_limit", "export_length"]
)
def test_comparative_publication_rejects_invalid_files_before_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    _, directory = _prepare(tmp_path, "minimal")
    store = tmp_path / "store"
    cached = provenance.export_decisions_provenance(
        "001", store=store, include_occurrences=True
    )
    if boundary == "companion":
        companion = cached.manifest.files[2].artifact
        assert companion.relative_path is not None
        path = directory / companion.relative_path
    elif boundary in ("export", "export_length"):
        path = Path(export_run("001", store=store).artifact_path)
    else:
        path = Path(cached.manifest_path)
    path.unlink()
    if boundary == "metadata_limit":
        with path.open("wb") as stream:
            stream.truncate(1_048_577)
    elif boundary == "export_length":
        path.write_bytes(b"\n")
    else:
        path.mkdir()

    _guard_content_open(monkeypatch, path)
    reply = CliRunner().invoke(app, [*_PUBLISH, "--store", str(store), "--json"])
    assert isinstance(reply.exception, SystemExit)
    envelope = json.loads(reply.stdout)
    assert envelope["error"]["category"] == "execution"
    assert not envelope.get("artifacts")


def _guard_content_open(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    def guard_open(open_file: Any) -> Any:
        def guarded(file: Any, *args: Any, **kwargs: Any) -> Any:
            assert not isinstance(file, (str, Path)) or Path(file) != path, (
                "publication opened the file before rejecting its metadata"
            )
            return open_file(file, *args, **kwargs)

        return guarded

    monkeypatch.setattr(builtins, "open", guard_open(builtins.open))
    monkeypatch.setattr(io, "open", guard_open(io.open))


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family, location",
    [
        ("transports", "reference"),
        ("transports", "object"),
        ("transports", "oversized"),
        ("acknowledgments", "reference"),
        ("acknowledgments", "object"),
        ("decisions-outcomes", "reference"),
        ("decisions-outcomes", "object"),
        ("evidence", "reference"),
        ("receipts", "object"),
    ],
)
async def test_republishing_comparative_cut_rejects_unexpected_receipt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, location: str
) -> None:
    _, directory = _prepare(tmp_path, "minimal")
    store = tmp_path / "store"
    await execute_run(
        "001", store=store, adapter=MockDecisionsAdapter(store / "mock-service.sqlite3")
    )
    runner = CliRunner()
    options = ["--store", str(store), "--json"]
    published = runner.invoke(app, [*_PUBLISH, *options])
    assert published.exit_code == 0, published.output
    report = json.loads(published.stdout)
    assert report["data"]["handoff_version"] == 2

    path = sorted((directory / family).glob("*.json"))[0]
    if location == "object":
        digest = sha256(path.read_bytes()).hexdigest()
        path = directory / "objects" / digest[:2] / digest
    path.unlink()
    if location == "oversized":
        with path.open("wb") as stream:
            stream.truncate(1_048_577)
    else:
        path.mkdir()
    _guard_content_open(monkeypatch, path)

    failed = runner.invoke(app, [*_PUBLISH, *options])
    assert failed.exit_code != 0
    envelope = json.loads(failed.stdout)
    assert envelope["error"]["category"] == "execution"
    assert not envelope.get("artifacts")

    reopened = runner.invoke(
        app,
        [
            "results",
            "open-decisions",
            "--run",
            "001",
            *options,
            "--handoff-sha256",
            report["data"]["handoff_sha256"],
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert json.loads(reopened.stdout)["artifacts"] == report["artifacts"]


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
def test_installed_comparative_handoff_reopens_saved_cuts(tmp_path: Path) -> None:
    config, directory = _prepare(tmp_path, "minimal")
    store = tmp_path / "store"

    def publish(mark: int, usage: int) -> tuple[str, dict[str, Any], dict[str, Path]]:
        report = _console(tmp_path, "results", "publish-decisions", "--run", "001")
        path = Path(report["artifacts"]["handoff"])
        digest = report["data"]["handoff_sha256"]
        receipt = json.loads(path.read_bytes())
        assert report["data"]["handoff_version"] == receipt["handoff_version"] == 2
        assert sha256(path.read_bytes()).hexdigest() == digest
        assert receipt["run_id"] == "001"
        assert (
            receipt["source_manifest_sha256"]
            == sha256((directory / "manifest.json").read_bytes()).hexdigest()
        )
        assert receipt["result_high_water_mark"] == receipt["result_rows"] == mark
        assert receipt["usage_high_water_mark"] == usage
        bundle_path = directory / receipt["provenance_manifest"]["relative_path"]
        bundle = json.loads(bundle_path.read_bytes())
        assert bundle["provenance_manifest_version"] == 5
        for field in (
            "bundle_id",
            "run_id",
            "source_manifest_sha256",
            "result_high_water_mark",
            "usage_high_water_mark",
            "event_high_water_mark",
        ):
            assert receipt[field] == bundle[field]
        files = {
            file["name"]: directory / file["artifact"]["relative_path"]
            for file in bundle["files"]
        }
        files["bundle"] = bundle_path
        files["results"] = directory / receipt["results"]["relative_path"]
        physical = _lines(files["physical.jsonl"])
        assert sum(row["selected_usage"] is not None for row in physical) == usage
        assert len(_lines(files["results"])) == mark
        return digest, receipt, files

    def reopen(digest: str, run: str = "001", *, ok: bool = True) -> dict[str, Any]:
        report = _console(
            tmp_path,
            "results",
            "open-decisions",
            "--run",
            run,
            "--handoff-sha256",
            digest,
            ok=ok,
        )
        if not ok:
            assert report["status"] == "error" and not report.get("artifacts")
        return report

    zero, _, zero_files = publish(0, 0)
    schedule = _check_schedule(zero_files)
    child = run_child(store, config, "after_result")
    assert child.returncode == 73, child.stderr
    partial, partial_receipt, partial_files = publish(2, 1)
    assert _check_schedule(partial_files) == schedule
    assert {row["status"] for row in _lines(partial_files["results"])} == {
        "complete",
        "refused",
    }

    resumed = run_child(store, config)
    assert resumed.returncode == 0, resumed.stderr
    complete, complete_receipt, complete_files = publish(12, 8)
    assert _check_schedule(complete_files) == schedule
    assert len({zero, partial, complete}) == 3
    assert len((store / "receiver.jsonl").read_bytes().splitlines()) == 8

    artifacts = ArtifactStore(directory, create=False)
    inconsistent = [
        {"source_manifest_sha256": "f" * 64},
        {"run_id": "002"},
        {"event_high_water_mark": complete_receipt["event_high_water_mark"]},
        {"provenance_manifest": complete_receipt["provenance_manifest"]},
        {"results": complete_receipt["results"]},
    ]
    invalid = [
        artifacts.put(
            canonical_bytes({**partial_receipt, **change}), "application/json"
        ).sha256
        for change in inconsistent
    ]
    for name in ("run.json", "responses.jsonl", "presentations.jsonl"):
        (tmp_path / name).unlink()
    before = snapshot(store)
    paths = [store, *store.rglob("*")]
    modes = [path.stat().st_mode for path in paths]
    try:
        for path in reversed(paths):
            path.chmod(0o500 if path.is_dir() else 0o400)
        if os.geteuid() != 0:
            assert not os.access(store, os.W_OK)
        for digest in (zero, partial, complete):
            report = reopen(digest)
            assert report["data"]["handoff_sha256"] == digest
            assert report["data"]["handoff_version"] == 2
        for digest in (*invalid, "0" * 64):
            reopen(digest, ok=False)
        reopen(partial, "002", ok=False)
        # --bundle-id remains the native Batch selector.
        _console(
            tmp_path,
            *_PROVENANCE,
            "--bundle-id",
            partial_receipt["bundle_id"],
            ok=False,
        )
        assert snapshot(store) == before
    finally:
        for path, mode in zip(paths, modes, strict=True):
            path.chmod(mode)

    receipt_path = directory / "objects" / partial[:2] / partial
    seal = partial_receipt["source_manifest_sha256"]
    for path in (
        receipt_path,
        directory / "manifest.json",
        directory / "objects" / seal[:2] / seal,
        *partial_files.values(),
        directory / "decisions-provenance" / f"{partial_receipt['bundle_id']}.json",
    ):
        raw = path.read_bytes()
        path.write_bytes(raw + b"corrupt")
        try:
            reopen(partial, ok=False)
            assert path.read_bytes() == raw + b"corrupt"
        finally:
            path.write_bytes(raw)
    occurrence_path = partial_files["occurrences.jsonl"]
    detached = tmp_path / "detached-occurrences.jsonl"
    occurrence_path.rename(detached)
    try:
        reopen(partial, ok=False)
        assert not occurrence_path.exists()
    finally:
        detached.rename(occurrence_path)
    assert snapshot(store) == before


_OFFLINE_HANDOFF_GUARD = """
import os
import sys
from pathlib import Path

source = Path(os.environ["CHECK_SOURCE"])
sqlite_uri = (source / "registry.sqlite3").as_uri() + "?mode=ro"
allow_sqlite = os.environ.get("ALLOW_SQLITE") == "1"
occupy = os.environ.get("OCCUPY_DESTINATION")
fail_sync = os.environ.get("FAIL_DESTINATION_SYNC")
gate = os.environ.get("PUBLICATION_GATE")
deny_staging = os.environ.get("DENY_STAGING") == "1"

def forbid(*args, **kwargs):
    os._exit(91)

def audit(event, args):
    if event == "os.mkdir" and deny_staging and Path(args[0]).name.startswith(".decisions-cut-"):
        forbid()
    if event == "sqlite3.connect":
        if not allow_sqlite or args[0] != sqlite_uri:
            forbid()
        if occupy:
            Path(occupy).mkdir()
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        forbid()
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0]).resolve()
        flags = args[2]
        if path.parent == source and path.name.startswith("registry.sqlite3"):
            forbid()
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if path.is_relative_to(source) or path.name.startswith("registry.sqlite3"):
                forbid()

sys.addaudithook(audit)
from judgmentllm import _auth
_auth._resolve_credentials = _auth._inspect_credentials = forbid

if gate:
    import time
    from judgmentllm.decisions import handoff

    project = handoff.project_comparative_provenance
    def awaiting_projection(repository, *args, **kwargs):
        assert repository.connection.in_transaction
        assert repository.connection.execute("PRAGMA query_only").fetchone()[0] == 1
        bundle = (
            project(repository, *args, **kwargs)
            if os.environ.get("PUBLICATION_AFTER_PROJECTION") == "1"
            else None
        )
        Path(gate + ".ready").touch()
        deadline = time.monotonic() + 12
        release = Path(gate + ".release")
        while not release.exists():
            if time.monotonic() > deadline:
                raise AssertionError("publication fixture was not released")
            time.sleep(0.01)
        if release.read_text() == "interrupt":
            raise KeyboardInterrupt
        return bundle if bundle is not None else project(repository, *args, **kwargs)
    handoff.project_comparative_provenance = awaiting_projection

if fail_sync:
    destination = Path(fail_sync)
    fsync = os.fsync
    def checked_fsync(fd):
        if destination.exists() and os.path.samestat(os.fstat(fd), destination.parent.stat()):
            raise OSError("synthetic failure confirming destination durability")
        fsync(fd)
    os.fsync = checked_fsync
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
@pytest.mark.parametrize(
    "committed", [False, True], ids=["unregistered-file", "committed-forwarding"]
)
def test_installed_separate_publication_reads_committed_forwarding(
    tmp_path: Path, committed: bool
) -> None:
    config, directory = _prepare(tmp_path, "minimal")
    store = tmp_path / "store"
    output = tmp_path / "exports"
    output.mkdir(mode=0o700)
    child = run_child(
        store,
        config,
        "after_decisions_invocation_registration"
        if committed
        else "after_decisions_invocation_receipt",
        "uncertain",
    )
    assert child.returncode == 73, child.stderr
    (reference,) = (directory / "decisions-invocations").glob("*.json")
    raw = reference.read_bytes()
    fact = json.loads(raw)
    digest = sha256(raw).hexdigest()
    retained = directory / "objects" / digest[:2] / digest
    assert retained.read_bytes() == raw
    submission_id = fact["identity"]["submission_id"]
    receiver = store / "receiver.jsonl"
    sent = receiver.read_bytes()
    assert len(sent.splitlines()) == 1
    selected = snapshot(directory)

    (tmp_path / "sitecustomize.py").write_text(_OFFLINE_HANDOFF_GUARD, encoding="utf-8")

    def publish(name: str, *, ok: bool = True) -> dict[str, Any]:
        child = subprocess.run(
            [
                str(Path(sys.executable).with_name("judgmentllm")),
                *_PUBLISH,
                "--store",
                str(store),
                "--destination",
                str(output / name),
                "--source-quiescent",
                "--json",
            ],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "CHECK_SOURCE": str(store),
                "PYTHONPATH": str(tmp_path),
                "PYTHONDONTWRITEBYTECODE": "1",
                "ALLOW_SQLITE": "1",
                "DENY_STAGING": str(int(not ok)),
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert child.returncode != 91, "CLI crossed the source or staging boundary"
        assert "Error in sitecustomize" not in child.stderr
        assert (child.returncode == 0) is ok, (child.stdout, child.stderr)
        response = json.loads(child.stdout)
        if not ok:
            assert not response.get("artifacts")
        assert (output / name).exists() is ok
        assert not list(output.glob(".decisions-cut-*"))
        assert receiver.read_bytes() == sent
        return response

    def projected(name: str) -> dict[str, Any]:
        report = publish(name)
        receipt = json.loads(Path(report["artifacts"]["handoff"]).read_bytes())
        assert (
            receipt["result_high_water_mark"] == receipt["usage_high_water_mark"] == 0
        )
        files = (output / name).glob("decisions-provenance/*.json")
        (bundle_path,) = files
        manifest = json.loads(bundle_path.read_bytes())
        physical = next(
            file for file in manifest["files"] if file["name"] == "physical.jsonl"
        )
        (row,) = [
            row
            for row in _lines(output / name / physical["artifact"]["relative_path"])
            if row["identity"]["submission_id"] == submission_id
        ]
        assert row["identity"] == fact["identity"]
        assert row["state"] == "submitting"
        return row

    if not committed:
        row = projected("unregistered")
        assert row["invocation_evidence"] == "unknown"
        assert row["usage_selection"] == "unavailable"
        assert row["selected_usage"] is None
        assert snapshot(directory) == selected
        return

    refusal = publish("ahead", ok=False)
    assert refusal["error"]["category"] == "execution"

    # Reacquiring and releasing the idle run advances its ordinary event
    # mark without reconciling, sending, or changing the submission state.
    with Repository(store) as repository:
        with ExecutorOwnership(repository, "001"):
            pass
        assert repository.get_submission("001", submission_id).state == "submitting"
        registration, event_cut = repository.connection.execute(
            "SELECT max(CASE WHEN kind='artifact_registered' AND entity_id=? THEN event_seq END), "
            "max(CASE WHEN kind!='artifact_registered' THEN event_seq END) "
            "FROM events WHERE run_id=?",
            (digest, "001"),
        ).fetchone()
        assert 0 < registration < event_cut
    refusal = publish("divergent", ok=False)["error"]
    assert refusal["category"] == "execution" and refusal["retryable"]
    assert "in-store V5 cut" in refusal["message"]
    assert "runs status" in refusal["message"]

    for path in (reference, retained):
        detached = tmp_path / "detached"
        path.rename(detached)
        try:
            refusal = publish("missing", ok=False)
            assert refusal["error"]["category"] == "execution"
        finally:
            detached.rename(path)
    assert snapshot(directory) == selected
    bundle, _, files = _read_cut(tmp_path, directory)
    assert bundle["event_high_water_mark"] == event_cut
    (in_store,) = [
        entry
        for entry in _lines(files["physical.jsonl"])
        if entry["identity"]["submission_id"] == submission_id
    ]
    assert in_store["state"] == "submitting"
    assert in_store["invocation_evidence"] == "unknown"
    assert in_store["selected_usage"] is None
    assert receiver.read_bytes() == sent


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
def test_installed_separate_comparative_handoff(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip(
            "a privilege-bypassing process cannot exercise read-only source permissions"
        )
    config, directory = _prepare(tmp_path, "minimal")
    store = tmp_path / "store"
    with prepare_run(config, store=store, run_id="unrelated"):
        pass
    output = tmp_path / "exports"
    output.mkdir(mode=0o700)
    (tmp_path / "sitecustomize.py").write_text(_OFFLINE_HANDOFF_GUARD, encoding="utf-8")
    seal = sha256((directory / "manifest.json").read_bytes()).hexdigest()

    def call(
        command: str,
        destination: Path,
        *options: str,
        source: Path = store,
        ok: bool = True,
        occupy: bool = False,
        fail_sync: bool = False,
        freeze: bool | None = None,
        attest: bool = True,
        allow_sqlite: bool = False,
        coordinate: Callable[[], None] | None = None,
        after_projection: bool = False,
        interrupt: bool = False,
        compare_source: bool = True,
    ) -> dict[str, Any]:
        publishing = command == "publish-decisions"
        freeze = not publishing if freeze is None else freeze

        def stable_entry(path: Path) -> bool:
            return not publishing or path not in {
                source,
                source / "registry.sqlite3-wal",
                source / "registry.sqlite3-shm",
            }

        def source_bytes() -> dict[str, str]:
            return {
                name: digest
                for name, digest in snapshot(source).items()
                if stable_entry(source / name)
            }

        before = source_bytes() if compare_source else {}
        paths = [source, *source.rglob("*")]
        modes = [path.stat().st_mode for path in paths]
        try:
            if freeze:
                for path in reversed(paths):
                    path.chmod(0o500 if path.is_dir() else 0o400)
                assert not os.access(source, os.W_OK)
            before_entries = {
                path: (path.stat().st_mtime_ns, path.stat().st_ctime_ns)
                for path in paths
                if stable_entry(path) and compare_source
            }
            quiescent = (
                ("--source-quiescent",)
                if attest and command == "publish-decisions"
                else ()
            )
            # Retrying the same destination after interruption needs fresh latches.
            gate = tmp_path / (
                destination.name + (".interrupt" if interrupt else "") + ".gate"
            )

            def invoke() -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        str(Path(sys.executable).with_name("judgmentllm")),
                        "results",
                        command,
                        "--run",
                        "001",
                        "--store",
                        str(source),
                        "--destination",
                        str(destination),
                        "--json",
                        *quiescent,
                        *options,
                    ],
                    cwd=tmp_path,
                    env={
                        "HOME": str(tmp_path),
                        "TMPDIR": str(source),
                        "CHECK_SOURCE": str(source),
                        "PYTHONPATH": str(tmp_path),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "ALLOW_SQLITE": str(int(allow_sqlite)),
                    }
                    | ({"OCCUPY_DESTINATION": str(destination)} if occupy else {})
                    | ({"FAIL_DESTINATION_SYNC": str(destination)} if fail_sync else {})
                    | (
                        {"PUBLICATION_GATE": str(gate)}
                        if coordinate is not None
                        else {}
                    )
                    | (
                        {"PUBLICATION_AFTER_PROJECTION": "1"}
                        if after_projection
                        else {}
                    ),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

            if coordinate is None:
                child = invoke()
            else:
                ready = gate.with_suffix(".gate.ready")
                release = gate.with_suffix(".gate.release")
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(invoke)
                    try:
                        deadline = time.monotonic() + 12
                        while not ready.exists():
                            if future.done() or time.monotonic() > deadline:
                                pytest.fail(
                                    "CLI did not reach the publication read cut"
                                )
                            time.sleep(0.01)
                        coordinate()
                    finally:
                        release.write_text("interrupt" if interrupt else "continue")
                    child = future.result(timeout=30)
            assert child.returncode != 91, "CLI crossed the offline read boundary"
            assert "Error in sitecustomize" not in child.stderr
            assert (child.returncode == 0) is ok, (child.stdout, child.stderr)
            if interrupt:
                assert child.returncode == 130
            if compare_source:
                assert source_bytes() == before
                assert {path for path in source.rglob("*") if stable_entry(path)} == {
                    path for path in paths[1:] if stable_entry(path)
                }
            assert all(
                (path.stat().st_mtime_ns, path.stat().st_ctime_ns) == times
                for path, times in before_entries.items()
            )
        finally:
            if freeze:
                for path, mode in zip(paths, modes, strict=True):
                    path.chmod(mode)
        report = json.loads(child.stdout)
        if not ok:
            assert report["status"] == "error" and not report.get("artifacts")
        return report

    def publish(
        name: str,
        mark: int,
        usage: int,
        *,
        coordinate: Callable[[], None] | None = None,
    ) -> tuple[str, dict[str, Any], dict[str, Path]]:
        destination = output / name
        report = call(
            "publish-decisions",
            destination,
            allow_sqlite=True,
            coordinate=coordinate,
            compare_source=coordinate is None,
        )
        path = Path(report["artifacts"]["handoff"])
        digest = report["data"]["handoff_sha256"]
        assert path == destination / "objects" / digest[:2] / digest
        assert sha256(path.read_bytes()).hexdigest() == digest
        assert (destination / "handoff.json").read_bytes() == path.read_bytes()
        receipt = json.loads(path.read_bytes())
        assert receipt["handoff_version"] == report["data"]["handoff_version"] == 2
        assert receipt["run_id"] == "001" and receipt["source_manifest_sha256"] == seal

        def verify(descriptor: dict[str, Any]) -> Path:
            retained = destination / descriptor["relative_path"]
            content = retained.read_bytes()
            assert (sha256(content).hexdigest(), len(content)) == (
                descriptor["sha256"],
                descriptor["byte_length"],
            )
            return retained

        bundle_path = verify(receipt["provenance_manifest"])
        bundle = json.loads(bundle_path.read_bytes())
        assert bundle["provenance_manifest_version"] == 5
        assert all(
            bundle[field] == receipt[field]
            for field in (
                "run_id",
                "source_manifest_sha256",
                "bundle_id",
                "result_high_water_mark",
                "usage_high_water_mark",
                "event_high_water_mark",
            )
        )
        files = {file["name"]: verify(file["artifact"]) for file in bundle["files"]}
        files["results"] = verify(receipt["results"])
        assert receipt["result_high_water_mark"] == receipt["result_rows"] == mark
        assert receipt["usage_high_water_mark"] == usage
        assert len(_lines(files["results"])) == mark
        assert (
            sum(
                row["selected_usage"] is not None
                for row in _lines(files["physical.jsonl"])
            )
            == usage
        )
        assert set(snapshot(destination)) == {
            str(file.relative_to(destination))
            for file in (*files.values(), path, bundle_path)
        } | {
            f"objects/{seal[:2]}/{seal}",
            f"decisions-provenance/{bundle['bundle_id']}.json",
            "handoff.json",
        }
        assert destination.stat().st_mode & 0o077 == 0
        return digest, receipt, files

    blocked = call("publish-decisions", output / "ineligible", ok=False, attest=False)
    assert blocked["error"]["category"] == "validation"
    assert not list(output.iterdir())

    # An ordinary query can leave an empty WAL after all connections close.
    _console(tmp_path, "runs", "status", "--run", "001")
    wal = store / "registry.sqlite3-wal"
    assert wal.stat().st_size == 0
    zero, zero_receipt, zero_files = publish("zero", 0, 0)
    schedule = _check_schedule(zero_files)

    child = run_child(store, config, "after_result")
    assert child.returncode == 73, child.stderr
    assert wal.stat().st_size > 0
    partial, partial_receipt, partial_files = publish("partial", 2, 1)
    child = run_child(store, config)
    assert child.returncode == 0, child.stderr

    with Repository(store) as writer, ExecutorOwnership(writer, "001"):
        busy = call(
            "publish-decisions", output / "busy", ok=False, compare_source=False
        )
        assert (
            busy["error"]["retryable"]
            and "source run is busy" in busy["error"]["message"]
        )
    assert not (output / "busy").exists()

    call(
        "publish-decisions",
        output / "complete",
        allow_sqlite=True,
        coordinate=lambda: None,
        interrupt=True,
        ok=False,
    )
    assert not (output / "complete").exists()
    assert not list(output.glob(".decisions-cut-*"))

    selected = snapshot(directory)

    with Repository(store) as writer:
        # Seed uncheckpointed frames before the publisher pins its snapshot.
        # The idle writer keeps the WAL open without holding a read transaction.
        with ExecutorOwnership(writer, "unrelated"):
            pass
        assert wal.stat().st_size > 0
        assert not writer.connection.in_transaction

        def publish_unrelated_preparation() -> None:
            with prepare_run(config, store=store, run_id="concurrent"):
                pass
            busy, total, copied = writer.connection.execute(
                "PRAGMA wal_checkpoint(PASSIVE)"
            ).fetchone()
            assert busy == 0 and 0 < copied < total

        complete, complete_receipt, complete_files = publish(
            "complete",
            12,
            8,
            coordinate=publish_unrelated_preparation,
        )
        busy, total, copied = writer.connection.execute(
            "PRAGMA wal_checkpoint(PASSIVE)"
        ).fetchone()
        assert busy == 0 and 0 < copied == total
    assert snapshot(directory) == selected

    acknowledgment = next((directory / "acknowledgments").glob("*.json"))
    detached_acknowledgment = tmp_path / "detached-acknowledgment"

    def move_acknowledgment() -> None:
        acknowledgment.rename(detached_acknowledgment)

    try:
        refused = call(
            "publish-decisions",
            output / "changed",
            allow_sqlite=True,
            ok=False,
            coordinate=move_acknowledgment,
            after_projection=True,
            compare_source=False,
        )
        assert refused["error"]["category"] == "execution"
        assert "artifact names changed" in refused["error"]["message"]
        assert not (output / "changed").exists()
        assert not list(output.glob(".decisions-cut-*"))
    finally:
        if detached_acknowledgment.exists():
            detached_acknowledgment.rename(acknowledgment)
    assert snapshot(directory) == selected
    assert _check_schedule(partial_files) == _check_schedule(complete_files) == schedule
    assert {row["status"] for row in _lines(partial_files["results"])} == {
        "complete",
        "refused",
    }
    assert (
        zero_receipt["event_high_water_mark"]
        < partial_receipt["event_high_water_mark"]
        < complete_receipt["event_high_water_mark"]
    )
    assert len((store / "receiver.jsonl").read_bytes().splitlines()) == 8

    legacy = _console(tmp_path, *_PUBLISH)
    legacy_receipt = json.loads(Path(legacy["artifacts"]["handoff"]).read_bytes())
    assert legacy_receipt == complete_receipt | {
        "store_identity": legacy_receipt["store_identity"]
    }
    # Identical descriptors bind identical companion and canonical result bytes.
    manifest_path = directory / legacy_receipt["provenance_manifest"]["relative_path"]
    legacy_manifest = json.loads(manifest_path.read_bytes())
    for descriptor in legacy_manifest["files"]:
        assert (
            directory / descriptor["artifact"]["relative_path"]
        ).read_bytes() == complete_files[descriptor["name"]].read_bytes()
    assert (
        directory / legacy_receipt["results"]["relative_path"]
    ).read_bytes() == complete_files["results"].read_bytes()
    copied = tmp_path / "copied"
    shutil.copytree(store, copied)
    for name in ("run.json", "responses.jsonl", "presentations.jsonl"):
        (tmp_path / name).unlink()

    before = snapshot(output)
    for name, digest in (("zero", zero), ("partial", partial), ("complete", complete)):
        report = call("open-decisions", output / name, "--handoff-sha256", digest)
        assert report["data"]["handoff_sha256"] == digest
    for destination, digest in (
        (output / "partial", complete),
        (output / "absent", partial),
    ):
        call("open-decisions", destination, "--handoff-sha256", digest, ok=False)
    call(
        "open-decisions",
        output / "partial",
        "--handoff-sha256",
        partial,
        source=copied,
        ok=False,
    )
    assert snapshot(output) == before

    occurrence = partial_files["occurrences.jsonl"]
    absent = tmp_path / "detached"
    occurrence.rename(absent)
    occurrence.symlink_to(absent)
    call("open-decisions", output / "partial", "--handoff-sha256", partial, ok=False)
    occurrence.unlink()
    call("open-decisions", output / "partial", "--handoff-sha256", partial, ok=False)
    absent.rename(occurrence)
    assert snapshot(output) == before

    fixed = directory / "manifest.json"
    raw = fixed.read_bytes()
    fixed.unlink()
    try:
        call("publish-decisions", output / "unsealed", ok=False, allow_sqlite=True)
        call(
            "open-decisions", output / "partial", "--handoff-sha256", partial, ok=False
        )
    finally:
        fixed.write_bytes(raw)

    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    empty = output / "empty"
    empty.mkdir()
    for destination in (
        store,
        store / "new",
        tmp_path,
        alias / "new",
        empty,
        output / "partial",
    ):
        call("publish-decisions", destination, ok=False)
    assert not list(empty.iterdir())
    race = output / "race"
    failure = call("publish-decisions", race, occupy=True, ok=False, allow_sqlite=True)
    assert failure["error"]["category"] == "validation"
    assert race.is_dir() and not list(race.iterdir())
    race.rmdir()
    blocked_parent = output / "without-sync-handle"
    blocked_parent.mkdir(mode=0o300)
    try:
        call("publish-decisions", blocked_parent / "cut", ok=False)
    finally:
        blocked_parent.chmod(0o700)
    assert not list(blocked_parent.iterdir())
    blocked_parent.rmdir()
    assert snapshot(output) == before

    uncertain = output / "uncertain"
    failure = call(
        "publish-decisions", uncertain, fail_sync=True, ok=False, allow_sqlite=True
    )
    digest = sha256((uncertain / "handoff.json").read_bytes()).hexdigest()
    assert failure["error"]["category"] == "execution"
    assert digest in failure["error"]["message"]
    recovered = call("open-decisions", uncertain, "--handoff-sha256", digest)
    assert recovered["data"]["handoff_sha256"] == digest
    call("publish-decisions", uncertain, ok=False)
    assert set(output.iterdir()) == {
        output / name for name in ("zero", "partial", "complete", "empty", "uncertain")
    }


@pytest.mark.skipif(sys.platform != "linux", reason="Decisions handoff requires Linux")
def test_separate_comparative_handoff_requires_grouping(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip(
            "a privilege-bypassing process cannot exercise read-only source permissions"
        )
    store = tmp_path / "store"
    with prepare_run(pair_spec(tmp_path, maximum=None), store=store, run_id="001"):
        pass

    def application_files() -> dict[str, str]:
        return {
            name: digest
            for name, digest in snapshot(store).items()
            if name not in {"registry.sqlite3-wal", "registry.sqlite3-shm"}
        }

    before = application_files()
    destination = tmp_path / "outside"
    reply = _console(
        tmp_path,
        *_PUBLISH,
        "--destination",
        str(destination),
        "--source-quiescent",
        ok=False,
    )
    assert reply["error"]["category"] == "unsupported_capability"
    assert not destination.exists()
    assert application_files() == before


def test_installed_decisions_occurrences_require_explicit_presentations(
    tmp_path: Path,
) -> None:
    with prepare_run(
        native_spec(tmp_path), store=tmp_path / "store", run_id="001"
    ) as prepared:
        directory = prepared.store.root
    failed = _console(tmp_path, *_PROVENANCE, "--include-occurrences", ok=False)
    assert failed["error"]["category"] == "validation"
    assert not list((directory / "decisions-provenance").glob("*.json"))


@contextmanager
def _without_trigger(repository: Repository, name: str) -> Generator[None]:
    connection = repository.connection
    trigger = connection.execute(
        "SELECT sql FROM sqlite_schema WHERE name=?", (name,)
    ).fetchone()[0]
    with repository.transaction():
        connection.execute(f"DROP TRIGGER {name}")
        yield
        connection.execute(trigger)


def test_installed_decisions_occurrences_reject_different_sealed_projection(
    tmp_path: Path,
) -> None:
    config, directory = _prepare(tmp_path, "minimal")
    manifest_path = directory / "manifest.json"
    original = parse_executable_manifest(manifest_path.read_bytes())
    assert isinstance(original, ExecutableRunManifestV8)
    # Prepare a valid seed-42 source, then bind it to the seed-41 transport index.
    (tmp_path / "presentations.jsonl").write_bytes(
        canonical_bytes(presentation(42)) + b"\n"
    )
    with prepare_run(config, store=tmp_path / "alternate", run_id="001") as alternate:
        source = next(
            s for s in alternate.manifest.sources if s.role == "pair_presentations"
        )
        row = alternate.repository.get_source("001", source.source_id)
        (index,) = iter_presentations(alternate.repository, "001")
    rebound = original.model_copy(
        update={
            "sources": tuple(
                source if s.source_id == source.source_id else s
                for s in original.sources
            )
        }
    )
    assert rebound.sources != original.sources
    with Repository(tmp_path / "store") as repository:
        connection = repository.connection
        with _without_trigger(repository, "sources_frozen_update"):
            connection.execute(
                "UPDATE sources SET raw_sha256=?,canonical_sha256=?,generation_json=? WHERE run_id=? AND source_id=?",
                (
                    row.raw_sha256,
                    row.canonical_sha256,
                    row.generation_json,
                    "001",
                    source.source_id,
                ),
            )
        with _without_trigger(repository, "presentation_inputs_immutable_update"):
            connection.execute(
                "UPDATE presentation_inputs SET record_sha256=?,structure_json=? WHERE run_id=? AND source_presentation_id=?",
                (
                    index.record_sha256,
                    index.structure_json,
                    "001",
                    index.source_presentation_id,
                ),
            )
        assert presentation_index_digest(repository, "001") == (
            source.index_sha256,
            source.record_count,
        )
        raw = canonical_bytes(rebound)
        artifact = ArtifactStore(directory, create=False).put(raw, "application/json")
        repository.register_artifact("001", artifact)
        with _without_trigger(repository, "runs_manifest_immutable"):
            connection.execute(
                "UPDATE runs SET manifest_sha256=? WHERE run_id=?",
                (artifact.sha256, "001"),
            )
        manifest_path.write_bytes(raw)
    _console(tmp_path, *_PROVENANCE)
    failed = _console(tmp_path, *_PROVENANCE, "--include-occurrences", ok=False)
    assert failed["error"]["category"] == "execution"


@pytest.mark.parametrize("fault", ["missing", "mutated"])
def test_installed_decisions_occurrences_require_saved_source_binding(
    tmp_path: Path, fault: str
) -> None:
    _prepare(tmp_path)
    with Repository(tmp_path / "store") as repository:
        # Leave the indexed structure and transport receipts intact.
        if fault == "missing":
            repository.connection.execute("PRAGMA foreign_keys=OFF")
            with _without_trigger(repository, "sources_frozen_delete"):
                repository.connection.execute(
                    "DELETE FROM sources WHERE run_id=? AND role='pair_presentations'",
                    ("001",),
                )
        else:
            with _without_trigger(repository, "sources_frozen_update"):
                repository.connection.execute(
                    "UPDATE sources SET byte_length=byte_length+1 WHERE run_id=? AND role='pair_presentations'",
                    ("001",),
                )
    _console(tmp_path, *_PROVENANCE)
    failed = _console(tmp_path, *_PROVENANCE, "--include-occurrences", ok=False)
    assert failed["error"]["category"] == "execution"


def test_installed_decisions_occurrences_revalidate_cached_cut(tmp_path: Path) -> None:
    config, directory = _prepare(tmp_path)
    child = run_child(tmp_path / "store", config, "after_result")
    assert child.returncode == 73, (child.stdout, child.stderr)
    cached, path, _ = _read_cut(tmp_path, directory)
    assert (
        cached["result_high_water_mark"] == 2 and cached["usage_high_water_mark"] == 1
    )
    legacy = _console(tmp_path, *_PROVENANCE)["data"]["manifest"]
    with Repository(tmp_path / "store") as repository:
        last = list(repository.iter_attempts("001"))[-1]
        assert last.state == "prepared"
        with _without_trigger(repository, "attempt_tasks_no_delete"):
            repository.connection.execute(
                "DELETE FROM attempt_tasks WHERE run_id=? AND attempt_id=?",
                ("001", last.attempt_id),
            )
    failed = _console(tmp_path, *_PROVENANCE, "--include-occurrences", ok=False)
    assert failed["error"]["category"] == "execution"
    assert json.loads(path.read_bytes()) == cached
    assert _console(tmp_path, *_PROVENANCE)["data"]["manifest"] == legacy


def test_installed_decisions_cached_cut_tolerates_missing_unused_response(
    tmp_path: Path,
) -> None:
    config, directory = _prepare(tmp_path)
    child = run_child(tmp_path / "store", config, "after_result")
    assert child.returncode == 73, (child.stdout, child.stderr)
    cached, path, files = _read_cut(tmp_path, directory)
    assert cached["result_high_water_mark"] == 2
    assert {
        item
        for row in _lines(files["occurrences.jsonl"])
        for item in row["pair"]["original_order"]
    } == set(_ORIGINAL)
    with Repository(tmp_path / "store") as repository:
        with _without_trigger(repository, "input_records_no_delete"):
            deleted = repository.connection.execute(
                "DELETE FROM input_records WHERE run_id=? AND record_kind='response' AND record_id=?",
                ("001", "000"),
            )
            assert deleted.rowcount == 1
    assert _read_cut(tmp_path, directory) == (cached, path, files)


@pytest.mark.parametrize("case", ["missing", "swapped", "duplicate"])
def test_installed_decisions_occurrence_rejects_corrupt_membership(
    tmp_path: Path, case: str
) -> None:
    _, directory = _prepare(tmp_path)
    with Repository(tmp_path / "store") as repository:
        connection = repository.connection
        first, same_order_repeat = list(repository.iter_requests("001"))[::4]
        if case == "missing":
            trigger_name = "attempt_tasks_no_delete"
            mutations = [
                (
                    "DELETE FROM attempt_tasks WHERE position=0 AND request_uid=?",
                    (first.request_uid,),
                )
            ]
        elif case == "swapped":
            # The two requests have the same criteria and presented order.
            trigger_name = "requests_identity"
            mutations = [
                (
                    "UPDATE requests SET scheduling_ordinal=? WHERE request_uid=?",
                    (ordinal, uid),
                )
                for ordinal, uid in (
                    (8, first.request_uid),
                    (0, same_order_repeat.request_uid),
                    (4, first.request_uid),
                )
            ]
        else:
            # Simulate duplicate evidence across requests, bypassing the FK to the
            # original attempt membership only in this disposable fixture.
            connection.execute("PRAGMA foreign_keys=OFF")
            trigger_name = "request_tasks_no_update"
            task_id = repository.request_task_ids("001", same_order_repeat.request_uid)[
                0
            ]
            mutations = [
                (
                    "UPDATE request_tasks SET task_id=? WHERE request_uid=? AND position=0",
                    (task_id, first.request_uid),
                )
            ]
        with _without_trigger(repository, trigger_name):
            for sql, parameters in mutations:
                connection.execute(sql, parameters)
    failed = _console(tmp_path, *_PROVENANCE, "--include-occurrences", ok=False)
    assert failed["status"] == "error"
    assert not list((directory / "decisions-provenance").glob("*.json"))


@pytest.mark.r_interop
def test_r_joins_installed_decisions_occurrence_cuts(tmp_path: Path) -> None:
    paths = _check_cuts(tmp_path, "minimal")
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            read <- function(path) jsonlite::fromJSON(path, simplifyVector = FALSE)
            records <- function(path) lapply(readLines(path), jsonlite::fromJSON,
                                              simplifyVector = FALSE)
            companion <- function(path, manifest, name) {
              entry <- Filter(function(x) x$name == name, manifest$files)
              stopifnot(length(entry) == 1L)
              file.path(dirname(dirname(path)), entry[[1]]$artifact$relative_path)
            }
            empty <- read(args[[1]])
            partial <- read(args[[2]])
            stopifnot(empty$result_high_water_mark == 0L,
                      partial$result_high_water_mark == 2L,
                      identical(empty$source_manifest_sha256, partial$source_manifest_sha256))
            occurrence_file <- function(path, manifest) companion(path, manifest, "occurrences.jsonl")
            plan <- records(occurrence_file(args[[1]], empty))
            stopifnot(identical(plan, records(occurrence_file(args[[2]], partial))),
                      length(plan) == 12L)
            questions <- rev(records(companion(args[[2]], partial, "questions.jsonl")))
            physical <- rev(records(companion(args[[2]], partial, "physical.jsonl")))
            results <- rev(records(args[[3]]))
            orders <- vapply(plan, function(x) paste(unlist(x$pair$presented_order),
                                                     collapse = ","), character(1))
            stopifnot(identical(orders, rep(c("002,001", "001,002"), each = 3, times = 2)),
                      length(unique(vapply(plan, function(x) x$pair$pair_uid, character(1)))) == 12L)
            for (occurrence in plan) {
              q <- Filter(function(x) identical(x$identity, occurrence$identity) &&
                          identical(x$question$task_id, occurrence$task_id), questions)
              p <- Filter(function(x) identical(x$identity, occurrence$identity), physical)
              stopifnot(length(q) == 1L, length(p) == 1L,
                        identical(q[[1]]$question$pair, occurrence$pair),
                        identical(q[[1]]$question$key, occurrence$question_key),
                        identical(unlist(occurrence$pair$original_order), c("001", "002")),
                        identical(occurrence$source_presentation_id, "comparison-001"))
              row <- Filter(function(x) identical(x$task_id, occurrence$task_id) &&
                            identical(x$attempt_id, occurrence$identity$attempt_id), results)
              if (is.null(q[[1]]$normalized_result_sha256)) {
                stopifnot(length(row) == 0L, is.null(q[[1]]$status), is.null(p[[1]]$selected_usage))
              } else {
                stopifnot(length(row) == 1L, identical(row[[1]]$pair_uid, occurrence$pair$pair_uid),
                          identical(row[[1]]$trait_id, occurrence$pair$trait_id))
              }
            }
            stopifnot(sum(vapply(physical, function(x) !is.null(x$selected_usage), logical(1))) == 1L)
            """,
            *map(str, paths),
        ],
        check=True,
        timeout=30,
    )
