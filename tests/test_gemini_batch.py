"""Offline Gemini Developer Batch through the guarded pinned SDK and public API."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import tempfile
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from batch_clock import batch_clock
from httpx2 import MockTransport, Response
from test_cli_lifecycle import control

from judgmentllm import lifecycle, native_batch
from judgmentllm._gemini_batch_wire import BatchWireError
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchMemberReceiptV1,
    BatchOperationIntentV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.config import load_run_spec
from judgmentllm.execution import gemini_batch
from judgmentllm.execution.batch_exports import (
    BatchAuditFileV1,
    BatchAuditReportV4,
    export_batch_audit,
)
from judgmentllm.execution.native_batch import GeminiInvocationBudget
from judgmentllm.gemini_batch_models import GeminiBatchHTTPV1
from judgmentllm.gemini_batch_transport import execution_context
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import IntegrityError, RunRecord
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers.gemini_batch import FIXTURE_KEY, GeminiBatchAdapter
from judgmentllm.providers.gemini_batch_response import screen_row
from judgmentllm.results import RubricResult
from scripts.gemini_batch_fixture import (
    INPUT,
    JOB,
    MODEL,
    ORIGIN,
    OUTPUT,
    PRIVATE,
    SESSION,
    Parts,
    Service,
    installed,
    write_case,
)


def facts(root: Path, prefix: str) -> list[dict[str, Any]]:
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        return [
            json.loads(row[0])
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_facts WHERE entity_id LIKE ? ORDER BY fact_seq",
                (prefix + "%",),
            )
        ]


@pytest.fixture
def batch(tmp_path: Path) -> Iterator[tuple[Path, Service]]:
    native_batch.prepare_batch(
        write_case(tmp_path), store=tmp_path / "store", run_id="001", enable_remote=True
    )
    service = Service(tmp_path)
    with installed(service):
        yield tmp_path / "store", service


def accept(root: Path) -> None:
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    assert native_batch.poll_batch("001", store=root).outcome == "ok"


def prepare_shards(directory: Path) -> tuple[Path, Service]:
    root = directory / "store"
    native_batch.prepare_batch(
        write_case(directory, count=18), store=root, run_id="001", enable_remote=True
    )
    return root, Service(directory)


def _file_without_size(raw: bytes) -> bytes:
    body = json.loads(raw)
    del body["sizeBytes"]
    return json.dumps(body).encode()


def _running_job(raw: bytes) -> bytes:
    body = json.loads(raw)
    del body["done"], body["response"], body["metadata"]["output"]
    body["metadata"]["state"] = "BATCH_STATE_RUNNING"
    return json.dumps(body).encode()


def test_gemini_v16_admission_and_local_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path)
    root = tmp_path / "store"
    native_batch.prepare_batch(config, store=root, run_id="001", enable_remote=True)

    def denied(*_args: object, **_kwargs: object) -> Any:
        pytest.fail("read-only rejection reached a writer or fixture")

    with monkeypatch.context() as guard:
        guard.setattr(Repository, "__init__", denied)
        for action in (
            native_batch.submit_batch,
            native_batch.poll_batch,
            native_batch.collect_batch,
            native_batch.resume_batch,
            lifecycle.resume_run,
        ):
            with pytest.raises(LifecycleError, match="remote controls are disabled"):
                action("001", store=root)
        guard.setattr(native_batch, "_admit_gemini_fixture", denied)
        with pytest.raises(LifecycleError, match="remote cancellation is disabled"):
            native_batch.cancel_batch("001", store=root)
        payload, _ = control(
            ["batch", "cancel", "--run", "001", "--store", str(root)], 2
        )
        assert payload["error"]["category"] == "unsupported_capability"
    status = lifecycle.cancel_run("001", store=root)
    assert (
        status.batch is not None
        and status.batch.local_stop
        and not status.batch.cancel_all
    )
    assert not Service(tmp_path).calls()


def test_gemini_v16_constructor_has_no_default_transport() -> None:
    context = GeminiBatchExecutionContextV1(model="synthetic-batch")
    with pytest.raises(TypeError):
        GeminiBatchAdapter(context)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="private synthetic transport"):
        GeminiBatchAdapter(context, transport=None)
    with pytest.raises(ValueError, match="private synthetic transport"):
        GeminiBatchAdapter(context, transport=object())


def test_gemini_v16_requires_dedicated_root_in_both_insertion_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path)
    v15, v16 = tmp_path / "v15", tmp_path / "v16"
    native_batch.prepare_batch(config, store=v15, run_id="001")
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(config, store=v15, run_id="002", enable_remote=True)
    native_batch.prepare_batch(config, store=v16, run_id="001", enable_remote=True)
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(config, store=v16, run_id="002")

    ordinary = RunRecord(
        run_id="002",
        provider="gemini",
        endpoint="models.generate_content",
        model="synthetic-batch",
        task_kind="rubric",
        capture="full",
    )
    # Bypass preparation preflight to represent a competing insert after it.
    checked: list[bool] = []
    require_root = Repository.require_preparation_root

    def observe(repository: Repository, *, gemini_execution: bool) -> None:
        assert repository.connection.in_transaction
        checked.append(gemini_execution)
        require_root(repository, gemini_execution=gemini_execution)

    monkeypatch.setattr(Repository, "require_preparation_root", observe)
    with (
        Repository(v16) as repository,
        pytest.raises(IntegrityError, match="dedicated store"),
    ):
        repository.create_run(ordinary)
    with (
        Repository(v15) as repository,
        pytest.raises(IntegrityError, match="dedicated store"),
    ):
        repository.create_run(
            ordinary,
            _gemini_batch_execution=GeminiBatchExecutionContextV1(
                model="synthetic-batch"
            ),
        )
    assert checked == [False, True]


def test_gemini_v16_rejects_settings_even_when_empty(tmp_path: Path) -> None:
    config = write_case(tmp_path)
    (tmp_path / "responses.jsonl").write_bytes(b"")
    document = json.loads(config.read_bytes())
    document["generation"] = {"temperature": 0}
    config.write_text(json.dumps(document), encoding="utf-8")
    spec = load_run_spec(config)
    with pytest.raises(
        ValueError, match=r"^Gemini Batch execution intent has unsupported settings$"
    ):
        execution_context(spec)

    root = tmp_path / "store"
    with pytest.raises(LifecycleError) as denied:
        native_batch.prepare_batch(spec, store=root, enable_remote=True)
    assert (denied.value.category, denied.value.message) == (
        "validation",
        "configuration, source, or recovery inputs are invalid or incompatible",
    )
    assert not root.exists()


def test_gemini_keyed_mixed_rows_and_named_audit(batch: tuple[Path, Service]) -> None:
    root, service = batch
    accept(root)
    partial = native_batch.collect_batch(
        "001", store=root, wait=True, options=BatchControlOptionsV1(max_result_rows=1)
    )
    assert (partial.outcome, partial.batch.missing_members) == ("partial", 1)
    before = native_batch.export_batch_provenance("001", store=root)
    final = native_batch.resume_batch("001", store=root)
    assert (final.outcome, final.batch.missing_members) == ("ok", 0)
    reopened = native_batch.export_batch_provenance(
        "001", store=root, bundle_id=before.manifest.bundle_id
    )
    assert reopened.manifest == before.manifest
    after = native_batch.export_batch_provenance("001", store=root)
    assert after.schema_version == 4
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        results = list(repository.iter_results("001"))
        assert [
            (r.item_id, r.status) for r in results if isinstance(r, RubricResult)
        ] == [
            ("002", "complete"),
            ("002", "complete"),
            ("001", "errored"),
            ("001", "errored"),
        ]
        receipts = [
            json.loads(row[0])
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            )
        ]
    assert [r["usage"]["input_tokens"] for r in receipts] == [7, None]
    assert [r["usage"]["output_tokens"] for r in receipts] == [3, None]
    assert (
        receipts[0]["usage"]["reported_model"] == "different-synthetic-serving-version"
    )
    assert service.calls().count("create") == 1
    for file in root.rglob("*"):
        if file.is_file():
            content = file.read_bytes()
            assert (
                PRIVATE.encode() not in content
                and b"private-session-marker" not in content
            )


def _audit_rows(
    root: Path, report: BatchAuditReportV4, name: str
) -> list[dict[str, Any]]:
    companion = next(file for file in report.manifest.files if file.name == name)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory(report.run_id), create=False)
        return [
            json.loads(line) for line in store.read(companion.artifact).splitlines()
        ]


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_gemini_retains_screened_keyed_error_for_private_debugging(
    tmp_path: Path, capture: str
) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path, capture=capture),
        store=root,
        run_id="001",
        enable_remote=True,
    )
    service = Service(tmp_path)
    message = "Internal error encountered."
    with installed(service):
        accept(root)
        success, raw_error = service.results().splitlines()
        key: str = json.loads(raw_error)["key"]
        _, _, _, code_only, _ = screen_row(raw_error, {key}, credential=FIXTURE_KEY)
        raw_with_message = canonical_bytes(
            {
                "key": key,
                "status": {
                    "code": 13,
                    "message": message,
                    "details": [{"debug": PRIVATE}],
                },
            }
        )
        service.raw_result = b"\n".join((success, raw_with_message, b""))
        partial = native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        )
        assert (partial.outcome, partial.batch.missing_members) == ("partial", 1)
        eof = facts(root, "gemini-eof:")
        assert eof[0]["rows"][1] == {
            "schema_version": 1,
            "key": key,
            "screened_sha256": sha256(code_only).hexdigest(),
            "original_sha256": None,
        }
        assert native_batch.resume_batch("001", store=root).outcome == "ok"
        assert service.calls().count("media") == 2
        assert facts(root, "gemini-eof:") == eof

    final = export_batch_audit("001", root)
    report = export_batch_audit("001", root, bundle_id=final.manifest.bundle_id)
    assert isinstance(report, BatchAuditReportV4)
    evidence = BatchMemberReceiptV1.model_validate_json(
        canonical_bytes(
            next(
                row["evidence"]
                for row in _audit_rows(root, report, "members.jsonl")
                if row["preparation"]["member_key"] == key
            )
        )
    )
    create = next(
        row["receipt"]
        for row in _audit_rows(root, report, "operations.jsonl")
        if row["intent"]["kind"] == "create"
    )
    assert (create["instance_id"], create["remote_id"], evidence.member_key) == (
        evidence.identity.submission_id,
        JOB,
        key,
    )
    assert evidence.original is None
    assert evidence.retained.sha256 == sha256(code_only).hexdigest()
    assert evidence.usage.input_tokens is evidence.usage.output_tokens is None
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        diagnostic = store.reference_path(
            f"batch/gemini-row-diagnostics/{evidence.source_id}/{key}.json"
        )
        if capture == "full":
            assert store.read(evidence.retained) == code_only
            assert json.loads(diagnostic.read_bytes()) == {
                "key": key,
                "status": {"code": 13, "message": message},
            }
        else:
            assert evidence.retained.relative_path is None
            assert not diagnostic.exists()
        for companion in report.manifest.files:
            assert message.encode() not in store.read(companion.artifact)
    forbidden = (
        FIXTURE_KEY.encode(),
        b"private-session-marker",
        PRIVATE.encode(),
        sha256(raw_with_message).hexdigest().encode(),
    )
    if capture == "minimal":
        forbidden += (message.encode(),)
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert all(value not in content for value in forbidden)


def _forge_audit_companion(
    root: Path,
    report: BatchAuditReportV4,
    companion: str,
    records: list[dict[str, Any]],
) -> None:
    """Rebind the outer test-only artifacts while keeping the original cut."""
    with Repository(root) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        files: list[BatchAuditFileV1] = []
        for file in report.manifest.files:
            if file.name == companion + ".jsonl":
                raw = b"".join(canonical_bytes(record) + b"\n" for record in records)
            elif file.name == companion + ".csv":
                header = next(
                    csv.reader(
                        io.StringIO(store.read(file.artifact).decode(), newline="")
                    )
                )
                output = io.StringIO(newline="")
                writer = csv.writer(output)
                writer.writerow(header)
                for record in records:
                    writer.writerow(
                        canonical_bytes(record[column]).decode() for column in header
                    )
                raw = output.getvalue().encode()
            else:
                files.append(file)
                continue
            artifact = store.put(raw, file.artifact.media_type)
            repository.register_artifact("001", artifact)
            files.append(
                BatchAuditFileV1(name=file.name, artifact=artifact, rows=len(records))
            )
        manifest = report.manifest.model_copy(update={"files": tuple(files)})
        replacement = store.put(canonical_bytes(manifest), "application/json")
        repository.register_artifact("001", replacement)
        reference = f"batch/audits/{manifest.bundle_id}.json"
        store.publish_reference(replacement, "batch/forged-audit-fixture.json").replace(
            store.reference_path(reference)
        )


@pytest.mark.parametrize("pairwise", [False, True], ids=["rubric", "comparative"])
@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("missing-create", "lacks its original named create receipt"),
        ("job", "audit job differs from its submission"),
        ("operation", "audit operation differs from the cut"),
        ("sealed-input", "create differs from its sealed input File"),
        ("file", "File binding differs"),
        ("member", "named audit preparation differs"),
        ("none", ""),
    ],
    ids=[
        "missing-create",
        "job",
        "operation",
        "sealed-input",
        "file",
        "member",
        "consistent",
    ],
)
def test_gemini_named_audit_verifies_original_execution(
    tmp_path: Path, pairwise: bool, damage: str, reason: str
) -> None:
    config = write_case(tmp_path, pairwise=pairwise)
    originals = {
        path: path.read_bytes() for path in (config, *tmp_path.glob("*.jsonl"))
    }
    root = tmp_path / "store"
    native_batch.prepare_batch(config, store=root, run_id="001", enable_remote=True)
    service = Service(tmp_path)
    unsubmitted = native_batch.export_batch_provenance("001", store=root)
    with installed(service):
        accept(root)
        accepted = native_batch.export_batch_provenance("001", store=root)
        assert isinstance(accepted, BatchAuditReportV4)
        assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    assert report.manifest.cut.member_receipt_count == 2

    if damage == "missing-create":
        (job,) = _audit_rows(root, report, "jobs.jsonl")
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            directory = repository.run_directory("001")
        (directory / f"batch/operations/{job['submission_id']}.json").unlink()
    elif damage == "job":
        records = _audit_rows(root, report, "jobs.jsonl")
        records[0]["remote_id"] = "batches/OtherJob"
        _forge_audit_companion(root, report, "jobs", records)
    elif damage == "operation":
        records = _audit_rows(root, report, "operations.jsonl")
        create = next(row for row in records if row["intent"]["kind"] == "create")
        create["receipt"]["input"]["file"] = "files/OtherInput"
        _forge_audit_companion(root, report, "operations", records)
    elif damage in ("sealed-input", "file"):
        if damage == "sealed-input":
            report = accepted
        kind = (
            "gemini_batch_create_v1"
            if damage == "sealed-input"
            else "gemini_batch_file_v1"
        )
        records = _audit_rows(root, report, "controls.jsonl")
        control = next(
            row for row in records if row["record"].get("record_type") == kind
        )
        update: dict[str, object] = (
            {"input": control["record"]["input"] | {"sha256": "0" * 64}}
            if damage == "sealed-input"
            else {"name": "files/OtherOutput"}
        )
        _rewrite_gemini_fact(root, {"record_type": kind}, update)
        control["record"].update(update)
        control["receipt_sha256"] = sha256(
            canonical_bytes(control["record"])
        ).hexdigest()
        _forge_audit_companion(root, report, "controls", records)
    elif damage == "member":
        records = _audit_rows(root, report, "members.jsonl")
        records[0]["preparation"]["member_key"] = "0" * 64
        _forge_audit_companion(root, report, "members", records)

    calls = service.calls()
    if damage == "none":
        for saved in (unsubmitted, accepted, report):
            reopened = native_batch.export_batch_provenance(
                "001", store=root, bundle_id=saved.manifest.bundle_id
            )
            assert reopened.manifest == saved.manifest
    else:
        with pytest.raises(IntegrityError, match=reason):
            export_batch_audit(
                "001",
                root,
                bundle_id=report.manifest.bundle_id,
                scratch_directory=tmp_path,
            )
    assert service.calls() == calls
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize(
    "placement",
    ["store", "alias", "external", "unavailable", "loop-first", "loop-last"],
)
def test_gemini_named_audit_keeps_wal_scratch_outside_store(
    batch: tuple[Path, Service],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placement: str,
) -> None:
    root, service = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    saved = native_batch.export_batch_provenance("001", store=root)
    scratch = root
    if placement in ("external", "loop-first", "loop-last"):
        scratch = tmp_path / "external-scratch"
        scratch.mkdir()
    elif placement == "alias":
        scratch = tmp_path / "scratch-alias"
        try:
            scratch.symlink_to(root, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Directory symlinks are unavailable on this platform")
    loop = tmp_path / "scratch-loop"
    if placement in ("loop-first", "loop-last"):
        try:
            loop.symlink_to(loop, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Directory symlinks are unavailable on this platform")

    def store_state() -> list[tuple[Path, int, int, bytes | None]]:
        state: list[tuple[Path, int, int, bytes | None]] = []
        for path in (root, *sorted(root.rglob("*"))):
            stat = path.stat()
            state.append(
                (
                    path,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    path.read_bytes() if path.is_file() else None,
                )
            )
        return state

    make_temporary = tempfile.TemporaryDirectory
    snapshots: list[Path] = []

    def tracked_temporary(
        *, prefix: str, dir: str | Path | None = None
    ) -> tempfile.TemporaryDirectory[str]:
        assert dir is not None
        temporary = make_temporary(prefix=prefix, dir=dir)
        snapshots.append(Path(temporary.name).resolve())
        return temporary

    with Repository(root):
        assert (root / "registry.sqlite3-wal").is_file()
        assert (root / "registry.sqlite3-shm").is_file()
        before, calls = store_state(), service.calls()
        monkeypatch.setenv(
            "TMPDIR", str(loop if placement == "loop-first" else scratch)
        )
        if placement in ("loop-first", "loop-last"):
            monkeypatch.setenv(
                "TEMP", str(loop if placement == "loop-last" else scratch)
            )
        monkeypatch.setattr(tempfile, "tempdir", None)
        monkeypatch.setattr(tempfile, "TemporaryDirectory", tracked_temporary)
        if placement == "unavailable":
            access = os.access

            def deny_scratch(path: str | Path, mode: int, **kwargs: Any) -> bool:
                return mode != (os.W_OK | os.X_OK) and access(path, mode, **kwargs)

            monkeypatch.setattr(os, "access", deny_scratch)

        envelope, _ = control(
            [
                "results",
                "provenance",
                "--run",
                "001",
                "--store",
                str(root),
                "--bundle-id",
                saved.manifest.bundle_id,
            ],
            expected=2 if placement == "unavailable" else 0,
        )
        assert store_state() == before
        assert service.calls() == calls
        if placement == "unavailable":
            assert (
                "no verification scratch directory outside"
                in envelope["error"]["message"]
            )
            assert not snapshots
        else:
            assert envelope["data"]["manifest"] == saved.manifest.model_dump(
                mode="json"
            )
            assert snapshots and all(
                not path.is_relative_to(root) and not path.exists()
                for path in snapshots
            )
            if placement in ("external", "loop-first", "loop-last"):
                assert all(path.parent == scratch for path in snapshots)


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_gemini_audit_rejects_rehashed_receipt_swap_across_event_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: str
) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path, capture=capture),
        store=root,
        run_id="001",
        enable_remote=True,
    )

    grouped_writes: list[str] = []

    async def cut_inside_group() -> None:
        with batch_clock(monkeypatch) as clock:

            def fault(stage: str, identity: str) -> None:
                if stage != "during_batch_results":
                    return
                grouped_writes.append(identity)
                if len(grouped_writes) == 1:
                    if capture == "full":
                        clock.advance(31)
                    else:
                        call.cancel()

            call = asyncio.create_task(
                native_batch.acollect_batch("001", store=root, wait=True, _fault=fault)
            )
            if capture == "full":
                assert (await call).outcome == "partial"
            else:
                with pytest.raises(asyncio.CancelledError):
                    await call

    with installed(Service(tmp_path)):
        accept(root)
        asyncio.run(cut_inside_group())
        earlier = native_batch.export_batch_provenance("001", store=root)
        assert isinstance(earlier, BatchAuditReportV4)
        assert set(earlier.artifacts) == {"store", "export"}
        assert earlier.manifest.cut.member_receipt_count == 1
        assert earlier.manifest.cut.result_high_water_mark == 0
        original = _audit_rows(root, earlier, "members.jsonl")
        assert len(original) == 2
        (prior,) = (
            link["evidence"] for link in original if link["evidence"] is not None
        )
        assert grouped_writes == [prior["member_key"]] * 2
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            assert not list(repository.iter_results("001"))
            attempt = repository.get_attempt("001", prior["identity"]["attempt_id"])
            assert attempt.state == "response_saved"
            assert not repository.connection.execute(
                "SELECT 1 FROM events WHERE run_id='001' AND kind='result_recorded'"
            ).fetchone()
        (proof,) = facts(root, "gemini-eof:")
        assert {row["key"] for row in proof["rows"]} == {
            link["preparation"]["member_key"] for link in original
        }
        assert not facts(root, "gemini-source:")
        assert native_batch.resume_batch("001", store=root).outcome == "ok"
        later = native_batch.export_batch_provenance("001", store=root)
        assert isinstance(later, BatchAuditReportV4)
        assert later.manifest.cut.member_receipt_count == 2
        reopened = native_batch.export_batch_provenance(
            "001", store=root, bundle_id=earlier.manifest.bundle_id
        )
        assert reopened.manifest == earlier.manifest
        later_by_key = {
            link["preparation"]["member_key"]: link["evidence"]
            for link in _audit_rows(root, later, "members.jsonl")
        }
        assert later_by_key[prior["member_key"]] == prior
        assert {
            (evidence["usage"]["input_tokens"], evidence["usage"]["output_tokens"])
            for evidence in later_by_key.values()
        } == {(7, 3), (None, None)}
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert len(list(repository.iter_results("001"))) == 4
        for link in original:
            key = link["preparation"]["member_key"]
            event = repository.connection.execute(
                "SELECT event_seq FROM events WHERE run_id='001' AND kind='observation_recorded' "
                "AND entity_kind='observation' AND entity_id=?",
                (later_by_key[key]["identity"]["observation_id"],),
            ).fetchall()
            assert len(event) == 1
            assert (event[0][0] <= earlier.manifest.cut.event_high_water_mark) == (
                link["evidence"] is not None
            )
    swapped = [
        link
        | {
            "evidence": later_by_key[link["preparation"]["member_key"]]
            if link["evidence"] is None
            else None
        }
        for link in original
    ]
    assert sum(link["evidence"] is not None for link in swapped) == 1
    assert all(link["result_ids"] == [] for link in swapped)
    _forge_audit_companion(root, earlier, "members", swapped)
    with pytest.raises(
        IntegrityError, match="member receipt does not belong to the cut"
    ):
        export_batch_audit("001", root, bundle_id=earlier.manifest.bundle_id)
    with pytest.raises(
        LifecycleError, match="durable run integrity or storage operation failed"
    ):
        native_batch.export_batch_provenance(
            "001", store=root, bundle_id=earlier.manifest.bundle_id
        )


@pytest.mark.parametrize(
    "damage", ["missing-object", "wrong-link", "duplicate-position", "disposition"]
)
def test_gemini_named_audit_validates_full_member_evidence(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, service = batch
    accept(root)
    first, second = service.results().splitlines()
    service.raw_result = b"\n".join((first, first, second, b""))
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    records = _audit_rows(root, report, "members.jsonl")
    evidence = next(
        link["evidence"] for link in records if link["evidence"]["source_position"] == 0
    )
    assert evidence["disposition"] == "exact"
    if damage == "missing-object":
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            path = (
                repository.run_directory("001") / evidence["retained"]["relative_path"]
            )
        path.unlink()
        expected = "retained member is unreadable"
    else:
        if damage == "wrong-link":
            evidence["source_id"] = "0" * 64
            expected = "observation bridge differs"
        else:
            if damage == "duplicate-position":
                evidence["source_position"] = 1
                expected = "differs from its screened position"
            else:
                evidence.update(disposition="redacted", original=None)
                expected = "member disposition differs"
            # Simulate consistent tampering with the copied receipt and its
            # immutable bridge so the source-position/disposition checks run.
            with Repository(root) as repository:
                store = ArtifactStore(repository.run_directory("001"), create=False)
                raw = canonical_bytes(evidence)
                artifact = store.put(raw, "application/json")
                repository.register_artifact("001", artifact)
                with repository.transaction():
                    (trigger,) = repository.connection.execute(
                        "SELECT sql FROM sqlite_master WHERE type='trigger' "
                        "AND name='batch_member_receipts_immutable_update'"
                    ).fetchone()
                    repository.connection.execute(
                        "DROP TRIGGER batch_member_receipts_immutable_update"
                    )
                    changed = repository.connection.execute(
                        "UPDATE batch_member_receipts SET record_json=?,receipt_sha256=? "
                        "WHERE run_id='001' AND attempt_id=?",
                        (
                            raw.decode(),
                            artifact.sha256,
                            evidence["identity"]["attempt_id"],
                        ),
                    )
                    assert changed.rowcount == 1
                    repository.connection.execute(trigger)
        _forge_audit_companion(root, report, "members", records)
    with pytest.raises(IntegrityError, match=expected):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)


@pytest.mark.parametrize("damage", ["post-cut", "duplicate"])
def test_gemini_named_audit_requires_exact_selection_facts(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, _ = batch
    accept(root)
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    early = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(early, BatchAuditReportV4)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    late = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(late, BatchAuditReportV4)
    early_records = _audit_rows(root, early, "controls.jsonl")
    first = next(
        i
        for i, row in enumerate(early_records)
        if row["entity_id"].startswith("gemini-selection:")
    )
    late_mark = next(
        row
        for row in _audit_rows(root, late, "controls.jsonl")
        if row["entity_id"].startswith("gemini-selection:")
        and row["fact_seq"] > early.manifest.cut.fact_high_water_mark
    )
    if damage == "post-cut":
        early_records[first] = late_mark
    else:
        early_records.insert(first + 1, early_records[first].copy())
    _forge_audit_companion(root, early, "controls", early_records)
    with pytest.raises(IntegrityError, match="named audit evidence differs"):
        export_batch_audit("001", root, bundle_id=early.manifest.bundle_id)


def test_gemini_missing_proof_is_pending_and_contradiction_fails(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    native_batch.submit_batch("001", store=root)

    def missing(stage: str, raw: bytes) -> Response | None:
        if stage == "job":
            job = json.loads(raw)
            del job["done"]
            return Response(200, stream=Parts(json.dumps(job).encode()))
        return None

    service.override = missing
    assert (
        native_batch.collect_batch(
            "001", store=root, wait=True, options=BatchControlOptionsV1(max_polls=1)
        ).outcome
        == "partial"
    )
    assert "media" not in service.calls()

    def contradict(stage: str, raw: bytes) -> Response | None:
        if stage == "job":
            return Response(
                200, stream=Parts(raw.replace(b'"done": true', b'"done": false'))
            )
        return None

    service.override = contradict
    assert native_batch.poll_batch("001", store=root).outcome == "error"
    assert "media" not in service.calls()


@pytest.mark.parametrize("change", ["missing", "changed"])
def test_gemini_reopen_requires_original_before_any_forward(
    batch: tuple[Path, Service], change: str
) -> None:
    root, service = batch
    accept(root)
    before = service.calls()
    source = root.parent / "responses.jsonl"
    if change == "missing":
        source.unlink()
    else:
        original = source.read_bytes()
        source.write_bytes(original.replace(b"Synthetic", b"Different"))
    for action in (
        native_batch.poll_batch,
        native_batch.collect_batch,
        lifecycle.resume_run,
    ):
        with pytest.raises(LifecycleError):
            action("001", store=root)
    assert service.calls() == before


@pytest.mark.parametrize("code", [None, "missing-code", 13, True])
def test_gemini_terminal_failure_requires_typed_error_and_never_settles_rows(
    batch: tuple[Path, Service], code: object
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1

    def job_failure(stage: str, raw: bytes) -> Response | None:
        if stage != "job":
            return None
        body = json.loads(raw)
        del body["response"]
        del body["metadata"]["output"]
        body["metadata"]["state"] = "BATCH_STATE_FAILED"
        if code == "missing-code":
            body["error"] = {"message": PRIVATE}
        elif code is not None:
            body["error"] = {"code": code, "message": PRIVATE}
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = job_failure
    result = native_batch.collect_batch(
        "001", store=root, wait=True, options=BatchControlOptionsV1(max_polls=1)
    )
    assert result.outcome == ("error" if code is True else "partial")
    assert result.batch.missing_members == 2
    assert "media" not in service.calls()
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))
        retained = repository.connection.execute(
            "SELECT record_json FROM batch_facts WHERE kind='status'"
        ).fetchall()
    assert [json.loads(row[0])["error_code"] for row in retained] == (
        [13] if type(code) is int else []
    )
    assert all(PRIVATE not in row[0] for row in retained)


@pytest.mark.parametrize("digest", ["missing", "invalid"])
def test_gemini_upload_requires_affirmative_digest_proof(
    batch: tuple[Path, Service], digest: str
) -> None:
    root, service = batch

    def file_response(stage: str, body: bytes) -> Response | None:
        if stage != "input":
            return None
        fields = json.loads(body)
        if digest == "missing":
            del fields["sha256Hash"]
        else:
            fields["sha256Hash"] = "synthetic-noncanonical-digest"
        return Response(200, stream=Parts(json.dumps(fields).encode()))

    service.override = file_response
    if digest == "missing":
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    else:
        with pytest.raises(LifecycleError, match="Invalid Gemini Batch wire metadata"):
            native_batch.submit_batch("001", store=root)
    assert service.calls() == ["start", "finalize", "input"]


@pytest.mark.serial
def test_gemini_input_ceiling_is_one_finalize(tmp_path: Path) -> None:
    service = Service(tmp_path)
    context = GeminiBatchExecutionContextV1(model="synthetic-batch")
    row = b'{"key":"' + b"a" * 64 + b'","request":{}}'
    payload = row.ljust(16_777_215) + b"\n"
    intent = BatchOperationIntentV1(
        run_id="001",
        shard_id="fixture",
        logical_id="1" * 64,
        instance_id="2" * 64,
        sequence=1,
        kind="upload",
        service_id=context.service_id,
        manifest_sha256="3" * 64,
        payload_sha256=sha256(payload).hexdigest(),
        owner_token="fixture",
    )
    accepted: list[bytes] = []

    async def drive() -> None:
        adapter = GeminiBatchAdapter(context, transport=MockTransport(service.request))
        budget = GeminiInvocationBudget(
            BatchControlOptionsV1(),
            waiting=False,
            entered=asyncio.get_running_loop().time(),
        )
        adapter.bind(budget, lambda _record: "4" * 64)
        try:
            await adapter.upload(
                intent,
                payload,
                guard=lambda: None,
                acknowledge=accepted.append,
            )
        finally:
            await adapter.aclose()

    with installed(service):
        asyncio.run(drive())
    assert service.calls() == ["start", "finalize"]
    assert len(accepted) == 1


def test_gemini_rejected_media_is_unread_and_partial_framing_fails(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, service = batch
    accept(root)

    async def failed_close() -> None:
        raise OSError("fixture rejection cleanup failure")

    async def failed_client_close(_transport: MockTransport) -> None:
        await failed_close()

    rejected = Parts(b"rejection payload", on_close=failed_close)
    service.override = lambda stage, _: (
        Response(503, headers={"content-encoding": "gzip"}, stream=rejected)
        if stage == "media"
        else None
    )
    with monkeypatch.context() as patch:
        patch.setattr(MockTransport, "aclose", failed_client_close)
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert rejected.reads == 0 and rejected.closed
    assert not facts(root, "gemini-eof:")
    assert facts(root, "gemini-http:")[-1]["outcome"] == "pending"

    charged: list[int] = []
    receive = GeminiInvocationBudget.receive_bytes
    buffered = b" " * 1009

    def observe(budget: GeminiInvocationBudget, size: int) -> None:
        charged.append(size)
        receive(budget, size)

    monkeypatch.setattr(GeminiInvocationBudget, "receive_bytes", observe)
    service.override = lambda stage, _: (
        Response(503, content=buffered) if stage == "media" else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert charged.count(len(buffered)) == 1
    assert not facts(root, "gemini-eof:")

    service.override = lambda stage, raw: (
        Response(206, headers={"content-range": "bytes 0-1/3"}, stream=Parts(raw))
        if stage == "media"
        else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert not facts(root, "gemini-source:")
    inspected = native_batch.get_batch_status("001", store=root)
    assert inspected.outcome == "ok"
    assert inspected.collection is not None and inspected.collection.failed_sources == 1
    assert native_batch.submit_batch("001", store=root).outcome == "ok"
    assert native_batch.export_batch_provenance("001", store=root).schema_version == 4


def test_gemini_success_media_still_checks_response_framing(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    media = Parts(service.results())
    service.override = lambda stage, _: (
        Response(200, headers={"content-encoding": "gzip"}, stream=media)
        if stage == "media"
        else None
    )
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert media.reads == 0 and media.closed
    assert not facts(root, "gemini-eof:")


@pytest.mark.parametrize("limit", ["exact", "step-short", "byte-short"])
def test_gemini_media_reserve_and_last_step(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    service.scenario = "four"
    assert len(service.results()) == 400
    binding = {
        "model": MODEL,
        "inputConfig": {"fileName": INPUT},
        "batchStats": {"requestCount": "2"},
    }
    running = json.dumps(
        {"name": JOB, "metadata": binding | {"state": "BATCH_STATE_RUNNING"}}
    ).encode()
    terminal = json.dumps(
        {
            "name": JOB,
            "done": True,
            "metadata": binding
            | {"state": "BATCH_STATE_SUCCEEDED", "output": {"responsesFile": OUTPUT}},
            "response": {"responsesFile": OUTPUT},
        }
    ).encode()
    named_file = json.dumps(
        {"name": OUTPUT, "source": "GENERATED", "sizeBytes": "400"}
    ).encode()
    prelude_bytes = 2 * (len(running) + len(terminal)) + len(named_file)
    observed_steps: list[int] = []
    charged: list[int] = []
    physical_step = GeminiInvocationBudget.physical_step
    receive_bytes = GeminiInvocationBudget.receive_bytes

    def record_step(budget: GeminiInvocationBudget) -> None:
        physical_step(budget)
        observed_steps.append(budget.steps)

    def record_bytes(budget: GeminiInvocationBudget, size: int) -> None:
        receive_bytes(budget, size)
        charged.append(size)

    def fragmentation(stage: str, raw: bytes) -> Response:
        if "media" in service.calls():
            if stage != "media":
                raw = (terminal if stage == "job" else named_file).ljust(1_048_576)
            return Response(200, stream=Parts(raw, advances=128))
        if stage == "job":
            round_number = service.calls().count("job")
            if round_number == 1:
                return Response(
                    200, stream=Parts(running, advances=122 + (limit == "step-short"))
                )
            if round_number == 2:
                return Response(200, stream=Parts(running, advances=123))
            return Response(
                200, stream=Parts(terminal, advances=123 if round_number == 3 else 128)
            )
        assert stage == "file"
        return Response(200, stream=Parts(named_file, advances=128))

    monkeypatch.setattr(GeminiInvocationBudget, "physical_step", record_step)
    monkeypatch.setattr(GeminiInvocationBudget, "receive_bytes", record_bytes)
    monkeypatch.setattr(
        GeminiInvocationBudget,
        "byte_limit",
        property(lambda _budget: prelude_bytes + 2_097_552 - (limit == "byte-short")),
    )
    service.override = fragmentation
    payload, _ = control(
        [
            "batch",
            "collect",
            "--run",
            "001",
            "--store",
            str(root),
            "--wait",
            "--max-polls",
            "3",
            "--poll-interval-seconds",
            "0.001",
            "--max-io-steps",
            "1024",
            "--max-result-rows",
            "1",
        ],
        3,
    )
    collection = payload["data"]["collection"]
    if limit == "exact":
        assert observed_steps == list(range(1, 1025))
        assert sum(charged) - prelude_bytes == 2_097_552
        assert facts(root, "gemini-source:")[-1]["position"] == 1
        assert payload["data"]["batch"]["missing_members"] == 1
        assert service.calls()[-8:] == [
            "job",
            "job",
            "job",
            "job",
            "file",
            "media",
            "file",
            "job",
        ]
        assert "collection_budget_unfit" not in collection["codes"]
    else:
        assert observed_steps == list(range(1, 632 + (limit == "step-short")))
        assert sum(charged) == prelude_bytes
        assert service.calls()[-5:] == ["job", "job", "job", "job", "file"]
        assert not facts(root, "gemini-admission:")
        assert not facts(root, "gemini-failure:")
        assert collection["selection_pending"]
        assert collection["codes"] == ["collection_budget_unfit"]


@pytest.mark.parametrize(
    "cut",
    ["lost-start", "lost-finalize", "lost-create", "before-eof", "close", "cancel"],
)
def test_gemini_raw_acknowledgement_survives_only_complete_eof(
    batch: tuple[Path, Service],
    cut: str,
) -> None:
    root, service = batch
    entered = asyncio.Event()
    stage_cut = cut.removeprefix("lost-") if cut.startswith("lost-") else "create"

    async def bad_close() -> None:
        entered.set()
        if cut == "cancel":
            await asyncio.sleep(0.01)
        raise OSError("fixture close failure")

    def override(stage: str, raw: bytes) -> Response | None:
        if stage != stage_cut:
            return None
        if cut.startswith("lost"):
            return Response(503, stream=Parts(raw))
        if cut == "before-eof":
            # Valid JSON prefix that still misses promised bytes.
            return Response(
                200, headers={"content-length": str(len(raw) + 1)}, stream=Parts(raw)
            )
        return Response(200, stream=Parts(raw, on_close=bad_close))

    service.override = override
    if cut == "cancel":

        async def cancel_at_close() -> None:
            task = asyncio.create_task(native_batch.asubmit_batch("001", store=root))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancel_at_close())
    elif cut in ("close", "before-eof"):
        with pytest.raises(LifecycleError):
            native_batch.submit_batch("001", store=root)
    else:
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    service.override = None
    resumed = native_batch.resume_batch("001", store=root)
    assert resumed.batch.accepted_jobs == int(cut in ("cancel", "close"))
    assert service.calls().count(stage_cut) == 1
    assert service.calls().count("finalize") == int(cut != "lost-start")


@pytest.mark.parametrize("cut", ["short", "late", "close", "cancel-before-close"])
def test_gemini_finalize_receipt_and_owned_close(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    root, service = batch
    closed: list[bool] = []

    async def exercise() -> None:
        with batch_clock(monkeypatch) as clock:

            async def at_eof() -> None:
                if cut == "late":
                    clock.advance(31)

            async def at_close() -> None:
                closed.append(True)
                if cut in ("close", "cancel-before-close"):
                    raise OSError("synthetic finalize cleanup failure")

            def offer(stage: str, raw: bytes) -> Response | None:
                if stage != "finalize":
                    return None
                return Response(
                    200,
                    headers={
                        "x-goog-upload-status": "final",
                        "content-length": str(len(raw) + (cut == "short")),
                    },
                    stream=Parts(raw, on_eof=at_eof, on_close=at_close),
                )

            def fault(stage: str, _identity: str) -> None:
                if (
                    cut == "cancel-before-close"
                    and stage == "after_batch_operation_receipt"
                ):
                    assert not closed
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel()

            service.override = offer
            call = asyncio.create_task(
                native_batch.asubmit_batch("001", store=root, _fault=fault)
            )
            if cut == "cancel-before-close":
                with pytest.raises(asyncio.CancelledError):
                    await call
            elif cut in ("short", "close"):
                with pytest.raises(LifecycleError):
                    await call
            else:
                assert (await call).outcome == "partial"

    asyncio.run(exercise())
    assert closed == [True]
    assert service.calls() == ["start", "finalize"]
    receipts = list(root.glob("runs/*/batch/operations/*.json"))
    kept = cut in ("close", "cancel-before-close")
    assert len(receipts) == int(kept)
    if kept:
        assert json.loads(receipts[0].read_bytes())["remote_id"] == INPUT
    service.override = None
    assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 0
    assert service.calls() == ["start", "finalize"]
    if cut == "close":
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
        assert service.calls() == ["start", "finalize", "input", "create"]


@pytest.mark.parametrize("invalid", [False, True])
def test_gemini_late_row_screening_cannot_publish_failure(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, invalid: bool
) -> None:
    root, service = batch
    accept(root)
    service.override = lambda stage, _raw: (
        Response(503, stream=Parts(b"")) if stage == "media" else None
    )
    for _ in range(2):
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    service.override = None

    async def expire_during_screen() -> None:
        with batch_clock(monkeypatch) as clock:
            original = GeminiBatchAdapter.screen_member
            calls = 0

            def screen(
                adapter: GeminiBatchAdapter, raw: bytes, *args: Any, **kwargs: Any
            ) -> Any:
                nonlocal calls
                calls += 1
                clock.advance(31)
                return original(
                    adapter, b"invalid" if invalid else raw, *args, **kwargs
                )

            with monkeypatch.context() as patch:
                patch.setattr(GeminiBatchAdapter, "screen_member", screen)
                result = await native_batch.acollect_batch("001", store=root)
            assert calls == 1
            assert result.outcome == "partial"

    asyncio.run(expire_during_screen())
    assert service.calls().count("media") == 3
    assert len(facts(root, "gemini-admission:")) == 3
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")
    assert not facts(root, "gemini-failure:")
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert facts(root, "gemini-failure:")[0]["code"] == "collection_no_progress"
    assert service.calls().count("media") == 3


def test_gemini_rotation_preserves_exact_651_step_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = prepare_shards(tmp_path)
    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        assert len(service.get("keys", 0)) == 16 and len(service.get("keys", 1)) == 2
        success, error = service.results(1).splitlines()
        assert json.loads(success)["response"]["usageMetadata"]["promptTokenCount"] == 7
        service.shard_results[1] = b"\n".join((success, success, error, b""))
        steps: list[int] = []
        physical_step = GeminiInvocationBudget.physical_step

        def count(budget: GeminiInvocationBudget) -> None:
            physical_step(budget)
            steps.append(budget.steps)

        monkeypatch.setattr(GeminiInvocationBudget, "physical_step", count)
        a_pending = True

        def offer(slot: int, stage: str, raw: bytes) -> Response:
            if slot == 0 and stage == "file" and a_pending:
                raw = _file_without_size(raw)
            return Response(
                200,
                stream=Parts(
                    raw, advances=127 if slot == 1 and stage == "media" else 128
                ),
            )

        service.override_shard = offer
        args = [
            "batch",
            "collect",
            "--run",
            "001",
            "--store",
            str(root),
            "--max-io-steps",
        ]
        payload, _ = control([*args, "651"], 3)
        assert steps == list(range(1, 517))
        assert 651 - steps[-1] == 135
        assert payload["data"]["collection"]["codes"] == ["collection_budget_unfit"]
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [0]
        assert "media" not in service.calls()
        assert not facts(root, "gemini-admission:") and not facts(
            root, "gemini-failure:"
        )
        early = native_batch.export_batch_provenance("001", store=root)

        steps.clear()
        a_calls = service.calls(0)
        control([*args, "651"], 3)
        assert steps == list(range(1, 652))
        assert service.calls(0) == a_calls
        assert service.calls(1)[-5:] == ["job", "file", "media", "file", "job"]
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [0, 1]
        assert len(facts(root, "gemini-admission:")) == 1
        cursor = facts(root, "gemini-source:")[-1]
        assert (cursor["position"], cursor["exhausted"]) == (3, True)
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            b_outcomes = list(repository.iter_results("001"))
            b_receipts = repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
        assert len(b_outcomes) == 4 and len(b_receipts) == 2
        assert [json.loads(row[0])["usage"]["input_tokens"] for row in b_receipts] == [
            7,
            None,
        ]

        reopened = native_batch.export_batch_provenance(
            "001", store=root, bundle_id=early.manifest.bundle_id
        )
        assert reopened.manifest == early.manifest
        steps.clear()
        a_pending = False
        control([*args, "679"], 0)
        assert steps == list(range(1, 679))
        assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == [
            0,
            1,
            0,
        ]
        assert service.calls(0).count("media") == service.calls(1).count("media") == 1
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            results = list(repository.iter_results("001"))
            receipts = repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
        assert len(results) == 36 and results[:4] == b_outcomes
        assert len(receipts) == 18 and receipts[:2] == b_receipts


@pytest.mark.parametrize("claim", ["prelude", "media", "repair"])
def test_gemini_resume_passes_share_selection_and_claim(
    tmp_path: Path, claim: str
) -> None:
    root, service = prepare_shards(tmp_path)

    def hold_b(slot: int, stage: str, raw: bytes) -> Response | None:
        if slot == 1 and stage == "job":
            return Response(200, stream=Parts(_running_job(raw)))
        return None

    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        service.override_shard = hold_b
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        if claim == "repair":

            def after_receipt(stage: str, _identity: str) -> None:
                if stage == "after_batch_member_receipt":
                    raise OSError("synthetic repair boundary")

            assert (
                native_batch.collect_batch(
                    "001", store=root, _fault=after_receipt
                ).outcome
                == "partial"
            )
            assert not facts(root, "gemini-source:")
        a_start, b_start = len(service.calls(0)), len(service.calls(1))

        def offer(slot: int, stage: str, raw: bytes) -> Response | None:
            if slot == 0 and stage == "file" and claim != "media":
                return Response(200, stream=Parts(_file_without_size(raw)))
            if slot == 0 and stage == "media" and claim == "media":
                return Response(503, stream=Parts(b""))
            return None

        service.override_shard = offer
        assert native_batch.resume_batch("001", store=root).outcome == "partial"
    assert service.calls(0)[a_start:] == ["job", "file"] + (
        ["media"] if claim == "media" else []
    )
    assert service.calls(1)[b_start:] == (
        ["job", "job", "file", "media", "file", "job"] if claim == "prelude" else []
    )
    marks = facts(root, "gemini-selection:")
    assert [mark["ordinal"] for mark in marks] == ([0, 0] if claim == "repair" else [0])
    assert len(facts(root, "gemini-admission:")) == 1
    cursors = facts(root, "gemini-source:")
    if claim == "repair":
        assert cursors[-1]["position"] == 1
    elif claim == "prelude":
        assert cursors[-1]["exhausted"]
    else:
        assert not cursors


@pytest.mark.parametrize("boundary", ["before", "after"])
def test_gemini_selection_cancellation_preserves_only_the_committed_mark(
    tmp_path: Path, boundary: str
) -> None:
    root, service = prepare_shards(tmp_path)
    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        calls = service.calls()

        def stop(stage: str, _identity: str) -> None:
            if stage == f"{boundary}_gemini_batch_selection":
                task = asyncio.current_task()
                assert task is not None
                task.cancel()

        async def collect_cancelled() -> None:
            call = asyncio.create_task(
                native_batch.acollect_batch("001", store=root, wait=True, _fault=stop)
            )
            with pytest.raises(asyncio.CancelledError):
                await call

        asyncio.run(collect_cancelled())
        assert service.calls() == calls
        assert not native_batch.get_batch_status("001", store=root).batch.local_stop
        assert not facts(root, "gemini-admission:")
        assert len(facts(root, "gemini-selection:")) == int(boundary == "after")
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert service.calls(int(boundary == "after")).count("media") == 1


@pytest.mark.parametrize("sticky", [False, True])
def test_gemini_failed_prelude_does_not_suppress_ready_sibling(
    tmp_path: Path, sticky: bool
) -> None:
    root, service = prepare_shards(tmp_path)
    hold_b = sticky

    def offer(slot: int, stage: str, raw: bytes) -> Response | None:
        if slot == 0 and stage == "file":
            fields = json.loads(raw)
            fields["sizeBytes"] = "not-size"
            return Response(200, stream=Parts(json.dumps(fields).encode()))
        if slot == 1 and stage == "job" and hold_b:
            return Response(200, stream=Parts(_running_job(raw)))
        return None

    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        service.override_shard = offer
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
        if sticky:
            assert native_batch.collect_batch("001", store=root).outcome == "error"
            hold_b = False
            assert native_batch.poll_batch("001", store=root).outcome == "error"
        result = native_batch.collect_batch("001", store=root, wait=True)
    assert result.outcome == "error"
    assert result.collection is not None and result.collection.failed_sources == 1
    assert service.calls(0).count("media") == 0 and service.calls(1).count("media") == 1
    assert facts(root, "gemini-source:")[-1]["exhausted"]


def test_gemini_changed_screened_suffix_preserves_committed_prefix(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    service.raw_result = service.results().replace(b'"code": 13', b'"code": 14')
    assert native_batch.resume_batch("001", store=root).outcome == "error"
    assert facts(root, "gemini-source:")[-1]["position"] == 1


def _session_echoes(form: str) -> dict[str, str]:
    session = SESSION if form == "full" else SESSION.removeprefix(ORIGIN)
    uri = session.replace(":", "%3A").replace("/", "%2f").replace("upload", "%75pload")
    # Four URI layers enclose two JSON escapes. Hiding the percent signs and
    # serializing the row adds two more layers, exposing the path on pass eight.
    escaped_path = session.replace("/", r"\u005cu002f")
    mixed = quote(escaped_path, safe="").replace("%", "%252525")
    return {
        "plain": session.replace("/", r"\u002f") if form == "escaped" else session,
        "uri": uri.replace("%", r"\u0025") if form == "escaped" else uri,
        "mixed": mixed.replace("%", r"\u0025"),
        "over-bound": uri.replace("%", "%" + "25" * 8),
    }


def _session_echo(line: bytes, echo: str) -> bytes:
    row = json.loads(line)
    part = row["response"]["candidates"][0]["content"]["parts"][0]
    part["text"] = part["text"][:-1] + ', "echo": "' + echo + '"}'
    return canonical_bytes(row)


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_gemini_result_session_echo_cannot_acquire_evidence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, form: str, capture: str
) -> None:
    for name, echo in _session_echoes(form).items():
        case = tmp_path / name
        root = case / "store"
        native_batch.prepare_batch(
            write_case(case, capture=capture),
            store=root,
            run_id="001",
            enable_remote=True,
        )
        service = Service(case)
        with installed(service):
            accept(root)
            service.scenario = "success"
            first, second = service.results().splitlines()
            unsafe = _session_echo(second, echo)
            service.raw_result = b"\n".join((first, unsafe, b""))
            payload, stderr = control(
                ["batch", "collect", "--run", "001", "--store", str(root)], 1
            )
            report = native_batch.export_batch_provenance("001", store=root)
        assert report.manifest.cut.member_receipt_count == 0
        assert not facts(root, "gemini-eof:")
        assert not facts(root, "gemini-source:")
        assert facts(root, "gemini-failure:")[0]["code"] == "source_integrity"
        forbidden = (b"private-session-marker", sha256(unsafe).hexdigest().encode())
        for path in root.rglob("*"):
            if path.is_file():
                contents = path.read_bytes()
                assert all(
                    value not in contents and value.decode() not in path.name
                    for value in forbidden
                )
        assert all(
            value
            not in canonical_bytes(payload) + stderr.encode() + caplog.text.encode()
            for value in forbidden
        )


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
def test_gemini_full_replay_screens_before_verifying_digest(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    root, service = batch
    accept(root)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
    line = service.results().splitlines()[0]
    key = json.loads(line)["key"]
    eighth_pass = "%" + "25" * 7
    benign = _session_echo(
        line, rf"100% complete, /docs/a%20b, C:\\notes, %ZZ, {eighth_pass}61"
    )
    retained = store.put(benign, "application/json")
    raw, screened = gemini_batch.read_retained_member(store, retained, key)
    assert raw == benign
    derivative = json.loads(screened[1].raw)

    def reject_hash(_value: bytes) -> str:
        pytest.fail("private replay bytes reached digest verification")

    monkeypatch.setattr(gemini_batch, "bytes_digest", reject_hash)
    # These last two values need a ninth pass and have harmless final text.
    # One leaves a URI octet at the limit and the other leaves a JSON escape.
    for echo in (
        *_session_echoes(form).values(),
        eighth_pass + "2561",
        eighth_pass + "5cu0061",
    ):
        unsafe = _session_echo(line, echo)
        candidate = json.loads(unsafe)["response"]["candidates"][0]
        assessment = candidate["content"]["parts"][0]["text"]
        for body in (unsafe, canonical_bytes(derivative | {"assessment": assessment})):
            # Model a hash-consistent row retained before the screen was fixed.
            identity = store.put(body, "application/json")
            with pytest.raises(BatchWireError, match="invalid or unsafe"):
                gemini_batch.read_retained_member(store, identity, key)
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize("form", ["full", "relative", "escaped"])
def test_gemini_minimal_replay_rejects_same_size_session_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    digest = gemini_batch.bytes_digest

    def screened_only(raw: bytes) -> str:
        assert b"private-session-marker" not in raw
        return digest(raw)

    for name, echo in _session_echoes(form).items():
        case = tmp_path / name
        root = case / "store"
        native_batch.prepare_batch(
            write_case(case, capture="minimal"),
            store=root,
            run_id="001",
            enable_remote=True,
        )
        service = Service(case)
        with installed(service):
            accept(root)
            service.scenario = "success"
            first, second = service.results().splitlines()
            unsafe = _session_echo(second, echo)
            service.raw_result = b"\n".join((first, second.ljust(len(unsafe)), b""))
            result = native_batch.collect_batch(
                "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
            )
            assert result.outcome == "partial"
            before = facts(root, "gemini-eof:"), facts(root, "gemini-source:")
            replacement = b"\n".join((first, unsafe, b""))
            assert len(replacement) == len(service.raw_result)
            service.raw_result = replacement
            with monkeypatch.context() as patch:
                patch.setattr(gemini_batch, "bytes_digest", screened_only)
                assert native_batch.resume_batch("001", store=root).outcome == "error"
            assert (facts(root, "gemini-eof:"), facts(root, "gemini-source:")) == before
            assert (
                native_batch.export_batch_provenance(
                    "001", store=root
                ).manifest.cut.member_receipt_count
                == 1
            )


def test_gemini_control_session_echo_cannot_bind_create(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch

    def offer(stage: str, raw: bytes) -> Response | None:
        if stage != "input":
            return None
        body = json.loads(raw)
        body["description"] = SESSION.removeprefix(ORIGIN)
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = offer
    with pytest.raises(LifecycleError, match="control evidence is unsafe"):
        native_batch.submit_batch("001", store=root)
    assert service.calls() == ["start", "finalize", "input"]
    assert all(
        b"private-session-marker" not in path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    )


@pytest.mark.parametrize("binding", ["job", "model", "input", "count", "file"])
def test_gemini_confirmation_must_match_previously_admitted_binding(
    batch: tuple[Path, Service], binding: str
) -> None:
    root, service = batch
    accept(root)

    def changed(stage: str, raw: bytes) -> Response | None:
        if (
            stage != ("file" if binding == "file" else "job")
            or "media" not in service.calls()
        ):
            return None
        body = json.loads(raw)
        if binding == "job":
            body["name"] = "batches/other"
        elif binding == "model":
            body["metadata"]["model"] = "models/other"
        elif binding == "input":
            body["metadata"]["inputConfig"]["fileName"] = "files/other"
        elif binding == "count":
            body["metadata"]["batchStats"]["requestCount"] = "02"
        else:
            body["sizeBytes"] = str(int(body["sizeBytes"]) + 1)
        return Response(200, stream=Parts(json.dumps(body).encode()))

    service.override = changed
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert service.calls().count("media") == 1
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize("phase", ["eof", "confirmation"])
@pytest.mark.parametrize("wait", [False, True])
def test_gemini_late_proof_is_never_published(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    wait: bool,
) -> None:
    root, service = batch
    accept(root)

    async def exercise() -> None:
        with batch_clock(monkeypatch) as clock:

            async def expire() -> None:
                clock.advance(31)

            def stalled(stage: str, raw: bytes) -> Response | None:
                if (phase == "eof" and stage == "media") or (
                    phase == "confirmation"
                    and stage == "job"
                    and "media" in service.calls()
                ):
                    return Response(200, stream=Parts(raw, on_eof=expire))
                return None

            service.override = stalled
            result = await native_batch.acollect_batch("001", store=root, wait=wait)
            assert result.outcome == "partial" and not result.batch.local_stop

    asyncio.run(exercise())
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


def test_gemini_progress_resets_admission_after_reopen(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)

    def unavailable(stage: str, _raw: bytes) -> Response | None:
        return Response(503, stream=Parts(b"")) if stage == "media" else None

    service.override = unavailable
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    service.override = None
    assert (
        native_batch.collect_batch(
            "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
        ).outcome
        == "partial"
    )
    service.override = unavailable
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    observed = facts(root, "gemini-admission:")
    assert [
        (entry["sequence"], entry["frontier"], entry["stalls"]) for entry in observed
    ] == [
        (1, 0, 1),
        (2, 0, 2),
        (3, 1, 1),
    ]


@pytest.mark.parametrize("kind", ["foreign-key", "prefix", "truncated", "conflict"])
def test_gemini_rejects_unproved_member_sequences(
    batch: tuple[Path, Service], kind: str
) -> None:
    root, service = batch
    accept(root)
    success, error = service.results().splitlines()
    row = json.loads(error)
    key = row["key"]
    if kind == "foreign-key":
        row["key"] = key[:-1] + ("0" if key.endswith("1") else "1")
    if kind == "prefix":
        row["key"] = key[:-1]
    if kind == "conflict":
        row["key"] = json.loads(success)["key"]
    suffix = json.dumps(row).encode()
    service.raw_result = (
        success + b"\n" + (suffix[:-1] if kind == "truncated" else suffix)
    )
    result = native_batch.collect_batch("001", store=root)
    assert (result.outcome, result.batch.missing_members) == ("error", 2)
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize(
    ("phase", "fault", "message"),
    [
        pytest.param("start", "missing", None, id="start-missing-session"),
        pytest.param(
            "start", "foreign", "upload session is invalid", id="start-foreign-session"
        ),
        pytest.param("finalize", "missing-status", None, id="finalize-missing-status"),
        pytest.param(
            "finalize", "active", "finalize status conflicts", id="finalize-active"
        ),
        pytest.param("finalize", "missing-file", None, id="finalize-missing-file"),
        pytest.param(
            "finalize", "size", "Invalid Gemini Batch wire metadata", id="finalize-size"
        ),
        pytest.param(
            "finalize",
            "digest",
            "Invalid Gemini Batch wire metadata",
            id="finalize-digest",
        ),
    ],
)
def test_gemini_unproved_upload_acknowledgement_never_replays(
    batch: tuple[Path, Service], phase: str, fault: str, message: str | None
) -> None:
    from base64 import b64encode

    root, service = batch

    def offer(stage: str, raw: bytes) -> Response | None:
        if stage != phase:
            return None
        if phase == "start":
            headers = (
                {"x-goog-upload-url": ORIGIN + "/outside-fixture/session"}
                if fault == "foreign"
                else {}
            )
            return Response(200, headers=headers, stream=Parts(raw))
        fields = json.loads(raw)
        headers = {"x-goog-upload-status": "final"}
        if fault == "missing-status":
            headers.clear()
        elif fault == "active":
            headers["x-goog-upload-status"] = "active"
        elif fault == "missing-file":
            del fields["file"]["name"]
        elif fault == "size":
            fields["file"]["sizeBytes"] = str(service.get("size") + 1)
        else:
            fields["file"]["sha256Hash"] = b64encode(bytes(32)).decode()
        return Response(200, headers=headers, stream=Parts(canonical_bytes(fields)))

    service.override = offer
    if message is None:
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    else:
        with pytest.raises(LifecycleError, match=message):
            native_batch.submit_batch("001", store=root)
    assert facts(root, "gemini-http:")[-1]["outcome"] == (
        "pending" if message is None else "integrity"
    )
    assert not list(root.glob("runs/*/batch/operations/*.json"))
    service.override = None
    assert native_batch.submit_batch("001", store=root).outcome == "partial"
    assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 0
    assert service.calls() == (["start"] if phase == "start" else ["start", "finalize"])


@pytest.mark.parametrize("failure", ["framing", "connection"])
def test_gemini_failed_create_transport_cannot_be_resubmitted(
    batch: tuple[Path, Service], failure: str
) -> None:
    from httpx2 import ConnectError, RemoteProtocolError

    root, service = batch

    def interrupt(stage: str, _raw: bytes) -> Response | None:
        if stage == "create":
            if failure == "framing":
                raise RemoteProtocolError(PRIVATE)
            raise ConnectError(PRIVATE)
        return None

    service.override = interrupt
    if failure == "framing":
        with pytest.raises(LifecycleError, match="response framing was interrupted"):
            native_batch.submit_batch("001", store=root)
    else:
        assert native_batch.submit_batch("001", store=root).outcome == "partial"
    diagnostic = facts(root, "gemini-http:")[-1]
    assert (diagnostic["phase"], diagnostic["outcome"], diagnostic["status"]) == (
        "completion",
        "integrity" if failure == "framing" else "pending",
        None,
    )
    assert PRIVATE not in json.dumps(diagnostic)
    service.override = None
    assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 0
    assert native_batch.submit_batch("001", store=root).outcome == "partial"
    assert service.calls() == ["start", "finalize", "input", "create"]


@pytest.mark.parametrize(
    "contradiction", ["inline-output", "different-output", "count"]
)
def test_gemini_poll_cannot_admit_contradictory_result_binding(
    batch: tuple[Path, Service], contradiction: str
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1

    def offer(stage: str, raw: bytes) -> Response | None:
        if stage != "job":
            return None
        job = json.loads(raw)
        if contradiction == "inline-output":
            job["response"]["inlinedResponses"] = []
        elif contradiction == "different-output":
            job["response"]["responsesFile"] = "files/OtherOutput"
        else:
            job["metadata"]["batchStats"]["requestCount"] = "3"
        return Response(200, stream=Parts(canonical_bytes(job)))

    service.override = offer
    result = native_batch.poll_batch("001", store=root)
    assert (result.outcome, result.batch.missing_members) == ("error", 2)
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert service.calls() == ["start", "finalize", "input", "create", "job"]
    assert not facts(root, "gemini-source:")
    assert not facts(root, "gemini-eof:")


@pytest.mark.parametrize("status", [302, 403])
def test_gemini_rejected_poll_closes_unread_response(
    batch: tuple[Path, Service], status: int
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    rejected = Parts(PRIVATE.encode())
    service.override = lambda stage, _: (
        Response(status, stream=rejected) if stage == "job" else None
    )

    assert native_batch.poll_batch("001", store=root).outcome == "error"
    assert rejected.reads == 0 and rejected.closed
    diagnostic = facts(root, "gemini-http:")[-1]
    assert (diagnostic["outcome"], diagnostic["status"]) == ("integrity", status)
    assert PRIVATE not in json.dumps(diagnostic)
    assert "media" not in service.calls()


def test_gemini_terminal_job_cannot_regress_to_running(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    service.override = lambda stage, raw: (
        Response(200, stream=Parts(_running_job(raw))) if stage == "job" else None
    )

    result = native_batch.poll_batch("001", store=root)
    assert (result.outcome, result.batch.missing_members) == ("error", 2)
    assert facts(root, "gemini-failure:")[-1]["code"] == "source_integrity"
    assert "media" not in service.calls()


@pytest.mark.parametrize("field", ["usageMetadata", "assessment"])
def test_gemini_bad_output_or_usage_does_not_invent_usage_or_success(
    batch: tuple[Path, Service], field: str
) -> None:
    root, service = batch
    accept(root)
    success, error = service.results().splitlines()
    row = json.loads(success)
    body = row["response"]
    body["usageMetadata"] = True
    if field == "assessment":
        body["candidates"][0]["content"]["parts"][0]["text"] = "{"
    service.raw_result = canonical_bytes(row) + b"\n" + error + b"\n"

    collected = native_batch.collect_batch("001", store=root)
    assert (collected.outcome, collected.batch.missing_members) == ("ok", 0)
    assert native_batch.resume_batch("001", store=root).outcome == "ok"
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert [
            (result.item_id, result.status)
            for result in repository.iter_results("001")
            if isinstance(result, RubricResult)
        ] == [
            ("002", "invalid" if field == "assessment" else "complete"),
            ("002", "invalid" if field == "assessment" else "complete"),
            ("001", "errored"),
            ("001", "errored"),
        ]
        usage = [
            json.loads(raw)["usage"]
            for (raw,) in repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
    assert len(usage) == 2
    assert all(
        item["input_tokens"] is None and item["output_tokens"] is None for item in usage
    )


def test_gemini_keyed_failure_requires_rpc_code(batch: tuple[Path, Service]) -> None:
    root, service = batch
    accept(root)
    success, error = service.results().splitlines()
    row = json.loads(error)
    del row["status"]["code"]
    service.raw_result = success + b"\n" + canonical_bytes(row) + b"\n"

    collected = native_batch.collect_batch("001", store=root)
    assert (collected.outcome, collected.batch.missing_members) == ("error", 2)
    assert not facts(root, "gemini-source:")
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))


def test_gemini_successful_create_with_failed_client_close_is_still_durable(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = batch

    async def failed_close(_transport: MockTransport) -> None:
        raise OSError("synthetic client cleanup failure")

    with monkeypatch.context() as patch:
        patch.setattr(MockTransport, "aclose", failed_close)
        with pytest.raises(LifecycleError, match="Gemini Batch cleanup failed"):
            native_batch.submit_batch("001", store=root)
    assert native_batch.get_batch_status("001", store=root).batch.accepted_jobs == 1
    calls = service.calls()
    assert calls == ["start", "finalize", "input", "create"]
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    assert service.calls() == calls


def test_gemini_v16_rejects_changed_sealed_version_and_limits(
    batch: tuple[Path, Service],
) -> None:
    from pydantic import ValidationError

    from judgmentllm.batch_models import BatchLimitsV1
    from judgmentllm.preparation import open_prepared_run
    from judgmentllm.preparation.manifest import ExecutableRunManifestV16

    root, service = batch
    with open_prepared_run("001", store=root) as prepared:
        values = prepared.manifest.model_dump(mode="json")
    values["schema_version"] = "16"
    with pytest.raises(ValidationError, match="supported integer 16"):
        ExecutableRunManifestV16.model_validate_json(canonical_bytes(values))
    unsealed_limits = BatchLimitsV1(max_members=15, max_record_bytes=65_536)
    with pytest.raises(ValidationError, match="Invalid evidence record"):
        GeminiBatchExecutionContextV1(model="synthetic-batch", limits=unsealed_limits)
    assert service.calls() == []


@pytest.mark.parametrize(
    ("selector", "field", "value", "reason"),
    [
        pytest.param(
            {"record_type": "gemini_batch_carrier_v1"},
            "manifest_sha256",
            "0" * 64,
            "carrier differs from the run",
            id="carrier-seal",
        ),
        pytest.param(
            {"record_type": "gemini_batch_http_v1", "phase": "headers"},
            "carrier_sha256",
            "0" * 64,
            "HTTP carrier differs from its cut",
            id="http-carrier",
        ),
        pytest.param(
            {"record_type": "gemini_batch_http_v1", "phase": "completion"},
            "request_id",
            "req_other",
            "headers differ",
            id="completion-headers",
        ),
        pytest.param(
            {"remote_id": INPUT, "outcome": "accepted"},
            "intent_sha256",
            "0" * 64,
            "upload binding differs",
            id="upload-intent",
        ),
        pytest.param(
            {"record_type": "gemini_batch_create_v1"},
            "input.file",
            "files/OtherUpload",
            "create binding differs",
            id="create-upload",
        ),
        pytest.param(
            {"record_type": "gemini_batch_job_v1"},
            "model",
            "models/other",
            "job differs",
            id="job-model",
        ),
        pytest.param(
            {"record_type": "gemini_batch_file_v1"},
            "source_id",
            "0" * 64,
            "File binding differs",
            id="file-source",
        ),
        pytest.param(
            {"record_type": "gemini_batch_eof_v1"},
            "binding.source_id",
            "0" * 64,
            "EOF lacks its File",
            id="eof-file",
        ),
        pytest.param(
            {"run_id": "001", "position": 1},
            "prefix_sha256",
            "0" * 64,
            "cursor differs",
            id="cursor-prefix",
        ),
        pytest.param(
            {"record_type": "gemini_batch_admission_v1"},
            "source_id",
            "0" * 64,
            "admission differs",
            id="admission-source",
        ),
        pytest.param(
            {"record_type": "gemini_batch_admission_v1"},
            "entity_id",
            "gemini-foreign:fixture",
            "admission namespace differs",
            id="admission-namespace",
        ),
        pytest.param(
            {"record_type": "gemini_batch_selection_v1"},
            "sequence",
            2,
            "selection mark differs",
            id="selection-sequence",
        ),
        pytest.param(
            {"record_type": "gemini_batch_http_v1", "phase": "headers"},
            "entity_id",
            "gemini-foreign:headers",
            "control identity differs",
            id="headers-identity",
        ),
    ],
)
def test_gemini_named_audit_rejects_rebound_control(
    batch: tuple[Path, Service],
    selector: dict[str, object],
    field: str,
    value: object,
    reason: str,
) -> None:
    root, service = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    controls = _audit_rows(root, report, "controls.jsonl")
    control = next(
        row
        for row in controls
        if all(row["record"].get(key) == expected for key, expected in selector.items())
    )
    record = control["record"]
    prefix, _, field_name = field.partition(".")
    if field == "entity_id":
        control[field] = value
    elif field_name:
        record[prefix][field_name] = value
    else:
        record[field] = value

    # Rebind both the fact and its copied companion so the named reader must
    # validate the relationships inside the original cut.
    raw = canonical_bytes(record)
    with Repository(root) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        artifact = store.put(raw, "application/json")
        repository.register_artifact("001", artifact)
        control["receipt_sha256"] = artifact.sha256
        with repository.transaction():
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' "
                "AND name='batch_facts_immutable_update'"
            ).fetchone()
            repository.connection.execute("DROP TRIGGER batch_facts_immutable_update")
            changed = repository.connection.execute(
                "UPDATE batch_facts SET entity_id=?, receipt_sha256=?, record_json=? "
                "WHERE run_id=? AND fact_seq=?",
                (
                    control["entity_id"],
                    artifact.sha256,
                    raw.decode(),
                    "001",
                    control["fact_seq"],
                ),
            )
            assert changed.rowcount == 1
            repository.connection.execute(trigger)
    _forge_audit_companion(root, report, "controls", controls)
    calls = service.calls()
    with pytest.raises(IntegrityError, match=reason):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        pytest.param("controls", "named audit control set differs", id="controls"),
        pytest.param("members", "named audit member set differs", id="members"),
        pytest.param(
            "preparation", "named audit preparation differs", id="preparation"
        ),
        pytest.param(
            "results", "audit member results differ from the cut", id="results"
        ),
    ],
)
def test_gemini_named_audit_rejects_incomplete_or_misbound_companions(
    batch: tuple[Path, Service], damage: str, reason: str
) -> None:
    root, _ = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    companion = "controls" if damage == "controls" else "members"
    records = _audit_rows(root, report, companion + ".jsonl")
    if damage in ("controls", "members"):
        records.pop()
    elif damage == "preparation":
        records[0]["preparation"]["position"] += 1
    else:
        settled = next(row for row in records if row["result_ids"])
        settled["result_ids"] = []
    _forge_audit_companion(root, report, companion, records)
    with pytest.raises(IntegrityError, match=reason):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)


def test_gemini_audit_v4_codecs_reject_string_versions(
    batch: tuple[Path, Service],
) -> None:
    from pydantic import ValidationError

    root, service = batch
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    for value in (report, report.manifest):
        payload = value.model_dump(mode="json")
        payload["schema_version"] = "4"
        with pytest.raises(ValidationError):
            type(value).model_validate_json(canonical_bytes(payload))
    assert not service.calls()


@pytest.mark.parametrize(
    "damage",
    ["headers-outcome", "completion-header", "unbound-request-id", "terminal-output"],
)
def test_gemini_durable_evidence_cannot_invent_headers_or_terminal_output(
    batch: tuple[Path, Service], damage: str
) -> None:
    from pydantic import ValidationError

    from judgmentllm.gemini_batch_models import GeminiBatchJobV1

    root, _ = batch
    accept(root)
    if damage == "terminal-output":
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            (value,) = repository.connection.execute(
                "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='status'",
                ("001",),
            ).fetchone()
        job = json.loads(value)
        assert job["output_file"] != job["input_file"]
        job["output_file"] = job["input_file"]
        with pytest.raises(ValidationError, match="Invalid evidence record"):
            GeminiBatchJobV1.model_validate_json(canonical_bytes(job))
        return

    phase = "headers" if damage == "headers-outcome" else "completion"
    event = next(row for row in facts(root, "gemini-http:") if row["phase"] == phase)
    if damage == "headers-outcome":
        event["outcome"] = "observed"
    elif damage == "completion-header":
        event["header_sha256"] = None
    else:
        assert event["request_id"] is not None
        event.update(status=None, header_sha256=None)
    with pytest.raises(ValidationError, match="Invalid evidence record"):
        GeminiBatchHTTPV1.model_validate_json(canonical_bytes(event))


@pytest.mark.parametrize("damage", ["length", "digest", "private"])
def test_gemini_named_audit_rejects_damaged_retained_member_bytes(
    batch: tuple[Path, Service], damage: str
) -> None:
    from judgmentllm.providers.gemini_batch import FIXTURE_KEY

    root, service = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    members = _audit_rows(root, report, "members.jsonl")
    evidence = next(
        link["evidence"]
        for link in members
        if link["evidence"]["disposition"] == "exact"
    )
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        path = repository.run_directory("001") / evidence["retained"]["relative_path"]
    raw = path.read_bytes()
    if damage == "length":
        bad, reason = raw[:-1], "retained member length differs"
    else:
        serving_model = b"different-synthetic-serving-version"
        assert raw.count(serving_model) == 1
        if damage == "private":
            value = FIXTURE_KEY.encode().ljust(len(serving_model), b"_")
            reason = "retained member is unsafe"
        else:
            value = b"Different-synthetic-serving-version"
            reason = "retained member digest differs"
        bad = raw.replace(serving_model, value)
        assert len(bad) == len(raw)
    path.write_bytes(bad)
    calls = service.calls()
    with pytest.raises(IntegrityError, match=reason):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


def test_gemini_fixture_without_pinned_distribution_never_forwards(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib.metadata import PackageNotFoundError

    from judgmentllm.providers import gemini_batch as adapter

    root, service = batch
    installed_version = adapter.version

    def missing(name: str) -> str:
        if name == "google-genai":
            raise PackageNotFoundError(name)
        return installed_version(name)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "version", missing)
        with pytest.raises(LifecycleError) as error:
            native_batch.submit_batch("001", store=root)
        assert isinstance(error.value.__context__, IntegrityError)
        assert (
            str(error.value.__context__)
            == "Gemini Batch fixture runtime differs from its seal"
        )
    assert not facts(root, "gemini-http:")
    assert native_batch.get_batch_status("001", store=root).batch.accepted_jobs == 0
    assert native_batch.submit_batch("001", store=root).outcome == "partial"
    assert not service.calls()


def test_gemini_v16_refuses_frozen_resume_before_admitting_fixture(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = batch

    def forbidden(_context: GeminiBatchExecutionContextV1) -> Any:
        pytest.fail("frozen resume admitted a Gemini Batch fixture")

    monkeypatch.setattr(native_batch, "_admit_gemini_fixture", forbidden)
    with pytest.raises(LifecycleError) as denied:
        native_batch.resume_batch("001", store=root, use_frozen_snapshot=True)
    assert denied.value.category == "validation"
    assert not service.calls()


def test_gemini_v16_marker_cannot_be_bound_to_another_run_model(tmp_path: Path) -> None:
    run = RunRecord(
        run_id="001",
        provider="gemini",
        endpoint="models.generate_content",
        model="synthetic-batch",
        task_kind="rubric",
        capture="full",
    )
    context = GeminiBatchExecutionContextV1(model="different-model")
    with Repository(tmp_path / "store") as repository:
        with pytest.raises(IntegrityError, match="marker differs from its run"):
            repository.create_run(run, _gemini_batch_execution=context)
        assert (
            repository.connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            == 0
        )
        assert (
            repository.connection.execute("SELECT COUNT(*) FROM batch_runs").fetchone()[
                0
            ]
            == 0
        )


@pytest.mark.parametrize(
    ("stage", "failure"),
    [
        pytest.param("job", "cancelled-close", id="poll-close-interrupted"),
        pytest.param("media", "close", id="media-close-failed"),
        pytest.param("media", "timeout", id="media-read-timeout"),
    ],
)
def test_gemini_read_cleanup_cannot_turn_proof_into_source_failure(
    batch: tuple[Path, Service], stage: str, failure: str
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    if stage == "media":
        assert native_batch.poll_batch("001", store=root).outcome == "ok"

    async def at_eof() -> None:
        if failure == "timeout":
            raise TimeoutError("synthetic read deadline")

    async def at_close() -> None:
        if failure == "cancelled-close":
            raise asyncio.CancelledError
        if failure == "close":
            raise OSError("synthetic response close failure")

    streams: list[Parts] = []

    def override(current: str, raw: bytes) -> Response | None:
        if current != stage:
            return None
        stream = Parts(raw, on_eof=at_eof, on_close=at_close)
        streams.append(stream)
        return Response(200, stream=stream)

    service.override = override
    action = native_batch.poll_batch if stage == "job" else native_batch.collect_batch
    if failure == "timeout":
        assert action("001", store=root).outcome == "partial"
    else:
        with pytest.raises(LifecycleError, match="cleanup"):
            action("001", store=root)
    assert len(streams) == 1 and streams[0].closed and streams[0].reads == 2
    completion = facts(root, "gemini-http:")[-1]
    assert (completion["phase"], completion["stage"], completion["outcome"]) == (
        "completion",
        stage,
        "budget" if failure == "timeout" else "cleanup",
    )
    assert not facts(root, "gemini-failure:")
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")

    service.override = None
    assert native_batch.resume_batch("001", store=root).outcome == "ok"
    assert service.calls().count("create") == 1
    assert service.calls().count("media") == (2 if stage == "media" else 1)


@pytest.mark.parametrize("interrupt", [False, True], ids=["direct", "reopen"])
def test_gemini_empty_eof_is_durable_with_members_still_pending(
    batch: tuple[Path, Service], interrupt: bool
) -> None:
    root, service = batch
    accept(root)
    service.raw_result = b""

    def fault(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise KeyboardInterrupt

    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(native_batch.acollect_batch("001", store=root, _fault=fault))
        assert not facts(root, "gemini-source:")
        assert facts(root, "gemini-eof:")[-1]["rows"] == []
        calls = service.calls()
        report = native_batch.resume_batch("001", store=root)
        assert service.calls() == calls
    else:
        report = native_batch.collect_batch("001", store=root)

    assert (report.outcome, report.batch.missing_members) == ("partial", 2)
    assert facts(root, "gemini-eof:")[-1]["rows"] == []
    cursor = facts(root, "gemini-source:")[-1]
    assert (cursor["position"], cursor["exhausted"]) == (0, True)
    assert service.calls().count("media") == 1
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert not list(repository.iter_results("001"))


def test_gemini_last_committed_member_repairs_cursor_without_redownload(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    cursors = 0

    def fault(stage: str, _identity: str) -> None:
        nonlocal cursors
        if stage == "before_gemini_batch_cursor":
            cursors += 1
            if cursors == 2:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(native_batch.acollect_batch("001", store=root, _fault=fault))
    before = facts(root, "gemini-source:")[-1]
    assert before["position"] == 1 and not before.get("exhausted", False)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        rows = list(repository.iter_results("001"))
        usage = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
        ).fetchall()
    assert len(rows) == 4 and len(usage) == 2
    assert [json.loads(row[0])["usage"]["input_tokens"] for row in usage] == [7, None]

    calls = service.calls()
    assert native_batch.resume_batch("001", store=root).outcome == "ok"
    after = facts(root, "gemini-source:")[-1]
    assert (after["position"], after["exhausted"]) == (2, True)
    assert service.calls() == calls
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert list(repository.iter_results("001")) == rows
        assert (
            repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
            == usage
        )


@pytest.mark.parametrize("cut", ["prelude", "prelude-job", "confirmation"])
def test_gemini_collection_rejects_changed_prelude_and_confirmation(
    batch: tuple[Path, Service], cut: str
) -> None:
    root, service = batch
    accept(root)
    if cut == "prelude":
        # Keep the binding and then present a different valid size at the next prelude.
        service.override = lambda stage, raw: (
            Response(503, stream=Parts(raw)) if stage == "media" else None
        )
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
        service.raw_result = service.results() + b" "
    else:
        # The returned file still has the admitted size, but the job completes
        # for a different, well-formed output File before the final check.
        def override(stage: str, raw: bytes) -> Response | None:
            if stage == "job" and (cut == "prelude-job" or "media" in service.calls()):
                return Response(
                    200, stream=Parts(raw.replace(OUTPUT.encode(), b"files/New_Output"))
                )
            return None

        service.override = override

    calls = service.calls()
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert service.calls()[len(calls) :].count("media") == int(cut == "confirmation")
    assert len(facts(root, "gemini-admission:")) == int(cut != "prelude-job")
    assert facts(root, "gemini-failure:")[-1]["code"] == "source_integrity"
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


def test_gemini_create_cannot_admit_a_job_owned_by_another_shard(
    tmp_path: Path,
) -> None:
    root, service = prepare_shards(tmp_path)

    def substitute(slot: int, stage: str, raw: bytes) -> Response | None:
        if slot == 1 and stage == "create":
            body = json.loads(raw)
            body["name"] = JOB
            return Response(200, stream=Parts(canonical_bytes(body)))
        return None

    service.override_shard = substitute
    with installed(service):
        with pytest.raises(LifecycleError):
            native_batch.submit_batch("001", store=root)
        assert native_batch.get_batch_status("001", store=root).batch.accepted_jobs == 1
        assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 1
    assert [service.calls(slot).count("create") for slot in (0, 1)] == [1, 1]
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert (
            repository.connection.execute(
                "SELECT remote_id FROM submissions WHERE run_id=? AND certainty='accepted'",
                ("001",),
            ).fetchone()[0]
            == JOB
        )


@pytest.mark.parametrize("damage", ["crlf", "extra-records", "oversized-screened-row"])
def test_gemini_invalid_physical_result_cannot_publish_an_eof(
    batch: tuple[Path, Service], damage: str
) -> None:
    from judgmentllm._gemini_batch_wire import MEDIA_LIMIT

    root, service = batch
    accept(root)
    success, error = service.results().splitlines()
    if damage == "crlf":
        service.raw_result = success + b"\r\n" + error + b"\n"
    elif damage == "extra-records":
        service.raw_result = (success + b"\n") * 5
    else:
        row = json.loads(success)
        body = row["response"]
        body["responseId"] = "invalid response id"
        part = body["candidates"][0]["content"]["parts"][0]
        part["text"] = ""
        part["text"] = "x" * (MEDIA_LIMIT - len(canonical_bytes(row)) - 1)
        service.raw_result = canonical_bytes(row) + b"\n"
        assert len(service.raw_result) == MEDIA_LIMIT
    result = native_batch.collect_batch("001", store=root)
    assert (result.outcome, result.batch.missing_members) == ("error", 2)
    assert service.calls().count("media") == 1
    assert facts(root, "gemini-failure:")[-1]["code"] == "source_integrity"
    assert not facts(root, "gemini-eof:")
    assert not facts(root, "gemini-source:")


@pytest.mark.parametrize("damage", ["noncanonical-retained-row", "response-kind"])
def test_gemini_replay_and_interpreter_reject_incompatible_screened_evidence(
    batch: tuple[Path, Service], damage: str
) -> None:
    from judgmentllm.providers.gemini_batch_response import parse

    root, service = batch
    accept(root)
    _, error = service.results().splitlines()
    key = json.loads(error)["key"]
    _, response, _, screened, _ = screen_row(error, {key}, credential=FIXTURE_KEY)
    assert (
        screen_row(screened, {key}, credential=FIXTURE_KEY, replay=True)[3] == screened
    )
    with pytest.raises(BatchWireError, match="invalid or unsafe"):
        if damage == "noncanonical-retained-row":
            screen_row(screened + b" ", {key}, credential=FIXTURE_KEY, replay=True)
        else:
            parse(response.model_copy(update={"kind": "response"}))
    assert "media" not in service.calls()


def test_gemini_named_audit_v4_round_trips_local_stop(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    baseline = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(baseline, BatchAuditReportV4)
    before = service.calls()
    lifecycle.cancel_run("001", store=root)
    closed = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(closed, BatchAuditReportV4)
    restored = BatchAuditReportV4.model_validate_json(canonical_bytes(closed))
    assert restored == closed
    assert closed.manifest.bundle_id != baseline.manifest.bundle_id
    saved = export_batch_audit("001", root, bundle_id=closed.manifest.bundle_id)
    assert saved.manifest == restored.manifest
    assert any(
        row["kind"] == "stop" for row in _audit_rows(root, restored, "controls.jsonl")
    )
    assert service.calls() == before


def test_gemini_named_audit_checks_original_member_crosswalk(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    with Repository(root) as repository, repository.transaction():
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='batch_members_no_update'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER batch_members_no_update")
        result = repository.connection.execute(
            "UPDATE batch_members SET position=position+2 WHERE run_id=? AND position=1",
            ("001",),
        )
        assert result.rowcount == 1
        repository.connection.execute(trigger)
    with pytest.raises(IntegrityError, match="audit membership differs from the seal"):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert not service.calls()


def _rewrite_gemini_fact(
    root: Path,
    selector: dict[str, object],
    updates: dict[str, object],
    *,
    latest: bool = False,
) -> None:
    """Keep the blob and ledger digest valid while breaking a semantic binding."""
    with Repository(root) as repository, repository.transaction():
        rows = repository.connection.execute(
            "SELECT fact_seq,record_json FROM batch_facts WHERE run_id=? "
            "ORDER BY fact_seq DESC",
            ("001",),
        ).fetchall()
        records = [(sequence, json.loads(raw)) for sequence, raw in rows]
        matches = [
            (sequence, record)
            for sequence, record in records
            if all(record.get(key) == expected for key, expected in selector.items())
        ]
        assert matches and (latest or len(matches) == 1)
        sequence, record = matches[0]
        raw = canonical_bytes(record | updates)
        store = ArtifactStore(repository.run_directory("001"), create=False)
        artifact = store.put(raw, "application/json")
        repository.register_artifact("001", artifact)
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='batch_facts_immutable_update'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER batch_facts_immutable_update")
        assert (
            repository.connection.execute(
                "UPDATE batch_facts SET receipt_sha256=?,record_json=? "
                "WHERE run_id=? AND fact_seq=?",
                (artifact.sha256, raw.decode(), "001", sequence),
            ).rowcount
            == 1
        )
        repository.connection.execute(trigger)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        pytest.param("status", "status differs from the accepted receipt", id="status"),
        pytest.param("cursor", "source evidence differs", id="cursor"),
        pytest.param("rotation", "selection mark differs from its seal", id="rotation"),
        pytest.param("admission", "admission differs from its source", id="admission"),
        pytest.param(
            "create", "create receipt lacks its original File binding", id="create"
        ),
    ],
)
def test_gemini_reopen_rejects_rehashed_incompatible_progress(
    batch: tuple[Path, Service], damage: str, reason: str
) -> None:
    root, service = batch
    accept(root)
    selector: dict[str, object]
    updates: dict[str, object]
    if damage == "status":
        selector = {"record_type": "gemini_batch_job_v1"}
        updates = {"model": "models/Other"}
    elif damage == "create":
        selector = {"record_type": "gemini_batch_create_v1"}
        updates = {"model": "models/Other"}
    else:
        # A well-formed but unavailable result lets us retain admission without
        # a frontier. The cursor fault instead starts with one real receipt.
        if damage == "admission":
            service.override = lambda stage, raw: (
                Response(503, stream=Parts(raw)) if stage == "media" else None
            )
        assert (
            native_batch.collect_batch(
                "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
            ).outcome
            == "partial"
        )
        if damage == "cursor":
            selector = {"position": 1, "schema_version": 1}
            updates = {"prefix_sha256": "0" * 64}
        elif damage == "rotation":
            selector = {"record_type": "gemini_batch_selection_v1"}
            updates = {"ordinal": 1}
        else:
            selector = {"record_type": "gemini_batch_admission_v1"}
            updates = {"frontier": 1}

    _rewrite_gemini_fact(root, selector, updates, latest=damage == "status")
    prior_calls = service.calls()
    observe = (
        native_batch.resume_batch if damage == "create" else native_batch.collect_batch
    )
    with pytest.raises(LifecycleError) as refused:
        observe("001", store=root)
    assert refused.value.category == "execution"
    assert isinstance(refused.value.__context__, IntegrityError)
    assert reason in str(refused.value.__context__)
    assert service.calls() == prior_calls


def test_gemini_reopen_rechecks_the_adapter_context_before_forwarding(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = batch
    substitute = GeminiBatchAdapter(
        GeminiBatchExecutionContextV1(model="synthetic-other"),
        transport=MockTransport(service.request),
    )

    def admit(_context: GeminiBatchExecutionContextV1) -> GeminiBatchAdapter:
        return substitute

    with monkeypatch.context() as patch:
        patch.setattr(native_batch, "_admit_gemini_fixture", admit)
        with pytest.raises(LifecycleError) as denied:
            native_batch.submit_batch("001", store=root)
        assert isinstance(denied.value.__context__, IntegrityError)
        assert (
            str(denied.value.__context__)
            == "Gemini Batch adapter differs from the seal"
        )
        assert not service.calls()
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1


def test_gemini_unproved_media_exhaustion_is_sticky_across_wait_and_collect(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    responses: list[Parts] = []

    def unavailable(stage: str, raw: bytes) -> Response | None:
        if stage != "media":
            return None
        response = Parts(raw)
        responses.append(response)
        return Response(503, stream=response)

    service.override = unavailable
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert native_batch.collect_batch("001", store=root, wait=True).outcome == "partial"
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    assert [record["stalls"] for record in facts(root, "gemini-admission:")] == [
        1,
        2,
        3,
    ]
    assert [(stream.reads, stream.closed) for stream in responses] == [(0, True)] * 3
    assert [row["code"] for row in facts(root, "gemini-failure:")] == [
        "collection_no_progress"
    ]
    calls = service.calls()
    assert [
        action("001", store=root).outcome
        for action in (
            native_batch.resume_batch,
            native_batch.poll_batch,
            native_batch.collect_batch,
        )
    ] == ["error"] * 3
    assert service.calls() == calls
    assert not facts(root, "gemini-eof:")


def test_gemini_named_completed_header_evidence_must_exist_at_the_cut(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    controls = _audit_rows(root, report, "controls.jsonl")
    index, control = next(
        (index, row)
        for index, row in enumerate(controls)
        if row["record"].get("stage") == "job"
        and row["record"].get("phase") == "completion"
    )
    replacement = control["record"] | {"header_sha256": "0" * 64}
    digest = sha256(canonical_bytes(replacement)).hexdigest()
    _rewrite_gemini_fact(
        root,
        {"call_id": replacement["call_id"], "phase": "completion"},
        {"header_sha256": "0" * 64},
    )
    controls[index] = control | {"record": replacement, "receipt_sha256": digest}
    _forge_audit_companion(root, report, "controls", controls)
    calls = service.calls()
    with pytest.raises(IntegrityError, match="audit lacks associated evidence"):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


def test_gemini_legacy_fixture_cut_keeps_original_unattributed_http_facts(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = batch

    def bind_legacy(session: gemini_batch.GeminiBatchSession) -> None:
        def record(value: GeminiBatchHTTPV1) -> str:
            return session._fact(  # pyright: ignore[reportPrivateUsage]
                f"gemini-http:{value.call_id}:{value.phase}", value, diagnostic=True
            )

        session.transport.bind(session.io, record)

    with monkeypatch.context() as legacy:
        legacy.setattr(gemini_batch.GeminiBatchSession, "bind_carrier", bind_legacy)
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    early = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(early, BatchAuditReportV4)
    prior_http = facts(root, "gemini-http:")
    assert prior_http and all("carrier_sha256" not in row for row in prior_http)
    assert not facts(root, "gemini-carrier")

    assert native_batch.resume_batch("001", store=root).outcome == "ok"
    (carrier,) = facts(root, "gemini-carrier")
    assert carrier["carrier"] == "synthetic_fixture" and carrier["route"] == "fixture"
    assert facts(root, "gemini-http:")[: len(prior_http)] == prior_http
    reopened = native_batch.export_batch_provenance(
        "001", store=root, bundle_id=early.manifest.bundle_id
    )
    assert reopened.manifest == early.manifest
    assert service.calls().count("create") == 1


def test_gemini_named_audit_requires_the_retained_member_identity(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    members = _audit_rows(root, report, "members.jsonl")
    digest = next(
        link["evidence"]["retained"]["sha256"]
        for link in members
        if link["evidence"]["kind"] == "response"
    )
    # Keep the cut, companion, receipt and blob unchanged. Only its registered
    # media type disagrees with the immutable receipt.
    with Repository(root) as repository, repository.transaction():
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='artifacts_no_update'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER artifacts_no_update")
        assert (
            repository.connection.execute(
                "UPDATE artifacts SET media_type=? WHERE run_id=? AND sha256=?",
                ("application/octet-stream", "001", digest),
            ).rowcount
            == 1
        )
        repository.connection.execute(trigger)
    calls = service.calls()
    with pytest.raises(IntegrityError, match="audit retained identity differs"):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


@pytest.mark.parametrize("damage", ["buffered", "unowned-stream"])
def test_gemini_physical_read_rejects_outside_its_admitted_body_contract(
    batch: tuple[Path, Service], damage: str
) -> None:
    from collections.abc import AsyncIterator

    from httpx2 import AsyncByteStream

    root, service = batch
    accept(root)
    closed: list[bool] = []

    class Unowned(AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            pytest.fail("an unowned stream was advanced")
            yield b""

        async def aclose(self) -> None:
            closed.append(True)

    def send(stage: str, _raw: bytes) -> Response | None:
        if stage != "file":
            return None
        if damage == "buffered":
            limit = GeminiBatchExecutionContextV1(
                model="synthetic-batch"
            ).max_control_bytes
            return Response(200, content=b"x" * (limit + 1))
        return Response(200, stream=Unowned())

    service.override = send
    assert native_batch.collect_batch("001", store=root).outcome == "error"
    completion = facts(root, "gemini-http:")[-1]
    assert (completion["phase"], completion["stage"], completion["outcome"]) == (
        "completion",
        "file",
        "integrity",
    )
    assert closed == ([True] if damage == "unowned-stream" else [])
    assert "media" not in service.calls()
    assert not facts(root, "gemini-admission:")


def test_non_gemini_batch_cannot_select_gemini_preparation_intent(
    tmp_path: Path,
) -> None:
    from openai_batch_fixture import specification

    spec = specification(tmp_path)
    root = tmp_path / "store"
    with pytest.raises(LifecycleError) as denied:
        native_batch.prepare_batch(spec, store=root, run_id="001", enable_remote=True)
    assert denied.value.category == "validation"
    assert not root.exists()


def test_gemini_terminal_response_without_named_result_remains_pending(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1

    def offer(stage: str, raw: bytes) -> Response | None:
        if stage != "job":
            return None
        row = json.loads(raw)
        row["response"] = {}
        return Response(200, stream=Parts(canonical_bytes(row)))

    service.override = offer
    reply = native_batch.poll_batch("001", store=root)
    assert (reply.outcome, reply.batch.missing_members) == ("partial", 2)
    assert facts(root, "gemini-http:")[-1]["outcome"] == "pending"
    assert not facts(root, "gemini-failure:")
    assert "media" not in service.calls()
    service.override = None
    assert native_batch.resume_batch("001", store=root).outcome == "ok"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param("route", "fixture dispatch differs from admission", id="route"),
        pytest.param("sync", "synchronous transport is unavailable", id="sync"),
        pytest.param("missing", "SDK bypassed fixture transport", id="missing-forward"),
        pytest.param("exception", "SDK exchange failed", id="unexpected-sdk-error"),
    ],
)
def test_gemini_sdk_route_drift_is_fenced_at_the_fixture(
    batch: tuple[Path, Service],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    reason: str,
) -> None:
    from google.genai.batches import AsyncBatches, Batches

    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    before = service.calls()
    real_get = AsyncBatches.get

    async def get(api: AsyncBatches, *, name: str) -> Any:
        if change == "route":
            return await real_get(api, name="batches/WrongRoute")
        if change == "sync":
            return Batches(api._api_client).get(name=name)  # pyright: ignore[reportPrivateUsage]
        if change == "exception":
            raise ValueError(PRIVATE)
        return None

    with monkeypatch.context() as patch:
        patch.setattr(AsyncBatches, "get", get)
        if change in ("route", "exception"):
            assert native_batch.poll_batch("001", store=root).outcome == "error"
            assert facts(root, "gemini-failure:")[-1]["code"] == "source_integrity"
        else:
            with pytest.raises(LifecycleError) as denied:
                native_batch.poll_batch("001", store=root)
            assert isinstance(denied.value.__context__, IntegrityError)
            assert reason in str(denied.value.__context__)
        assert service.calls() == before
        assert all(row["stage"] != "job" for row in facts(root, "gemini-http:"))


@pytest.mark.parametrize(
    "damage", ["read-name", "media-size", "unbound", "upload", "create", "receipt"]
)
def test_gemini_direct_adapter_refuses_unbound_requests(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, service = batch
    accept(root)
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        intent = BatchOperationIntentV1.model_validate_json(
            repository.connection.execute(
                "SELECT record_json FROM batch_operations WHERE run_id=? AND kind=?",
                ("001", "upload" if damage in ("upload", "receipt") else "create"),
            ).fetchone()[0]
        )
    adapter = GeminiBatchAdapter(
        GeminiBatchExecutionContextV1(model="synthetic-batch"),
        transport=MockTransport(service.request),
    )
    before = service.calls()

    def denied(*_args: object) -> Any:
        pytest.fail("unbound request reached a dispatch or acknowledgment")

    async def run() -> None:
        if damage == "read-name":
            await adapter.read("job", intent.instance_id, INPUT)
        elif damage == "media-size":
            await adapter.read("media", intent.instance_id, OUTPUT)
        elif damage == "unbound":
            await adapter.read("job", intent.instance_id, JOB)
        elif damage == "upload":
            await adapter.upload(intent, b"[]", guard=denied, acknowledge=denied)
        elif damage == "create":
            await adapter.create(
                intent, MODEL, "files/OtherUpload", guard=denied, acknowledge=denied
            )
        else:
            record = next(
                row
                for row in facts(root, intent.instance_id)
                if row.get("outcome") == "accepted"
            )
            payload = canonical_bytes(record | {"intent_sha256": "0" * 64})
            adapter.decode_receipt(payload, intent)

    reason = {
        "read-name": "named route",
        "media-size": "bound File size",
        "unbound": "no owned invocation",
        "upload": "upload differs from its intent",
        "create": "create differs from its intent",
        "receipt": "receipt differs from its original intent",
    }[damage]
    with pytest.raises(IntegrityError, match=reason):
        asyncio.run(run())
    assert service.calls() == before


@pytest.mark.parametrize("damage", ["deleted", "rebound"])
def test_gemini_named_audit_rechecks_the_original_operation_journal(
    batch: tuple[Path, Service], damage: str
) -> None:
    root, service = batch
    accept(root)
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    with Repository(root) as repository, repository.transaction():
        operation = "delete" if damage == "deleted" else "update"
        trigger_name = f"batch_operations_immutable_{operation}"
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name=?", (trigger_name,)
        ).fetchone()
        repository.connection.execute(f"DROP TRIGGER {trigger_name}")
        if damage == "deleted":
            result = repository.connection.execute(
                "DELETE FROM batch_operations WHERE run_id=? AND kind='upload'",
                ("001",),
            )
            reason = "audit lacks its original intent"
        else:
            (old,) = repository.connection.execute(
                "SELECT record_json FROM batch_operations WHERE run_id=? AND kind='upload'",
                ("001",),
            ).fetchone()
            raw = canonical_bytes(json.loads(old) | {"manifest_sha256": "0" * 64})
            store = ArtifactStore(repository.run_directory("001"), create=False)
            artifact = store.put(raw, "application/json")
            repository.register_artifact("001", artifact)
            result = repository.connection.execute(
                "UPDATE batch_operations SET record_json=?,intent_sha256=? "
                "WHERE run_id=? AND kind='upload'",
                (raw.decode(), artifact.sha256, "001"),
            )
            reason = "audit intent differs"
        assert result.rowcount == 1
        repository.connection.execute(trigger)
    calls = service.calls()
    with pytest.raises(IntegrityError, match=reason):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    if damage == "rebound":
        with pytest.raises(LifecycleError) as refused:
            native_batch.resume_batch("001", store=root)
        assert isinstance(refused.value.__context__, IntegrityError)
        assert "operation differs from its original intent" in str(
            refused.value.__context__
        )
    assert service.calls() == calls


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        pytest.param("shard", "audit shard differs from the seal", id="shard"),
        pytest.param("member", "audit member differs from the seal", id="member"),
        pytest.param("index", "audit preparation index differs", id="index"),
    ],
)
def test_gemini_named_audit_rechecks_sealed_preparation_records(
    batch: tuple[Path, Service], damage: str, reason: str
) -> None:
    root, service = batch
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    table, position = (
        ("batch_prepared_members", "position")
        if damage == "member"
        else ("batch_preparations", "ordinal")
    )
    with Repository(root) as repository, repository.transaction():
        (raw,) = repository.connection.execute(
            f"SELECT record_json FROM {table} WHERE run_id=? AND {position}=0", ("001",)
        ).fetchone()
        record = json.loads(raw)
        if damage == "shard":
            record["context"]["model"] = "synthetic-other"
        elif damage == "member":
            record["position"] = 1
        else:
            record["input"]["sha256"] = "0" * 64
        altered = canonical_bytes(record)
        store = ArtifactStore(repository.run_directory("001"), create=False)
        artifact = store.put(altered, "application/json")
        repository.register_artifact("001", artifact)
        trigger_name = f"{table}_immutable_update"
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name=?", (trigger_name,)
        ).fetchone()
        repository.connection.execute(f"DROP TRIGGER {trigger_name}")
        assert (
            repository.connection.execute(
                f"UPDATE {table} SET record_json=?,receipt_sha256=? WHERE run_id=? AND {position}=0",
                (altered.decode(), artifact.sha256, "001"),
            ).rowcount
            == 1
        )
        repository.connection.execute(trigger)
    if damage == "index":
        # Make the copied job agree with the altered registry shard so the
        # reader still has to check the preparation index in the manifest.
        jobs = _audit_rows(root, report, "jobs.jsonl")
        jobs[0]["preparation"] = record
        _forge_audit_companion(root, report, "jobs", jobs)
    with pytest.raises(IntegrityError, match=reason):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert not service.calls()


def test_gemini_execution_preparation_leaves_a_real_schema_one_store_unmigrated(
    tmp_path: Path,
) -> None:
    from test_evidence_persistence import create_schema_one_store

    root = tmp_path / "historical"
    root.mkdir()
    create_schema_one_store(root)
    with pytest.raises(LifecycleError) as denied:
        native_batch.prepare_batch(
            write_case(tmp_path), store=root, run_id="001", enable_remote=True
        )
    assert isinstance(denied.value.__context__, IntegrityError)
    assert (
        str(denied.value.__context__) == "native batch requires a fresh schema-4 store"
    )
    run = RunRecord(
        run_id="001",
        provider="gemini",
        endpoint="models.generate_content",
        model="synthetic-batch",
        task_kind="rubric",
        capture="full",
    )
    with Repository(root) as archive:
        with pytest.raises(
            IntegrityError, match="Gemini Batch execution requires a schema-4 store"
        ):
            archive.create_run(
                run,
                _gemini_batch_execution=GeminiBatchExecutionContextV1(model=run.model),
            )
    with ReadOnlyRepository(root, preserve_files=True) as archive:
        assert archive.connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            archive.connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
        )
    assert not (root / "runs").exists()


@pytest.mark.parametrize("companion", ["controls", "members"])
def test_gemini_named_audit_rejects_rehashed_companion_count(
    batch: tuple[Path, Service], companion: str
) -> None:
    root, service = batch
    accept(root)
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    files = tuple(
        file.model_copy(update={"rows": file.rows + 1})
        if file.name.removesuffix(".jsonl").removesuffix(".csv") == companion
        else file
        for file in report.manifest.files
    )
    manifest = report.manifest.model_copy(update={"files": files})
    with Repository(root) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        rebound = store.put(canonical_bytes(manifest), "application/json")
        repository.register_artifact("001", rebound)
        store.publish_reference(rebound, "batch/count-fixture.json").replace(
            store.reference_path(f"batch/audits/{manifest.bundle_id}.json")
        )
    calls = service.calls()
    with pytest.raises(IntegrityError, match="named audit (row|member) count differs"):
        export_batch_audit("001", root, bundle_id=manifest.bundle_id)
    assert service.calls() == calls


def test_gemini_replay_cannot_accept_foreign_member_in_retained_eof(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(native_batch.acollect_batch("001", store=root, _fault=interrupt))
    eof = facts(root, "gemini-eof:")[-1]
    assert eof["rows"][0]["key"] != "0" * 64
    eof["rows"][0]["key"] = "0" * 64
    _rewrite_gemini_fact(
        root, {"record_type": "gemini_batch_eof_v1"}, {"rows": eof["rows"]}
    )
    calls = service.calls()
    with pytest.raises(LifecycleError) as denied:
        native_batch.resume_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "proof contains a foreign member" in str(denied.value.__context__)
    assert service.calls() == calls
    assert not facts(root, "gemini-source:")


def test_gemini_full_replay_requires_original_receipt_position(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "before_gemini_batch_cursor":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(native_batch.acollect_batch("001", store=root, _fault=interrupt))
    assert not facts(root, "gemini-source:")
    with Repository(root) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        first = facts(root, "gemini-eof:")[-1]["rows"][0]["key"]
        ref = store.reference_path(f"batch/members/{first}.json")
        record = json.loads(ref.read_bytes())
        assert record["source_position"] == 0
        rebound = store.put(
            canonical_bytes(record | {"source_position": 1}), "application/json"
        )
        repository.register_artifact("001", rebound)
        store.publish_reference(rebound, "batch/member-position-fixture.json").replace(
            ref
        )
    before = service.calls()
    with pytest.raises(LifecycleError) as denied:
        native_batch.resume_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "member receipt differs from its screened position" in str(
        denied.value.__context__
    )
    assert service.calls() == before


def test_gemini_rejects_reused_invocation_id_before_second_prelude(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import UUID

    root, service = batch
    accept(root)
    invocation = UUID(int=1)
    monkeypatch.setattr(gemini_batch, "uuid4", lambda: invocation)
    options = BatchControlOptionsV1(max_result_rows=1)
    assert (
        native_batch.collect_batch("001", store=root, options=options).outcome
        == "partial"
    )
    mark = facts(root, "gemini-selection:")
    assert len(mark) == 1 and mark[0]["invocation_id"] == invocation.hex
    calls = service.calls()
    with pytest.raises(LifecycleError) as denied:
        native_batch.collect_batch("001", store=root, options=options)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "invocation already has a selection mark" in str(denied.value.__context__)
    assert facts(root, "gemini-selection:") == mark
    assert service.calls() == calls


def test_gemini_named_audit_rejects_receipt_without_its_pre_result_observation(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "after_batch_member_observation":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(native_batch.acollect_batch("001", store=root, _fault=interrupt))
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    members = _audit_rows(root, report, "members.jsonl")
    link = next(link for link in members if link["evidence"] is not None)
    assert link["result_ids"] == []
    assert link["evidence"]["identity"]["observation_id"] is not None
    link["evidence"]["identity"]["observation_id"] = None
    link["evidence"]["usage"]["observation_id"] = None
    _forge_audit_companion(root, report, "members", members)
    calls = service.calls()
    with pytest.raises(IntegrityError, match="audit member lacks its observation"):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


def test_gemini_named_audit_requires_accepted_create_before_terminal_evidence(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    controls = _audit_rows(root, report, "controls.jsonl")
    index, control = next(
        (index, row)
        for index, row in enumerate(controls)
        if row["record"].get("record_type") == "gemini_batch_create_v1"
    )
    replacement = control["record"] | {"outcome": "unresolved"}
    _rewrite_gemini_fact(
        root, {"record_type": "gemini_batch_create_v1"}, {"outcome": "unresolved"}
    )
    controls[index] = control | {
        "record": replacement,
        "receipt_sha256": sha256(canonical_bytes(replacement)).hexdigest(),
    }
    _forge_audit_companion(root, report, "controls", controls)
    calls = service.calls()
    with pytest.raises(IntegrityError, match="audit lacks its accepted job"):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


def test_gemini_reopen_token_cannot_authorize_preparation_only_store(
    tmp_path: Path,
) -> None:
    from judgmentllm.preparation import PreparationError, open_prepared_run

    root = tmp_path / "store"
    native_batch.prepare_batch(write_case(tmp_path), store=root, run_id="001")
    with open_prepared_run("001", store=root) as prepared:
        assert prepared.manifest.schema_version == 15
    service = Service(tmp_path)
    with installed(service):
        with pytest.raises(PreparationError, match="reopen has incompatible ownership"):
            open_prepared_run(
                "001", store=root, _gemini_owner_token="synthetic-other-run"
            )
    assert not service.calls()


def test_gemini_refuses_to_replay_hash_only_artifact_as_retained_bytes(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    success = service.results().splitlines()[0]
    key = json.loads(success)["key"]
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        identity = store.hash_only(
            sha256(success).hexdigest(), len(success), "application/json"
        )
        assert identity.relative_path is None
        with pytest.raises(IntegrityError, match="retained member identity is invalid"):
            gemini_batch.read_retained_member(store, identity, key)
    assert "media" not in service.calls()


def test_gemini_already_consumed_rejection_cannot_supply_cached_proof(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Request

    root, service = batch
    accept(root)
    original_request = service.request
    body = Parts(b"synthetic consumed response")
    service.override = lambda stage, _raw: (
        Response(429, stream=body) if stage == "file" else None
    )

    async def consume(request: Request) -> Response:
        response = await original_request(request)
        if response.status_code == 429:
            assert [part async for part in response.aiter_raw()] == [body.raw]
            assert response.is_stream_consumed
        return response

    monkeypatch.setattr(service, "request", consume)
    assert native_batch.collect_batch("001", store=root).outcome == "partial"
    assert (body.reads, body.closed) == (2, True)
    completion = facts(root, "gemini-http:")[-1]
    assert (completion["stage"], completion["status"], completion["outcome"]) == (
        "file",
        429,
        "pending",
    )
    assert not facts(root, "gemini-failure:")
    assert "media" not in service.calls()


def test_gemini_revalidates_the_durable_intent_at_the_forward_boundary(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch

    def remove_registered_intent(stage: str, identity: str) -> None:
        if stage != "before_batch_forward":
            return
        with Repository(root) as repository, repository.transaction():
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='batch_operations_immutable_delete'"
            ).fetchone()
            repository.connection.execute(
                "DROP TRIGGER batch_operations_immutable_delete"
            )
            removed = repository.connection.execute(
                "DELETE FROM batch_operations WHERE run_id=? AND instance_id=? AND kind='upload'",
                ("001", identity),
            )
            assert removed.rowcount == 1
            repository.connection.execute(trigger)

    with pytest.raises(LifecycleError) as denied:
        asyncio.run(
            native_batch.asubmit_batch(
                "001", store=root, _fault=remove_registered_intent
            )
        )
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "forward lacks its registered intent" in str(denied.value.__context__)
    assert not service.calls()


def test_gemini_duplicate_cannot_replace_its_missing_first_receipt(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    success = service.results().splitlines()[0]
    service.raw_result = (success + b"\n") * 2
    options = BatchControlOptionsV1(max_result_rows=1)
    assert (
        native_batch.collect_batch("001", store=root, options=options).outcome
        == "partial"
    )
    assert facts(root, "gemini-source:")[-1]["position"] == 1
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        store = ArtifactStore(repository.run_directory("001"), create=False)
        key = json.loads(success)["key"]
        store.reference_path(f"batch/members/{key}.json").unlink()
        results = list(repository.iter_results("001"))
        usage = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts"
        ).fetchall()
    assert len(results) == 2 and len(usage) == 1
    assert json.loads(usage[0][0])["usage"]["input_tokens"] == 7

    with pytest.raises(LifecycleError) as denied:
        native_batch.resume_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "duplicate lacks its first member receipt" in str(denied.value.__context__)
    assert facts(root, "gemini-source:")[-1]["position"] == 1
    assert service.calls().count("media") == 2
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert list(repository.iter_results("001")) == results
        assert (
            repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            ).fetchall()
            == usage
        )


def test_gemini_poll_requires_projected_create_acknowledgement(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    with Repository(root) as repository, repository.transaction():
        (instance,) = repository.connection.execute(
            "SELECT instance_id FROM batch_operations WHERE run_id=? AND kind='create'",
            ("001",),
        ).fetchone()
        store = ArtifactStore(repository.run_directory("001"), create=False)
        assert store.reference_path(f"batch/operations/{instance}.json").exists()
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='batch_facts_immutable_delete'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER batch_facts_immutable_delete")
        assert (
            repository.connection.execute(
                "DELETE FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
                ("001", instance),
            ).rowcount
            == 1
        )
        repository.connection.execute(trigger)
    calls = service.calls()
    with pytest.raises(LifecycleError) as denied:
        native_batch.poll_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "job differs from its original submission" in str(denied.value.__context__)
    assert service.calls() == calls

    assert native_batch.resume_batch("001", store=root).outcome == "ok"
    assert service.calls().count("create") == 1


def test_gemini_rejects_incompatible_loaded_sdk_client_before_forwarding(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from google.genai import Client

    root, service = batch
    with monkeypatch.context() as patch:
        patch.setattr(Client, "vertexai", property(lambda self: True))
        with pytest.raises(LifecycleError) as denied:
            native_batch.submit_batch("001", store=root)
        assert isinstance(denied.value.__context__, IntegrityError)
        assert "client differs from its fixture route" in str(denied.value.__context__)
        assert not service.calls()
        assert not facts(root, "gemini-http:")
    assert native_batch.resume_batch("001", store=root).outcome == "partial"
    assert not service.calls()


def test_gemini_named_audit_reinterprets_the_retained_member_kind(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    accept(root)
    assert native_batch.collect_batch("001", store=root).outcome == "ok"
    report = native_batch.export_batch_provenance("001", store=root)
    assert isinstance(report, BatchAuditReportV4)
    members = _audit_rows(root, report, "members.jsonl")
    evidence = next(
        link["evidence"]
        for link in members
        if link["evidence"]["kind"] == "provider_error"
    )
    # Rebind the copied receipt, bridge and observation coherently. Keep the
    # authenticated screened row unchanged. Both error kinds use the same key.
    evidence["kind"] = "refusal"
    with Repository(root) as repository, repository.transaction():
        store = ArtifactStore(repository.run_directory("001"), create=False)
        raw = canonical_bytes(evidence)
        artifact = store.put(raw, "application/json")
        repository.register_artifact("001", artifact)
        for name, statement, parameters in (
            (
                "batch_member_receipts_immutable_update",
                "UPDATE batch_member_receipts SET record_json=?,receipt_sha256=? "
                "WHERE run_id=? AND attempt_id=?",
                (
                    raw.decode(),
                    artifact.sha256,
                    "001",
                    evidence["identity"]["attempt_id"],
                ),
            ),
            (
                "observations_no_update",
                "UPDATE observations SET kind='refusal' WHERE run_id=? AND observation_id=?",
                ("001", evidence["identity"]["observation_id"]),
            ),
        ):
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name=?", (name,)
            ).fetchone()
            repository.connection.execute(f"DROP TRIGGER {name}")
            assert repository.connection.execute(statement, parameters).rowcount == 1
            repository.connection.execute(trigger)
    _forge_audit_companion(root, report, "members", members)
    calls = service.calls()
    with pytest.raises(
        IntegrityError, match="audit retained member differs from its receipt"
    ):
        export_batch_audit("001", root, bundle_id=report.manifest.bundle_id)
    assert service.calls() == calls


@pytest.mark.parametrize("stage", ["ingestion", "replay"])
def test_gemini_screens_session_echo_after_outer_json_decode(
    batch: tuple[Path, Service], stage: str
) -> None:
    from judgmentllm._gemini_batch_wire import has_private_batch_value
    from judgmentllm.providers.gemini_batch import FIXTURE_KEY

    root, service = batch
    accept(root)
    echo = r"/\u005c%5cu0075pload-fixture/"
    assert has_private_batch_value(echo.encode(), FIXTURE_KEY)
    output = json.loads(service.results().splitlines()[0])

    if stage == "ingestion":
        output["response"]["candidates"][0]["content"]["parts"][0]["text"] = echo
        unsafe = canonical_bytes(output)
        assert not has_private_batch_value(unsafe, FIXTURE_KEY)
        service.raw_result = unsafe + b"\n"
        before_calls = service.calls()
        before_eof = []
    else:
        # Force the normal full-capture derivative, then stop after its receipt
        # has been committed and before the source frontier advances.
        output["response"]["responseId"] = "invalid response id"
        service.raw_result = canonical_bytes(output) + b"\n"

        def interrupt(stage: str, _identity: str) -> None:
            if stage == "before_gemini_batch_cursor":
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            asyncio.run(
                native_batch.acollect_batch("001", store=root, _fault=interrupt)
            )
        before_eof = facts(root, "gemini-eof:")
        digest = before_eof[-1]["rows"][0]["screened_sha256"]
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            artifact = repository.get_artifact("001", digest)
            store = ArtifactStore(repository.run_directory("001"), create=False)
            raw = store.read(artifact)
        derivative = json.loads(raw)
        assert derivative["record_type"] == "screened_gemini_batch_row_v1"
        padding = len(canonical_bytes(derivative["assessment"])) - len(
            canonical_bytes(echo)
        )
        assert padding >= 0
        unsafe = canonical_bytes(derivative | {"assessment": echo + " " * padding})
        assert len(unsafe) == len(raw)
        assert not has_private_batch_value(unsafe, FIXTURE_KEY)
        assert artifact.relative_path is not None
        store.reference_path(artifact.relative_path).write_bytes(unsafe)
        before_calls = service.calls()

    with ReadOnlyRepository(root, preserve_files=True) as repository:
        receipts = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
        ).fetchall()
        results = list(repository.iter_results("001"))
    action = (
        native_batch.collect_batch
        if stage == "ingestion"
        else native_batch.resume_batch
    )
    assert action("001", store=root).outcome == "error"
    assert service.calls().count("media") == 1
    if stage == "replay":
        assert service.calls() == before_calls
    else:
        assert service.calls()[len(before_calls) :] == [
            "job",
            "file",
            "media",
            "file",
            "job",
        ]
    assert facts(root, "gemini-eof:") == before_eof
    assert not facts(root, "gemini-source:")
    assert [fact["code"] for fact in facts(root, "gemini-failure:")] == [
        "source_integrity"
    ]
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert (
            repository.connection.execute(
                "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
            ).fetchall()
            == receipts
        )
        assert list(repository.iter_results("001")) == results
        assert (
            repository.connection.execute(
                "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=?",
                ("001", sha256(unsafe).hexdigest()),
            ).fetchone()
            is None
        )


def test_gemini_damaged_submission_projection_cannot_recreate_registered_job(
    batch: tuple[Path, Service],
) -> None:
    root, service = batch
    assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
    with Repository(root) as repository, repository.transaction():
        original = repository.connection.execute(
            "SELECT instance_id,intent_sha256,record_json FROM batch_operations "
            "WHERE run_id=? AND kind='create'",
            ("001",),
        ).fetchall()
        assert len(original) == 1
        (trigger,) = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='submissions_acceptance_immutable'"
        ).fetchone()
        repository.connection.execute("DROP TRIGGER submissions_acceptance_immutable")
        assert (
            repository.connection.execute(
                "UPDATE submissions SET state='uncertain',certainty='unknown' "
                "WHERE run_id=? AND submission_id=? AND certainty='accepted'",
                ("001", original[0][0]),
            ).rowcount
            == 1
        )
        repository.connection.execute(trigger)
    receipt = facts(root, original[0][0])
    assert len(receipt) == 1 and receipt[0]["outcome"] == "accepted"
    calls = service.calls()

    with pytest.raises(LifecycleError) as denied:
        native_batch.submit_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert "cannot replay a registered mutation" in str(denied.value.__context__)
    assert service.calls() == calls + ["input"]
    assert service.calls().count("create") == 1
    assert facts(root, original[0][0]) == receipt
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        assert (
            repository.connection.execute(
                "SELECT instance_id,intent_sha256,record_json FROM batch_operations "
                "WHERE run_id=? AND kind='create'",
                ("001",),
            ).fetchall()
            == original
        )


def _gemini_submit_state(
    root: Path,
) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]]]:
    with ReadOnlyRepository(root, preserve_files=True) as repository:
        operations = [
            tuple(row)
            for row in repository.connection.execute(
                "SELECT instance_id,kind,intent_sha256,record_json FROM batch_operations "
                "WHERE run_id=? ORDER BY instance_id",
                ("001",),
            )
        ]
    return operations, facts(root, "gemini-source:")


def test_gemini_rejects_coherent_seal_replacement_between_reads(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.config import RunSpecification

    root, service = batch
    original_open = gemini_batch.GeminiBatchSession.open_sources

    def reopen(
        session: gemini_batch.GeminiBatchSession,
        spec: RunSpecification | None,
        use_frozen_snapshot: bool,
    ) -> None:
        with Repository(root) as repository, repository.transaction():
            store = ArtifactStore(repository.run_directory("001"), create=False)
            original = store.read(repository.get_manifest("001").artifact)
            record = json.loads(original)
            location = Path(record["configuration_location"])
            alternate = location.with_name("alternate-" + location.name)
            alternate.write_bytes(location.read_bytes())
            raw = canonical_bytes(record | {"configuration_location": str(alternate)})
            rebound = store.put(raw, "application/json")
            repository.register_artifact("001", rebound)
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='runs_manifest_immutable'"
            ).fetchone()
            repository.connection.execute("DROP TRIGGER runs_manifest_immutable")
            assert (
                repository.connection.execute(
                    "UPDATE runs SET manifest_sha256=? WHERE run_id=? AND manifest_sha256=?",
                    (rebound.sha256, "001", session.manifest_sha256),
                ).rowcount
                == 1
            )
            repository.connection.execute(trigger)
            store.publish_reference(rebound, "alternate-manifest.json").replace(
                store.reference_path("manifest.json")
            )
        original_open(session, spec, use_frozen_snapshot)

    monkeypatch.setattr(gemini_batch.GeminiBatchSession, "open_sources", reopen)
    with pytest.raises(LifecycleError) as denied:
        native_batch.submit_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert str(denied.value.__context__) == "Gemini Batch seal changed during reopen"
    assert _gemini_submit_state(root) == ([], [])
    assert not service.calls()


def test_gemini_rechecks_shard_input_before_registering_upload_intent(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.preparation.session import PreparedRun

    root, service = batch
    original_verify = PreparedRun.verify_transport_index

    def verify(prepared: PreparedRun, *, active_gemini: bool = False) -> None:
        original_verify(prepared, active_gemini=active_gemini)
        with Repository(root) as repository, repository.transaction():
            (shard_id, encoded) = repository.connection.execute(
                "SELECT shard_id,record_json FROM batch_preparations WHERE run_id=?",
                ("001",),
            ).fetchone()
            store = ArtifactStore(repository.run_directory("001"), create=False)
            record = json.loads(encoded)
            original = store.read(
                repository.get_artifact("001", record["input"]["sha256"])
            )
            changed = original.replace(b"Synthetic response", b"Different response", 1)
            assert changed != original and len(changed) == len(original)
            artifact = store.put(changed, record["input"]["media_type"])
            repository.register_artifact("001", artifact)
            record["input"] = artifact.model_dump(mode="json")
            rebound = store.put(canonical_bytes(record), "application/json")
            repository.register_artifact("001", rebound)
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='batch_preparations_immutable_update'"
            ).fetchone()
            repository.connection.execute(
                "DROP TRIGGER batch_preparations_immutable_update"
            )
            assert (
                repository.connection.execute(
                    "UPDATE batch_preparations SET record_json=?,receipt_sha256=? "
                    "WHERE run_id=? AND shard_id=?",
                    (canonical_bytes(record).decode(), rebound.sha256, "001", shard_id),
                ).rowcount
                == 1
            )
            repository.connection.execute(trigger)

    monkeypatch.setattr(PreparedRun, "verify_transport_index", verify)
    with pytest.raises(LifecycleError) as denied:
        native_batch.submit_batch("001", store=root)
    assert isinstance(denied.value.__context__, IntegrityError)
    assert str(denied.value.__context__) == "Gemini Batch upload differs from its seal"
    assert _gemini_submit_state(root) == ([], [])
    assert not service.calls()


def test_gemini_stops_if_projected_upload_receipt_disappears_after_recovery(
    batch: tuple[Path, Service], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, service = batch
    service.override = lambda stage, raw: (
        Response(503, stream=Parts(raw)) if stage == "input" else None
    )
    assert native_batch.submit_batch("001", store=root).outcome == "partial"
    service.override = None
    calls = service.calls()
    assert calls == ["start", "finalize", "input"]
    before = _gemini_submit_state(root)
    assert len(before[0]) == 1 and before[0][0][1] == "upload" and not before[1]
    instance = before[0][0][0]
    original_recover = gemini_batch.GeminiBatchSession.recover_operations

    async def recover(session: gemini_batch.GeminiBatchSession) -> None:
        await original_recover(session)
        assert not session.block_mutations
        with Repository(root) as repository, repository.transaction():
            store = ArtifactStore(repository.run_directory("001"), create=False)
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='batch_facts_immutable_delete'"
            ).fetchone()
            repository.connection.execute("DROP TRIGGER batch_facts_immutable_delete")
            assert (
                repository.connection.execute(
                    "DELETE FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
                    ("001", instance),
                ).rowcount
                == 1
            )
            repository.connection.execute(trigger)
            store.reference_path(f"batch/operations/{instance}.json").unlink()

    monkeypatch.setattr(gemini_batch.GeminiBatchSession, "recover_operations", recover)
    result = native_batch.submit_batch("001", store=root)
    assert result.outcome == "partial" and result.batch.accepted_jobs == 0
    assert _gemini_submit_state(root) == before
    assert not facts(root, instance)
    assert service.calls() == calls
