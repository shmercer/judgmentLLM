"""Advisory storage and checked recovery through ordinary Batch controls."""

from __future__ import annotations

import errno
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from openai_batch_fixture import Service, install, specification
from test_managed_decisions_cut import private_directory as private_directory
from typer.testing import CliRunner

from judgmentllm import storage
from judgmentllm.cli import app
from judgmentllm.execution import native_batch as batch_engine
from judgmentllm.native_batch import collect_batch, get_batch_status, submit_batch
from judgmentllm.persistence import authority, project_namespace
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_capacity import reserve_evidence_capacity
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)


@pytest.mark.parametrize(
    "available, explanations",
    [
        (25_000_000_000, False),
        (50_000_000_000, False),
        (3_000_000, False),
        (50_000_000_000, True),
    ],
)
def test_ordinary_batch_storage_advisory_and_recovery(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: int,
    explanations: bool,
) -> None:
    root = private_directory
    # The filesystem can reuse a deleted test project's directory identity.
    # Keep the registry lifetime equal to this temporary original's lifetime.
    monkeypatch.setattr(project_namespace, "default_base", lambda: root)
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    spec = specification(root, responses=5, explanations=explanations)
    config = spec.model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 2048 if explanations else 1024}
    spec_path = root / "config.json"
    spec_path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "independent-service.sqlite")
    service.set("stream_uploads", True)
    service.set("result_expires_at", 2_000_000_000)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    # The old gate obtained its input directly from disk_usage.
    usage = storage.shutil.disk_usage(root)

    def disk_usage(_path: str | Path):
        return type(usage)(usage.total, usage.used, available)

    from judgmentllm.persistence import _windows_namespace

    def windows_available(_path: Path) -> int:
        return available

    monkeypatch.setattr(_windows_namespace, "caller_available_bytes", windows_available)
    monkeypatch.setattr(storage.shutil, "disk_usage", disk_usage)
    runner = CliRunner()
    control = ["--run", "storage-study", "--store", str(catalog.root), "--json"]
    prepared = runner.invoke(
        app, ["batch", "prepare", "--config", str(spec_path), *control]
    )
    assert prepared.exit_code == 0, prepared.output
    estimate = json.loads(prepared.stdout)["data"]["storage_estimate"]
    assert estimate["available_bytes"] == available
    assert estimate["physical_requests"] == 5
    assert estimate["prepared_input_bytes"] > 0
    warning = "storage_forecast_shortage"
    assert prepared.stderr.count(warning) == int(available == 3_000_000)
    assert service.events() == []

    # A checked balance from an earlier operation exceeds each illustrative
    # free-space reading. Its existing ledger entry must survive the upgrade.
    legacy_balance = 675_024_462_336
    trait = config["rubric"]["traits"][0]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
        ]
    }
    explanation = ("The evidence supports this assessment. " * 120).strip()
    if explanations:
        answer["scores"][0]["explanation"] = explanation
    with authority_repository(catalog) as repository, repository.transaction():
        reserve_evidence_capacity(
            repository.connection,
            "storage-study",
            "legacy-operation",
            byte_limit=legacy_balance,
            admission_limit=2**63 - 1,
        )
        keys = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        with service.connect() as ledger:
            ledger.executemany(
                "INSERT INTO outputs VALUES (?,?)",
                [(key, json.dumps(answer)) for (key,) in keys],
            )

    if available == 50_000_000_000 and not explanations:
        original_commit = batch_engine.commit_managed_operation_receipt

        def lose_receipt_sync(
            executor: Any, adapter: Any, intent: Any, receipt: Any, **kwargs: Any
        ) -> bool:
            if intent.kind != "create":
                return original_commit(executor, adapter, intent, receipt, **kwargs)
            original_fact = AuthorityRepository.record_reserved_fact

            def no_space(_fd: int) -> None:
                raise OSError(errno.ENOSPC, "synthetic create receipt storage failure")

            def commit_fact(
                self: AuthorityRepository, *args: Any, **keywords: Any
            ) -> bool:
                with monkeypatch.context() as fault:
                    fault.setattr(authority, "sync_file", no_space)
                    return original_fact(self, *args, **keywords)

            with monkeypatch.context() as fault:
                fault.setattr(AuthorityRepository, "record_reserved_fact", commit_fact)
                return original_commit(executor, adapter, intent, receipt, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(
                batch_engine, "commit_managed_operation_receipt", lose_receipt_sync
            )
            failed = runner.invoke(app, ["batch", "submit", *control])
        assert failed.exit_code == 1, failed.output
        failure = json.loads(failed.stdout)["data"]["storage_failure"]
        assert failure["phase"] == "recording a Batch provider receipt"
        assert service.events().count(("POST", "/v1/batches")) == 1

    accepted = submit_batch("storage-study", store=catalog.root)
    assert accepted.batch.accepted_jobs == 1
    if available == 25_000_000_000:
        original = AuthorityRepository.record_reserved_batch_members

        def fail_group(self: AuthorityRepository, *args: Any, **kwargs: Any) -> object:
            def no_space(_: int) -> None:
                raise OSError(errno.ENOSPC, "synthetic checked WAL sync failure")

            with monkeypatch.context() as fault:
                fault.setattr(authority, "sync_file", no_space)
                return original(self, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(
                AuthorityRepository, "record_reserved_batch_members", fail_group
            )
            failed = runner.invoke(app, ["batch", "collect", *control])
        assert failed.exit_code == 1, failed.output
        failure = json.loads(failed.stdout)["data"]["storage_failure"]
        assert failure["location"] == str(catalog.root)
        assert failure["accepted_remote_jobs"] == ["batch_1"]

    collected = collect_batch("storage-study", store=catalog.root)
    assert collected.batch.missing_members == 0
    assert service.events().count(("POST", "/v1/batches")) == 1
    reopened = get_batch_status("storage-study", store=catalog.root)
    assert reopened.storage_estimate is not None
    assert reopened.storage_estimate.pending_requests == 0
    assert reopened.storage_estimate.estimated_retained_growth_bytes > 0
    assert (
        reopened.storage_estimate.estimated_peak_additional_bytes
        > reopened.storage_estimate.estimated_retained_growth_bytes
    )
    assert {expiry.file_id for expiry in reopened.result_expirations} == {
        "file-output_1",
        "file-error_1",
    }
    assert all(
        expiry.expires_at == datetime.fromtimestamp(2_000_000_000, UTC)
        and expiry.remote_job_id == "batch_1"
        and expiry.basis == "provider_file_metadata"
        for expiry in reopened.result_expirations
    )
    with authority_repository(catalog, read_only=True) as repository:
        run_dir = repository.run_directory("storage-study")
        results = tuple(repository.iter_results("storage-study"))
        assert len(results) == 5
        if explanations:
            assert all(row.explanation == explanation for row in results), [
                (row.status, row.error_kind, len(row.explanation or ""))
                for row in results
            ]
        (remaining,) = repository.connection.execute(
            "SELECT remaining FROM authority_reservations WHERE operation_id=?",
            ("legacy-operation",),
        ).fetchone()
        assert remaining == legacy_balance

    provenance = ["results", "provenance", *control]
    free = storage.available_storage

    def constrained(path: Path) -> int | None:
        return 0 if path == run_dir else free(path)

    with monkeypatch.context() as limited:
        limited.setattr(storage, "available_storage", constrained)
        failed = runner.invoke(app, provenance)
    assert failed.exit_code == 1, failed.output
    shortage = json.loads(failed.stdout)["data"]["storage_failure"]
    assert shortage["phase"] == "publishing a managed Batch audit companion"
    assert shortage["location"] == str(run_dir)
    assert shortage["required_bytes"] > 0 and shortage["available_bytes"] == 0
    published = runner.invoke(app, provenance)
    assert published.exit_code == 0, published.output
    data = json.loads(published.stdout)["data"]["manifest"]
    assert data["cut"]["member_receipt_count"] == 5
    named = runner.invoke(app, [*provenance, "--bundle-id", data["bundle_id"]])
    assert named.exit_code == 0, named.output
    assert json.loads(named.stdout)["data"]["manifest"] == data
    settled = get_batch_status("storage-study", store=catalog.root).storage_estimate
    assert settled is not None and settled.estimated_peak_additional_bytes == 0
    assert service.events().count(("POST", "/v1/batches")) == 1


def test_imminent_storage_preserves_actual_sqlite_full(tmp_path: Path) -> None:
    database = tmp_path / "local.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE evidence(payload BLOB)")
        (pages,) = connection.execute("PRAGMA page_count").fetchone()
        connection.execute(f"PRAGMA max_page_count={pages}")
        with (
            pytest.raises(storage.StorageWriteError) as error,
            storage.storage_write("staging fixture evidence", database),
        ):
            connection.execute("INSERT INTO evidence VALUES(zeroblob(1048576))")
        assert error.value.phase == "staging fixture evidence"
        assert error.value.location == str(database)
        assert isinstance(error.value.__cause__, sqlite3.Error)
        assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_FULL
        assert connection.execute("SELECT count(*) FROM evidence").fetchone() == (0,)


def test_windows_space_probe_can_report_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.persistence import _windows_namespace

    def inaccessible(_path: Path) -> bool:
        raise PermissionError(errno.EACCES, "synthetic inaccessible export path")

    def unexpected_probe(_path: Path) -> int:
        pytest.fail("The caller quota probe should not receive an inaccessible path")

    with monkeypatch.context() as probe:
        probe.setattr(storage.sys, "platform", "win32")
        probe.setattr(Path, "is_file", inaccessible)
        probe.setattr(_windows_namespace, "caller_available_bytes", unexpected_probe)
        assert storage.available_storage(tmp_path) is None


def test_remaining_estimate_allows_publication_of_previously_collected_rows(
    tmp_path: Path,
) -> None:
    report = storage.estimate_storage(
        tmp_path,
        requests=10_000,
        tasks=20_000,
        pending_requests=200,
        capture="full",
        output_tokens=500,
        explanations=False,
    )
    assert report.pending_requests == 200
    assert (
        report.estimated_peak_additional_bytes - report.estimated_retained_growth_bytes
        == (20_000 * 12 * 1024 + 16 * 1024**2)
    )
