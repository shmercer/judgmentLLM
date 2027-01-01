"""Original managed OpenAI study approval and operation recovery."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Literal

import pytest
from openai_batch_fixture import Service, install, specification
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_responses_batch_study import approval
from typer.testing import CliRunner

from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
)
from judgmentllm.cli import app
from judgmentllm.execution import _openai_batch_admission as study
from judgmentllm.execution._managed_openai_study import run_managed_openai_study
from judgmentllm.execution.native_batch import InvocationBudget
from judgmentllm.lifecycle import (
    backup_managed_store,
    export_run_results,
    verify_managed_backup,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    poll_batch,
    prepare_batch,
    submit_batch,
)
from judgmentllm.persistence import authority_batch
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_batch import (
    read_batch_dispatch,
    verify_batch_approval,
)
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import fact, put, read_reference
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Existing Linux study approval scope"
)


def _prepare(
    catalog: ManagedCatalog, config: Path, directory: Path, *, responses: int = 1
) -> str:
    catalog.bootstrap()
    if not config.exists():
        spec = specification(directory, capture="minimal", responses=responses)
        payload = spec.model_dump(mode="json")
        payload["prompt"].update(
            structured_output="native", native_mechanism="openai.responses.text.format"
        )
        payload["generation"] = {"max_output_tokens": 4096}
        config.write_text(json.dumps(payload), encoding="utf-8")
    seal = prepare_batch(
        config, store=catalog.root, run_id="study"
    ).source_manifest_sha256
    assert seal is not None
    return seal


def _approve(
    catalog: ManagedCatalog,
    config: Path,
    seal: str,
    *,
    expires_at: datetime | None = None,
    members: int = 1,
) -> int:
    outcome = CliRunner().invoke(
        app,
        [
            "batch",
            "approve-openai-submit",
            "--store",
            str(catalog.root),
            "--run",
            "study",
            "--config",
            str(config),
            "--json",
            *approval(seal, expires_at=expires_at, members=members),
        ],
    )
    return outcome.exit_code


@pytest.mark.parametrize("lost", ["upload", "create"])
def test_reconcile_only_original_managed_openai_operation(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    lost: Literal["upload", "create"],
) -> None:
    catalog = ManagedCatalog(private_directory / "original")
    config = private_directory / "spec.json"
    seal = _prepare(catalog, config, private_directory)
    service = Service(private_directory / "synthetic.sqlite3")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")

    assert _approve(catalog, config, "0" * 64) == 2
    assert (
        _approve(
            catalog, config, seal, expires_at=datetime.now(UTC) - timedelta(minutes=1)
        )
        == 2
    )
    with monkeypatch.context() as interrupted:

        def fail_approval(*_args: object) -> None:
            raise IntegrityError("Injected failure before managed approval commit.")

        interrupted.setattr(study, "register_batch_approval", fail_approval)
        assert _approve(catalog, config, seal) == 1
    with authority_repository(catalog, read_only=True) as repository:
        assert (
            read_reference(repository, "study", study.REFERENCE, study.StudyApproval)
            is None
        )
        assert not repository.connection.execute(
            "SELECT 1 FROM batch_operations"
        ).fetchone()
        if lost == "create":
            (member,) = repository.connection.execute(
                "SELECT member_key FROM batch_prepared_members"
            ).fetchone()
            with service.connect() as ledger:
                ledger.execute("INSERT INTO outputs VALUES (?,?)", (member, "{}"))
    assert _approve(catalog, config, seal) == 0
    assert service.events() == []

    def lose_reply(_stage: str, _instance: str) -> None:
        if service.events()[-1] == (
            "POST",
            "/v1/files" if lost == "upload" else "/v1/batches",
        ):
            raise RuntimeError("synthetic interrupted receipt admission")

    async def run(
        *, submit: bool = False, fault: bool = False
    ) -> BatchOperationReceiptV1 | None:
        return await run_managed_openai_study(
            catalog.root,
            "study",
            seal,
            InvocationBudget(BatchControlOptionsV1()),
            submitting=submit,
            fault=lose_reply if fault else None,
        )

    assert asyncio.run(run()) is None
    assert service.events() == []
    with pytest.raises(RuntimeError, match="interrupted receipt admission"):
        asyncio.run(run(submit=True, fault=True))
    posts = [event for event in service.events() if event[0] == "POST"]
    assert posts == [("POST", "/v1/files")] + (
        [("POST", "/v1/batches")] if lost == "create" else []
    )

    changed = service.events()
    with monkeypatch.context() as different_account:
        different_account.setenv("OPENAI_API_KEY", "different-synthetic-key")
        with pytest.raises(LifecycleError, match="credential differs"):
            asyncio.run(run())
    assert service.events() == changed
    recovered = asyncio.run(run())
    assert asyncio.run(run()) == recovered
    assert [event for event in service.events() if event[0] == "POST"] == posts
    assert (recovered is not None) == (lost == "create")

    with authority_repository(catalog, read_only=True) as repository:
        (original_intent,) = repository.connection.execute(
            "SELECT record_json FROM batch_operations WHERE kind='upload'"
        ).fetchone()
        intent = BatchOperationIntentV1.model_validate_json(original_intent)
        dispatch = read_batch_dispatch(repository, intent)
        assert dispatch.approval.catalog_generation_sha256 == bytes_digest(
            repository.original_generation
        )
        assert dispatch.action == "submit"
    other = ManagedCatalog(private_directory / "other-generation")
    assert _prepare(other, config, private_directory) == seal
    with authority_repository(other, read_only=True) as repository:
        with pytest.raises(IntegrityError, match="original catalog or run seal"):
            verify_batch_approval(repository, dispatch.approval)


def test_managed_study_refuses_a_historical_approval(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = ManagedCatalog(private_directory / "managed")
    config = private_directory / "spec.json"
    seal = _prepare(catalog, config, private_directory)
    historical = ManagedCatalog(private_directory / "historical")
    historical.root.mkdir(mode=0o700)
    service = Service(private_directory / "synthetic.sqlite3")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    assert (
        prepare_batch(
            config, store=historical.root, run_id="study"
        ).source_manifest_sha256
        == seal
    )
    assert _approve(historical, config, seal) == 0

    with ReadOnlyRepository(historical.root) as repository:
        old = read_reference(repository, "study", study.REFERENCE, study.StudyApproval)
        assert old is not None
    with managed_executor(catalog, "study") as owner, owner.repository() as repository:
        artifact = put(repository, "study", old, reference=study.REFERENCE)
        fact(
            repository,
            "study",
            owner.owner.token,
            "cursor",
            study.APPROVAL,
            study.StudyAnchor(approval_sha256=artifact.sha256),
        )

    async def submit() -> None:
        with pytest.raises(
            LifecycleError, match="approval differs from its sealed scope"
        ):
            await run_managed_openai_study(
                catalog.root,
                "study",
                seal,
                InvocationBudget(BatchControlOptionsV1()),
                submitting=True,
            )

    asyncio.run(submit())
    assert service.events() == []


def test_expiry_between_upload_and_create_grants_no_further_dispatch(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = ManagedCatalog(private_directory / "original")
    config = private_directory / "spec.json"
    seal = _prepare(catalog, config, private_directory)
    service = Service(private_directory / "synthetic.sqlite3")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    expiry = datetime.now(UTC) + timedelta(minutes=5)
    assert _approve(catalog, config, seal, expires_at=expiry) == 0

    class ExpiredClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> ExpiredClock:
            assert tz == UTC
            return cls.fromtimestamp(expiry.timestamp() + 1, tz)

    with monkeypatch.context() as clock:

        def expire_after_upload(_stage: str, _instance: str) -> None:
            if service.events()[-1] == ("POST", "/v1/files"):
                clock.setattr(authority_batch, "datetime", ExpiredClock)

        async def submit() -> None:
            await run_managed_openai_study(
                catalog.root,
                "study",
                seal,
                InvocationBudget(BatchControlOptionsV1()),
                submitting=True,
                fault=expire_after_upload,
            )

        with pytest.raises(LifecycleError, match="approval has expired"):
            asyncio.run(submit())
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files")
    ]
    assert (
        collect_batch(
            "study", store=catalog.root, openai_study_seal=seal
        ).batch.accepted_jobs
        == 0
    )
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files")
    ]


@pytest.mark.parametrize("source_fault", [None, "stream", "binding", "metadata", "row"])
def test_public_openai_study_collects_bounded_rows_once(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, source_fault: str | None
) -> None:
    catalog = ManagedCatalog(private_directory / "original")
    config = private_directory / "spec.json"
    seal = _prepare(catalog, config, private_directory, responses=2)
    service = Service(private_directory / "synthetic.sqlite3")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    trait = json.loads(config.read_bytes())["rubric"]["traits"][0]
    result = json.dumps(
        {
            "scores": [
                {
                    "trait_id": trait["trait_id"],
                    "category_label": trait["levels"][0]["label"],
                }
            ]
        }
    )
    with authority_repository(catalog, read_only=True) as repository:
        rows = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members ORDER BY position"
        ).fetchall()
    with service.connect() as ledger:
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)", [(row[0], result) for row in rows]
        )
    assert _approve(catalog, config, seal, members=2) == 0
    assert (
        submit_batch(
            "study", store=catalog.root, openai_study_seal=seal
        ).batch.accepted_jobs
        == 1
    )
    assert (
        poll_batch(
            "study", store=catalog.root, openai_study_seal=seal
        ).batch.missing_members
        == 2
    )
    with monkeypatch.context() as interrupted:
        reached_admission = False

        def fail_admission(*_args: object, **_kwargs: object) -> None:
            nonlocal reached_admission
            reached_admission = True
            raise RuntimeError(
                "synthetic interruption after writing the member receipt"
            )

        interrupted.setattr(AuthorityRepository, "commit_results", fail_admission)
        with pytest.raises(
            LifecycleError, match="lifecycle operation could not be completed"
        ):
            collect_batch("study", store=catalog.root, openai_study_seal=seal)
        assert reached_admission
    with authority_repository(catalog, read_only=True) as repository:
        assert not repository.connection.execute(
            "SELECT 1 FROM batch_member_receipts"
        ).fetchone()
        assert tuple(repository.iter_results("study")) == ()
    first = collect_batch(
        "study",
        store=catalog.root,
        openai_study_seal=seal,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    assert first.batch.missing_members == 1
    partial = export_run_results("study", store=catalog.root)
    assert partial.row_count == 1 and partial.incomplete_source
    if source_fault is not None:
        posts = [event for event in service.events() if event[0] == "POST"]
        content = OpenAIBatchAdapter.content
        metadata = OpenAIBatchAdapter.result_file_metadata

        async def faulty_stream(
            adapter: OpenAIBatchAdapter, file_id: str, byte_size: int
        ) -> AsyncIterator[bytes]:
            data = b"".join(
                [chunk async for chunk in content(adapter, file_id, byte_size)]
            )
            first, separator, remainder = data.partition(b"\n")
            yield first + separator
            if source_fault == "stream":
                raise OSError("synthetic transport exception must stay private")
            changed = remainder.replace(b'"custom_id"', b'"invalid_x"', 1)
            assert changed != remainder and len(changed) == len(remainder)
            yield changed

        async def changed_metadata(
            adapter: OpenAIBatchAdapter, file_id: str
        ) -> tuple[tuple[str, str, int], int | None]:
            if source_fault == "metadata":
                raise BatchEvidenceWithheld(
                    "synthetic provider detail must stay private"
                )
            (name, purpose, size), expiry = await metadata(adapter, file_id)
            return (name, purpose, size + 1), expiry

        with monkeypatch.context() as changed:
            if source_fault in ("binding", "metadata"):
                changed.setattr(
                    OpenAIBatchAdapter, "result_file_metadata", changed_metadata
                )
            else:
                changed.setattr(OpenAIBatchAdapter, "content", faulty_stream)
            if source_fault == "stream":
                interrupted_result = collect_batch(
                    "study", store=catalog.root, openai_study_seal=seal
                )
                assert interrupted_result.outcome == "partial"
                assert interrupted_result.batch.missing_members == 1
                issue = interrupted_result.batch_collection_diagnostic
                assert issue is not None and issue.code == "batch_stream_interrupted"
            else:
                with pytest.raises(LifecycleError) as failure:
                    collect_batch("study", store=catalog.root, openai_study_seal=seal)
                assert failure.value.reason == (
                    "batch_source_binding"
                    if source_fault in ("binding", "metadata")
                    else "batch_row_rejected"
                )
        with authority_repository(catalog, read_only=True) as repository:
            retained = repository.connection.execute(
                "SELECT count(*) FROM batch_member_receipts"
            ).fetchone()
            assert retained is not None and retained[0] == 1
        assert [event for event in service.events() if event[0] == "POST"] == posts
    final = collect_batch("study", store=catalog.root, openai_study_seal=seal)
    assert final.batch.missing_members == 0
    assert final.run_status == "completed"
    collect_batch("study", store=catalog.root, openai_study_seal=seal)
    published = export_run_results("study", store=catalog.root)
    assert published.row_count == 2 and not published.incomplete_source
    reopened = export_run_results(
        "study", store=catalog.root, high_water_mark=partial.result_high_water_mark
    )
    assert reopened.files == partial.files
    (delivered,) = published.files
    exported = Path(delivered.path).read_bytes()
    assert bytes_digest(exported) == delivered.sha256
    r_export = export_run_results("study", store=catalog.root, format="csv", view="r")
    assert r_export.row_count == 2
    with authority_repository(catalog, read_only=True) as repository:
        rows = tuple(repository.iter_results("study"))
        assert len(rows) == 2
        assert {row.status for row in rows} == {"complete"}
        projected = [json.loads(line) for line in exported.splitlines()]
        assert {row["attempt_id"] for row in projected} == {
            row.attempt_id for row in rows
        }
        usage = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts ORDER BY attempt_id"
        ).fetchall()
        assert [json.loads(row[0])["usage"]["input_tokens"] for row in usage] == [
            20,
            20,
        ]
    destination = private_directory / "research-copy"
    backup = backup_managed_store(store=catalog.root, destination=destination)
    assert (
        verify_managed_backup(
            destination=destination, receipt_sha256=backup.receipt_sha256
        )
        == backup
    )
    relative_path = backup.backup.database.relative_path
    assert relative_path is not None
    with (
        catalog.snapshot() as original,
        closing(
            sqlite3.connect(
                f"{(destination / relative_path).as_uri()}?mode=ro&immutable=1",
                uri=True,
            )
        ) as detached,
    ):
        for table, order, count in (
            ("batch_operations", "instance_id", 2),
            ("batch_member_receipts", "attempt_id", 2),
            ("results", "result_seq", 2),
        ):
            sql = f"SELECT * FROM {table} ORDER BY {order}"
            expected_rows: list[tuple[object, ...]] = [
                tuple(row) for row in original.execute(sql)
            ]
            assert len(expected_rows) == count
            assert detached.execute(sql).fetchall() == expected_rows
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
