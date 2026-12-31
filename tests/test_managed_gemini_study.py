"""Configured Gemini study controls through the public managed backend."""

import json
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import TypedDict

import httpx2
import pytest
from test_managed_decisions_cut import private_directory as private_directory

from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchRunStatusV1,
    GeminiStudyOriginalJobV1,
)
from judgmentllm.execution.batch_exports import BatchAuditReportV5
from judgmentllm.lifecycle import export_run_provenance, export_run_results
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    export_batch_provenance,
    get_batch_status,
    inspect_gemini_batch_retry,
    managed_batch_retry,
    poll_batch,
    prepare_batch,
    resume_batch,
    retry_gemini_batch,
    submit_batch,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_capacity import inspect_authority_storage
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV20
from scripts.gemini_batch_fixture import (
    CONFIGURED_KEY,
    JOB,
    OUTPUT,
    Service,
    installed,
    shard_resource,
    write_case,
)


class StoreSeal(TypedDict):
    store: Path
    gemini_developer_seal: str


class Interrupted(BaseException):
    pass


def _case(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    *,
    provider_capacity: bool = False,
    allowance: int | None = None,
    max_requests: int | None = None,
    automatic_retry: bool = False,
    count: int = 3,
    max_input_bytes: int = 65536,
    capture: str | None = None,
    cache_max_creates: int | None = None,
) -> tuple[Service, ManagedCatalog, StoreSeal]:
    config = write_case(
        private_directory,
        count=count,
        pairwise=comparative,
        capture=capture or ("minimal" if comparative else "full"),
    )
    values = json.loads(config.read_bytes())
    values["model"] = "gemini-3.5-flash-lite"
    values["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "gemini.generate_content.response_json_schema",
    }
    if cache_max_creates is not None:
        values["execution"]["cache_policy"] = "explicit"
        values["prompt"].update(
            cache_breakpoints=[{"after": "assessment"}],
            gemini_cache_ttl_seconds=93600,
            gemini_cache_max_creates=cache_max_creates,
        )
    values["generation"] = {"max_output_tokens": 1024}
    if allowance is not None:
        values["execution"]["batch_capacity"] = {
            "basis": "available",
            "amount": allowance,
        }
    if comparative:
        pairs = Path(values["pairs"])
        originals = [
            json.loads(line) for line in pairs.read_text(encoding="utf-8").splitlines()
        ]
        pairs.write_text(
            "".join(
                json.dumps(originals[i % 2] | {"pair_uid": f"{i:03}"}) + "\n"
                for i in range(3)
            ),
            encoding="utf-8",
        )
    config.write_text(json.dumps(values), encoding="utf-8")
    service = Service(private_directory)
    service.set("model", "models/gemini-3.5-flash-lite")
    service.set("study_pure_success", True)
    service.set("configured_media_chunks", True)
    catalog = ManagedCatalog(private_directory / "store")
    catalog.bootstrap()
    service.set("study_prepare", True)
    service.set("named_cache", cache_max_creates is not None)
    job_limit = max_requests or (1 if provider_capacity else 2)
    service.set("shards", (count + job_limit - 1) // job_limit)
    service.set("hold_job", True, 1)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", CONFIGURED_KEY)
    run = "001"
    if not provider_capacity:

        def preserve_legacy_admission(
            manifest: ExecutableRunManifestV20,
        ) -> ExecutableRunManifestV20:
            return manifest

        monkeypatch.setattr(
            ExecutableRunManifestV20,
            "with_provider_capacity",
            preserve_legacy_admission,
        )
    prepared = prepare_batch(
        config,
        store=catalog.root,
        run_id=run,
        job_size=BatchJobSizeV1(
            max_requests=job_limit, max_input_bytes=max_input_bytes
        ),
        automatic_retry=automatic_retry,
    )
    assert prepared.source_manifest_sha256 is not None
    kwargs: StoreSeal = {
        "store": catalog.root,
        "gemini_developer_seal": prepared.source_manifest_sha256,
    }

    return service, catalog, kwargs


@pytest.mark.parametrize("comparative", [False, True])
@pytest.mark.parametrize("allowance", [None, 16_384], ids=["uncapped", "two-estimates"])
def test_managed_gemini_admits_originals_before_any_processing_finishes(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    allowance: int | None,
) -> None:
    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        comparative,
        provider_capacity=True,
        allowance=allowance,
    )
    for slot in range(3):
        service.set("hold_job", True, slot)
    config = private_directory / "config.json"
    target = BatchJobSizeV1(max_requests=1, max_input_bytes=65536)
    available = (
        prepare_batch(
            config, store=catalog.root, run_id="available-peer", job_size=target
        )
        if allowance is not None
        else None
    )
    with installed(service, developer_wire=True, configured=True):
        status = submit_batch("001", **kwargs)
        jobs = 3 if allowance is None else 2
        assert status.batch.accepted_jobs == jobs
        assert service.calls() == ["start", "finalize", "input", "create"] * jobs
        if allowance is not None:
            assert available is not None
            peer_config = private_directory / "total.json"
            total_spec = json.loads(config.read_bytes())
            total_spec["execution"]["batch_capacity"]["basis"] = "total"
            peer_config.write_text(json.dumps(total_spec), encoding="utf-8")
            total = prepare_batch(
                peer_config, store=catalog.root, run_id="total-peer", job_size=target
            )
            for peer in (available, total):
                assert peer.source_manifest_sha256 is not None
                deferred = submit_batch(
                    peer.run_id,
                    store=catalog.root,
                    gemini_developer_seal=peer.source_manifest_sha256,
                )
                assert (
                    deferred.batch.accepted_jobs
                    == deferred.batch.unresolved_operations
                    == 0
                )
                assert deferred.original_progress is not None
                assert deferred.original_progress.previously_capacity_deferred == 1
                assert deferred.processing_capacity is not None
                assert deferred.processing_capacity.known_remaining is None
            assert service.calls() == ["start", "finalize", "input", "create"] * jobs
        service.set("hold_job", False, 1)
        service.set("result_expiration_time", "2026-12-24T01:02:03.123456Z", 1)
        partial = resume_batch("001", **kwargs)
        assert partial.original_jobs is not None
        assert [job.state for job in partial.original_jobs] == [
            "submitted",
            "completed",
            "submitted" if allowance is None else "pending",
        ]
        if allowance is not None:
            collect_batch(
                "001", wait=True, advance_waves=True, wait_seconds=4, **kwargs
            )
            assert service.calls(2).count("create") == 1
        for slot in (0, 2):
            service.set("hold_job", False, slot)
        assert resume_batch("001", **kwargs).run_status == "completed"
        assert service.calls().count("create") == 3
        (expiry,) = get_batch_status("001", store=catalog.root).result_expirations
        assert expiry.basis == "provider_file_metadata"
        assert expiry.remote_job_id == shard_resource(JOB, 1)
        assert expiry.file_id == shard_resource(OUTPUT, 1)
        assert expiry.expires_at == datetime(2026, 12, 24, 1, 2, 3, 123456, UTC)
        audit = export_batch_provenance("001", store=catalog.root)
        assert audit.manifest.cut.member_receipt_count == 3
        assert (
            export_batch_provenance(
                "001", store=catalog.root, bundle_id=audit.manifest.bundle_id
            ).manifest
            == audit.manifest
        )
        assert service.calls().count("create") == 3


def test_gemini_file_space_does_not_release_when_processing_finishes(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.execution import _batch_processing

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True
    )
    with authority_repository(catalog, read_only=True) as repository:
        sizes = [
            json.loads(row[0])["input"]["byte_length"]
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_preparations ORDER BY ordinal"
            )
        ]
    monkeypatch.setattr(_batch_processing, "GEMINI_FILE_STORAGE_BYTES", sum(sizes[:2]))
    service.set("hold_job", False, 1)
    with installed(service, developer_wire=True, configured=True):
        initial = submit_batch("001", **kwargs)
        assert initial.batch.accepted_jobs == 2
        resume_batch("001", **kwargs)
        assert submit_batch("001", **kwargs).batch.accepted_jobs == 2
        assert not service.calls(2)

        class Later(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = UTC) -> datetime:
                return datetime.now(tz) + timedelta(hours=49)

        monkeypatch.setattr(_batch_processing, "datetime", Later)
        assert submit_batch("001", **kwargs).batch.accepted_jobs == 3
        assert service.calls(2).count("start") == service.calls(2).count("create") == 1


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (BatchControlOptionsV1(), (1800, 5000)),
        (BatchControlOptionsV1(deadline_seconds=30, max_result_rows=2), (30, 2)),
    ],
)
def test_managed_gemini_wait_applies_only_omitted_collection_limits(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: BatchControlOptionsV1,
    expected: tuple[int, int],
) -> None:
    from judgmentllm.execution import _managed_gemini
    from judgmentllm.execution.native_batch import GeminiInvocationBudget

    service, _, kwargs = _case(
        private_directory, monkeypatch, True, provider_capacity=True, max_requests=5000
    )
    with installed(service, developer_wire=True, configured=True):
        assert submit_batch("001", **kwargs).batch.accepted_jobs == 1

        class ObservedBudget(GeminiInvocationBudget):
            def __init__(
                self, options: BatchControlOptionsV1, *, waiting: bool, entered: float
            ) -> None:
                assert (options.deadline_seconds, options.max_result_rows) == expected
                super().__init__(options, waiting=waiting, entered=entered)

        monkeypatch.setattr(_managed_gemini, "GeminiInvocationBudget", ObservedBudget)
        status = collect_batch(
            "001", wait=True, wait_seconds=10, options=options, **kwargs
        )
        assert status.run_status == "completed"
        assert service.calls().count("create") == 1


def test_managed_gemini_reports_pressure_without_recreating_the_original(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True
    )
    service.override = lambda stage, _body: (
        httpx2.Response(
            429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
        )
        if stage == "create"
        else None
    )
    with installed(service, developer_wire=True, configured=True):
        partial = submit_batch("001", **kwargs)
        assert partial.outcome == "partial" and partial.batch.unresolved_operations == 1
        (pressure,) = partial.provider_pressure
        assert pressure.http_status == 429 and pressure.operation == "create"
        assert partial.batch.accepted_jobs == 0
        calls = service.calls()
        service.override = None
        for control in (submit_batch, resume_batch, collect_batch):
            assert control("001", **kwargs).provider_pressure == (pressure,)
        assert service.calls() == calls


def test_managed_gemini_can_collect_after_temporary_accepted_job_poll_failure(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True
    )
    with installed(service, developer_wire=True, configured=True):
        assert submit_batch("001", **kwargs).batch.accepted_jobs == 3
        service.override = lambda stage, _body: (
            httpx2.Response(
                429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
            )
            if stage == "job"
            else None
        )
        interrupted = resume_batch("001", **kwargs)
        assert interrupted.outcome == "partial" and interrupted.batch.accepted_jobs == 3
        service.override = None
        service.set("hold_job", False, 1)
        assert resume_batch("001", **kwargs).run_status == "completed"
        assert service.calls().count("create") == 3


def test_managed_gemini_collects_an_accepted_original_after_later_create_pressure(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True
    )
    service.set("hold_job", True, 0)

    def pressure(slot: int, stage: str, _: bytes) -> httpx2.Response | None:
        if slot == 1 and stage == "create":
            return httpx2.Response(
                429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
            )
        return None

    service.override_shard = pressure
    with installed(service, developer_wire=True, configured=True):
        partial = submit_batch("001", **kwargs)
        assert partial.batch.accepted_jobs == partial.batch.unresolved_operations == 1
        assert partial.batch.accepted_collection_pending
        service.set("hold_job", False, 0)
        settled = collect_batch("001", wait=True, wait_seconds=10, **kwargs)
        assert settled.batch.accepted_jobs == settled.batch.unresolved_operations == 1
        assert settled.batch.missing_members == 2
        assert not settled.batch.accepted_collection_pending
        assert service.calls().count("create") == 2


@pytest.mark.parametrize("comparative", [False, True])
def test_managed_gemini_study_reconciles_original_and_advances_exactly_once(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
) -> None:
    service, catalog, kwargs = _case(private_directory, monkeypatch, comparative)
    run = "001"

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "after_gemini_managed_receipt":
            raise Interrupted

    with installed(service, developer_wire=True, configured=True):
        with pytest.raises(LifecycleError, match="original configured seal"):
            submit_batch(run, store=catalog.root, gemini_developer_seal="0" * 64)
        assert not service.calls(0)
        with pytest.raises(Interrupted):
            submit_batch(run, _fault=interrupt, **kwargs)
        assert service.calls(0).count("finalize") == 1
        assert "create" not in service.calls(0)
        resume_batch(run, **kwargs)
        assert "create" not in service.calls(0)
        monkeypatch.setenv("GEMINI_API_KEY", "SYNTHETIC_CHANGED_GEMINI_KEY")
        with pytest.raises(
            LifecycleError, match="differs from the original submission"
        ):
            submit_batch(run, **kwargs)
        monkeypatch.setenv("GEMINI_API_KEY", CONFIGURED_KEY)
        first = submit_batch(run, **kwargs)
        assert first.batch.accepted_jobs == 1
        assert (
            service.calls(0).count("finalize") == service.calls(0).count("create") == 1
        )

        def interrupt_admission(*_args: object, **_kwargs: object) -> None:
            raise Interrupted

        with monkeypatch.context() as interrupted:
            interrupted.setattr(
                AuthorityRepository, "commit_results", interrupt_admission
            )
            with pytest.raises(Interrupted):
                resume_batch(run, **kwargs)
        with authority_repository(catalog, read_only=True) as repository:
            assert not tuple(repository.iter_results(run))
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM batch_member_receipts WHERE run_id=?", (run,)
                ).fetchone()[0]
                == 0
            )
        partial = resume_batch(
            run, options=BatchControlOptionsV1(max_result_rows=1), **kwargs
        )
        assert partial.outcome == "partial"
        cut = export_run_results(run, store=catalog.root)
        assert cut.row_count == (1 if comparative else 2)
        audit = export_run_provenance(run, store=catalog.root)
        assert isinstance(audit, BatchAuditReportV5)
        assert audit.manifest.cut.member_receipt_count == 1
        resume_batch(run, **kwargs)
        assert not service.calls(1)
        # Slow native full synchronization may consume a one-second pass
        # before the accepted upload reaches the second create boundary.
        collect_batch(run, wait=True, wait_seconds=30, advance_waves=True, **kwargs)
        assert service.calls(1).count("create") == 1
        service.set("hold_job", False, 1)
        completed = resume_batch(run, **kwargs)
        assert completed.run_status == "completed"
        assert completed.original_jobs is not None
        assert [job.state for job in completed.original_jobs] == [
            "completed",
            "completed",
        ]
        resume_batch(run, **kwargs)
        assert service.calls(1).count("create") == 1
    earlier = export_run_results(
        run, store=catalog.root, high_water_mark=cut.result_high_water_mark
    )
    assert earlier.files == cut.files
    earlier_audit = export_batch_provenance(
        run, store=catalog.root, bundle_id=audit.manifest.bundle_id
    )
    assert earlier_audit.manifest == audit.manifest
    complete_audit = export_batch_provenance(run, store=catalog.root)
    assert complete_audit.manifest.cut.member_receipt_count == 3
    inspection = inspect_gemini_batch_retry(
        run, store=catalog.root, bundle_id=complete_audit.manifest.bundle_id
    )
    assert inspection.candidates == () and not inspection.dispatch_qualified
    with pytest.raises(
        LifecycleError, match="Managed Gemini selected-member retry is unavailable"
    ):
        retry_gemini_batch(
            run,
            store=catalog.root,
            bundle_id=complete_audit.manifest.bundle_id,
            retry_id="denied",
        )

    exported = export_run_results(run, store=catalog.root, format="csv", view="r")
    assert exported.row_count == (3 if comparative else 6)
    with authority_repository(catalog, read_only=True) as repository:
        assert len(tuple(repository.iter_results(run))) == (3 if comparative else 6)
        usage = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts WHERE run_id=? ORDER BY attempt_id",
            (run,),
        ).fetchall()
        records = [json.loads(row[0]) for row in usage]
        assert len({record["identity"]["attempt_id"] for record in records}) == 3
        assert [record["usage"]["input_tokens"] for record in records] == [7, 7, 7]
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM authority_reservations WHERE run_id=? AND remaining>0",
                (run,),
            ).fetchone()[0]
            == 0
        )


def test_managed_gemini_holds_lost_create_across_repeated_controls(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _, kwargs = _case(private_directory, monkeypatch, False)
    run = "001"

    def lost_create(stage: str, _identity: str) -> None:
        if stage == "after_batch_forward" and service.calls(0)[-1] == "create":
            raise Interrupted

    with installed(service, developer_wire=True, configured=True):
        with pytest.raises(Interrupted):
            submit_batch(run, _fault=lost_create, **kwargs)
        calls = service.calls(0)
        assert calls.count("create") == calls.count("finalize") == 1
        for control in (resume_batch, collect_batch, submit_batch):
            pending = control(run, **kwargs)
            assert pending.outcome == "partial"
            assert pending.batch.unresolved_operations == 1
            assert pending.batch.accepted_jobs == 0
        assert service.calls(0) == calls
        assert not service.calls(1)


def test_original_only_collects_accepted_siblings_after_short_wave_wait(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, catalog, kwargs = _case(
        private_directory, monkeypatch, True, provider_capacity=True, allowance=16_384
    )
    for slot in (0, 1):
        service.set("hold_job", True, slot)

    def lose_third_ack(stage: str, _identity: str) -> None:
        if stage == "after_batch_forward" and service.calls(2)[-1:] == ["create"]:
            raise Interrupted

    with installed(service, developer_wire=True, configured=True):
        assert submit_batch("001", **kwargs).batch.accepted_jobs == 2
        for slot in (0, 1):
            service.set("hold_job", False, slot)
        short = collect_batch(
            "001", wait=True, advance_waves=True, wait_seconds=1, **kwargs
        )
        assert short.batch.accepted_jobs == 2
        assert short.batch.unresolved_operations == 0
        assert not service.calls(2)
        with pytest.raises(Interrupted):
            collect_batch(
                "001",
                wait=True,
                advance_waves=True,
                wait_seconds=15,
                _fault=lose_third_ack,
                **kwargs,
            )
        held = get_batch_status("001", store=catalog.root)
        assert held.batch.accepted_jobs == 2 and held.batch.unresolved_operations == 1
        recovered = resume_batch("001", original_only=True, **kwargs)
        assert recovered.outcome == "partial"
        assert recovered.batch.accepted_jobs == 2
        assert (
            recovered.batch.unresolved_operations
            == recovered.batch.missing_members
            == 1
        )
        assert not recovered.batch.accepted_collection_pending
        assert service.calls(2) == ["start", "finalize", "input", "create"]
        assert (
            get_batch_status("001", store=catalog.root).batch.unresolved_operations == 1
        )
        audit = export_batch_provenance("001", store=catalog.root)
        assert audit.manifest.cut.member_receipt_count == 2


def test_managed_gemini_inspects_terminal_failure_without_dispatch_authority(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, catalog, kwargs = _case(private_directory, monkeypatch, False)
    service.set("study_failure_count", 1, 0)
    service.set("hold_job", False, 1)
    run = "001"

    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        # Leave enough time for an APFS full sync between the durable intent
        # and the intercepted second create, even during concurrent checks.
        collect_batch(run, wait=True, wait_seconds=30, advance_waves=True, **kwargs)
        settled = resume_batch(run, **kwargs)
        assert settled.original_jobs is not None
        assert [job.state for job in settled.original_jobs] == [
            "completed",
            "completed",
        ]
        calls = [service.calls(slot) for slot in range(2)]
        bundle = export_batch_provenance(run, store=catalog.root)
        cut = bundle.manifest.bundle_id
        inspection = inspect_gemini_batch_retry(run, store=catalog.root, bundle_id=cut)
        assert not inspection.dispatch_qualified
        (candidate,) = inspection.candidates
        assert candidate.code == 13
        assert (
            inspect_gemini_batch_retry(
                run,
                store=catalog.root,
                bundle_id=cut,
                request_uids=(candidate.request_uid,),
            )
            == inspection
        )
        with pytest.raises(
            LifecycleError, match="Managed Gemini selected-member retry is unavailable"
        ):
            retry_gemini_batch(
                run,
                store=catalog.root,
                bundle_id=cut,
                retry_id="denied",
                request_uids=(candidate.request_uid,),
            )
        assert [service.calls(slot) for slot in range(2)] == calls


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_managed_gemini_terminal_no_file_releases_only_unused_capacity(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    service, catalog, kwargs = _case(private_directory, monkeypatch, False)
    service.set("study_terminal_state", f"BATCH_STATE_{terminal}", 0)
    with installed(service, developer_wire=True, configured=True):
        submitted = submit_batch("001", **kwargs)
        assert submitted.batch.accepted_jobs == 1
        assert inspect_authority_storage(catalog).reserved_bytes > 0
        for control in (resume_batch, collect_batch, resume_batch):
            current = control("001", **kwargs)
            assert current.outcome == "error"
            assert current.batch.accepted_jobs == 1
            assert current.original_jobs is not None
            first_job = current.original_jobs[0]
            assert isinstance(first_job, GeminiStudyOriginalJobV1)
            assert first_job.state == (
                "cancelled" if terminal == "CANCELLED" else "failed"
            )
            assert inspect_authority_storage(catalog).reserved_bytes == 0
        calls = service.calls(0)
        assert calls.count("create") == calls.count("job") == 1
        assert "file" not in calls and "results" not in calls
        assert not service.calls(1)


@pytest.mark.parametrize("comparative", [False, True])
def test_managed_gemini_retries_verified_member_under_original_run(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        comparative,
        provider_capacity=True,
        max_requests=2,
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("hold_job", False, 1)
    run = "001"

    with installed(service, developer_wire=True, configured=True):
        original = submit_batch(run, **kwargs)
        assert original.batch.accepted_jobs == 2
        resume_batch(run, **kwargs)
        cut = export_batch_provenance(run, store=catalog.root).manifest.bundle_id
        evidence = inspect_gemini_batch_retry(run, store=catalog.root, bundle_id=cut)
        (candidate,) = evidence.candidates
        assert evidence.dispatch_qualified

        def retry(retry_id: str = "retry-one") -> None:
            retry_gemini_batch(
                run,
                store=catalog.root,
                bundle_id=cut,
                retry_id=retry_id,
                request_uids=(candidate.request_uid,),
            )

        with monkeypatch.context() as wrong:
            wrong.setenv("GEMINI_API_KEY", "synthetic-wrong-Gemini-retry-key")
            with pytest.raises(LifecycleError, match="credential"):
                retry()
        assert service.calls(2) == []
        retry()
        sent = service.calls(2)
        assert sent == ["start", "finalize", "input", "create"]
        retry()
        assert service.calls(2) == sent
        resume_batch(run, **kwargs)
        assert service.calls(2).count("create") == 1
        cumulative = export_batch_provenance(run, store=catalog.root)
        assert cumulative.manifest.bundle_id != cut
        assert not inspect_gemini_batch_retry(
            run, store=catalog.root, bundle_id=cut
        ).candidates
        with pytest.raises(LifecycleError, match="no verified terminal"):
            retry("retry-twice")
        assert service.calls(2).count("create") == 1


def test_installed_gemini_saved_run_retry_looks_up_selector_after_reopen(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_gemini_cache_batch import installed_cli

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True, max_requests=2
    )
    service.set("shards", 4)
    service.set("study_failure_count", 1, 0)
    service.set("study_failure_count", 1, 1)
    service.set("hold_job", False, 1)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
    args = ("batch", "retry", "--store", str(catalog.root), "--run", run)
    inspected = installed_cli(private_directory, *args, "--inspect")
    assert inspected["data"]["dispatch_qualified"]
    assert inspected["data"]["total"]["physical_requests"] == 3
    assert inspected["data"]["total"]["scientific_units"] == 3
    assert inspected["data"]["eligible_explicit"]["physical_requests"] == 2
    assert inspected["data"]["eligible_automatic"]["physical_requests"] == 0
    original_cut_args = (
        "batch",
        "result-cut",
        "--store",
        str(catalog.root),
        "--run",
        run,
    )
    original = installed_cli(private_directory, *original_cut_args, "--scope=original")
    with catalog.snapshot_session() as session:
        repository = AuthorityRepository(session)
        item_ids: list[str] = []
        for candidate in inspected["data"]["candidates"]:
            (item_id,) = {
                repository.get_task(run, task).item_id
                for task in repository.request_task_ids(run, candidate["request_uid"])
            }
            assert item_id is not None
            item_ids.append(item_id)
    first, later = item_ids
    assert first != later
    selected = (*args, "--item-id", first)
    installed_cli(
        private_directory,
        *selected,
        credential=("GEMINI_API_KEY", CONFIGURED_KEY),
        expected=3,
    )
    assert service.calls(2) == ["start", "finalize", "input", "create"]
    with installed(service, developer_wire=True, configured=True):
        resume_batch(run, **kwargs)
    before = service.calls(2)
    installed_cli(private_directory, *selected, expected=3)
    outcome = installed_cli(private_directory, *args, "--action", "outcome", expected=3)
    assert outcome["data"]["retry_operation"]["disposition"] == "settled"
    assert outcome["data"]["retry_operation"]["authorized_requests"] == 1
    assert outcome["data"]["retry_operation"]["settled_requests"] == 1
    cumulative = installed_cli(
        private_directory, *original_cut_args, "--scope=cumulative"
    )
    assert cumulative["data"]["manifest"]["cut"]["member_receipt_count"] == 4
    restored = installed_cli(private_directory, *original_cut_args, "--scope=original")
    assert restored["data"]["manifest"] == original["data"]["manifest"]
    assert service.calls(2) == before
    with installed(service, developer_wire=True, configured=True):
        second = managed_batch_retry(
            run, store=catalog.root, action="new", item_ids=(later,)
        )
        resume_batch(run, **kwargs)
    assert isinstance(second, BatchRunStatusV1) and second.retry_operation is not None
    calls = service.calls()
    assert calls.count("create") == 4
    repeated = installed_cli(private_directory, *selected)["data"]["retry_operation"]
    assert (
        repeated["operation_id"] == outcome["data"]["retry_operation"]["operation_id"]
    )
    assert repeated["operation_id"] != second.retry_operation.operation_id
    assert service.calls() == calls


def test_installed_gemini_recovers_a_frozen_all_selection_after_lost_return(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_gemini_cache_batch import installed_cli

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True, max_requests=2
    )
    service.set("shards", 4)
    service.set("study_failure_count", 1, 0)
    service.set("study_failure_count", 1, 1)
    service.set("hold_job", False, 1)
    service.set("hold_job", True, 2)
    service.set("hold_job", True, 3)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
    args = ("batch", "retry", "--run", run, "--store", str(catalog.root))
    inspected = installed_cli(private_directory, *args, "--inspect")
    assert inspected["data"]["eligible_explicit"]["physical_requests"] == 2
    essay = inspected["data"]["groups"][0]["item_ids"][0]
    selected = (*args, "--item-id", essay)
    credential = ("GEMINI_API_KEY", CONFIGURED_KEY)
    first = installed_cli(
        private_directory, *selected, credential=credential, expected=3
    )
    first_id = first["data"]["retry_operation"]["operation_id"]
    service.set("hold_job", False, 2)
    settled = installed_cli(
        private_directory, *args, "--action=resume", credential=credential, expected=3
    )
    assert settled["data"]["retry_operation"]["operation_id"] == first_id
    assert settled["data"]["retry_operation"]["disposition"] == "settled"

    # Discard a successful dispatch reply before any caller records its ID.
    new = (*args, "--action=new")
    installed_cli(private_directory, *new, credential=credential, expected=3)
    calls = service.calls(3)
    assert calls.count("create") == 1
    active = installed_cli(private_directory, *args, "--action=outcome", expected=3)
    second_id = active["data"]["retry_operation"]["operation_id"]
    replay = installed_cli(private_directory, *new, credential=credential, expected=3)
    assert replay["data"]["retry_operation"]["operation_id"] == second_id
    assert service.calls(3).count("create") == 1

    service.set("hold_job", False, 3)
    installed_cli(private_directory, *args, "--action=resume", credential=credential)
    inspected = installed_cli(private_directory, *args, "--inspect")
    assert inspected["data"]["eligible_explicit"]["physical_requests"] == 0
    before = service.calls()
    original = installed_cli(private_directory, *selected)["data"]["retry_operation"]
    frozen = installed_cli(private_directory, *new)["data"]["retry_operation"]
    assert original["operation_id"] == first_id != second_id
    assert frozen["operation_id"] == second_id
    assert original["disposition"] == frozen["disposition"] == "settled"
    assert original["authorized_requests"] == frozen["authorized_requests"] == 1
    for operation in (original, frozen):
        assert operation["known_input_tokens"] == 7
        assert operation["known_output_tokens"] == 3
        assert operation["unknown_usage_requests"] == 0
    assert service.calls() == before


@pytest.mark.parametrize("scenario", ["mixed", "ineligible", "unresolved", "disputed"])
def test_installed_essay_retry_preserves_an_independent_success(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    import sys

    from test_gemini_cache_batch import installed_cli

    grouped_case = write_case

    def independent_case(
        root: Path, *, capture: str = "full", pairwise: bool = False, count: int = 2
    ) -> Path:
        path = grouped_case(root, capture=capture, pairwise=pairwise, count=count)
        configured = json.loads(path.read_bytes())
        configured["execution"].update(grouping="independent", explanations=False)
        traits = configured["rubric"]["traits"]
        traits.append(traits[-1] | {"trait_id": "03", "name": "Third"})
        path.write_text(json.dumps(configured), encoding="utf-8")
        return path

    monkeypatch.setattr(sys.modules[__name__], "write_case", independent_case)
    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        count=1,
        max_requests=3,
    )
    service.set("shards", 2)
    service.set("study_failure_count", 2, 0)
    original_results = Service.results
    run = "001"

    def independent_results(self: Service, slot: int = 0) -> bytes:
        with authority_repository(catalog, read_only=True) as repository:
            traits = dict(
                repository.connection.execute(
                    "SELECT m.member_key,t.trait_id FROM batch_prepared_members m "
                    "JOIN attempt_tasks a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
                    "JOIN tasks t ON t.run_id=a.run_id AND t.task_id=a.task_id WHERE m.run_id=?",
                    (run,),
                )
            )
        rows = [json.loads(raw) for raw in original_results(self, slot).splitlines()]
        if slot == 0:
            rows[0]["status"] = {"code": 3} if scenario != "unresolved" else {}
            if scenario == "ineligible":
                rows[1]["status"] = {"code": 3}
        for row in rows:
            if "response" in row:
                part = row["response"]["candidates"][0]["content"]["parts"][0]
                part["text"] = json.dumps(
                    {
                        "scores": [
                            {"trait_id": traits[row["key"]], "category_label": "top"}
                        ]
                    }
                )
        return b"".join(json.dumps(row).encode() + b"\n" for row in rows)

    monkeypatch.setattr(Service, "results", independent_results)
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
    with authority_repository(catalog, read_only=True) as repository:
        before = tuple(repository.iter_results(run))
    assert sorted(row.status for row in before) == (
        ["complete", "errored"]
        if scenario == "unresolved"
        else ["complete", "errored", "errored"]
    )
    inspection = managed_batch_retry(run, store=catalog.root, inspect=True)
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        GeminiBatchRetryInspectionV1,
    )

    assert isinstance(inspection, GeminiBatchRetryInspectionV1)
    assert len(inspection.candidates) == (
        0 if scenario in ("ineligible", "unresolved") else 1
    )
    successful = next(row for row in before if row.status == "complete")

    args = ("batch", "retry", "--run", run, "--store", str(catalog.root))
    credential = ("GEMINI_API_KEY", CONFIGURED_KEY)
    selected = (*args, "--item-id", "001")
    if scenario == "disputed":
        from judgmentllm.batch_models import BatchDiagnosticV1
        from judgmentllm.persistence.authority_execution import managed_executor
        from judgmentllm.persistence.native_batch import fact

        with managed_executor(catalog, run) as owner, owner.repository() as repository:
            (member_key,) = repository.connection.execute(
                "SELECT member_key FROM batch_member_receipts WHERE run_id=? AND attempt_id=?",
                (run, successful.attempt_id),
            ).fetchone()
            fact(
                repository,
                run,
                owner.owner.token,
                "conflict",
                member_key,
                BatchDiagnosticV1(code="conflicting_member"),
            )
    if scenario in ("disputed", "unresolved"):
        rejected = installed_cli(
            private_directory, *selected, credential=credential, expected=2
        )
        assert any(
            phrase in rejected["error"]["message"]
            for phrase in (
                "unresolved, disputed",
                "settled original",
                "verify the original",
            )
        )
        assert service.calls().count("create") == 1
        with authority_repository(catalog, read_only=True) as repository:
            assert not repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=?", (run,)
            ).fetchone()
        return
    if scenario == "ineligible":
        empty = installed_cli(
            private_directory, *selected, credential=credential, expected=3
        )
        calls = service.calls()
        assert calls.count("create") == 1
        repeat = installed_cli(private_directory, *selected, expected=3)
        assert empty["data"]["retry_operation"] == repeat["data"]["retry_operation"]
        assert repeat["data"]["retry_operation"]["disposition"] == "no_eligible_members"
        assert service.calls() == calls
        return
    failed_uid = inspection.candidates[0].request_uid
    for essay_ids in (("missing",), ("001", "001")):
        with pytest.raises(LifecycleError, match="absent|distinct"):
            managed_batch_retry(run, store=catalog.root, item_ids=essay_ids)
    rejected = installed_cli(
        private_directory,
        *args,
        "--request-uid",
        failed_uid,
        "--request-uid",
        successful.request_uid,
        credential=credential,
        expected=2,
    )
    assert "no verified terminal retry candidate" in rejected["error"]["message"]
    assert service.calls().count("create") == 1
    started = installed_cli(
        private_directory, *selected, credential=credential, expected=3
    )
    operation = started["data"]["retry_operation"]
    assert operation["authorized_requests"] == operation["accepted_requests"] == 1
    assert service.calls().count("create") == 2

    service.set("hold_job", False, 1)
    with installed(service, developer_wire=True, configured=True):
        resume_batch(run, **kwargs)
    calls = service.calls()
    reopened = installed_cli(private_directory, *selected, expected=3)["data"][
        "retry_operation"
    ]
    assert reopened["operation_id"] == operation["operation_id"]
    assert reopened["disposition"] == "settled"
    assert reopened["known_input_tokens"] == 7
    assert service.calls() == calls
    with authority_repository(catalog, read_only=True) as repository:
        after = tuple(repository.iter_results(run))
    assert len(after) == 4 and all(row in after for row in before)
    assert {row.request_uid for row in after if row not in before} == {failed_uid}


def test_installed_gemini_retry_holds_missing_create_acknowledgment(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_gemini_cache_batch import installed_cli

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True, max_requests=2
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("hold_job", False, 1)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
    args = ("batch", "retry", "--store", str(catalog.root), "--run", run)
    service.set("configured_cut", "lost_create")
    credential = ("GEMINI_API_KEY", CONFIGURED_KEY)
    installed_cli(private_directory, *args, credential=credential, expected=73)
    service.set("configured_cut", "none")
    calls = service.calls(2)
    assert calls == ["start", "finalize", "input", "create"]
    outcome = installed_cli(private_directory, *args, "--action=outcome", expected=3)
    assert outcome["data"]["retry_operation"]["disposition"] == "pending"
    installed_cli(private_directory, *args, credential=credential, expected=3)
    installed_cli(
        private_directory, *args, "--action=resume", credential=credential, expected=3
    )
    assert service.calls(2) == calls


@pytest.mark.parametrize("comparative", [False, True])
def test_installed_gemini_automatic_operation_resumes_with_original_origin(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    from test_gemini_cache_batch import installed_cli

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        comparative,
        provider_capacity=True,
        max_requests=2,
        automatic_retry=True,
        capture="full",
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("study_failure_code", 14, 0)
    service.set("hold_job", False, 1)
    service.set("hold_job", True, 2)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
    assert service.calls(2).count("create") == 1
    args = ("batch", "retry", "--store", str(catalog.root), "--run", run)
    pending = installed_cli(private_directory, *args, "--action=outcome", expected=3)
    operation = pending["data"]["retry_operation"]
    assert operation["origin"] == "automatic" and operation["accepted_requests"] == 1
    service.set("hold_job", False, 2)
    finished = installed_cli(
        private_directory,
        *args,
        "--action=resume",
        credential=("GEMINI_API_KEY", CONFIGURED_KEY),
    )
    settled = finished["data"]["retry_operation"]
    assert settled["operation_id"] == operation["operation_id"]
    assert settled["origin"] == "automatic" and settled["verified_member_receipts"] == 1
    assert settled["disposition"] == "settled" and settled["uncertain_requests"] == 0
    after = service.calls(2)
    assert after.count("create") == 1
    assert (
        installed_cli(private_directory, *args, "--action=outcome")["data"][
            "retry_operation"
        ]
        == settled
    )
    assert service.calls(2) == after


def test_gemini_terminal_retry_without_output_closes_the_operation(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_gemini_cache_batch import installed_cli

    from judgmentllm.batch_models import BatchRunStatusV1

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=2,
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("hold_job", False, 1)
    service.set("hold_job", True, 2)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
        args = ("batch", "result-cut", "--run", run, "--store", str(catalog.root))
        original = installed_cli(private_directory, *args, "--scope=original")
        first = managed_batch_retry(run, store=catalog.root)
        assert isinstance(first, BatchRunStatusV1) and first.retry_operation is not None
        assert first.retry_operation.accepted_requests == 1
        service.set("study_terminal_state", "BATCH_STATE_FAILED", 2)
        service.set("hold_job", False, 2)
        terminal = managed_batch_retry(run, store=catalog.root, action="resume")
        collected = collect_batch(run, **kwargs)
        assert not collected.batch.recovery_required
        assert collected.batch.missing_members == 1
    sent = service.calls()
    cumulative = installed_cli(private_directory, *args, "--scope=cumulative")
    prior = installed_cli(private_directory, *args, "--scope=original")
    assert prior["data"]["manifest"] == original["data"]["manifest"]
    for envelope, count in ((prior, 2), (cumulative, 3)):
        jobs = next(
            file
            for file in envelope["data"]["manifest"]["files"]
            if file["name"] == "jobs.jsonl"
        )
        assert jobs["rows"] == count
    assert service.calls() == sent
    assert (
        isinstance(terminal, BatchRunStatusV1) and terminal.retry_operation is not None
    )
    final = terminal.retry_operation
    assert final.operation_id == first.retry_operation.operation_id
    assert (
        final.disposition == "settled"
        and final.failed_requests == final.settled_requests == 1
    )
    assert final.verified_member_receipts == 0 and final.unknown_usage_requests == 1
    assert service.calls(2).count("create") == 1
    assert "results" not in service.calls(2)


def test_gemini_sticky_stop_fences_registered_unsent_retry(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1
    from judgmentllm.execution._batch_processing import ProcessingCapacityBusy
    from judgmentllm.execution._managed_gemini_operations import ManagedGeminiOperations
    from judgmentllm.native_batch import stop_batch

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=2,
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("hold_job", False, 1)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)

        async def capacity_busy(*args: object) -> None:
            del args
            raise ProcessingCapacityBusy("Synthetic request capacity is held.")

        with monkeypatch.context() as limited:
            limited.setattr(ManagedGeminiOperations, "submit", capacity_busy)
            first = managed_batch_retry(run, store=catalog.root)
        stop_batch(run, store=catalog.root)
    assert isinstance(first, BatchRunStatusV1) and first.retry_operation is not None
    assert (
        first.retry_operation.disposition == "pending"
        and first.retry_operation.unsent_requests == 1
    )
    assert service.calls(2) == []
    final = managed_batch_retry(run, store=catalog.root, action="outcome")
    assert isinstance(final, BatchRunStatusV1) and final.retry_operation is not None
    assert final.retry_operation.operation_id == first.retry_operation.operation_id
    assert final.retry_operation.disposition == "settled"
    assert (
        final.retry_operation.authorized_requests
        == final.retry_operation.fenced_requests
        == 1
    )
    assert (
        final.retry_operation.uncertain_requests
        == final.retry_operation.accepted_requests
        == 0
    )
    assert service.calls(2) == []


def test_gemini_retry_permit_blocks_a_late_dispute_on_an_original_sibling(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import (
        BatchDiagnosticV1,
        BatchOperationReceiptV1,
        BatchRunStatusV1,
        BatchShardV1,
    )
    from judgmentllm.execution._managed_gemini_operations import ManagedGeminiOperations
    from judgmentllm.gemini_batch_models import GeminiBatchInputV1
    from judgmentllm.persistence.native_batch import fact
    from judgmentllm.providers.batch_protocol import BatchUpload

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=2,
        count=4,
    )
    service.set("shards", 4)
    service.set("study_failure_count", 1, 0)
    service.set("study_failure_count", 1, 1)
    service.set("hold_job", False, 1)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
        original_calls = [service.calls(index) for index in range(2)]
        source = export_batch_provenance(run, store=catalog.root).manifest.bundle_id
        first, second = inspect_gemini_batch_retry(
            run, store=catalog.root, bundle_id=source
        ).candidates
        original_send = ManagedGeminiOperations._send  # pyright: ignore[reportPrivateUsage]
        reached = False

        async def insert_sibling_dispute(
            self: ManagedGeminiOperations,
            shard: BatchShardV1,
            payload: BatchUpload | GeminiBatchInputV1,
        ) -> BatchOperationReceiptV1:
            nonlocal reached
            assert self.dispatch == "retry"
            if shard.ordinal == 3:
                reached = True
                assert service.calls(2).count("create") == 1
                with self.owner.repository() as repository:
                    (sibling,) = repository.connection.execute(
                        "SELECT sibling.member_key FROM batch_member_receipts selected "
                        "JOIN batch_member_receipts sibling ON sibling.run_id=selected.run_id "
                        "AND sibling.shard_id=selected.shard_id AND sibling.member_key<>selected.member_key "
                        "WHERE selected.run_id=? AND selected.member_key=?",
                        (run, second.original_member_key),
                    ).fetchone()
                    fact(
                        repository,
                        run,
                        self.owner.owner.token,
                        "conflict",
                        sibling,
                        BatchDiagnosticV1(code="conflicting_member"),
                    )
            return await original_send(self, shard, payload)

        with monkeypatch.context() as blocked:
            blocked.setattr(ManagedGeminiOperations, "_send", insert_sibling_dispute)
            result = managed_batch_retry(
                run,
                store=catalog.root,
                request_uids=(first.request_uid, second.request_uid),
            )
        resumed = managed_batch_retry(run, store=catalog.root, action="resume")
    assert (
        reached
        and isinstance(result, BatchRunStatusV1)
        and result.retry_operation is not None
    )
    assert result.retry_operation.fence_reasons == {"original_source_disputed": 1}
    assert (
        result.retry_operation.fenced_requests == 1
        and result.retry_operation.uncertain_requests == 0
    )
    assert result.batch.accepted_jobs == 3 and result.batch.conflicts == 1
    assert isinstance(resumed, BatchRunStatusV1) and resumed.retry_operation is not None
    assert resumed.retry_operation.disposition == "settled"
    assert resumed.retry_operation.verified_member_receipts == 1
    assert service.calls(2).count("create") == 1 and service.calls(3) == []
    for index, calls in enumerate(original_calls):
        assert service.calls(index) == calls


def test_gemini_exhausted_cache_limit_fences_unsent_retry_and_frees_selection(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Callable
    from datetime import UTC, datetime, timedelta

    from judgmentllm.batch_models import BatchRunStatusV1
    from judgmentllm.execution.gemini_cache import (
        GeminiCacheIntent,
        GeminiCachePlan,
        GeminiCacheReceipt,
        RunOwnedGeminiCache,
    )

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=3,
        cache_max_creates=1,
    )
    service.set("shards", 3)
    service.set("study_failure_count", 2, 0)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
        cut = export_batch_provenance(run, store=catalog.root).manifest.bundle_id
        first, second = inspect_gemini_batch_retry(
            run, store=catalog.root, bundle_id=cut
        ).candidates
        before = service.calls()
        assert before.count("cache") == before.count("create") == 1
        original_reserve = RunOwnedGeminiCache.reserve

        def after_expiry(
            self: RunOwnedGeminiCache,
            plan: GeminiCachePlan,
            *,
            ttl_seconds: int,
            required_seconds: int,
            authorize_create: Callable[[GeminiCacheIntent], None],
            max_creates: int | None = None,
            now: Callable[[], datetime] = lambda: datetime.now(UTC),
            batch_retry_partition: str | None = None,
        ) -> tuple[GeminiCacheIntent, GeminiCacheReceipt | None]:
            return original_reserve(
                self,
                plan,
                ttl_seconds=ttl_seconds,
                required_seconds=required_seconds,
                authorize_create=authorize_create,
                max_creates=max_creates,
                now=lambda: now() + timedelta(days=2),
                batch_retry_partition=batch_retry_partition,
            )

        with monkeypatch.context() as elapsed:
            elapsed.setattr(RunOwnedGeminiCache, "reserve", after_expiry)
            result = managed_batch_retry(
                run, store=catalog.root, request_uids=(first.request_uid,)
            )
            assert (
                isinstance(result, BatchRunStatusV1)
                and result.retry_operation is not None
            )
            assert (
                result.retry_operation.disposition == "settled"
                and not result.batch.recovery_required
            )
            assert result.retry_operation.fence_reasons == {
                "cache_create_limit_exhausted": 1
            }
            reopened = managed_batch_retry(run, store=catalog.root, action="outcome")
            assert (
                isinstance(reopened, BatchRunStatusV1)
                and reopened.retry_operation == result.retry_operation
            )
            later = managed_batch_retry(
                run,
                store=catalog.root,
                request_uids=(second.request_uid,),
                action="new",
            )
            assert (
                isinstance(later, BatchRunStatusV1)
                and later.retry_operation is not None
            )
            assert (
                later.retry_operation.operation_id
                != result.retry_operation.operation_id
            )
            assert later.retry_operation.fence_reasons == {
                "cache_create_limit_exhausted": 1
            }
            assert not later.batch.recovery_required
    assert service.calls() == before
    assert result.retry_operation.uncertain_requests == 0


@pytest.mark.parametrize(
    ("automatic_retry", "code", "expected"),
    [(False, 14, 0), (True, 13, 0), (True, 14, 1)],
)
def test_managed_gemini_automatic_retry_needs_saved_policy_and_advancing_action(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    automatic_retry: bool,
    code: int,
    expected: int,
) -> None:
    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=2,
        automatic_retry=automatic_retry,
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    service.set("study_failure_code", code, 0)
    service.set("hold_job", False, 1)
    service.set("study_failure_count", 1, 2)
    service.set("study_failure_code", 14, 2)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        poll_batch(run, **kwargs)
        collect_batch(run, **kwargs)
        assert service.calls(2) == []
        from test_gemini_cache_batch import installed_cli

        before = service.calls()
        coordinates = ("--run", run, "--store", str(catalog.root))
        installed_cli(private_directory, "batch", "status", *coordinates)
        inspected = installed_cli(
            private_directory, "batch", "retry", *coordinates, "--inspect"
        )
        assert inspected["data"]["automatic_retry"] is automatic_retry
        outcome = installed_cli(
            private_directory,
            "batch",
            "retry",
            *coordinates,
            "--action=outcome",
            expected=3,
        )
        assert "retry_operation" not in outcome["data"]
        assert service.calls() == before
        resume_batch(run, **kwargs)
        assert service.calls(2).count("create") == expected
        resume_batch(run, **kwargs)
        resume_batch(run, **kwargs)
        assert service.calls(2).count("create") == expected
        status = get_batch_status(run, store=catalog.root)
        assert status.batch.jobs == 2 + expected


@pytest.mark.resource
@pytest.mark.parametrize(("ceiling", "mib"), [(5_000, 32), (25_000, 128)])
def test_managed_gemini_retry_crosses_original_partition_boundary(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    ceiling: int,
    mib: int,
) -> None:
    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        count=ceiling + 1,
        max_requests=ceiling,
        max_input_bytes=mib * 1024**2,
    )
    service.set("shards", 4)
    service.set("hold_job", False, 1)
    service.set("all_terminal_failures", True, 0)
    service.set("all_terminal_failures", True, 1)
    controls = BatchControlOptionsV1(deadline_seconds=1200, max_result_rows=ceiling + 1)
    with installed(service, developer_wire=True, configured=True):
        prepared = get_batch_status("001", store=catalog.root)
        assert prepared.original_jobs is not None
        first, last = prepared.original_jobs
        assert isinstance(first, GeminiStudyOriginalJobV1)
        assert isinstance(last, GeminiStudyOriginalJobV1)
        assert (first.member_count, last.member_count) == (ceiling, 1)
        original = submit_batch("001", **kwargs, options=controls)
        assert original.batch.accepted_jobs == 2
        resume_batch("001", **kwargs, options=controls)
        assert (
            get_batch_status("001", store=catalog.root).batch.recovery_required is False
        )
        selected = managed_batch_retry("001", store=catalog.root)
        assert isinstance(selected, BatchRunStatusV1)
        assert selected.batch.jobs == 4
        assert service.calls(2).count("create") == service.calls(3).count("create") == 1
        managed_batch_retry("001", store=catalog.root)
        assert service.calls(2).count("create") == service.calls(3).count("create") == 1
        status = selected
        for _ in range(4):
            status = resume_batch("001", **kwargs, options=controls)
            if not status.batch.recovery_required:
                break
        assert not status.batch.recovery_required
        cumulative = export_batch_provenance("001", store=catalog.root)
        assert cumulative.manifest.cut.member_receipt_count == 2 * (ceiling + 1)


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
@pytest.mark.parametrize("essay_scope", [False, True], ids=["all-eligible", "essay"])
def test_gemini_ordinary_retry_preserves_terminal_original_missingness(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    essay_scope: bool,
) -> None:
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        GeminiBatchRetryInspectionV1,
    )
    from judgmentllm.execution.managed_batch_exports import (
        read_scoped_managed_batch_audit,
    )

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True, max_requests=2
    )
    service.set("shards", 3)
    service.set("study_failure_count", 1, 0)
    run = "001"
    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        resume_batch(run, **kwargs)
        pending = managed_batch_retry(run, store=catalog.root, inspect=True)
        assert isinstance(pending, GeminiBatchRetryInspectionV1)
        (candidate,) = pending.candidates
        with authority_repository(catalog, read_only=True) as repository:
            (essay_id,) = {
                repository.get_task(run, task).item_id
                for task in repository.request_task_ids(run, candidate.request_uid)
            }
            ((missing_essay,),) = repository.connection.execute(
                "SELECT DISTINCT t.item_id FROM batch_preparations p "
                "JOIN batch_prepared_members m ON m.run_id=p.run_id AND m.shard_id=p.shard_id "
                "JOIN attempt_tasks a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
                "JOIN tasks t ON t.run_id=a.run_id AND t.task_id=a.task_id "
                "WHERE p.run_id=? AND p.ordinal=1",
                (run,),
            ).fetchall()
        assert (
            essay_id is not None
            and isinstance(missing_essay, str)
            and essay_id != missing_essay
        )
        selectors = ((essay_id, missing_essay), None)
        calls = service.calls()
        assert calls.count("create") == 2
        for item_ids in selectors:
            with pytest.raises(LifecycleError, match="Collect and verify.*original"):
                managed_batch_retry(run, store=catalog.root, item_ids=item_ids)

        service.set("study_terminal_state", "BATCH_STATE_" + terminal, 1)
        service.set("hold_job", False, 1)
        # The provider fixture has changed, while the accepted original still has
        # no terminal evidence in the store.
        for item_ids in selectors:
            with pytest.raises(LifecycleError, match="Collect and verify.*original"):
                managed_batch_retry(run, store=catalog.root, item_ids=item_ids)
        assert service.calls() == calls
        with authority_repository(catalog, read_only=True) as repository:
            assert not repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=?", (run,)
            ).fetchone()

        collected = resume_batch(run, **kwargs)
        assert collected.batch.missing_members == 1
        inspected = managed_batch_retry(run, store=catalog.root, inspect=True)
        assert isinstance(inspected, GeminiBatchRetryInspectionV1)
        assert inspected.candidates == (candidate,)

        with authority_repository(catalog, read_only=True) as repository:
            before = tuple(repository.iter_results(run))
        # Retain the accepted terminal original through the ordinary public cut.
        original = read_scoped_managed_batch_audit(
            run, catalog.root, original=True
        ).manifest
        assert original.cut.member_receipt_count == 2
        assert (
            next(file.rows for file in original.files if file.name == "members.jsonl")
            == 3
        )
        item_ids = selectors[0 if essay_scope else 1]
        accepted = managed_batch_retry(run, store=catalog.root, item_ids=item_ids)
        assert isinstance(accepted, BatchRunStatusV1)
        assert accepted.retry_operation is not None
        operation = accepted.retry_operation
        assert operation.authorized_requests == operation.accepted_requests == 1
        assert operation.original_bundle_id == original.bundle_id
        assert service.calls(1).count("create") == 1
        assert service.calls(2).count("create") == 1
        finished = resume_batch(run, **kwargs)
        assert finished.batch.missing_members == 1
        calls = service.calls()
        monkeypatch.delenv("GEMINI_API_KEY")
        repeated = managed_batch_retry(run, store=catalog.root, item_ids=item_ids)
        assert isinstance(repeated, BatchRunStatusV1)
        assert repeated.retry_operation is not None
        assert repeated.retry_operation.disposition == "settled"
        assert repeated.retry_operation.known_input_tokens == 7
        assert repeated.retry_operation.known_output_tokens == 3
        assert repeated.retry_operation.verified_member_receipts == 1
        assert repeated.retry_operation.operation_id == operation.operation_id
        assert service.calls() == calls and calls.count("create") == 3

    assert (
        read_scoped_managed_batch_audit(run, catalog.root, original=True).manifest
        == original
    )
    cumulative = read_scoped_managed_batch_audit(
        run, catalog.root, original=False
    ).manifest
    assert cumulative.cut.member_receipt_count == 3
    with authority_repository(catalog, read_only=True) as repository:
        after = tuple(repository.iter_results(run))
    assert all(result in after for result in before)
    assert {row.request_uid for row in after if row not in before} == {
        candidate.request_uid
    }


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_gemini_collect_publishes_original_cut_without_member_receipts(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    from test_gemini_cache_batch import installed_cli

    from judgmentllm.execution.batch_retry_selection import EMPTY_RETRY_SELECTOR

    service, catalog, kwargs = _case(
        private_directory,
        monkeypatch,
        False,
        provider_capacity=True,
        max_requests=1,
        count=1,
    )
    run = "001"
    service.set("hold_job", True, 0)
    cut_args = ("batch", "result-cut", "--run", run, "--store", str(catalog.root))
    retry_args = ("batch", "retry", "--run", run, "--store", str(catalog.root))
    collect_args = ("batch", "collect", "--run", run, "--store", str(catalog.root))
    credential = ("GEMINI_API_KEY", CONFIGURED_KEY)

    def saved_cuts() -> set[str]:
        with catalog.snapshot_session() as session:
            repository = AuthorityRepository(session)
            return {
                name
                for (name,) in repository.connection.execute(
                    "SELECT relative_name FROM authority_references "
                    "WHERE run_id=? AND relative_name LIKE 'batch/audits/%.json'",
                    (run,),
                )
            }

    with installed(service, developer_wire=True, configured=True):
        submit_batch(run, **kwargs)
        pending = collect_batch(run, **kwargs)
        assert pending.batch.recovery_required
        assert not saved_cuts()
        pending_cut = export_batch_provenance(run, store=catalog.root).manifest
        pending_names = saved_cuts()
        assert len(pending_names) == 1 and pending_cut.cut.member_receipt_count == 0

        service.set("study_terminal_state", "BATCH_STATE_" + terminal, 0)
        service.set("hold_job", False, 0)
        calls = service.calls()
        hold = installed_cli(
            private_directory, *cut_args, "--scope=original", expected=2
        )
        assert hold["error"]["category"] == "validation"
        assert service.calls() == calls and saved_cuts() == pending_names

        polled = poll_batch(run, **kwargs)
        assert not polled.batch.recovery_required and saved_cuts() == pending_names
        collected = installed_cli(
            private_directory, *collect_args, credential=credential, expected=1
        )
        assert not collected["data"]["batch"]["recovery_required"]
        assert collected["data"]["batch"]["missing_members"] == 1
        before_read = service.calls()
        original = installed_cli(private_directory, *cut_args, "--scope=original")[
            "data"
        ]["manifest"]
        assert original["bundle_id"] != pending_cut.bundle_id
        assert (
            original["cut"]["member_receipt_count"]
            == original["cut"]["result_high_water_mark"]
            == 0
        )
        assert (
            next(
                file["rows"]
                for file in original["files"]
                if file["name"] == "members.jsonl"
            )
            == 1
        )
        assert service.calls() == before_read and before_read.count("create") == 1
        published_names = saved_cuts()
        assert len(published_names - pending_names) == 1

        installed_cli(
            private_directory, *collect_args, credential=credential, expected=1
        )
        assert saved_cuts() == published_names
        assert (
            export_batch_provenance(
                run, store=catalog.root, bundle_id=pending_cut.bundle_id
            ).manifest
            == pending_cut
        )
        with authority_repository(catalog, read_only=True) as repository:
            assert not repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=?", (run,)
            ).fetchone()
            assert not repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND entity_id LIKE ?",
                (run, EMPTY_RETRY_SELECTOR + "%"),
            ).fetchone()
            assert not repository.connection.execute(
                "SELECT 1 FROM attempts WHERE run_id=? AND attempt_number>1", (run,)
            ).fetchone()

    before_retry = service.calls()
    selector = ("--item-id", "001") if terminal == "CANCELLED" else ()
    first = installed_cli(
        private_directory, *retry_args, *selector, credential=credential
    )
    repeated = installed_cli(private_directory, *retry_args, *selector)
    outcome = first["data"]["retry_operation"]
    assert outcome == repeated["data"]["retry_operation"]
    assert outcome["disposition"] == "no_eligible_members"
    assert outcome["original_bundle_id"] == original["bundle_id"]
    assert outcome["authorized_requests"] == outcome["verified_member_receipts"] == 0
    assert (
        outcome["known_input_tokens"] is None and outcome["known_output_tokens"] is None
    )
    assert (
        installed_cli(private_directory, *cut_args, "--scope=original")["data"][
            "manifest"
        ]
        == original
    )
    assert service.calls() == before_retry


@pytest.mark.parametrize("stage", ["start", "finalize"])
def test_gemini_stop_only_drains_the_upload_that_crossed_start(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from collections.abc import Awaitable, Callable

    from judgmentllm.native_batch import stop_batch
    from judgmentllm.providers.gemini_batch import (
        GeminiBatchAdapter,
        _Exchange,  # pyright: ignore[reportPrivateUsage]
    )

    service, catalog, kwargs = _case(
        private_directory, monkeypatch, False, provider_capacity=True
    )
    original = GeminiBatchAdapter._exchange  # pyright: ignore[reportPrivateUsage]
    stopped = False

    async def exchange(
        self: GeminiBatchAdapter,
        exchange: _Exchange,
        call: Callable[[], Awaitable[object]],
    ) -> bytes:
        nonlocal stopped
        if exchange.stage == stage and not stopped:
            status = stop_batch(
                "001", store=catalog.root, expected_seal=kwargs["gemini_developer_seal"]
            )
            assert status.executor_active and status.batch.local_stop
            stopped = True
        return await original(self, exchange, call)

    monkeypatch.setattr(GeminiBatchAdapter, "_exchange", exchange)
    with installed(service, developer_wire=True, configured=True):
        submit_batch("001", **kwargs)
        before = service.calls()
        resume_batch("001", **kwargs)
        assert service.calls() == before
    status = get_batch_status("001", store=catalog.root)
    assert (
        stopped
        and status.batch.accepted_jobs == status.batch.unresolved_operations == 0
    )
    assert status.batch.stopped_before_forward == int(stage == "start")
    assert "create" not in before
    assert before.count("start") == before.count("finalize") == int(stage == "finalize")
