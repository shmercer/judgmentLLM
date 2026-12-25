"""The production SDK transport uses the managed credential and intent fences."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from gemini_offline import isolate
from test_decisions_lifecycle import native_spec
from test_gemini_decisions import envelope as gemini_envelope
from test_gemini_decisions import gemini_spec
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_decisions_sdk import envelope, spec_for
from test_openai_decisions_sdk import offline as offline
from test_typesafe_decisions import jev_envelope, jev_spec
from typer.testing import CliRunner

from judgmentllm.cli import app
from judgmentllm.config import BulkLimits, RunSpecV4
from judgmentllm.decisions.handoff import DecisionsHandoffReportV5
from judgmentllm.execution import managed_decisions
from judgmentllm.execution.managed_decisions import (
    claim_managed_decisions_work,
    forward_managed_decisions,
)
from judgmentllm.execution.session import ExecutionWork
from judgmentllm.lifecycle import (
    get_managed_storage,
    publish_decisions_results,
    read_decisions_results,
    run_bulk_live,
)
from judgmentllm.persistence import authority
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import AuthorityNotReady, ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.bulk import committed_reservations, event_high_water
from judgmentllm.persistence.decisions_account import (
    OpenAIDecisionsAccountProofV1,
    read_account_proof,
    register_account_proof,
)
from judgmentllm.persistence.evidence import (
    DecisionsEvidenceReceiptV3,
    DecisionsEvidenceReceiptV4,
    DecisionsEvidenceReceiptV5,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.receipts import read_acknowledgment
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.decisions import prepare_managed_decisions_run
from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter
from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter
from judgmentllm.providers.protocol import (
    GeminiDecisionsRequestRejected,
    TypeSafeRequestRejected,
)
from judgmentllm.providers.typesafe_decisions import TypeSafeDecisionsAdapter
from judgmentllm.transport import physical_identity


def test_managed_preparation_identity_and_seal_through_public_commands(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    config = private_directory / "run.json"
    config.write_text(
        spec_for(private_directory / "inputs").model_dump_json(), encoding="utf-8"
    )
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    run_id = "native-preparation"
    args = ["--run", run_id, "--store", str(catalog.root), "--json"]
    runner = CliRunner()
    issued = runner.invoke(app, ["runs", "prepare-identity", *args])
    assert issued.exit_code == 0, issued.stdout
    identity = json.loads(issued.stdout)["data"]["preparation_identity"]
    prepare = [
        "runs",
        "prepare",
        *args,
        "--config",
        str(config),
        "--preparation-identity",
        identity,
        "--expect-provider",
        "openai",
        "--expect-endpoint",
        "decisions",
        "--expect-config-sha256",
    ]
    wrong = runner.invoke(app, [*prepare, "a" * 64])
    assert wrong.exit_code != 0
    with authority_repository(catalog, read_only=True) as repository:
        assert (
            repository.connection.execute("SELECT count(*) FROM runs").fetchone()[0]
            == 0
        )
    accepted = runner.invoke(app, [*prepare, bytes_digest(config.read_bytes())])
    assert accepted.exit_code == 0, accepted.stdout
    seal = json.loads(accepted.stdout)["data"]["preparation"]["source_manifest_sha256"]
    proof = runner.invoke(
        app, ["runs", "preparation-proof", *args, "--preparation-identity", identity]
    )
    assert proof.exit_code == 0, proof.stdout
    envelope = json.loads(proof.stdout)
    assert envelope["data"]["source_manifest_sha256"] == seal
    assert envelope["data"]["preparation_identity"] == identity
    projection = Path(envelope["artifacts"]["manifest"])
    assert projection.is_file()
    recovery = runner.invoke(app, ["runs", "resume", *args])
    assert recovery.exit_code != 0 and "committed start" in recovery.stdout
    held = runner.invoke(app, ["runs", "start", *args, "--preparation-seal", seal])
    assert held.exit_code != 0
    with authority_repository(catalog, read_only=True) as repository:
        assert tuple(repository.iter_submissions(run_id)) == ()


def test_managed_unstarted_bulk_cut_regenerates_absent_reservation_cells(
    private_directory: Path,
) -> None:
    spec = spec_for(private_directory / "inputs")
    spec = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": "bulk_live"})}
    )
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    run_id = "unstarted-bulk"
    with prepare_managed_decisions_run(spec, store=catalog.root, run_id=run_id):
        pass

    destination = private_directory / "unstarted-cut"
    cut = publish_decisions_results(
        run_id, store=catalog.root, destination=destination, snapshot=True
    )
    assert isinstance(cut, DecisionsHandoffReportV5)
    assert cut.coverage.planned_requests == 1
    assert cut.coverage.admitted_assessments == cut.result_high_water_mark == 0
    assert not cut.coverage.execution_settled
    delivered = read_decisions_results(
        run_id,
        store=None,
        handoff_sha256=cut.handoff_sha256,
        destination=destination,
    )
    assert delivered.coverage == cut.coverage and delivered.jsonl == ""


@pytest.mark.parametrize("interrupt", ["none", "after-ack", "storage"])
def test_public_bound_managed_synthetic_recovers_acknowledged_work(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    from test_decisions_lifecycle import native_spec

    from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    spec = native_spec(private_directory / "input")
    config = private_directory / "config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    run = "synthetic"
    args = ["--run", run, "--store", str(catalog.root), "--json"]
    runner = CliRunner()
    identity = runner.invoke(app, ["runs", "prepare-identity", *args])
    assert identity.exit_code == 0, identity.output
    prepared = runner.invoke(
        app,
        [
            "runs",
            "prepare",
            *args,
            "--config",
            str(config),
            "--preparation-identity",
            json.loads(identity.stdout)["data"]["preparation_identity"],
        ],
    )
    assert prepared.exit_code == 0, prepared.output
    seal = json.loads(prepared.stdout)["data"]["preparation"]["source_manifest_sha256"]
    command = ["runs", "start", *args, "--preparation-seal", seal]
    if interrupt != "none":
        with monkeypatch.context() as interrupted:

            def lose_admission(*_args: object, **_kwargs: object) -> None:
                raise AuthorityNotReady("Interrupted after the checked acknowledgment")

            if interrupt == "after-ack":
                interrupted.setattr(
                    managed_decisions, "retain_decisions_response", lose_admission
                )
            else:
                commit_response = AuthorityRepository.commit_received_evidence

                def fail_sync(_fd: int) -> None:
                    raise OSError(
                        errno.ENOSPC, "synthetic live response storage failure"
                    )

                def interrupted_response(
                    self: AuthorityRepository, *args: Any, **kwargs: Any
                ) -> object:
                    with monkeypatch.context() as fault:
                        fault.setattr(authority, "sync_file", fail_sync)
                        return commit_response(self, *args, **kwargs)

                interrupted.setattr(
                    AuthorityRepository,
                    "commit_received_evidence",
                    interrupted_response,
                )
            stopped = runner.invoke(app, command)
            assert stopped.exit_code != 0, stopped.output
            if interrupt == "storage":
                failure = json.loads(stopped.stdout)["data"]["storage_failure"]
                assert failure["phase"] == "persisting a received live response"
                assert failure["location"] == str(catalog.root)
        with authority_repository(catalog, read_only=True) as repository:
            assert len(tuple(repository.iter_attempts(run))) == 1
            attempt_state = repository.connection.execute(
                "SELECT state FROM attempts"
            ).fetchone()[0]
            if interrupt == "storage":
                # The failure follows COMMIT. A fresh checked scope can prove
                # the normalized response is already durable.
                assert attempt_state == "normalized"
                assert len(tuple(repository.iter_results(run))) == 3
            else:
                assert attempt_state in {"acknowledged", "response_saved"}
            assert repository.connection.execute(
                "SELECT state FROM submissions"
            ).fetchone()[0] in {"acknowledged", "resolved"}
    for _ in range(2):
        completed = runner.invoke(app, command)
        assert completed.exit_code == 0, completed.output
        assert json.loads(completed.stdout)["data"]["results"] == 3
    assert (
        MockDecisionsAdapter(
            catalog.root / "mock-service.sqlite3"
        ).ledger.acceptance_count()
        == 1
    )


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_public_managed_run_continues_only_untouched_scoring(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["live", "bulk_live"],
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    spec = spec_for(private_directory / "inputs", sources=3, capture="minimal")
    spec = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": mode})}
    )
    config = private_directory / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    run_id = "public-002"
    forwarded: list[bytes] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.content not in forwarded
        forwarded.append(request.content)
        return httpx2.Response(200, json=envelope(json.loads(request.content)))

    def adapter(*_args: object, **_kwargs: object) -> OpenAIDecisionsAdapter:
        return OpenAIDecisionsAdapter(
            spec.model, http_transport=httpx2.MockTransport(respond)
        )

    monkeypatch.setattr("judgmentllm.lifecycle._execution_adapter", adapter)
    args = ["--run", run_id, "--store", str(catalog.root), "--json"]
    runner = CliRunner()
    with monkeypatch.context() as fail:

        def lose_response(*_args: object, **_kwargs: object) -> None:
            raise AuthorityNotReady(
                "Injected checked admission failure after the SDK reply."
            )

        fail.setattr(managed_decisions, "retain_decisions_response", lose_response)
        stopped = runner.invoke(app, ["run", "--config", str(config), *args])
    assert stopped.exit_code != 0, stopped.stdout
    assert len(forwarded) == 1
    status = json.loads(runner.invoke(app, ["runs", "status", *args]).stdout)
    assert status["data"]["unresolved_submissions"] == 1
    assert status["data"]["results"] == 0

    resumed = runner.invoke(app, ["runs", "resume", *args])
    assert resumed.exit_code == 3, (resumed.stdout, resumed.stderr)
    report = json.loads(resumed.stdout)
    assert report["run_status"] == "partial"
    assert report["data"]["unresolved_submissions"] == 1
    assert report["data"]["results"] == 6
    assert len(forwarded) == 3
    monkeypatch.delenv("OPENAI_API_KEY")
    checked = runner.invoke(app, ["runs", "resume", *args])
    assert checked.exit_code == 3
    assert len(forwarded) == 3
    with authority_repository(catalog, read_only=True) as repository:
        attempts = tuple(repository.iter_attempts(run_id))
        assert len(attempts) == 3 and all(
            record.attempt_number == 1 for record in attempts
        )
        submissions = tuple(repository.iter_submissions(run_id))
        assert len(submissions) == 3
        if mode == "bulk_live":
            debits = tuple(
                committed_reservations(
                    repository,
                    run_id,
                    repository.get_manifest(run_id).artifact.sha256,
                    spec.execution.bulk_limits,
                    event_cut=event_high_water(repository, run_id),
                )
            )
            assert {debit.receipt.submission_id for debit in debits} == {
                submission.submission_id for submission in submissions
            }


def test_managed_bulk_reserves_two_concurrent_production_sdk_calls(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    spec = spec_for(private_directory / "inputs", sources=2)
    spec = spec.model_copy(
        update={
            "execution": spec.execution.model_copy(
                update={
                    "mode": "bulk_live",
                    "concurrency": 2,
                    "bulk_limits": BulkLimits(requests_per_minute=2),
                }
            )
        }
    )
    reached = asyncio.Event()
    forwarded = 0

    async def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal forwarded
        forwarded += 1
        if forwarded == 2:
            storage = get_managed_storage(store=catalog.root)
            assert storage.reserved_bytes > 2 * 8 * 1024**2
            reached.set()
        await asyncio.wait_for(reached.wait(), timeout=10)
        return httpx2.Response(200, json=envelope(json.loads(request.content)))

    adapter = OpenAIDecisionsAdapter(
        spec.model, concurrency=2, http_transport=httpx2.MockTransport(respond)
    )

    def make_adapter(*_args: object, **_kwargs: object) -> OpenAIDecisionsAdapter:
        return adapter

    monkeypatch.setattr("judgmentllm.lifecycle._execution_adapter", make_adapter)
    result = run_bulk_live(spec, store=catalog.root, run_id="parallel")
    assert result.run_status == "completed" and result.results == 6
    assert forwarded == 2
    assert get_managed_storage(store=catalog.root).reserved_bytes == 0


@pytest.mark.parametrize(
    ("capture", "interruption"),
    [
        ("full", "after"),
        ("minimal", "after"),
        ("full", "account"),
        ("minimal", "admission"),
    ],
)
def test_openai_sdk_forward_follows_the_checked_original_account(
    private_directory: Path,
    capture: str,
    interruption: Literal["account", "admission", "after"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = spec_for(private_directory / "inputs").model_copy(
        update={"capture": capture}
    )
    configuration = private_directory / "spec.json"
    configuration.write_text(spec.model_dump_json(), encoding="utf-8")
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    run_id = "openai-fixture"
    calls = 0

    def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        with authority_repository(catalog, read_only=True) as repository:
            submission = repository.get_submission(run_id, physical.submission_id)
            assert submission.state == "submitting"
            proof = read_account_proof(
                repository, None, run_id, submission.submission_id
            )
            assert proof is not None and proof.identity == physical
            assert proof.manifest_sha256 == seal
        calls += 1
        return httpx2.Response(200, json=envelope(json.loads(request.content)))

    adapter = OpenAIDecisionsAdapter(
        spec.model, http_transport=httpx2.MockTransport(respond)
    )
    with prepare_managed_decisions_run(
        configuration,
        store=catalog.root,
        run_id=run_id,
        context=adapter.transport_context,
        bound_start=True,
    ) as prepared:
        assert isinstance(prepared.spec, RunSpecV4)
        spec = prepared.spec
        seal = prepared.manifest_sha256
        (attempt,) = prepared.repository.iter_attempts(run_id)
        physical = physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
        dependency = prepared.dependency_for_request(attempt.request_uid)
        request = prepared.prepare_transport_attempt(dependency, physical)
    work = ExecutionWork(
        dependency,
        request,
        attempt.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    )

    def fail_barrier(_descriptor: int) -> None:
        raise OSError(errno.EIO, "synthetic checked proof barrier interruption")

    def register_then_fail(
        repository: Repository,
        store: ArtifactStore | None,
        proof: OpenAIDecisionsAccountProofV1,
        *,
        owner_token: str,
    ) -> None:
        with monkeypatch.context() as fault:
            fault.setattr(authority, "sync_file", fail_barrier)
            register_account_proof(repository, store, proof, owner_token=owner_token)

    def interrupt_admission(*_args: object) -> None:
        raise RuntimeError("synthetic interruption during atomic result admission")

    if interruption == "account":
        monkeypatch.setattr(
            managed_decisions, "register_account_proof", register_then_fail
        )
    elif interruption == "admission":
        monkeypatch.setattr(
            AuthorityRepository, "_admit_decisions_group", interrupt_admission
        )

    def interrupt_after_result(stage: str, _identity: str) -> None:
        if stage == "after_result":
            raise RuntimeError("synthetic interruption after checked result")

    async def execute() -> None:
        try:
            with managed_executor(catalog, run_id) as owner:
                submission = claim_managed_decisions_work(
                    owner, adapter, spec, work, preparation_seal=seal
                )
                forward = forward_managed_decisions(
                    owner,
                    adapter,
                    spec,
                    work,
                    submission,
                    evidence_bytes=1024**2,
                    admission_limit=4 * 1024**2,
                    preparation_seal=seal,
                    fault=interrupt_after_result,
                )
                if interruption == "account":
                    with pytest.raises(
                        AuthorityNotReady, match="storage barrier failed"
                    ):
                        await forward
                    with pytest.raises(
                        IntegrityError, match="differs from the prepared submission"
                    ):
                        owner.commit_scoring_intent(
                            submission,
                            evidence_bytes=1024**2,
                            admission_limit=4 * 1024**2,
                        )
                    return
                message = (
                    "during atomic result admission"
                    if interruption == "admission"
                    else "after checked result"
                )
                with pytest.raises(RuntimeError, match=message):
                    await forward
        finally:
            await adapter.aclose()

    asyncio.run(execute())
    assert calls == adapter.actual_call_count == int(interruption != "account")
    if interruption == "admission":
        with authority_repository(catalog, read_only=True) as repository:
            assert repository.get_submission(run_id, physical.submission_id).state == (
                "submitting"
            )
            assert (
                read_acknowledgment(
                    repository.receipt_store(run_id), physical.submission_id
                )
                is None
            )
            assert (
                repository.get_evidence_for_submission(run_id, physical.submission_id)
                is None
            )
            assert not repository.get_results_for_attempt(run_id, physical.attempt_id)
    elif interruption == "after":
        with authority_repository(catalog, read_only=True) as repository:
            evidence = repository.get_evidence_for_submission(
                run_id, physical.submission_id
            )
            assert isinstance(evidence, DecisionsEvidenceReceiptV3)
            assert evidence.usage.input_tokens == 120
            assert evidence.retained is not None
            assert (evidence.retained.relative_path is not None) == (capture == "full")
            rows = repository.get_results_for_attempt(run_id, physical.attempt_id)
            assert tuple(row.task_id for row in rows) == request.task_ids
            assert len(rows) == 3 and all(row.status == "complete" for row in rows)
            assert repository.get_submission(run_id, physical.submission_id).state == (
                "resolved"
            )
        cli = [sys.executable, "-I", "-c", "from judgmentllm.cli import app; app()"]
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("OPENAI_")
        }
        reopened = subprocess.run(
            [
                *cli,
                "runs",
                "resume",
                "--run",
                run_id,
                "--store",
                str(catalog.root),
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert json.loads(reopened.stdout)["run_status"] == "completed"
        published = subprocess.run(
            [
                *cli,
                "results",
                "publish-decisions",
                "--run",
                run_id,
                "--store",
                str(catalog.root),
                "--destination",
                str(private_directory / "export"),
                "--snapshot",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert json.loads(published.stdout)["status"] == "ok"


@pytest.mark.parametrize(
    ("capture", "rejected", "cancelled"),
    [
        ("full", False, False),
        ("minimal", False, False),
        ("full", True, False),
        ("minimal", False, True),
        ("minimal", True, True),
    ],
)
@pytest.mark.parametrize("provider", ["typesafe", "gemini"])
def test_managed_provider_admits_its_exact_typed_response(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: Literal["typesafe", "gemini"],
    capture: str,
    rejected: bool,
    cancelled: bool,
) -> None:
    isolate(monkeypatch)
    monkeypatch.setenv("TYPESAFE_API_KEY", "synthetic-jev-key")
    base = native_spec(private_directory / "inputs", traits=3, maximum=8)
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    run_id = "typed-fixture"
    wire_calls: list[bytes] = []
    closing = asyncio.Event()

    class ClosingStream(httpx2.AsyncByteStream):
        def __init__(self, raw: bytes) -> None:
            self.raw = raw

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self.raw

        async def aclose(self) -> None:
            closing.set()
            await asyncio.Event().wait()

    def respond(request: httpx2.Request) -> httpx2.Response:
        wire_calls.append(request.content)
        with authority_repository(catalog, read_only=True) as repository:
            assert repository.get_submission(run_id, identity.submission_id).state == (
                "submitting"
            )
        if rejected:
            status, body = 413, {"detail": "PRIVATE_CANARY"}
        else:
            status = 200
            body = (
                jev_envelope(request)
                if provider == "typesafe"
                else gemini_envelope(json.loads(request.content))
            )
        if cancelled:
            return httpx2.Response(
                status, stream=ClosingStream(json.dumps(body).encode())
            )
        return httpx2.Response(status, json=body)

    transport = httpx2.MockTransport(respond)
    spec = (
        jev_spec(base, capture=capture)
        if provider == "typesafe"
        else gemini_spec(base, capture=capture)
    )
    adapter, receipt_type = (
        (
            TypeSafeDecisionsAdapter(spec.model, http_transport=transport),
            DecisionsEvidenceReceiptV4,
        )
        if provider == "typesafe"
        else (
            GeminiDecisionsAdapter(spec.model, http_transport=transport),
            DecisionsEvidenceReceiptV5,
        )
    )
    with prepare_managed_decisions_run(
        spec, store=catalog.root, run_id=run_id, context=adapter.transport_context
    ) as prepared:
        (attempt,) = prepared.repository.iter_attempts(run_id)
        identity = physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
        dependency = prepared.dependency_for_request(attempt.request_uid)
        request = prepared.prepare_transport_attempt(dependency, identity)
    work = ExecutionWork(
        dependency,
        request,
        identity.attempt_id,
        identity.submission_id,
        identity.correlation_id,
    )

    async def execute() -> None:
        try:
            with managed_executor(catalog, run_id) as owner:
                submission = claim_managed_decisions_work(owner, adapter, spec, work)
                await forward_managed_decisions(
                    owner,
                    adapter,
                    spec,
                    work,
                    submission,
                    evidence_bytes=1024**2,
                    admission_limit=4 * 1024**2,
                )
        finally:
            await adapter.aclose()

    async def cancel_after_complete_body() -> None:
        task = asyncio.create_task(execute())
        try:
            await asyncio.wait_for(closing.wait(), 10)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)

    if cancelled:
        asyncio.run(cancel_after_complete_body())
    elif rejected:
        with pytest.raises((TypeSafeRequestRejected, GeminiDecisionsRequestRejected)):
            asyncio.run(execute())
    else:
        asyncio.run(execute())
    from judgmentllm.lifecycle import LifecycleError, managed_decisions_retry
    from judgmentllm.persistence.decisions_account import read_native_account_proof

    with authority_repository(catalog, read_only=True) as repository:
        proof = read_native_account_proof(repository, run_id, identity.submission_id)
        assert proof is not None and proof.provider == provider
        assert proof.matches_credential(
            "synthetic-jev-key"
            if provider == "typesafe"
            else "SYNTHETIC_SELECTED_GEMINI_KEY"
        )
        assert not proof.matches_credential("different-synthetic-key")
    if rejected:
        inspected = managed_decisions_retry(run_id, store=catalog.root, inspect=True)
        assert inspected["counts"] == {
            "production_retry_unqualified": {"scientific": 3, "physical": 1}
        }
        with pytest.raises(
            LifecycleError, match="Production Decisions retry is closed"
        ):
            managed_decisions_retry(run_id, store=catalog.root)
        assert (
            managed_decisions_retry(run_id, store=catalog.root, action="outcome")[
                "operation"
            ]
            is None
        )
    assert wire_calls == [request.payload]
    with authority_repository(catalog, read_only=True) as repository:
        evidence = repository.get_evidence_for_submission(
            run_id, identity.submission_id
        )
        assert isinstance(evidence, receipt_type)
        assert repository.usage_high_water_mark(run_id) == 1
        rows = repository.get_results_for_attempt(run_id, identity.attempt_id)
        assert tuple(row.task_id for row in rows) == request.task_ids
        assert len(rows) == 3
        if rejected:
            assert all(row.status == "errored" for row in rows)
            assert (
                evidence.rejection is not None and evidence.rejection.http_status == 413
            )
            assert (
                evidence.retained is None and evidence.identity.observation_id is None
            )
            assert "PRIVATE_CANARY" not in evidence.model_dump_json()
            assert repository.get_submission(run_id, identity.submission_id).state == (
                "confirmed_not_submitted"
            )
            assert tuple(repository.iter_attempts(run_id)) == (
                repository.get_attempt(run_id, identity.attempt_id),
            )
        else:
            assert all(row.status == "complete" for row in rows)
            assert evidence.usage.input_tokens == 120
            assert evidence.retained is not None
            assert (evidence.retained.relative_path is not None) == (capture == "full")
    with managed_executor(catalog, run_id) as reopened:
        with pytest.raises(IntegrityError, match="lacks its original preparation"):
            claim_managed_decisions_work(reopened, adapter, spec, work)
    assert wire_calls == [request.payload]


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_managed_bound_luna_independent_choice(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["live", "bulk_live"],
) -> None:
    from test_decisions_contracts import pair_spec

    spec = pair_spec(private_directory / "inputs", criteria=2)
    config = private_directory / "config.json"
    document = spec.model_dump(mode="json")
    document.update(provider="openai", endpoint="decisions", model="gpt-6-luna")
    document["execution"]["mode"] = mode
    document["execution"]["request_grouping"] = {
        "mode": "single",
        "max_questions_per_request": 1,
    }
    config.write_text(json.dumps(document), encoding="utf-8")
    store = private_directory / "active"
    ManagedCatalog(store).bootstrap()
    forwarded: list[dict[str, Any]] = []

    def service(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("POST", "/v1/decisions")
        body = json.loads(request.content)
        assert body["model"] == "gpt-6-luna"
        assert len(body["questions"]) == 1 and body["questions"][0]["type"] == "choice"
        forwarded.append(body)
        return httpx2.Response(200, json=envelope(body))

    def adapter(*_args: object, **_kwargs: object) -> OpenAIDecisionsAdapter:
        return OpenAIDecisionsAdapter(
            "gpt-6-luna", http_transport=httpx2.MockTransport(service)
        )

    monkeypatch.setattr("judgmentllm.lifecycle._execution_adapter", adapter)
    runner = CliRunner()
    args = ["--run", "001", "--store", str(store), "--json"]
    issued = runner.invoke(app, ["runs", "prepare-identity", *args])
    assert issued.exit_code == 0, issued.stdout
    identity = json.loads(issued.stdout)["data"]["preparation_identity"]
    base = ["runs", "prepare", "--config", str(config), *args]
    missing = runner.invoke(app, base)
    assert missing.exit_code != 0, missing.stdout
    assert "saved identity" in missing.stdout, missing.stdout
    prepared = runner.invoke(app, [*base, "--preparation-identity", identity])
    assert prepared.exit_code == 0, prepared.stdout
    seal = json.loads(prepared.stdout)["data"]["preparation"]["source_manifest_sha256"]
    assert runner.invoke(app, ["runs", "start", *args]).exit_code == 2
    assert runner.invoke(app, ["runs", "resume", *args]).exit_code == 2
    assert not forwarded
    start = ["runs", "start", *args, "--preparation-seal", seal]
    completed = runner.invoke(app, start)
    assert completed.exit_code == 0, completed.stdout
    assert json.loads(completed.stdout)["data"]["planned_tasks"] == 8
    assert len(forwarded) == 8
    assert runner.invoke(app, start).exit_code == 0
    assert len(forwarded) == 8
