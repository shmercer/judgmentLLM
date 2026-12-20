"""Fresh-process regeneration after a checked Decisions cut is selected."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_decisions_lifecycle import native_spec

from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.decisions.handoff import DecisionsHandoffReportV5
from judgmentllm.decisions.interpretation import interpret_decisions, outcome_vector
from judgmentllm.decisions.managed_cuts import (
    freeze_decisions_cut,
    materialize_decisions_cut,
)
from judgmentllm.execution.evidence import committed_authorization
from judgmentllm.execution.managed_decisions import retain_decisions_response
from judgmentllm.execution.session import (
    ExecutionWork,
    acknowledgment_receipt,
    result_provenance,
)
from judgmentllm.io import write_results_jsonl
from judgmentllm.lifecycle import publish_decisions_results, read_decisions_results
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_backup import (
    create_verified_backup,
    verify_detached_backup,
)
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.evidence import (
    UsageRevision,
    publish_usage_revision,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import IntegrityError, SubmissionRecord
from judgmentllm.preparation.decisions import (
    DecisionsPreparedRun,
    prepare_managed_decisions_run,
)
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter
from judgmentllm.providers.protocol import DecisionsReconciliationEvidenceV1
from judgmentllm.transport import physical_identity


@pytest.fixture
def private_directory() -> Iterator[Path]:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed storage requires the exact qualified native runtime")
    with tempfile.TemporaryDirectory(prefix=".managed-cut-", dir=Path.home()) as path:
        yield Path(path)


def test_earlier_cut_regenerates_after_result_and_usage_admission(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = private_directory
    spec = native_spec(root / "inputs")
    run_id = "frozen-001"
    adapter = MockDecisionsAdapter(root / "mock-service.sqlite3")
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    with prepare_managed_decisions_run(
        spec, store=catalog.root, run_id=run_id, context=adapter.transport_context
    ) as prepared:
        assert isinstance(prepared, DecisionsPreparedRun)
        manifest_sha256 = prepared.manifest_sha256
        (attempt,) = prepared.repository.iter_attempts(run_id)
        physical = physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
        dependency = prepared.dependency_for_request(attempt.request_uid)
        wire = prepared.prepare_transport_attempt(dependency, physical)
        prompt = prepared.repository.get_artifact(run_id, wire.prompt_sha256)
    work = ExecutionWork(
        dependency,
        wire,
        attempt.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    )
    submission = SubmissionRecord(
        run_id=run_id,
        submission_id=physical.submission_id,
        correlation_id=physical.correlation_id,
        payload_sha256=wire.payload_sha256,
        attempt_id=attempt.attempt_id,
    )
    with managed_executor(catalog, run_id) as owner:
        with (
            owner.repository() as repository,
            repository.execution_transaction(run_id, owner.owner.token),
        ):
            repository.create_submission(submission)
            repository.transition("attempt", run_id, attempt.attempt_id, "claimed")
            repository.transition("request", run_id, wire.request_uid, "active")
            for task_id in wire.task_ids:
                repository.transition("task", run_id, task_id, "active")
            committed_authorization(
                repository.receipt_store(run_id),
                run_id=run_id,
                manifest_sha256=manifest_sha256,
                provider=spec.provider,
                capture=spec.capture,
                adapter=adapter,
            )
        owner.commit_scoring_intent(
            submission,
            evidence_bytes=512 * 1024,
            admission_limit=1024**2,
            free_space_floor=0,
        ).consume(submission.submission_id)

        asyncio.run(
            adapter.submit(
                wire,
                submission_id=physical.submission_id,
                correlation_id=physical.correlation_id,
            )
        )

    # The first owner exits after the synthetic service accepts the request,
    # before any local acknowledgment is committed. Reconcile from its ledger.
    recovered_adapter = MockDecisionsAdapter(root / "mock-service.sqlite3")
    with managed_executor(
        catalog, run_id, recovery_operation=physical.submission_id
    ) as owner:
        reconciliation = asyncio.run(
            recovered_adapter.reconcile(
                wire,
                submission_id=physical.submission_id,
                correlation_id=physical.correlation_id,
            )
        )
        assert isinstance(reconciliation, DecisionsReconciliationEvidenceV1)
        assert reconciliation.acknowledgment is not None
        ack = acknowledgment_receipt(run_id, work, reconciliation.acknowledgment)
        with owner.repository() as repository:
            assert repository.commit_accepted_acknowledgment(
                ack, owner_token=owner.owner.token, capacity_charge=64 * 1024
            )
        response = asyncio.run(
            recovered_adapter.retrieve(
                wire,
                submission_id=physical.submission_id,
                correlation_id=physical.correlation_id,
            )
        )
        receipt = retain_decisions_response(owner, spec, work, response)
        assert receipt.response_receipt is not None and receipt.retained is not None
        assert retain_decisions_response(owner, spec, work, response) == receipt
        interpreted = interpret_decisions(
            adapter.parse_decisions(response, wire), spec, dependency, wire
        )
        results = tuple(
            result_provenance(
                row,
                spec,
                manifest_sha256=manifest_sha256,
                prompt_path=prompt.relative_path,
                raw_path=receipt.retained.relative_path,
            )
            for row in interpreted.results
        )
        vector = outcome_vector(
            interpreted,
            results,
            wire,
            observation_id=receipt.response_receipt.observation_id,
            response_sha256=bytes_digest(response.raw),
        )
        earlier = freeze_decisions_cut(catalog, run_id, max_companion_bytes=1024**2)
        assert earlier.result_rows == 0
        failed_destination = root / "failed-output"

        def fail_write(*args: object, **kwargs: object) -> None:
            raise OSError("synthetic loss during publication")

        with monkeypatch.context() as fail:
            fail.setattr(ArtifactStore, "publish_reference", fail_write)
            with pytest.raises(LifecycleError, match=earlier.selection.cut_id):
                publish_decisions_results(
                    run_id,
                    store=catalog.root,
                    snapshot=True,
                    destination=failed_destination,
                )
        assert not (failed_destination / "handoff.json").exists()
        with owner.repository() as repository:
            assert repository.commit_decisions_group(
                vector, results, owner_token=owner.owner.token
            )
            assert not repository.commit_decisions_group(
                vector, results, owner_token=owner.owner.token
            )
        before_revision = freeze_decisions_cut(
            catalog, run_id, max_companion_bytes=1024**2
        )
        with owner.repository() as repository:
            revised_usage = receipt.usage.model_copy(update={"input_tokens": 37})
            revision = UsageRevision(
                usage=revised_usage,
                revision_id="revision-001",
                revision_number=1,
                source="synthetic.authoritative",
            )
            with repository.transaction():
                publish_usage_revision(repository.receipt_store(run_id), revision)
            repository.append_usage_revision(revision, owner_token=owner.owner.token)
            assert (
                repository.authoritative_usage(run_id, submission.submission_id)
                == revised_usage
            )

    recovered_path = root / "recovered"
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "results",
            "publish-decisions",
            "--run",
            run_id,
            "--store",
            str(catalog.root),
            "--cut-id",
            earlier.selection.cut_id,
            "--destination",
            str(recovered_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, (child.stdout, child.stderr)
    envelope = ControlEnvelope.model_validate_json(child.stdout)
    report = DecisionsHandoffReportV5.model_validate(
        envelope.data | {"run_id": envelope.run_id, "artifacts": envelope.artifacts}
    )
    assert report.coverage == earlier.coverage
    assert report.result_high_water_mark == earlier.selection.result_high_water
    assert earlier.results.sha256 == bytes_digest(b"")
    recovered = ArtifactStore(recovered_path, create=False)
    assert recovered.read(earlier.results) == b""
    earlier, earlier_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        earlier.selection.cut_id,
        recovered,
        max_companion_bytes=1024**2,
    )
    later = freeze_decisions_cut(catalog, run_id, max_companion_bytes=1024**2)
    later, later_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        later.selection.cut_id,
        ArtifactStore(root / "later"),
        max_companion_bytes=1024**2,
    )
    expected_path = root / "expected.jsonl"
    write_results_jsonl(expected_path, results)
    assert later.results.sha256 == bytes_digest(expected_path.read_bytes())
    assert later.result_rows == len(results) == 3
    assert before_revision.results == later.results
    _, original_usage_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        before_revision.selection.cut_id,
        ArtifactStore(root / "original-usage"),
        max_companion_bytes=1024**2,
    )
    assert original_usage_bundle.totals.input_tokens == receipt.usage.input_tokens
    assert original_usage_bundle.totals.known_invocations == 1
    assert earlier_bundle.totals.input_tokens == receipt.usage.input_tokens
    assert later_bundle.totals.input_tokens == 37
    assert (
        earlier_bundle.totals.known_invocations
        == later_bundle.totals.known_invocations
        == 1
    )
    with authority_repository(catalog, read_only=True) as repository:
        assert len(tuple(repository.iter_attempts(run_id))) == 1
        assert len(tuple(repository.iter_submissions(run_id))) == 1
    assert adapter.ledger.acceptance_count() == 1
    assert adapter.submit_calls == adapter.forward_entries == 1
    assert recovered_adapter.submit_calls == recovered_adapter.forward_entries == 0
    backup_path = root / "backup"
    backup = create_verified_backup(catalog, backup_path)
    assert backup.backup.run_count == 1 and backup.backup.retained_objects > 0
    # The credential-free verifier gets only the research directory and the
    # caller's exact receipt digest. The backend need not open an active store.
    catalog.root.rename(root / "active-offline")
    assert verify_detached_backup(backup_path, backup.receipt_sha256) == backup
    reopened = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "results",
            "open-decisions",
            "--run",
            run_id,
            "--handoff-sha256",
            report.handoff_sha256,
            "--destination",
            str(recovered_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert reopened.returncode == 0, (reopened.stdout, reopened.stderr)
    envelope = ControlEnvelope.model_validate_json(reopened.stdout)
    assert (
        DecisionsHandoffReportV5.model_validate(
            envelope.data | {"run_id": envelope.run_id, "artifacts": envelope.artifacts}
        )
        == report
    )
    delivered = read_decisions_results(
        run_id,
        store=None,
        destination=recovered_path,
        handoff_sha256=report.handoff_sha256,
    )
    assert delivered.jsonl == "" and delivered.artifact_sha256 == earlier.results.sha256
    backup_name = backup.backup.database.relative_path
    assert backup_name is not None
    with (backup_path / backup_name).open("r+b") as database:
        database.write(b"tampered")
    with pytest.raises(IntegrityError, match="committed database"):
        verify_detached_backup(backup_path, backup.receipt_sha256)
