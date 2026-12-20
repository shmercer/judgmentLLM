"""The production SDK transport uses the managed credential and intent fences."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import httpx2
import pytest
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_decisions_sdk import envelope, spec_for
from test_openai_decisions_sdk import offline as offline

from judgmentllm.config import RunSpecV4
from judgmentllm.execution import managed_decisions
from judgmentllm.execution.managed_decisions import (
    claim_managed_decisions_work,
    forward_managed_decisions,
)
from judgmentllm.execution.session import ExecutionWork
from judgmentllm.persistence import authority
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import AuthorityNotReady, ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.decisions_account import (
    OpenAIDecisionsAccountProofV1,
    read_account_proof,
    register_account_proof,
)
from judgmentllm.persistence.evidence import DecisionsEvidenceReceiptV3
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.receipts import read_acknowledgment
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.decisions import prepare_managed_decisions_run
from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter
from judgmentllm.transport import physical_identity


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
                    free_space_floor=0,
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
                            free_space_floor=0,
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
        published = subprocess.run(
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
                "--destination",
                str(private_directory / "export"),
                "--snapshot",
                "--json",
            ],
            env={
                name: value
                for name, value in os.environ.items()
                if not name.startswith("OPENAI_")
            },
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert json.loads(published.stdout)["status"] == "ok"
