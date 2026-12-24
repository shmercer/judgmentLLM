"""Retain screened generative outcomes under the real managed send boundary."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import httpx2
import pytest
from test_managed_live_preparation import home_store as home_store
from test_openai_lifecycle import production_spec

from judgmentllm.execution.evidence import committed_authorization
from judgmentllm.execution.live_retry_basis import live_retry_basis
from judgmentllm.execution.managed_live_results import (
    retain_live_rejection,
    retain_live_response,
)
from judgmentllm.execution.session import ExecutionWork
from judgmentllm.lifecycle import _production_context
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.models import SubmissionRecord
from judgmentllm.preparation import _reopen_prepared_run, prepare_run
from judgmentllm.providers.openai import OpenAIAdapter, OpenAIRequestRejected
from judgmentllm.transport import physical_identity


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["pacing", "terminal"])
@pytest.mark.parametrize("automatic", [False, True])
async def test_managed_live_result_receipt_is_atomic_and_repeatable(
    home_store: Path, outcome: str, automatic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = home_store / "catalog"
    inputs = home_store / "inputs"
    inputs.mkdir()
    spec = production_spec(inputs, "responses", explanations=False)
    context = _production_context(spec)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic_g4_offline")
    posts = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal posts
        posts += 1
        assert request.url.path == "/v1/responses"
        if outcome == "pacing":
            return httpx2.Response(
                429,
                json={
                    "error": {
                        "type": "rate_limit_error",
                        "code": "rate_limit_exceeded",
                        "message": "PRIVATE",
                    }
                },
                headers={"retry-after": "3"},
            )
        return httpx2.Response(
            200,
            json={
                "object": "response",
                "id": "resp_fixture",
                "status": "failed",
                "output": [],
                "error": {"message": "PRIVATE", "code": "server_error"},
                "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
            },
        )

    adapter = OpenAIAdapter(
        spec.endpoint, spec.model, http_transport=httpx2.MockTransport(handler)
    )
    catalog = ManagedCatalog(root)
    catalog.bootstrap()
    try:
        with (
            ExitStack() as scope,
            prepare_run(
                spec,
                store=root,
                run_id="run",
                transport_context=context,
                capabilities=adapter.capabilities(spec),
                _managed_scope=scope,
                _managed_live_auto=automatic,
            ) as prepared,
        ):
            seal = prepared.manifest_sha256
        with managed_executor(root, "run") as executor:
            with (
                executor.repository() as repository,
                _reopen_prepared_run(
                    repository, "run", scope=None, transport_context=context
                ) as prepared,
            ):
                attempt = next(repository.iter_attempts("run"))
                ids = physical_identity("run", attempt.request_uid, attempt.attempt_id)
                dependency = prepared.dependency_for_request(attempt.request_uid)
                wire = prepared.prepare_transport_attempt(dependency, ids)
                work = ExecutionWork(
                    dependency,
                    wire,
                    attempt.attempt_id,
                    ids.submission_id,
                    ids.correlation_id,
                )
                submitted = SubmissionRecord(
                    run_id="run",
                    attempt_id=work.attempt_id,
                    submission_id=work.submission_id,
                    correlation_id=work.correlation_id,
                    payload_sha256=wire.payload_sha256,
                )
                with repository.execution_transaction("run", executor.owner.token):
                    committed_authorization(
                        repository.receipt_store("run"),
                        run_id="run",
                        manifest_sha256=seal,
                        provider=spec.provider,
                        capture=spec.capture,
                        adapter=adapter,
                    )
                    repository.transition("run", "run", "run", "running")
                    repository.transition(
                        "request", "run", attempt.request_uid, "active"
                    )
                    repository.transition(
                        "attempt", "run", attempt.attempt_id, "claimed"
                    )
                    for task_id in wire.task_ids:
                        repository.transition("task", "run", task_id, "active")
                    repository.create_submission(submitted)
            permit = executor.commit_scoring_intent(
                submitted,
                evidence_bytes=16 * 1024 * 1024,
                admission_limit=2**63 - 1,
            )
            permit.consume(work.submission_id)
            args = {
                "submission_id": work.submission_id,
                "correlation_id": work.correlation_id,
            }
            if outcome == "pacing":
                with pytest.raises(OpenAIRequestRejected) as rejected:
                    await adapter.submit(wire, **args)
                fact = retain_live_rejection(executor, spec, work, rejected.value)
                assert (
                    fact.live_rejection is not None
                    and fact.live_rejection.pacing_supported
                )
                assert fact.live_terminal_failure is None
                assert (
                    retain_live_rejection(executor, spec, work, rejected.value) == fact
                )
            else:
                accepted = await adapter.submit(wire, **args)
                response = await adapter.retrieve(wire, **args)
                fact = retain_live_response(
                    executor, adapter, spec, work, accepted, response
                )
                assert (
                    fact.live_rejection is None
                    and fact.live_terminal_failure is not None
                )
                assert fact.usage.input_tokens == 20
                assert (
                    retain_live_response(
                        executor, adapter, spec, work, accepted, response
                    )
                    == fact
                )
            with executor.repository(read_only=True) as repository:
                assert (
                    repository.get_evidence_for_submission("run", work.submission_id)
                    == fact
                )
                assert repository.get_results_for_attempt("run", work.attempt_id)
                assert all(
                    row.status != "complete"
                    for row in repository.get_results_for_attempt(
                        "run", work.attempt_id
                    )
                )
                basis = live_retry_basis(repository, "run", attempt.request_uid)
                assert basis.reason == (
                    "eligible_pacing" if outcome == "pacing" else "eligible_terminal"
                )
                auto_basis = live_retry_basis(
                    repository, "run", attempt.request_uid, automatic=True
                )
                assert auto_basis.eligible == (automatic and outcome == "pacing")
            assert posts == adapter.actual_call_count == 1
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.asyncio
async def test_managed_live_controller_never_repeats_forwarded_unknown(
    home_store: Path, bulk: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from socket import socket

    from judgmentllm.config import RunSpecV3, validate_run_spec
    from judgmentllm.execution.managed_live import advance_managed_live_originals
    from judgmentllm.persistence.authority_repository import authority_repository

    root = home_store / "catalog"
    inputs = home_store / "inputs"
    inputs.mkdir()
    data = production_spec(inputs, "responses", explanations=False).model_dump()
    data["execution"]["mode"] = "bulk_live" if bulk else "live"
    spec = validate_run_spec(data)
    assert isinstance(spec, RunSpecV3)
    context = _production_context(spec)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic_g4_offline")
    posts: list[bytes] = []
    original_connect = socket.connect

    def reject_external(
        self: socket, target: str | bytes | tuple[str, int] | tuple[str, int, int, int]
    ) -> None:
        if isinstance(target, tuple) and target[0] not in {"127.0.0.1", "::1"}:
            raise AssertionError("Unexpected provider socket")
        original_connect(self, target)

    monkeypatch.setattr(socket, "connect", reject_external)

    def interrupted(request: httpx2.Request) -> httpx2.Response:
        posts.append(request.content)
        raise httpx2.ReadError("SYNTHETIC_RESPONSE_LOSS", request=request)

    adapter = OpenAIAdapter(
        spec.endpoint, spec.model, http_transport=httpx2.MockTransport(interrupted)
    )
    ManagedCatalog(root).bootstrap()
    try:
        with (
            ExitStack() as scope,
            prepare_run(
                spec,
                store=root,
                run_id="run",
                transport_context=context,
                capabilities=adapter.capabilities(spec),
                _managed_scope=scope,
                _managed_live_auto=False,
            ) as prepared,
        ):
            seal = prepared.manifest_sha256
        await advance_managed_live_originals(root, "run", adapter, seal=seal)
        with authority_repository(root, read_only=True) as repository:
            first = tuple(repository.iter_submissions("run"))
            assert first and all(row.state == "uncertain" for row in first)
        await advance_managed_live_originals(root, "run", adapter, seal=seal)
        with authority_repository(root, read_only=True) as repository:
            rows = tuple(repository.iter_submissions("run"))
            assert rows == first
        assert len(posts) == len(first) == adapter.actual_call_count
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.asyncio
async def test_registered_live_retry_reuses_exact_science_and_slot(
    home_store: Path, automatic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from test_openai_lifecycle import envelope

    from judgmentllm.execution.managed_live import (
        advance_managed_live_originals,
        advance_managed_live_retry,
    )
    from judgmentllm.persistence.authority_repository import authority_repository

    root = home_store / "catalog"
    inputs = home_store / "inputs"
    inputs.mkdir()
    spec = production_spec(inputs, "responses", explanations=False)
    context = _production_context(spec)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic_g4_offline")
    assert spec.rubric is not None
    body = json.dumps(
        {
            "scores": [
                {"trait_id": trait.trait_id, "category_label": trait.levels[0].label}
                for trait in spec.rubric.traits
            ]
        }
    )
    posts: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        posts.append(request.content)
        if len(posts) == 1:
            return httpx2.Response(
                429,
                json={
                    "error": {
                        "type": "rate_limit_error",
                        "code": "rate_limit_exceeded",
                        "message": "PRIVATE",
                    }
                },
                headers={"retry-after": "0"},
            )
        return httpx2.Response(
            200, json={**envelope("responses", body), "service_tier": "default"}
        )

    adapter = OpenAIAdapter(
        spec.endpoint, spec.model, http_transport=httpx2.MockTransport(handler)
    )
    ManagedCatalog(root).bootstrap()
    try:
        with (
            ExitStack() as scope,
            prepare_run(
                spec,
                store=root,
                run_id="run",
                transport_context=context,
                capabilities=adapter.capabilities(spec),
                _managed_scope=scope,
                _managed_live_auto=automatic,
            ) as prepared,
        ):
            seal = prepared.manifest_sha256
        await advance_managed_live_originals(
            root, "run", adapter, seal=seal, max_new_requests=1
        )
        operation = await advance_managed_live_retry(
            root,
            "run",
            adapter,
            seal=seal,
            automatic=automatic,
        )
        assert operation is not None and operation.physical_count == 1
        again = await advance_managed_live_retry(
            root,
            "run",
            adapter,
            seal=seal,
            action="resume" if automatic else "retry",
        )
        assert again == operation
        assert len(posts) == 2 and posts[0] == posts[1]
        with authority_repository(root, read_only=True) as repository:
            original, retry = tuple(repository.iter_submissions("run"))
            assert original.attempt_id and retry.attempt_id
            assert original.attempt_id != retry.attempt_id
            assert retry.state == "resolved"
            assert (
                repository.get_results_for_attempt("run", original.attempt_id)[0].status
                == "errored"
            )
            assert (
                repository.get_results_for_attempt("run", retry.attempt_id)[0].status
                == "complete"
            )
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("variant", ["delay", "mixed", "truncated", "lost"])
@pytest.mark.asyncio
async def test_gemini_quota_and_uncertainty_cannot_register_a_retry(
    home_store: Path, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_gemini_lifecycle import production_spec as gemini_spec
    from test_gemini_sdk_adapter import quota_rejection_fixture

    from judgmentllm.execution.managed_live import (
        advance_managed_live_originals,
        advance_managed_live_retry,
    )
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.providers.gemini import GeminiAdapter

    root = home_store / "catalog"
    inputs = home_store / "inputs"
    inputs.mkdir()
    spec = gemini_spec(inputs, explanations=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic_g4_offline")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    forwards = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal forwards
        forwards += 1
        return quota_rejection_fixture(request, variant)

    adapter = GeminiAdapter(
        spec.endpoint, spec.model, http_transport=httpx2.MockTransport(handler)
    )
    ManagedCatalog(root).bootstrap()
    try:
        with (
            ExitStack() as scope,
            prepare_run(
                spec,
                store=root,
                run_id="gemini-closed",
                transport_context=_production_context(spec),
                capabilities=adapter.capabilities(spec),
                _managed_scope=scope,
                _managed_live_auto=True,
            ) as prepared,
        ):
            seal = prepared.manifest_sha256
        await advance_managed_live_originals(
            root, "gemini-closed", adapter, seal=seal, max_new_requests=1
        )
        assert (
            await advance_managed_live_retry(
                root, "gemini-closed", adapter, seal=seal, automatic=True
            )
            is None
        )
        explicit = await advance_managed_live_retry(
            root, "gemini-closed", adapter, seal=seal
        )
        assert explicit is not None and explicit.physical_count == 0
        with authority_repository(root, read_only=True) as repository:
            assert all(
                attempt.attempt_number == 1
                for attempt in repository.iter_attempts("gemini-closed")
            )
            (submission,) = tuple(repository.iter_submissions("gemini-closed"))
            evidence = repository.get_evidence_for_submission(
                "gemini-closed", submission.submission_id
            )
            if variant in {"truncated", "lost"}:
                assert submission.certainty == "unknown"
                assert evidence is None
            else:
                assert evidence is not None and evidence.live_rejection is not None
                assert evidence.live_rejection.reason == "gemini_quota_unverified"
                assert not evidence.live_rejection.pacing_supported
        assert forwards == adapter.actual_call_count == 1
    finally:
        await adapter.aclose()
