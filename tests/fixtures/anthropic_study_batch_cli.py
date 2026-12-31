"""Launch the installed console with only synthetic study policy and transport."""

import asyncio
import json
import logging
import os
import runpy
import sys
from contextlib import ExitStack
from datetime import datetime, timedelta, tzinfo
from functools import partial
from pathlib import Path
from select import select
from typing import Any
from unittest.mock import patch

import httpx2
from pydantic import ValidationError

import judgmentllm
from judgmentllm import _auth, _gemini_batch_keyring, native_batch
from judgmentllm.anthropic_batch_transport import BATCH_PATH
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicOrdinaryPartitionV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution import _anthropic_batch_admission, anthropic_batch
from judgmentllm.execution._anthropic_batch_admission import (
    HaikuStudyKeyringPolicyV1,
    StudyBatchFixtureAdmission,
    StudyBatchFixturePolicyV1,
)
from judgmentllm.execution.anthropic_batch import AnthropicBatchSession
from judgmentllm.execution.native_batch import InvocationBudget
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.persistence.native_batch import register
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers import anthropic_batch as anthropic_batch_provider
from judgmentllm.providers.anthropic_batch import _CredentialGrant  # pyright: ignore[reportPrivateUsage]

fixture = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/anthropic_batch_fixture.py")
)
service = fixture["Service"](Path("service.sqlite"))
console, installation, mode, fault, *arguments = sys.argv[1:]
if installation == "wheel":
    assert judgmentllm.__file__ is not None
    assert (
        Path(judgmentllm.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    )


def forbidden(*args: object, **kwargs: object) -> None:
    Path("forbidden-io").touch()
    raise AssertionError("unexpected external I/O")


def audit(event: str, args: tuple[object, ...]) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.exec"}:
        forbidden()


def admit(
    run_id: str, root: Path, seal: str, selector: str
) -> StudyBatchFixtureAdmission:
    enrollment = service.enrollment(run_id, seal)
    if root != Path("store").resolve() or enrollment is None:
        raise LifecycleError(
            "validation", "Synthetic study policy has no matching seal"
        )
    workspace, tag = enrollment
    workspace_id = service.get("study_workspace")
    policy = (
        HaikuStudyKeyringPolicyV1.model_validate(service.get("study_keyring_policy"))
        if mode == "keyring"
        else StudyBatchFixturePolicyV1.model_validate(service.get("study_policy"))
    )
    expiry = datetime.fromisoformat(service.get("study_expires_at"))
    key = f"synthetic-anthropic-carrier-{workspace}-key"

    def resolve(selected: str, item: str | None):
        service.record("LOOKUP", "initial" if item is None else "original")
        assert selected == "provider=anthropic"
        assert item == (None if arguments[1] == "approve-anthropic-submit" else tag)
        resolved_key = (
            "synthetic-anthropic-replaced-key" if mode == "wrong-key" else key
        )
        return _CredentialGrant(tag, resolved_key, workspace_id), policy.routing

    async def forward(request: httpx2.Request) -> httpx2.Response:
        assert request.headers.get_list("anthropic-workspace-id") == (
            [] if workspace_id is None else [workspace_id]
        )
        response = await service.request(request, grant=(run_id, workspace, tag))
        if fault == "lost_ack":
            assert request.method == "POST"
            await response.aclose()
            raise httpx2.ReadError("synthetic lost acceptance")
        return response

    return StudyBatchFixtureAdmission(
        seal,
        selector,
        None if mode == "keyring" else resolve,
        httpx2.MockTransport(forward),
        expiry,
        policy,
    )


checkpoint = AnthropicBatchSession.checkpoint
close_session = AnthropicBatchSession.close
freeze_wait_jobs = AnthropicBatchSession.freeze_wait_jobs
resolve = native_batch.resolve_run
reconcile_step = InvocationBudget.reconcile_step
create_forward = False


class StudyClock(datetime):
    current: datetime

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return cls.current.astimezone(tz)


def interrupt(session: AnthropicBatchSession, stage: str, identity: str) -> None:
    global create_forward
    if stage == "before_batch_forward":
        if fault == "expire_at_create_boundary":
            create_forward = True
        elif fault == "lose_earlier_wave_evidence":
            session.store.reference_path(service.get("remove_wave_reference")).unlink()
    if (
        fault == "expire_after_wave_acceptance"
        and stage == "after_ordinary_create_binding"
    ):
        service.record("DEADLINE", "accepted")
        loop = asyncio.get_running_loop()
        stack.enter_context(patch.object(loop, "time", lambda: session.budget.deadline))
    if fault == "trace_result_budget" and stage in (
        "after_anthropic_batch_admission",
        "after_batch_cursor",
    ):
        budget = session.budget
        service.record(
            "BUDGET",
            json.dumps(
                {
                    "stage": stage,
                    "remaining": budget.remaining(),
                    "deadline": budget.deadline,
                    "steps": budget.steps,
                    "bytes": budget.bytes,
                    "rows": budget.result_rows,
                }
            ),
        )
    if stage == fault or (
        fault == "historical_named_receipt" and stage == "after_batch_operation_receipt"
    ):
        os._exit(77)
    if fault == "expire_before_forward" and stage == "before_batch_forward":
        StudyClock.current = datetime.fromisoformat(service.get("study_expires_at"))
    checkpoint(session, stage, identity)


def elapse_after_forward_debit(budget: InvocationBudget) -> None:
    reconcile_step(budget)
    if create_forward:
        loop = asyncio.get_running_loop()
        service.record("DEADLINE", "create")
        stack.enter_context(patch.object(loop, "time", lambda: budget.deadline))


def register_historical_binding(
    repository: Repository, run_id: str, artifact: ArtifactIdentity
) -> None:
    # The older binding registered the digest, with the bytes kept by the named receipt.
    store = ArtifactStore(repository.run_directory(run_id), create=False)
    try:
        AnthropicBatchCreateReceiptV1.model_validate_json(store.read(artifact))
    except ValidationError:
        register(repository, run_id, artifact)


def drift_wait_receipt(session: AnthropicBatchSession) -> None:
    freeze_wait_jobs(session)
    scheduled = session.budget.scheduled
    assert scheduled is not None and scheduled.scope is not None
    (instance,) = scheduled.scope.receipts
    scheduled.scope.receipts[instance] = "0" * 64


def resolve_after_elapsed(
    run_id: str | Path, store: str | Path | None
) -> tuple[str, Path, bool]:
    result = resolve(run_id, store)
    loop = asyncio.get_running_loop()
    original_time = loop.time
    stack.enter_context(patch.object(loop, "time", lambda: original_time() + 60))
    return result


def pause_after_wave_release(session: AnthropicBatchSession) -> None:
    close_session(session)
    assert session.original_waves and not session.ownership.owner
    sync = int(os.environ["JUDGMENTLLM_TEST_WAVE_SYNC_FD"])
    os.write(sync, b"R")
    assert select([sync], [], [], 60)[0], "Retry writer did not finish within 60s"
    assert os.read(sync, 1) == b"W", "Retry writer closed before completion"


async def advance_wait_clock(seconds: float) -> None:
    if seconds == 0:
        await asyncio.sleep(0)
        return
    loop = asyncio.get_running_loop()
    previous = loop.time
    assert 0 < seconds <= 30
    service.record("WAIT", str(int(seconds)))
    stack.enter_context(patch.object(loop, "time", lambda: previous() + seconds))
    if not ordinary:
        StudyClock.current += timedelta(seconds=seconds)


async def ordinary_forward(request: httpx2.Request) -> httpx2.Response:
    assert request.headers.get_list("authorization") == [
        "Bearer synthetic-anthropic-carrier-alpha-key"
    ]
    assert not request.headers.get_list("anthropic-workspace-id")
    response = await service.request(request)
    if fault == "lost_ack":
        assert request.method == "POST"
        await response.aclose()
        raise httpx2.ReadError("synthetic lost acceptance")
    return response


def ordinary_transport(*, retries: int, trust_env: bool) -> httpx2.MockTransport:
    assert retries == 0 and not trust_env
    transport = httpx2.MockTransport(ordinary_forward)
    if (
        service.get("study_create_witnesses")
        or fault == "interrupt_during_create_stream"
    ):
        original = transport.handle_async_request

        async def handle(request: httpx2.Request) -> httpx2.Response:
            if request.method == "POST" and request.url.path == BATCH_PATH:
                assert request.headers.get_list("authorization") == [
                    "Bearer synthetic-anthropic-carrier-alpha-key"
                ]
                assert not request.headers.get_list("anthropic-workspace-id")
                if fault == "interrupt_during_create_stream":
                    service.record("POST", request.url.path)
                    stream = request.stream
                    assert isinstance(stream, httpx2.AsyncByteStream)
                    async for chunk in stream:
                        assert 0 < len(chunk) < int(request.headers["content-length"])
                        service.record("CREATE_BYTES", str(len(chunk)))
                        os._exit(77)
                    raise AssertionError("the create yielded no bytes")
                return await service.streamed_create(request)
            return await original(request)

        stack.enter_context(patch.object(transport, "handle_async_request", handle))
    return transport


original_operation_receipt = AnthropicBatchSession.operation_receipt
original_bound_receipt = anthropic_batch._bound_ordinary_receipt  # pyright: ignore[reportPrivateUsage]


def drift_create_proof_job(
    session: AnthropicBatchSession, intent: BatchOperationIntentV1
) -> BatchOperationReceiptV1 | None:
    receipt = original_operation_receipt(session, intent)
    assert isinstance(receipt, AnthropicBatchCreateReceiptV1)
    Path("drift-create-proof-job").write_text(arguments[1], encoding="utf-8")
    return receipt.model_copy(update={"expires_at": "2030-01-03T00:00:00Z"})


def drift_unprojected_receipt(
    repository: Repository, *args: Any
) -> AnthropicBatchCreateReceiptV1 | None:
    receipt = original_bound_receipt(repository, *args)
    if isinstance(repository, ReadOnlyRepository):
        return receipt
    assert receipt is not None
    Path("drift-create-proof-job").write_text(arguments[1], encoding="utf-8")
    return receipt.model_copy(update={"expires_at": "2030-01-03T00:00:00Z"})


sys.addaudithook(audit)
with ExitStack() as stack:
    ordinary = mode in ("ordinary", "ordinary-replaced")
    stack.enter_context(fixture["installed"](service, admit_legacy=False))
    stack.enter_context(
        patch.object(
            httpx2,
            "AsyncHTTPTransport",
            ordinary_transport if mode == "ordinary" else forbidden,
        )
    )
    keyring_bus = forbidden
    if mode == "keyring":
        openai_fixture = runpy.run_path(
            str(Path(__file__).resolve().parents[2] / "scripts/openai_batch_fixture.py")
        )
        keyring_bus = partial(
            openai_fixture["synthetic_keyring"],
            service,
            provider="anthropic",
            key=b"synthetic-anthropic-carrier-alpha-key",
            replacement=b"synthetic-anthropic-replaced-key",
        )
        logging.basicConfig(filename="sdk.log", level=logging.DEBUG)
        if installation == "development":
            stack.enter_context(
                patch.object(
                    _anthropic_batch_admission,
                    "_installed_wheel_sha256",
                    return_value="a" * 64,
                )
            )
    stack.enter_context(
        patch.object(_gemini_batch_keyring, "_bounded_gemini_bus", keyring_bus)
    )
    stack.enter_context(patch.object(AnthropicBatchSession, "checkpoint", interrupt))
    if fault == "deadline_during_create_reconstruction":
        reconstruct = anthropic_batch.reconstruct

        def expire_during_reconstruction(*args: Any, **kwargs: Any) -> Any:
            result = reconstruct(*args, **kwargs)
            loop = asyncio.get_running_loop()
            now = loop.time
            stack.enter_context(patch.object(loop, "time", lambda: now() + 60))
            service.record("DEADLINE", "sealed-body")
            return result

        stack.enter_context(
            patch.object(anthropic_batch, "reconstruct", expire_during_reconstruction)
        )
    if fault == "before_wave_finish":

        def interrupt_wave_finish(session: AnthropicBatchSession) -> None:
            assert session.original_waves
            os._exit(77)

        stack.enter_context(
            patch.object(AnthropicBatchSession, "finish", interrupt_wave_finish)
        )
    if ordinary and (record_limit := service.get("reduced_result_record_limit")):
        result_limits = anthropic_batch.ordinary_result_limits

        def reduced_result_limits(*, native_comparative: bool) -> tuple[int, int]:
            record_bytes, source_bytes = result_limits(
                native_comparative=native_comparative
            )
            assert 0 < record_limit < record_bytes
            return record_limit, source_bytes

        stack.enter_context(
            patch.object(
                anthropic_batch, "ordinary_result_limits", reduced_result_limits
            )
        )
    if arguments[:2] == ["batch", "prepare"] and not service.get("study_capacity"):
        from judgmentllm import anthropic_batch_transport as transport

        partition = transport.ordinary_partition

        def historical_jobs(
            spec: RunSpecification,
        ) -> AnthropicOrdinaryPartitionV1 | None:
            # Existing fixtures exercise historical pilot and original-wave seals.
            # Study capacity tests use the public default and CLI targets.
            if spec.capture != "full" or partition(spec) is None:
                return None
            legacy = service.get("original_wave_legacy")
            targets = AnthropicOrdinaryPartitionV1(
                max_requests=service.get("original_wave_requests")
                or transport.PRACTICAL_MAX_REQUESTS,
                max_input_bytes=(
                    transport.ORDINARY_MAX_INPUT_BYTES
                    if legacy
                    else service.get("original_wave_input_bytes")
                    or transport.PRACTICAL_MAX_INPUT_BYTES
                ),
                max_result_source_bytes=None
                if legacy
                else transport.PRACTICAL_MAX_RESULT_BYTES,
            )
            return targets

        stack.enter_context(
            patch.object(transport, "ordinary_partition", historical_jobs)
        )
    if fault == "historical_named_receipt":
        stack.enter_context(
            patch.object(anthropic_batch, "register", register_historical_binding)
        )
    if fault in (
        "forbid_ordinary_auth",
        "drift_create_proof_job",
        "drift_unprojected_receipt",
    ):
        stack.enter_context(patch.object(_auth, "_resolve_credentials", forbidden))
        stack.enter_context(
            patch.object(anthropic_batch, "_resolve_credentials", forbidden)
        )
        stack.enter_context(patch.object(anthropic_batch, "require_sdk", forbidden))
        stack.enter_context(
            patch.object(anthropic_batch_provider, "require_sdk", forbidden)
        )
        stack.enter_context(patch.object(anthropic_batch_provider, "_sdk", forbidden))
    if arguments[:2] == ["batch", "create-proof"]:
        from judgmentllm import batch_cli

        stack.enter_context(patch.object(batch_cli, "submit_batch", forbidden))
        stack.enter_context(patch.object(native_batch, "submit_batch", forbidden))
    if fault == "drift_create_proof_job":
        stack.enter_context(
            patch.object(
                AnthropicBatchSession, "operation_receipt", drift_create_proof_job
            )
        )
    if fault == "drift_unprojected_receipt":
        stack.enter_context(
            patch.object(
                anthropic_batch, "_bound_ordinary_receipt", drift_unprojected_receipt
            )
        )
    if fault in ("retry_after_wave_release", "retry_after_wave_release_at_deadline"):
        stack.enter_context(
            patch.object(AnthropicBatchSession, "close", pause_after_wave_release)
        )
    if fault in ("elapsed_preflight", "retry_after_wave_release_at_deadline"):
        stack.enter_context(
            patch.object(native_batch, "resolve_run", resolve_after_elapsed)
        )
    if fault == "expire_at_create_boundary":
        stack.enter_context(
            patch.object(InvocationBudget, "reconcile_step", elapse_after_forward_debit)
        )
    if fault in (
        "fixed_submit_clock",
        "advance_wait_clock",
        "drift_wait_receipt",
        "expire_after_wave_acceptance",
    ):

        def fixed_clock(_: asyncio.BaseEventLoop) -> float:
            return 0.0

        stack.enter_context(patch.object(asyncio.BaseEventLoop, "time", fixed_clock))
    if fault in ("advance_wait_clock", "drift_wait_receipt"):
        # Only the simulated sleep between passes advances the deadline clock.
        stack.enter_context(patch.object(native_batch, "sleep", advance_wait_clock))
    if fault == "drift_wait_receipt":
        stack.enter_context(
            patch.object(AnthropicBatchSession, "freeze_wait_jobs", drift_wait_receipt)
        )
    if mode != "closed" and not ordinary:
        StudyClock.current = datetime.fromisoformat(service.get("study_now"))
        stack.enter_context(
            patch.object(_anthropic_batch_admission, "datetime", StudyClock)
        )
        stack.enter_context(
            patch.object(native_batch, "_admit_anthropic_study_fixture", admit)
        )
    sys.argv = [console, *arguments]
    runpy.run_path(console, run_name="__main__")
