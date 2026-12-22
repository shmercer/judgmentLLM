"""Test-only interception around the ordinary installed CLI and actual SDK."""

import asyncio
import json
import os
import signal
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx2

import judgmentllm
import judgmentllm.preparation as preparation
from judgmentllm.execution.session import ExecutionSession
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.persistence.repository import Repository
from judgmentllm.providers import openai_decisions

ROOT = Path(os.environ["DECISIONS_FIXTURE_ROOT"])
(ROOT / "import-origin.txt").write_text(str(Path(judgmentllm.__file__).resolve()))
FORWARDING = ROOT / "forwarding.jsonl"
CANARY = "UNSAFE_WIRE_CANARY"
CHOICE_CONFIDENCE = os.environ.get("DECISIONS_FIXTURE_CHOICE_CONFIDENCE") == "1"
GATE_CONCURRENT = os.environ.get("DECISIONS_FIXTURE_GATE_CONCURRENT") == "1"
ROTATE_CREDENTIAL_TO = os.environ.get("DECISIONS_FIXTURE_ROTATE_CREDENTIAL_TO")
ACCOUNT_PUBLICATION_FAULT = os.environ.get(
    "DECISIONS_FIXTURE_ACCOUNT_PUBLICATION_FAULT"
)


def offline_credentials(_provider: str) -> SimpleNamespace:
    assert "OPENAI_API_KEY" not in os.environ
    return SimpleNamespace(_api_key=lambda: "offline-sdk-placeholder")


if CHOICE_CONFIDENCE or os.environ.get("DECISIONS_FIXTURE_OFFLINE_AUTH") == "1":
    openai_decisions._resolve_credentials = offline_credentials  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]


def reject_credential_lookup(_provider: str) -> SimpleNamespace:
    (ROOT / "unexpected-credential-lookup").touch()
    raise AssertionError("Blocked retry attempted credential lookup")


if os.environ.get("DECISIONS_FIXTURE_DENY_CREDENTIAL_LOOKUP") == "1":
    openai_decisions._resolve_credentials = reject_credential_lookup  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]


def forbidden(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Provider sockets blocked in fixture")


socket.getaddrinfo = forbidden
socket.create_connection = forbidden
_connect = socket.socket.connect


def connect_guard(sock: socket.socket, address: Any) -> Any:
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        # Windows uses literal loopback sockets for asyncio's wakeup channel.
        if os.name != "nt" or address[0] not in ("127.0.0.1", "::1"):
            return forbidden()
    return _connect(sock, address)


socket.socket.connect = connect_guard


def respond(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    with FORWARDING.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "path": request.url.path,
                    "question_keys": [
                        question["name"] for question in body["questions"]
                    ],
                }
            )
            + "\n"
        )
    answers: list[dict[str, Any]] = []
    for index, question in enumerate(body["questions"]):
        if question["type"] == "score":
            answer = dict(
                name=question["name"],
                type="score",
                score=1.55,
                confidence=0.8,
                probabilities=[
                    dict(value=i, label=level["label"], probability=p)
                    for i, (level, p) in enumerate(
                        zip(question["levels"], (0.1, 0.25, 0.65), strict=True)
                    )
                ],
            )
        else:
            answer = dict(
                name=question["name"],
                type="choice",
                choice="essay_02",
                confidence=0.7,
                probabilities=[
                    dict(value="essay_01", probability=0.2),
                    dict(value="essay_02", probability=0.8),
                ],
            )
        if os.environ.get("DECISIONS_FIXTURE_FILTER") == "1" and index == 1:
            answer["unsafe"] = CANARY
        if CHOICE_CONFIDENCE:
            winner_is_first = body["input"].startswith("essay_01:\nSynthetic source 1.")
            winner = "essay_01" if winner_is_first else "essay_02"
            answer["choice"] = "invalid_alias" if index == 4 else winner
            # Supply the winner even when its probability is smaller. Reverse
            # wire entries to exercise alias-based ordering in the companion.
            for p in answer["probabilities"]:
                p["probability"] = (
                    (0.1 if index == 3 else 0.2) if p["value"] == winner else 0.8
                )
            answer["probabilities"].reverse()
            if index == 1:
                answer["confidence"] = None
            elif index != 2:
                del answer["confidence"]
            if index == 5:
                answer["unsafe"] = CANARY
        answers.append(answer)
    if os.environ.get("DECISIONS_FIXTURE_FILTER") == "1":
        answers.insert(1, {"name": CANARY, "type": "refusal"})
    if os.environ.get("DECISIONS_FIXTURE_GATE_RESPONSE") == "1":
        if sys.stdin.buffer.read(1) != b"g":
            raise AssertionError("Missing parent release for synthetic response")
    return httpx2.Response(
        200,
        json=dict(
            model=body["model"],
            answers=answers,
            usage=dict(
                input_tokens=120,
                input_tokens_details=dict(cached_tokens=0, cache_write_tokens=0),
                output_tokens=4,
                output_tokens_details=dict(reasoning_tokens=0),
                total_tokens=124,
            ),
        ),
    )


def mock_transport(**_kwargs: Any) -> httpx2.MockTransport:
    if GATE_CONCURRENT:
        started = 0

        async def gated(request: httpx2.Request) -> httpx2.Response:
            nonlocal started
            started += 1
            release = ROOT / f"release-{started}"
            response = respond(request)
            async with asyncio.timeout(20):
                while not release.exists():
                    await asyncio.sleep(0.01)
            return response

        return httpx2.MockTransport(gated)
    return httpx2.MockTransport(respond)


httpx2.AsyncHTTPTransport = mock_transport  # type: ignore[assignment]
_original_checkpoint = ExecutionSession.checkpoint
_seen_checkpoints = 0
INTERRUPT_CHECKPOINT = os.environ.get("DECISIONS_FIXTURE_INTERRUPT")
workers_cancelled = Event()

if INTERRUPT_CHECKPOINT:
    task_group_abort = "_abort"
    abort_task_group: Callable[[asyncio.TaskGroup], None] = getattr(
        asyncio.TaskGroup, task_group_abort
    )

    def observe_abort(group: asyncio.TaskGroup) -> None:
        abort_task_group(group)
        workers_cancelled.set()

    setattr(asyncio.TaskGroup, task_group_abort, observe_abort)


def detect_task_scan(statement: str) -> None:
    sql = statement.upper()
    if "FROM TASKS WHERE RUN_ID=" in sql and "AND TASK_ID=" not in sql:
        (ROOT / "task-scan-after-result").touch()


def checkpoint(self: ExecutionSession, stage: str, *args: Any) -> None:
    global _seen_checkpoints
    if stage == os.environ.get("DECISIONS_FIXTURE_CRASH"):
        _seen_checkpoints += 1
        if _seen_checkpoints == int(
            os.environ.get("DECISIONS_FIXTURE_CRASH_ON_OCCURRENCE", "1")
        ):
            os._exit(79)
    _original_checkpoint(self, stage, *args)
    if stage == INTERRUPT_CHECKPOINT:
        os.kill(os.getpid(), signal.SIGINT)
        if not workers_cancelled.wait(15):
            raise RuntimeError("executor did not stop the provider workers")
    if (
        ROTATE_CREDENTIAL_TO
        and stage == "after_submitting"
        and self.repository.get_request(self.run_id, args[0]).scheduling_ordinal == 1
    ):
        os.environ["OPENAI_API_KEY"] = ROTATE_CREDENTIAL_TO
    if GATE_CONCURRENT and stage == "after_result":
        self.repository.connection.set_trace_callback(detect_task_scan)
    elif GATE_CONCURRENT and stage == "before_final_status":
        # The existing terminal status is allowed to summarize the whole run.
        self.repository.connection.set_trace_callback(None)


ExecutionSession.checkpoint = checkpoint  # pyright: ignore[reportAttributeAccessIssue]
_original_preparation_checkpoint = preparation._checkpoint  # pyright: ignore[reportPrivateUsage]

if ACCOUNT_PUBLICATION_FAULT:
    _original_publish = ArtifactStore.publish_reference

    def publish_reference(
        self: ArtifactStore, identity: ArtifactIdentity, relative_path: str
    ) -> Path:
        path = _original_publish(self, identity, relative_path)
        if relative_path.startswith("decisions-account/"):
            if ACCOUNT_PUBLICATION_FAULT == "interrupt":
                os._exit(79)
            assert ACCOUNT_PUBLICATION_FAULT == "lose-owner"
            run_id = json.loads(path.read_bytes())["identity"]["run_id"]
            with Repository(self.root.parent.parent) as repository:
                # Invalidate the registry token while this process still holds
                # its OS lock. The production transaction must reject the writer.
                owner = repository.get_owner(run_id)
                assert owner is not None
                repository.clear_owner(run_id, owner.token)
        return path

    ArtifactStore.publish_reference = publish_reference  # pyright: ignore[reportAttributeAccessIssue]

if TYPE_CHECKING:
    from judgmentllm._bulk_dispatch import BulkDispatch, BulkPermit
    from judgmentllm.execution.session import ExecutionWork


if _stop_before := os.environ.get("DECISIONS_FIXTURE_STOP_BEFORE_ORDINAL"):
    _original_next_work = ExecutionSession.next_work
    _stop_before_ordinal = int(_stop_before)

    def stop_before_ordinal(self: ExecutionSession) -> "ExecutionWork | None":
        work = _original_next_work(self)
        if work is not None:
            request = self.repository.get_request(
                self.run_id, work.prepared.request_uid
            )
            if request.scheduling_ordinal >= _stop_before_ordinal:
                return None
        return work

    ExecutionSession.next_work = stop_before_ordinal  # pyright: ignore[reportAttributeAccessIssue]


if _queued_schedule := os.environ.get("DECISIONS_FIXTURE_QUEUED_SCHEDULE"):
    _queued_schedule_path = Path(_queued_schedule)
    _original_boundary = ExecutionSession.boundary

    def replace_queued_schedule(
        self: ExecutionSession,
        work: "ExecutionWork",
        bulk: "BulkDispatch | None" = None,
    ) -> "bool | BulkPermit | None":
        # The worker has dequeued the sealed request but has yet to admit it.
        document = json.loads(_queued_schedule_path.read_bytes())
        assert document["schedule"]["seed"] == 41
        document["schedule"]["seed"] = 42
        _queued_schedule_path.write_text(json.dumps(document) + "\n", encoding="utf-8")
        return _original_boundary(self, work, bulk)

    ExecutionSession.boundary = replace_queued_schedule  # pyright: ignore[reportAttributeAccessIssue]


def preparation_checkpoint(stage: str, *args: Any) -> None:
    if stage == os.environ.get("DECISIONS_FIXTURE_CRASH"):
        os._exit(79)
    _original_preparation_checkpoint(stage, *args)


preparation._checkpoint = preparation_checkpoint  # pyright: ignore[reportPrivateUsage]
