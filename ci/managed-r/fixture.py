"""Exercise an installed console with the synthetic R integration fixtures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from judgmentllm.cli import app
from judgmentllm.execution import managed_decisions
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

G2_FIXTURE_MODEL = "gpt-6-luna-fixture-new"

if TYPE_CHECKING:
    from judgmentllm.config import RunSpecV4
    from judgmentllm.execution.session import ExecutionWork
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.evidence import DecisionsEvidenceReceiptV2
    from judgmentllm.providers import ProviderResponse
    from judgmentllm.providers.protocol import PreparedRequest, ProviderAcknowledgmentV2


def decisions(root: Path, *, interrupt: bool) -> None:
    """Allow one admission, then lose the process after the next acknowledgment."""
    submit = MockDecisionsAdapter.submit
    retain = managed_decisions.retain_decisions_response
    admissions = 0

    async def observe(
        adapter: MockDecisionsAdapter,
        prepared: PreparedRequest,
        *,
        submission_id: str,
        correlation_id: str,
    ) -> ProviderAcknowledgmentV2:
        with (root / "synthetic-submissions.txt").open("a", encoding="ascii") as report:
            print(submission_id, file=report)
        return await submit(
            adapter,
            prepared,
            submission_id=submission_id,
            correlation_id=correlation_id,
        )

    def after_acknowledgment(
        executor: ManagedExecutor,
        spec: RunSpecV4,
        work: ExecutionWork,
        response: ProviderResponse,
        *,
        synthetic_adapter: MockDecisionsAdapter | None = None,
    ) -> DecisionsEvidenceReceiptV2:
        nonlocal admissions
        assert synthetic_adapter is not None
        if interrupt and admissions == 1:
            (root / "interrupted").write_text(work.attempt_id, encoding="ascii")
            os._exit(77)
        receipt = retain(
            executor, spec, work, response, synthetic_adapter=synthetic_adapter
        )
        if interrupt:
            (root / "admitted-attempt.txt").write_text(
                work.attempt_id, encoding="ascii"
            )
        admissions += 1
        return receipt

    with (
        patch.object(MockDecisionsAdapter, "submit", observe),
        patch.object(
            managed_decisions, "retain_decisions_response", after_acknowledgment
        ),
    ):
        app()


def generative(root: Path) -> None:
    """Observe physical SDK sends on the verified backend using synthetic replies."""
    from datetime import UTC, datetime, timedelta

    import httpx2

    assert Path.cwd() == root
    log = root / "generative-wire.jsonl"
    active = 0
    checkpoint = (root / "concurrent-checkpoint").exists()
    overlapping_requests = asyncio.Event()

    def record(event: str, digest: str) -> None:
        with log.open("a", encoding="ascii") as stream:
            print(
                json.dumps(dict(event=event, sha256=digest, active=active)), file=stream
            )

    async def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal active
        assert request.method == "POST"
        key = "synthetic-managed-r-generative"
        assert (
            request.headers.get("authorization") == f"Bearer {key}"
            or request.headers.get("x-api-key") == key
            or request.headers.get("x-goog-api-key") == key
        )
        wire = json.loads(request.content)
        path = request.url.path
        gemini_model = "gemini-compatible-synthetic-vnext"
        named_gemini = path.endswith(f"/{gemini_model}:generateContent")
        cache_id = "cachedContents/synthetic-managed-r-original"
        if path == "/v1beta/cachedContents":
            assert wire["model"] == f"models/{gemini_model}"
            assert set(wire) == {"model", "contents", "ttl"}
            assert wire["contents"][0]["role"] == "user"
            assert wire["contents"][0]["parts"][0]["text"]
            created = datetime.now(UTC).replace(microsecond=0)
            expiry = created + timedelta(seconds=int(wire["ttl"].removesuffix("s")))
            record("cache", hashlib.sha256(request.content).hexdigest())
            return httpx2.Response(
                200,
                json={
                    "name": cache_id,
                    "model": wire["model"],
                    "createTime": created.isoformat().replace("+00:00", "Z"),
                    "expireTime": expiry.isoformat().replace("+00:00", "Z"),
                    "usageMetadata": {"totalTokenCount": 4096},
                },
                request=request,
            )
        if path == "/v1/decisions":
            assert wire["model"] == "gpt-6-luna"
            answers = [
                {
                    "name": question["name"],
                    "type": "choice",
                    "choice": "essay_02",
                    "confidence": 0.7,
                    "probabilities": [
                        {"value": "essay_01", "probability": 0.2},
                        {"value": "essay_02", "probability": 0.8},
                    ],
                }
                for question in wire["questions"]
            ]
            record("send", hashlib.sha256(request.content).hexdigest())
            return httpx2.Response(
                200,
                json={
                    "model": wire["model"],
                    "answers": answers,
                    "usage": {
                        "input_tokens": 120,
                        "input_tokens_details": {
                            "cached_tokens": 0,
                            "cache_write_tokens": 0,
                        },
                        "output_tokens": 4,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 124,
                    },
                },
                request=request,
            )
        if path == "/v1/responses":
            schema = wire["text"]["format"]["schema"]
            if wire["model"] == G2_FIXTURE_MODEL:
                assert wire["prompt_cache_options"] == {"mode": "explicit"}
                assert any(
                    "prompt_cache_breakpoint" in block
                    for message in wire["input"]
                    for block in message["content"]
                )
        elif path == "/v1/messages":
            schema = wire["output_config"]["format"]["schema"]
        else:
            assert path.endswith(":generateContent")
            if named_gemini:
                assert wire["cachedContent"] == cache_id
            schema = wire["generationConfig"]["responseJsonSchema"]
        properties = schema["properties"]
        prior = (
            log.read_text(encoding="ascii").count('"event": "send"')
            if log.exists()
            else 0
        )
        if "winner_id" in properties:
            assert properties["winner_id"]["enum"] == ["essay_01", "essay_02"]
            result = {"winner_id": "essay_02" if prior == 2 else "essay_01"}
        else:
            branches = properties["scores"]["items"]["anyOf"]
            assert len(branches) == 2
            result = {
                "scores": [
                    {
                        "trait_id": group["properties"]["trait_id"]["enum"][0],
                        "category_label": "middle",
                    }
                    for group in branches
                ]
            }
        digest = hashlib.sha256(request.content).hexdigest()
        active += 1
        record("send", digest)
        if (root / "lose-response").exists():
            record("lost", digest)
            os._exit(77)
        try:
            if checkpoint:
                if active == 2:
                    overlapping_requests.set()
                await asyncio.wait_for(overlapping_requests.wait(), timeout=10)
            content = json.dumps(result)
            envelope: dict[str, object]
            if path == "/v1/responses":
                cached = wire["model"] == G2_FIXTURE_MODEL
                input_tokens = 1030 if cached else 20
                envelope = {
                    "id": "resp-synthetic",
                    "object": "response",
                    "created_at": 1,
                    "model": wire["model"],
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg-synthetic",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": content,
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 10,
                        "total_tokens": input_tokens + 10,
                        "input_tokens_details": {
                            "cached_tokens": 1024 if cached and prior else 0,
                            **(
                                {"cache_write_tokens": 0 if prior else 1024}
                                if cached
                                else {}
                            ),
                        },
                        "output_tokens_details": {"reasoning_tokens": 1},
                    },
                }
            elif path == "/v1/messages":
                envelope = {
                    "id": "msg-synthetic",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-5-5",
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "content": [{"type": "text", "text": content}],
                    "usage": {"input_tokens": 20, "output_tokens": 10},
                }
            else:
                envelope = {
                    "responseId": "synthetic-result",
                    "modelVersion": gemini_model
                    if named_gemini
                    else "gemini-3.5-flash-lite",
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": content}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 4116 if named_gemini else 20,
                        "candidatesTokenCount": 10,
                        "totalTokenCount": 4126 if named_gemini else 30,
                        **({"cachedContentTokenCount": 4096} if named_gemini else {}),
                    },
                }
            return httpx2.Response(200, json=envelope, request=request)
        finally:
            active -= 1
            record("end", digest)

    def synthetic_transport(**_: object) -> httpx2.MockTransport:
        return httpx2.MockTransport(respond)

    with patch.object(httpx2, "AsyncHTTPTransport", synthetic_transport):
        app()


def batch_scheduling(source: Path, root: Path) -> None:
    """Supply only the synthetic HTTP boundary for ordinary Batch scheduling."""
    import httpx2

    provider = (root / "scheduled-provider").read_text(encoding="ascii").strip()
    fixture = runpy.run_path(str(source / "scripts" / f"{provider}_batch_fixture.py"))
    peak_file = root / "peak-local-dispatches.txt"
    peak = int(peak_file.read_text(encoding="ascii")) if peak_file.exists() else 0
    active = 0
    handle = httpx2.MockTransport.handle_async_request

    async def observed(
        transport: httpx2.MockTransport, request: httpx2.Request
    ) -> httpx2.Response:
        nonlocal active, peak
        interrupt = root / "interrupt-collection"
        if (
            interrupt.is_file()
            and request.method == "GET"
            and (
                request.url.path.endswith(("/content", "/results"))
                or request.url.params.get("alt") == "media"
            )
        ):
            interrupt.rename(root / "interrupted-collection")
            os._exit(77)
        active += 1
        try:
            if active > peak:
                peak = active
                peak_file.write_text(f"{peak}\n", encoding="ascii")
            reply = await handle(transport, request)
            lost = root / "lose-first-create"
            if (
                lost.is_file()
                and request.method == "POST"
                and request.url.path in ("/v1/batches", "/v1/messages/batches")
            ):
                lost.rename(root / "lost-first-create")
                os._exit(77)
            return reply
        finally:
            active -= 1

    observe = patch.object(httpx2.MockTransport, "handle_async_request", observed)
    if provider == "gemini":
        service = fixture["Service"](root)
        with (
            observe,
            fixture["installed"](service, developer_wire=True, configured=True),
        ):
            app()
        return

    service = fixture["Service"](root / "service.sqlite")
    if provider == "openai":

        def openai_response(request: httpx2.Request) -> httpx2.Response:
            assert request.headers.get_list("authorization") == [
                "Bearer synthetic-batch-key"
            ]
            if request.method == "POST" and request.url.path == "/v1/batches":
                uploaded = json.loads(request.content)["input_file_id"]
                output = service.get("scheduling_output")
                with service.connect() as db:
                    members = list(service.input_members(db, uploaded))
                    assert (
                        1
                        <= len(members)
                        <= (
                            5000
                            if (root / "study-scale").exists()
                            else 3
                            if (root / "native-batch-retry").exists()
                            else 1
                        )
                    )
                    db.executemany(
                        "INSERT INTO outputs VALUES (?,?)",
                        [(key, output) for key in members],
                    )
            response = service.request(request)
            if request.url.path.startswith("/v1/batches") and response.is_success:
                response.read()
                body = response.json()
                if (
                    request.method == "POST"
                    and body["id"] == "batch_1"
                    and (root / "native-batch-retry").is_file()
                ):
                    kept, *expired = service.file("file-output_1")[0].splitlines(
                        keepends=True
                    )
                    errors = b"".join(
                        json.dumps(
                            {
                                "custom_id": json.loads(member)["custom_id"],
                                "response": None,
                                "error": {
                                    "code": "batch_expired",
                                    "message": "synthetic member expiry",
                                },
                            }
                        ).encode()
                        + b"\n"
                        for member in expired
                    )
                    service.file("file-output_1", body=kept, declared=len(kept))
                    service.file("file-error_1", body=errors, declared=len(errors))
                    service.set("initial_status", "completed")
                if body.get("status") == "in_progress":
                    body.update(output_file_id=None, error_file_id=None)
                    return httpx2.Response(200, json=body, headers=response.headers)
            return response

        response_handler = openai_response
    else:

        async def anthropic_response(request: httpx2.Request) -> httpx2.Response:
            assert request.headers.get_list("authorization") == [
                "Bearer synthetic-anthropic-original"
            ]
            return await service.request(request)

        response_handler = anthropic_response

    def synthetic_transport(**_: object) -> httpx2.MockTransport:
        return httpx2.MockTransport(response_handler)

    with (
        observe,
        patch.object(httpx2, "AsyncHTTPTransport", synthetic_transport),
    ):
        app()


def main() -> None:
    console, source, root, mode, *args = sys.argv[1:]
    sys.argv = [console, *args]
    scratch = Path(root)
    if mode in {"interrupt", "observe"} and args[:2] == ["runs", "start"]:
        decisions(scratch, interrupt=mode == "interrupt")
    elif mode == "generative" and args[:2] in (["runs", "start"], ["runs", "resume"]):
        generative(scratch)
    elif (
        mode == "luna-choice"
        and args[:2] == ["runs", "prepare"]
        and (scratch / "lose-luna-preparation").is_file()
    ):
        import subprocess

        prepared = subprocess.run([console, *args], capture_output=True, check=True)
        assert json.loads(prepared.stdout)["run_status"] == "submitted"
        (scratch / "lose-luna-preparation").rename(scratch / "lost-luna-preparation")
        raise SystemExit(77)
    elif mode == "luna-choice" and args[:2] in (["runs", "start"], ["runs", "resume"]):
        fixture = Path(source) / "tests" / "fixtures" / "decisions_parity"
        os.environ["DECISIONS_PARITY_PROVIDER"] = "openai"
        os.environ["DECISIONS_FIXTURE_ROOT"] = str(scratch)
        sys.argv = [
            str(fixture / "run_offline.py"),
            str(fixture / "bootstrap.py"),
            console,
            *args,
        ]
        runpy.run_path(sys.argv[0], run_name="__main__")
    elif (
        mode == "batch-scheduling"
        and args[:1] == ["batch"]
        and args[1:2] in (["submit"], ["collect"], ["resume"], ["retry"], ["cancel"])
    ):
        batch_scheduling(Path(source), scratch)
    elif (
        mode == "batch"
        and args[:1] == ["batch"]
        and args[1:2] in (["submit"], ["collect"], ["resume"])
    ):
        sys.argv = ["anthropic_batch_fixture.py", "ordinary-cli", root, "-", *args]
        runpy.run_path(
            str(Path(source) / "scripts" / "anthropic_batch_fixture.py"),
            run_name="__main__",
        )
    else:
        os.execv(console, sys.argv)


if __name__ == "__main__":
    main()
