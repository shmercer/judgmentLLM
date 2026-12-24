"""Record only synthetic scoring request bodies after the real SDK transport guard."""

import json
import os
import sys
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Self

import httpx2


class CacheClock(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        now = super().now(tz)
        return (
            now - timedelta(days=2) if Path("expire-original-cache").exists() else now
        )


def cache_interruption() -> None:
    from judgmentllm.execution import gemini_cache
    from judgmentllm.execution.session import ExecutionSession
    from judgmentllm.persistence.models import ArtifactIdentity
    from judgmentllm.persistence.repository import Repository

    if Path("interrupt-before-assessment").exists():
        checkpoint = ExecutionSession.checkpoint

        def interrupted(
            self: ExecutionSession, stage: str, request_uid: str = ""
        ) -> None:
            if stage == "after_gemini_cache_binding":
                os._exit(96)
            checkpoint(self, stage, request_uid)

        ExecutionSession.checkpoint = interrupted
    if Path("interrupt-before-cache-registration").exists():
        register = Repository.register_artifact

        def interrupted_registration(
            self: Repository, run_id: str, identity: ArtifactIdentity
        ) -> None:
            if (
                identity.media_type
                == "application/vnd.judgmentllm.gemini-cache-intent+json"
            ):
                os._exit(96)
            register(self, run_id, identity)

        Repository.register_artifact = interrupted_registration
    gemini_cache.datetime = CacheClock


def _offline(event: str, args: tuple[Any, ...]) -> None:
    if event in ("socket.connect", "socket.bind") and sys.platform == "win32":
        # Windows asyncio uses a loopback socket pair for its wakeup channel.
        if args[1][0] in ("127.0.0.1", "::1"):
            return
    if event.startswith("socket.") and event not in (
        "socket.__new__",
        "socket.gethostname",
    ):
        raise AssertionError("Provider sockets are blocked in the CLI fixture")


def respond(request: httpx2.Request) -> httpx2.Response:
    from test_bulk_live_sdk import _response  # pyright: ignore[reportPrivateUsage]

    from judgmentllm.config import RunSpecV3, load_run_spec

    with Path("wire.jsonl").open("a", encoding="utf-8") as log:
        log.write(
            json.dumps({"path": request.url.path, "body": request.content.decode()})
            + "\n"
        )
    assert request.method == "POST"
    if os.environ.get("JUDGMENTLLM_SDK_FIXTURE_CRASH_AFTER_FORWARD") == "1":
        os._exit(97)
    if request.url.path == "/v1beta/cachedContents":
        body = json.loads(request.content)
        now = CacheClock.now(UTC)
        expires = now + timedelta(seconds=int(body["ttl"].removesuffix("s")))
        generation = Path("wire.jsonl").read_text().count("/v1beta/cachedContents")
        return httpx2.Response(
            200,
            json={
                "name": "cachedContents/synthetic-original"
                + (f"-{generation}" if generation > 1 else ""),
                "model": body["model"],
                "createTime": now.isoformat().replace("+00:00", "Z"),
                "expireTime": expires.isoformat().replace("+00:00", "Z"),
                "usageMetadata": {"totalTokenCount": 1024},
            },
            request=request,
        )
    spec = load_run_spec(Path("run.json"))
    assert isinstance(spec, RunSpecV3)
    if spec.task_kind == "pairwise":
        from test_openai_lifecycle import envelope

        assert request.url.path == "/v1/responses"
        call = len(Path("wire.jsonl").read_text(encoding="utf-8").splitlines())
        if call in (3, 4):
            raise httpx2.ReadTimeout("Synthetic acceptance is unknown", request=request)
        winner = {2: "essay_02", 5: "invalid"}.get(call, "essay_01")
        body = envelope(spec.endpoint, json.dumps({"winner_id": winner}))
        return httpx2.Response(200, json=body, request=request)
    return _response(spec, request, partial=False)


sys.addaudithook(_offline)
httpx2.AsyncHTTPTransport = lambda **_kwargs: httpx2.MockTransport(respond)  # type: ignore[assignment]
if any(
    Path(control).exists()
    for control in (
        "interrupt-before-assessment",
        "interrupt-before-cache-registration",
        "expire-original-cache",
    )
):
    cache_interruption()
