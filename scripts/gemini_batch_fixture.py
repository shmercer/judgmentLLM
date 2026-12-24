"""Independent synthetic service and installed-console seam for Gemini Batch tests."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import runpy
import socket
import sqlite3
import subprocess
import sys
from base64 import b64encode
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import ExitStack, closing, contextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx2
from httpx2 import AsyncByteStream, MockTransport, Request, Response
from httpx2._transports.default import AsyncResponseStream

from judgmentllm import native_batch
from judgmentllm._gemini_batch_wire import CancellationSafeStream
from judgmentllm.batch_models import GeminiBatchExecutionContextV1
from judgmentllm.execution.native_batch import BatchSession
from judgmentllm.providers.gemini_batch import FIXTURE_KEY, GeminiBatchAdapter

ORIGIN = "https://gemini-batch.invalid"
INPUT = "files/Synthetic_Input"
OUTPUT = "files/Synthetic_Output"
JOB = "batches/Synthetic_Job"
MODEL = "models/synthetic-batch"
SESSION = ORIGIN + "/upload-fixture/private-session-marker"
PRIVATE = "provider-error-private-sentinel"
HOST = "https://generativelanguage.googleapis.com"
SESSION_ID = "synthetic_private_upload_token"
UPLOAD = f"{HOST}/upload/v1beta/files?upload_id={SESSION_ID}&upload_protocol=resumable"
CONFIGURED_KEY = "synthetic-gemini-developer-original"
MEDIA = f"{HOST}/download/v1beta/{OUTPUT}:download?alt=media"


class Parts(AsyncByteStream, CancellationSafeStream):
    def __init__(
        self,
        raw: bytes,
        *,
        advances: int = 2,
        on_eof: Callable[[], Awaitable[None]] | None = None,
        on_close: Callable[[], Awaitable[None]] | None = None,
    ):
        self.raw, self.advances = raw, advances
        self.on_eof, self.on_close = on_eof, on_close
        self.reads = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.reads += 1
        yield self.raw
        for _ in range(self.advances - 2):
            self.reads += 1
            yield b""
        self.reads += 1
        if self.on_eof is not None:
            await self.on_eof()

    async def aclose(self) -> None:
        self.closed = True
        if self.on_close is not None:
            await self.on_close()


class ConfiguredMedia(Parts):
    def __init__(self, raw: bytes, *, interrupt_at: int | None, first_delay: float):
        super().__init__(raw)
        self.interrupt_at = interrupt_at
        self.first_delay = first_delay

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for offset in range(0, len(self.raw), 16_384):
            yield self.raw[offset : offset + 16_384]
            if offset == 0 and self.first_delay:
                await asyncio.sleep(self.first_delay)
            if self.interrupt_at is not None and offset + 16_384 >= self.interrupt_at:
                os._exit(73)


class Service:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "service.sqlite"
        self.scenario = "mixed"
        self.override: Callable[[str, bytes], Response | None] | None = None
        self.override_shard: Callable[[int, str, bytes], Response | None] | None = None
        self.raw_result: bytes | None = None
        self.shard_results: dict[int, bytes] = {}
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS calls(seq INTEGER PRIMARY KEY, slot INTEGER, stage TEXT)"
            )
            database.execute(
                "CREATE TABLE IF NOT EXISTS state(name TEXT PRIMARY KEY, value TEXT)"
            )

    def set(self, name: str, value: object, slot: int = 0) -> None:
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute(
                "INSERT OR REPLACE INTO state VALUES (?,?)",
                (f"{slot}:{name}", json.dumps(value)),
            )

    def get(self, name: str, slot: int = 0) -> Any:
        with closing(sqlite3.connect(self.path)) as database:
            row = database.execute(
                "SELECT value FROM state WHERE name=?", (f"{slot}:{name}",)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def calls(self, slot: int | None = None) -> list[str]:
        with closing(sqlite3.connect(self.path)) as database:
            return [
                row[0]
                for row in database.execute(
                    "SELECT stage FROM calls WHERE (? IS NULL OR slot=?) ORDER BY seq",
                    (slot, slot),
                )
            ]

    def results(self, slot: int = 0) -> bytes:
        keys = self.get("keys", slot)
        if self.get("all_terminal_failures", slot):
            return b"".join(
                json.dumps({"key": key, "status": {"code": 13}}).encode() + b"\n"
                for key in reversed(keys)
            )
        if self.get("pairwise"):
            assessed = {"winner_id": "essay_01"}
        else:
            size = self.get("study_explanation_size") or 0
            explanation = {"explanation": "Supporting detail. " * size} if size else {}
            assessed = {
                "scores": [
                    {"trait_id": trait, "category_label": label, **explanation}
                    for trait, label in (("01", "top"), ("02", "001"))
                ]
            }
        success = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "role": "model",
                        "parts": [{"text": json.dumps(assessed)}],
                    },
                }
            ],
            "modelVersion": "different-synthetic-serving-version",
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
        }
        if self.scenario == "four":
            values = [
                {"key": key, "status": {"code": 1}} for key in (*reversed(keys), *keys)
            ]
            encoded = b"".join(
                json.dumps(value, separators=(",", ":")).encode() + b"\n"
                for value in values
            )
            return encoded[:-1].ljust(399) + b"\n"
        terminal_failures = self.get("study_failure_count", slot) or 0
        failure_code = self.get("study_failure_code", slot) or 13
        rows = [
            {"key": key, "status": {"code": failure_code}}
            if index < terminal_failures
            else {"key": key, "response": success}
            for index, key in enumerate(reversed(keys))
        ]
        if (
            self.scenario == "mixed"
            and len(rows) > 1
            and not self.get("study_pure_success")
        ):
            rows[-1].pop("response")
            rows[-1]["status"] = {"code": 13, "message": PRIVATE}
        return b"".join(json.dumps(row).encode() + b"\n" for row in rows)

    async def request(self, request: Request) -> Response:
        url = str(request.url)
        model = self.get("model") or MODEL
        slots = range(self.get("shards") or 1)
        if url == ORIGIN + "/v1beta/cachedContents":
            assert request.method == "POST" and self.get("named_cache")
            raw = json.loads(request.content)
            assert list(raw) == ["model", "ttl", "contents"] and raw["model"] == model
            with closing(sqlite3.connect(self.path)) as database, database:
                database.execute("INSERT INTO calls(slot,stage) VALUES (0,'cache')")
            if self.get("configured_cut") == "lost_cache":
                os._exit(73)
            created = datetime.now(UTC).replace(microsecond=0)
            expires = created + timedelta(seconds=int(raw["ttl"].removesuffix("s")))
            name = "cachedContents/Synthetic_Cache_" + str(self.calls().count("cache"))
            self.set(name, raw)
            return Response(
                200,
                stream=Parts(
                    json.dumps(
                        {
                            "name": name,
                            "model": model,
                            "createTime": created.isoformat().replace("+00:00", "Z"),
                            "expireTime": expires.isoformat().replace("+00:00", "Z"),
                            "usageMetadata": {"totalTokenCount": 4096},
                        }
                    ).encode()
                ),
            )
        if url == ORIGIN + "/upload/v1beta/files":
            stage, slot = "start", self.calls().count("start")
            assert slot in slots
        elif url == ORIGIN + "/v1beta/" + model + ":batchGenerateContent":
            stage = "create"
            supplied_file = json.loads(request.content)["batch"]["inputConfig"][
                "fileName"
            ]
            slot = next(i for i in slots if supplied_file == shard_resource(INPUT, i))
        else:
            routes = {
                resource: (stage, slot)
                for slot in slots
                for resource, stage in (
                    (shard_resource(SESSION, slot), "finalize"),
                    (ORIGIN + "/v1beta/" + shard_resource(INPUT, slot), "input"),
                    (ORIGIN + "/v1beta/" + shard_resource(JOB, slot), "job"),
                    (ORIGIN + "/v1beta/" + shard_resource(OUTPUT, slot), "file"),
                    (
                        ORIGIN
                        + "/v1beta/"
                        + shard_resource(OUTPUT, slot)
                        + ":download?alt=media",
                        "media",
                    ),
                )
            }
            assert url in routes
            stage, slot = routes[url]
        input_name, job_name, output_name = (
            shard_resource(resource, slot) for resource in (INPUT, JOB, OUTPUT)
        )
        assert request.method == (
            "POST" if stage in ("start", "finalize", "create") else "GET"
        )
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute(
                "INSERT INTO calls(slot,stage) VALUES (?,?)", (slot, stage)
            )
        headers = {"x-request-id": "req_gemini_fixture"}
        body = b""
        if stage == "start":
            assert self.calls(slot).count("start") == 1
            assert (
                request.headers["x-goog-upload-header-content-type"]
                == "application/jsonl"
            )
            assert request.headers["x-goog-upload-command"] == "start"
            self.set(
                "size",
                int(request.headers["x-goog-upload-header-content-length"]),
                slot,
            )
            headers["x-goog-upload-url"] = shard_resource(SESSION, slot)
        elif stage == "finalize":
            assert self.calls(slot).count("finalize") == 1
            assert request.headers["x-goog-upload-command"] == "upload, finalize"
            assert request.headers["x-goog-upload-offset"] == "0"
            raw = await request.aread()
            assert len(raw) == self.get("size", slot) and raw.endswith(b"\n")
            rows = [json.loads(line) for line in raw.splitlines()]
            assert all(set(row) == {"key", "request"} for row in rows)
            if self.get("named_cache"):
                self.set("named_rows", rows, slot)
            expected_prompt = self.get("native_prompt_prefix", slot)
            if expected_prompt is not None:
                for row in rows:
                    request_body = row["request"]
                    generation = request_body["generationConfig"]
                    assert generation["responseMimeType"] == "application/json"
                    assert "responseJsonSchema" in generation
                    assert generation["maxOutputTokens"] == 2048
                    assert request_body["contents"][0]["parts"][0]["text"].startswith(
                        expected_prompt
                    )
            self.set("keys", [row["key"] for row in rows], slot)
            self.set(
                "digest", b64encode(sha256(raw).hexdigest().encode()).decode(), slot
            )
            headers["x-goog-upload-status"] = "final"
            body = json.dumps({"file": {"name": input_name}}).encode()
        elif stage == "input":
            assert self.get("digest", slot) is not None
            body = json.dumps(
                {
                    "name": input_name,
                    "source": "UPLOADED",
                    "sizeBytes": str(self.get("size", slot)),
                    "sha256Hash": self.get("digest", slot),
                }
            ).encode()
        elif stage == "create":
            assert self.calls(slot).count("create") == 1
            assert json.loads(request.content) == {
                "batch": {"inputConfig": {"fileName": input_name}}
            }
            body = json.dumps(
                {"name": job_name, "metadata": {"state": "BATCH_STATE_PENDING"}}
            ).encode()
        else:
            assert self.calls(slot).count("create") == 1
            result = self.shard_results.get(slot, self.raw_result)
            if result is None:
                stored = self.get("result", slot)
                result = (
                    stored.encode("utf-8") if stored is not None else self.results(slot)
                )
            if stage == "job":
                pending = self.get("hold_job", slot) is True
                terminal = (
                    self.get("study_terminal_state", slot) or "BATCH_STATE_SUCCEEDED"
                )
                body = json.dumps(
                    {
                        "name": job_name,
                        "done": not pending,
                        **(
                            {}
                            if pending
                            else {"response": {"responsesFile": output_name}}
                            if terminal == "BATCH_STATE_SUCCEEDED"
                            else {"error": {"code": 1}}
                        ),
                        "metadata": {
                            "model": model,
                            "state": "BATCH_STATE_RUNNING" if pending else terminal,
                            "inputConfig": {"fileName": input_name},
                            **(
                                {}
                                if pending or terminal != "BATCH_STATE_SUCCEEDED"
                                else {"output": {"responsesFile": output_name}}
                            ),
                            "batchStats": {
                                "requestCount": str(len(self.get("keys", slot)))
                            },
                        },
                    }
                ).encode()
            elif stage == "file":
                declared = self.get("declared_result_size", slot)
                digest = self.get("result_checksum", slot)
                expiry = self.get("result_expiration_time", slot)
                body = json.dumps(
                    {
                        "name": output_name,
                        "source": "GENERATED",
                        **({"expirationTime": expiry} if expiry is not None else {}),
                        **(
                            {
                                "sha256Hash": b64encode(
                                    sha256(
                                        result if digest == "body" else b"wrong-result"
                                    ).digest()
                                ).decode()
                            }
                            if digest
                            else {}
                        ),
                        **(
                            {}
                            if self.get("omit_result_size", slot)
                            else {
                                "sizeBytes": str(
                                    len(result) if declared is None else declared
                                )
                            }
                        ),
                    }
                ).encode()
            else:
                body = result
        if self.override_shard is not None:
            supplied = self.override_shard(slot, stage, body)
            if supplied is not None:
                return supplied
        if self.override is not None:
            supplied = self.override(stage, body)
            if supplied is not None:
                return supplied
        stream = (
            ConfiguredMedia(
                body,
                first_delay=self.get("configured_media_delay") or 0,
                interrupt_at=(
                    self.get("configured_media_cut_bytes") or 32_768
                    if self.get("configured_cut") == "media"
                    else None
                ),
            )
            if stage == "media" and self.get("configured_media_chunks")
            else Parts(body)
        )
        return Response(200, headers=headers, stream=stream)


def shard_resource(name: str, slot: int) -> str:
    return name if slot == 0 else f"{name}_{slot}"


async def developer_exchange(service: Service, key: str, request: Request) -> Response:
    # The terminal fixture ledger counts physical dispatches independently.
    url = str(request.url)
    assert url.startswith(HOST + "/")
    assert request.headers.get_list("x-goog-api-key") == [key]
    assert "authorization" not in request.headers
    if url == HOST + "/v1beta/cachedContents":
        assert not request.url.params
        return await service.request(
            Request(
                request.method,
                ORIGIN + "/v1beta/cachedContents",
                content=request.content,
            )
        )
    assert request.headers.get_list("accept-encoding") == ["identity"]
    assert not {"project", "workspace", "key"} & set(request.url.params)
    assert not {"x-goog-user-project", "x-goog-project", "x-goog-workspace"} & set(
        request.headers
    )
    slots = range(service.get("shards") or 1)
    uploads = {
        UPLOAD.replace(SESSION_ID, shard_resource(SESSION_ID, slot)): shard_resource(
            SESSION, slot
        )
        for slot in slots
    }
    path = uploads.get(url, ORIGIN + url.removeprefix(HOST))
    media = ":download" in url
    if media:
        assert url in {
            MEDIA.replace(OUTPUT, shard_resource(OUTPUT, slot)) for slot in slots
        }
        path = path.replace("/download/v1beta/", "/v1beta/", 1)
    response = await service.request(
        Request(request.method, path, headers=request.headers, content=request.content)
    )
    upload_session = response.headers.get("x-goog-upload-url")
    if upload_session is not None:
        response.headers["x-goog-upload-url"] = next(
            (wire for wire, local in uploads.items() if local == upload_session),
            upload_session,
        )
    if (
        media
        and "content-length" not in response.headers
        and "connection" not in response.headers
    ):
        response.headers["Transfer-Encoding"] = "chunked"
    assert isinstance(response.stream, AsyncByteStream)
    response.stream = AsyncResponseStream(response.stream)
    return response


@contextmanager
def installed(
    service: Service, *, developer_wire: bool = False, configured: bool = False
) -> Generator[None]:
    async def developer_request(request: Request) -> Response:
        if configured:
            service.set(
                "configured_dispatches", (service.get("configured_dispatches") or 0) + 1
            )
        result = await developer_exchange(
            service, CONFIGURED_KEY if configured else FIXTURE_KEY, request
        )
        if (
            configured
            and service.get("configured_cut") == "lost_create"
            and (service.calls()[-1] == "create")
        ):
            os._exit(73)
        return result

    def configured_transport(**kwargs: object) -> MockTransport:
        assert kwargs.get("trust_env") is False and kwargs.get("retries") == 0
        return MockTransport(developer_request)

    checkpoint = BatchSession.checkpoint

    def configured_checkpoint(
        session: BatchSession, stage: str, identity: str = ""
    ) -> None:
        cut = service.get("configured_cut")
        if (
            stage == "after_batch_operation_receipt"
            and cut == service.calls()[-1]
            or stage == "after_batch_member_receipt"
            and cut == "member_receipt"
            or stage == "after_gemini_study_media"
            and cut == "study_media"
            or stage == "after_gemini_retry_shard"
            and cut == "retry_shard"
        ):
            os._exit(73)
        checkpoint(session, stage, identity)

    def adapter(context: GeminiBatchExecutionContextV1) -> GeminiBatchAdapter:
        handler = developer_request if developer_wire else service.request
        return GeminiBatchAdapter(
            context, transport=MockTransport(handler), developer_wire=developer_wire
        )

    def denied(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("Gemini Batch fixture attempted external I/O")

    original_connect = socket.socket.connect
    pair_code = getattr(socket.socketpair, "__code__", None)

    def connect(sock: socket.socket, address: object) -> None:
        caller = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
        listener = caller.f_locals.get("lsock")
        if (
            platform.system() != "Windows"
            or caller.f_code is not pair_code
            or caller.f_locals.get("csock") is not sock
            or not isinstance(listener, socket.socket)
            or listener.family != socket.AF_INET
            or not isinstance(address, tuple)
            or address != listener.getsockname()
            or listener.getsockname()[0] != "127.0.0.1"
        ):
            denied()
            return
        original_connect(sock, cast(tuple[object, ...], address))

    with (
        ExitStack() as stack,
        patch.object(socket, "getaddrinfo", denied),
        patch.object(socket, "create_connection", denied),
        patch.object(socket.socket, "connect", connect),
        patch.object(socket.socket, "connect_ex", denied),
    ):
        if not service.get("study_prepare"):
            prepare = native_batch._prepare_batch  # pyright: ignore[reportPrivateUsage]

            def prepare_historical(*args: Any, **kwargs: Any) -> Any:
                return prepare(*args, **kwargs, _legacy_gemini_fixture=True)

            stack.enter_context(
                patch.object(native_batch, "_prepare_batch", prepare_historical)
            )
        if configured:
            stack.enter_context(
                patch.object(httpx2, "AsyncHTTPTransport", configured_transport)
            )
            if service.get("study_retry_qualification"):
                from judgmentllm.execution import _gemini_batch_retry_evidence

                def synthetic_retry(backend: str) -> None:
                    assert backend == "developer"

                stack.enter_context(
                    patch.object(
                        _gemini_batch_retry_evidence,
                        "require_gemini_retry_qualification",
                        synthetic_retry,
                    )
                )
            if service.get("configured_cut") in (
                "finalize",
                "create",
                "member_receipt",
                "study_media",
                "retry_shard",
            ):
                stack.enter_context(
                    patch.object(BatchSession, "checkpoint", configured_checkpoint)
                )
        else:
            stack.enter_context(
                patch.object(native_batch, "_admit_gemini_fixture", adapter)
            )
        yield


def write_case(
    directory: Path, *, capture: str = "full", pairwise: bool = False, count: int = 2
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "responses.jsonl"
    source.write_text(
        "".join(
            json.dumps({"item_id": f"{i:03}", "text": f"Synthetic response {i}"}) + "\n"
            for i in range(1, count + 1)
        ),
        encoding="utf-8",
    )
    config: dict[str, object] = dict(
        schema_version=3,
        task_kind="pairwise" if pairwise else "rubric",
        provider="gemini",
        endpoint="models.generate_content",
        model="synthetic-batch",
        input=str(source),
        capture=capture,
        prompt={"structured_output": "text"},
        execution={
            "mode": "batch_native",
            "grouping": "independent" if pairwise else "grouped",
        },
    )
    if pairwise:
        pairs = directory / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(
                    dict(
                        pair_id="01",
                        pair_uid=uid,
                        left_item_id="001",
                        right_item_id="002",
                        trait_id="01",
                        presented_order=order,
                    )
                )
                + "\n"
                for uid, order in (("01", ["001", "002"]), ("02", ["002", "001"]))
            ),
            encoding="utf-8",
        )
        config.update(
            pairs=str(pairs),
            criteria=[dict(trait_id="01", name="Quality", description="Compare")],
        )
    else:
        config["rubric"] = dict(
            rubric_id="01",
            name="Synthetic",
            traits=[
                dict(
                    trait_id=trait,
                    name=trait,
                    description="Assess",
                    levels=[
                        dict(label=label, numeric_value=value)
                        for label, value in (("001", 1), ("middle", 2), ("top", 7))
                    ],
                )
                for trait in ("01", "02")
            ],
        )
    path = directory / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(directory)
    service.set("pairwise", pairwise)
    service.set("shards", (count + 15) // 16)
    return path


def create(root: Path) -> None:
    write_case(root / "gemini-batch-grouped-full")
    write_case(root / "gemini-batch-pair-minimal", capture="minimal", pairwise=True)


def verify_older_reader(root: Path, checkout: Path) -> None:
    """Exercise the genuine #94 reader from a clean baseline checkout."""
    from judgmentllm.persistence.models import RunRecord
    from judgmentllm.persistence.repository import Repository

    identity = subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "-C",
            str(checkout),
            "rev-parse",
            "HEAD",
            "HEAD^{tree}",
        ],
        text=True,
    ).splitlines()
    assert identity == [
        "81e3909941486e8cb76510f2072d4be7623dcbf8",
        "a9fc0ad3b84aaced65e77402f8cbb3323650c8d8",
    ]
    assert not subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(checkout), "status", "--porcelain"],
    )
    root = root.resolve()
    config = write_case(root)
    store = root / "store"
    native_batch.prepare_batch(config, store=store, run_id="sealed", enable_remote=True)
    legacy = root / "legacy"
    native_batch.prepare_batch(config, store=legacy, run_id="v15")
    context = GeminiBatchExecutionContextV1(model="synthetic-batch")
    with Repository(store) as repository:
        repository.create_run(
            RunRecord(
                run_id="marker",
                provider="gemini",
                endpoint=context.endpoint,
                model=context.model,
                capture="full",
                task_kind="rubric",
            ),
            _gemini_batch_execution=context,
        )
    code = """
import socket
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from judgmentllm import lifecycle, native_batch, preparation
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.repository import Repository
for module in (lifecycle, native_batch, preparation):
    assert Path(module.__file__).resolve().is_relative_to(sys.argv[1])

def denied(*args, **kwargs):
    raise AssertionError("the #94 reader reached a writer or transport")

with (
    patch.object(Repository, "__init__", denied),
    patch.object(lifecycle, "_execution_adapter", denied),
    patch.object(socket, "getaddrinfo", denied),
    patch.object(socket, "create_connection", denied),
):
    with preparation.open_prepared_run("v15", store=sys.argv[3]) as prepared:
        assert prepared.manifest.schema_version == 15
    assert native_batch.get_batch_status("v15", store=sys.argv[3]).outcome == "ok"
    for run in ("sealed", "marker"):
        for control in (
            preparation.open_prepared_run, native_batch.get_batch_status,
            lifecycle.cancel_run, lifecycle.resume_run, native_batch.cancel_batch,
        ):
            try:
                control(run, store=sys.argv[2])
            except (LifecycleError, preparation.PreparationError):
                continue
            raise AssertionError("the #94 reader admitted a V16 run")
"""
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP"}
    }
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(checkout.resolve() / "src"),
            str(store),
            str(legacy),
        ],
        cwd=root,
        env=environment,
        check=True,
        timeout=30,
    )


def main() -> None:
    command, directory, *arguments = sys.argv[1:]
    root = Path(directory)
    if command == "older":
        verify_older_reader(root, Path(arguments[0]))
        return
    service = Service(root)
    with installed(
        service,
        developer_wire=service.get("developer_wire") is True,
        configured=command == "configured-cli",
    ):
        if command in ("cli", "configured-cli"):
            console, *options = arguments
            sys.argv = [console, *options]
            runpy.run_path(console, run_name="__main__")
        elif command == "cut":
            verb, checkpoint = arguments
            boundary, _, stage_required = checkpoint.partition(":")

            def fault(stage: str, _identity: str) -> None:
                if stage == boundary and (
                    not stage_required or stage_required in service.calls()
                ):
                    os._exit(73)

            operation = {
                "submit": native_batch.asubmit_batch,
                "collect": native_batch.acollect_batch,
            }[verb]
            asyncio.run(operation("001", store=root / "store", _fault=fault))
            raise AssertionError("Gemini Batch process cut was not reached")
        else:
            raise SystemExit("Unsupported synthetic fixture command")


if __name__ == "__main__":
    main()
