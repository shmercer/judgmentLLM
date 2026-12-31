"""Synthetic SDK injection/inputs for the installed R CLI gate; no lifecycle calls.

R initiates every command. The dedicated CLI process runs its installed console
with actual SDK MockTransport and a synthetic resolver; no HTTP server or public
transport/configuration escape hatch is introduced.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import runpy
import socket
import sqlite3
import sys
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, tzinfo
from email.parser import BytesParser
from email.policy import default
from inspect import currentframe
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Protocol
from unittest.mock import patch

import httpx2

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.project_runs import resolve


def envelope(endpoint: str, output: str) -> dict[str, Any]:
    if endpoint == "responses":
        return {
            "id": "resp_offline",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "synthetic-reported-model",
            "output": [
                {
                    "id": "msg_offline",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": output, "annotations": []}
                    ],
                }
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
                "input_tokens_details": {"cached_tokens": 3},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
    return {
        "id": "chatcmpl_offline",
        "object": "chat.completion",
        "created": 1,
        "model": "synthetic-reported-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": output, "refusal": None},
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


class Service:
    """Provider-owned SQLite ledger; never derived from client submission state."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.advance_content_clock: Callable[[int], None] | None = None
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS files(id TEXT PRIMARY KEY,purpose TEXT,filename TEXT,body BLOB,declared INTEGER);
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,body TEXT);
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,method TEXT,path TEXT);
                CREATE TABLE IF NOT EXISTS reads(file TEXT,byte_count INTEGER);
                CREATE TABLE IF NOT EXISTS outputs(member TEXT PRIMARY KEY,text TEXT);
                CREATE TABLE IF NOT EXISTS controls(name TEXT PRIMARY KEY,value TEXT);
            """)

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def set(self, name: Any, value: Any) -> Any:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO controls VALUES (?,?)",
                (name, json.dumps(value)),
            )

    def get(self, name: Any, default: Any = None) -> Any:
        with self.connect() as db:
            row = db.execute(
                "SELECT value FROM controls WHERE name=?", (name,)
            ).fetchone()
        return default if row is None else json.loads(row[0])

    def record(self, method: str, path: str) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO events(method,path) VALUES (?,?)", (method, path))

    def configure(
        self,
        store: Any,
        spec: Any,
        *,
        padding: Any = 0,
        explanation_sample: str | None = None,
    ) -> Any:
        sample = explanation_sample or "x"
        explanation = (
            "Synthetic café " + (sample * (padding // len(sample) + 1))[:padding]
        )
        with (
            status_repository(resolve(Path(store), "001")) as repo,
            self.connect() as db,
        ):
            for key, attempt in repo.connection.execute(
                "SELECT member_key,attempt_id FROM batch_prepared_members ORDER BY position"
            ):
                tasks = [
                    repo.get_task("001", task)
                    for task in repo.attempt_task_ids("001", attempt)
                ]
                scores = [
                    {
                        "trait_id": task.trait_id,
                        "category_label": next(
                            t for t in spec.rubric.traits if t.trait_id == task.trait_id
                        )
                        .levels[0]
                        .label,
                    }
                    for task in tasks
                    if spec.task_kind == "rubric"
                ]
                if spec.execution.explanations:
                    for score in scores:
                        score["explanation"] = explanation
                output = (
                    {"winner_id": "essay_01"}
                    if spec.task_kind == "pairwise"
                    else {"scores": scores}
                )
                db.execute(
                    "INSERT OR REPLACE INTO outputs VALUES (?,?)",
                    (key, json.dumps(output, ensure_ascii=False)),
                )

    def events(self) -> Any:
        with self.connect() as db:
            return db.execute("SELECT method,path FROM events ORDER BY seq").fetchall()

    def file(self, file_id: Any, *, body: Any = None, declared: Any = None) -> Any:
        with self.connect() as db:
            if body is not None:
                db.execute("UPDATE files SET body=? WHERE id=?", (body, file_id))
            if declared is not None:
                db.execute(
                    "UPDATE files SET declared=? WHERE id=?", (declared, file_id)
                )
            return db.execute(
                "SELECT body,declared FROM files WHERE id=?", (file_id,)
            ).fetchone()

    async def stream_upload(self, request: Any) -> Any:
        """Record an installed SDK upload without materializing its multipart body."""
        assert request.headers.get_list("authorization") == [
            "Bearer synthetic-batch-key"
        ]
        assert "openai-project" not in request.headers
        assert "openai-organization" not in request.headers
        boundary = request.headers["content-type"].split("boundary=", 1)[1].encode()
        suffix = b"\r\n--" + boundary + b"--\r\n"
        marker = re.compile(
            rb'Content-Disposition: form-data; name="file"; filename="([^"\r\n]+)"'
            rb"\r\nContent-Type: application/jsonl\r\n\r\n"
        )
        chunks = request.stream.__aiter__()
        head = b""
        match = None
        while match is None:
            head += await anext(chunks)
            assert len(head) <= 65_536 + 16_384
            match = marker.search(head)
        filename = match[1].decode("ascii")
        declared = int(request.headers["content-length"]) - match.end() - len(suffix)
        assert declared > 0
        remaining = declared
        trailer = bytearray()
        with self.connect() as db:
            db.execute("INSERT INTO events(method,path) VALUES ('POST','/v1/files')")
            number = (
                db.execute(
                    "SELECT count(*) FROM files WHERE purpose='batch'"
                ).fetchone()[0]
                + 1
            )
            file_id = f"file-input_{number}"
            row = db.execute(
                "INSERT INTO files VALUES (?,?,?,zeroblob(?),?)",
                (file_id, "batch", filename, declared, declared),
            ).lastrowid
            assert row is not None
            with db.blobopen("files", "body", row) as output:

                def write(chunk: bytes) -> None:
                    nonlocal remaining
                    length = min(remaining, len(chunk))
                    output.write(chunk[:length])
                    remaining -= length
                    trailer.extend(chunk[length:])
                    assert len(trailer) <= len(suffix)

                write(head[match.end() :])
                async for chunk in chunks:
                    write(chunk)
            assert remaining == 0 and trailer == suffix
        if self.get("lose_upload_ack"):
            raise OSError("synthetic lost upload acknowledgment")
        return httpx2.Response(
            200,
            json=dict(
                id=file_id,
                object="file",
                filename=filename,
                purpose="batch",
                bytes=declared,
                created_at=1,
            ),
        )

    @staticmethod
    def input_members(db: sqlite3.Connection, file_id: str) -> Generator[str]:
        row = db.execute("SELECT rowid FROM files WHERE id=?", (file_id,)).fetchone()
        with db.blobopen("files", "body", row[0], readonly=True) as source:
            pending = b""
            for chunk in iter(lambda: source.read(65_536), b""):
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    yield json.loads(line)["custom_id"]
            assert not pending

    def request(self, request: Any) -> Any:
        path = request.url.path
        if os.environ.get("JUDGMENTLLM_TEST_OPENAI_STUDY") == "1":
            assert request.headers.get_list("openai-project") == []
            assert request.headers.get_list("openai-organization") == []
            assert request.headers.get_list("authorization") == [
                "Bearer synthetic-batch-key"
            ]
        with self.connect() as db:
            db.execute(
                "INSERT INTO events(method,path) VALUES (?,?)", (request.method, path)
            )
        if self.get("stall_poll") and path == "/v1/batches/" + self.get("stall_poll"):
            return httpx2.Response(503, stream=httpx2.ByteStream(b"{}"))
        if request.method == "POST" and path == "/v1/files":
            message = BytesParser(policy=default).parsebytes(
                b"Content-Type: "
                + request.headers["content-type"].encode()
                + b"\r\n\r\n"
                + request.content
            )
            part = next(
                p
                for p in message.iter_parts()
                if p.get_param("name", header="content-disposition") == "file"
            )
            body = part.get_payload(decode=True)
            with self.connect() as db:
                file_id = "file-input_" + str(
                    db.execute(
                        "SELECT count(*) FROM files WHERE purpose='batch'"
                    ).fetchone()[0]
                    + 1
                )
                db.execute(
                    "INSERT INTO files VALUES (?,?,?,?,?)",
                    (file_id, "batch", part.get_filename(), body, len(body)),
                )
            response = dict(
                id=file_id,
                object="file",
                filename=part.get_filename(),
                purpose="batch",
                bytes=len(body),
                created_at=1,
            )
            if self.get("lose_upload_ack"):
                raise OSError("synthetic lost upload acknowledgment")
        elif request.method == "POST" and path == "/v1/batches":
            if self.get("reject_create_for_capacity"):
                return httpx2.Response(
                    429, json={"error": {"code": "rate_limit_exceeded"}}
                )
            values = json.loads(request.content)
            initial_status = self.get("initial_status", "completed")
            all_expired = self.get("all_members_expire", False)
            assert not all_expired or initial_status == "expired"
            with self.connect() as db:
                ordinal = db.execute("SELECT count(*) FROM jobs").fetchone()[0] + 1
                job_id = "batch_" + str(ordinal)
                members = list(self.input_members(db, values["input_file_id"]))

                def result_rows() -> Generator[bytes]:
                    for member in reversed(members):
                        if all_expired:
                            yield (
                                json.dumps(
                                    {
                                        "custom_id": member,
                                        "response": None,
                                        "error": {
                                            "code": "batch_expired",
                                            "message": "synthetic provider expiration",
                                        },
                                    },
                                    separators=(",", ":"),
                                ).encode()
                                + b"\n"
                            )
                            continue
                        text = db.execute(
                            "SELECT text FROM outputs WHERE member=?",
                            (member,),
                        ).fetchone()[0]
                        yield (
                            json.dumps(
                                {
                                    "id": "batch_req_" + member,
                                    "custom_id": member,
                                    "response": {
                                        "status_code": 200,
                                        "request_id": "req_offline",
                                        "body": envelope(
                                            "responses"
                                            if values["endpoint"] == "/v1/responses"
                                            else "chat.completions",
                                            text,
                                        ),
                                    },
                                    "error": None,
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode()
                            + b"\n"
                        )

                result_bytes = sum(len(record) for record in result_rows())
                output_id = None if all_expired else f"file-output_{ordinal}"
                error_id = f"file-error_{ordinal}"
                result_row = db.execute(
                    "INSERT INTO files VALUES (?,?,?,zeroblob(?),?)",
                    (
                        error_id if all_expired else output_id,
                        "batch_output",
                        "error.jsonl" if all_expired else "output.jsonl",
                        result_bytes,
                        result_bytes,
                    ),
                ).lastrowid
                assert result_row is not None
                with db.blobopen("files", "body", result_row) as result:
                    for record in result_rows():
                        result.write(record)
                if not all_expired:
                    db.execute(
                        "INSERT INTO files VALUES (?,?,?,?,?)",
                        (error_id, "batch_output", "error.jsonl", b"", 0),
                    )
                response = dict(
                    id=job_id,
                    object="batch",
                    endpoint=values["endpoint"],
                    input_file_id=values["input_file_id"],
                    metadata=values["metadata"],
                    status=initial_status,
                    output_file_id=output_id,
                    error_file_id=error_id,
                )
                db.execute(
                    "INSERT INTO jobs VALUES (?,?)", (job_id, json.dumps(response))
                )
            if self.get("lose_create_ack"):
                raise OSError("synthetic lost create acknowledgment")
        elif path.startswith("/v1/batches/"):
            job_id = path.split("/")[3]
            with self.connect() as db:
                response = json.loads(
                    db.execute(
                        "SELECT body FROM jobs WHERE id=?", (job_id,)
                    ).fetchone()[0]
                )
                if path.endswith("/cancel"):
                    response["status"] = "cancelled"
                    db.execute(
                        "UPDATE jobs SET body=? WHERE id=?",
                        (json.dumps(response), job_id),
                    )
            if path.endswith("/cancel") and self.get("lose_cancel_ack"):
                raise OSError("synthetic lost cancel acknowledgment")
        elif path == "/v1/batches":
            with self.connect() as db:
                response = {
                    "data": [
                        json.loads(r[0]) for r in db.execute("SELECT body FROM jobs")
                    ],
                    "has_more": self.get("incomplete_batch_listing", False),
                    "object": "list",
                }
        elif path == "/v1/files":
            with self.connect() as db:
                response = {
                    "data": [
                        dict(id=r[0], purpose=r[1], filename=r[2], bytes=r[3])
                        for r in db.execute(
                            "SELECT id,purpose,filename,declared FROM files WHERE purpose='batch'"
                        )
                    ],
                    "has_more": False,
                    "object": "list",
                }
        else:
            file_id = path.split("/")[3]
            with self.connect() as db:
                row = db.execute(
                    "SELECT purpose,filename,rowid,declared,length(body) FROM files WHERE id=?",
                    (file_id,),
                ).fetchone()
            if path.endswith("/content"):
                if self.get("stall_content") == file_id:
                    return httpx2.Response(503, stream=httpx2.ByteStream(b"{}"))
                assert "range" not in request.headers
                service = self
                file_row = row[2]
                actual_bytes = row[4]

                class Content(httpx2.AsyncByteStream):
                    async def __aiter__(self) -> AsyncIterator[bytes]:
                        step = service.get("fragment_bytes", 65_536)
                        for offset in range(0, actual_bytes, step):
                            await asyncio.sleep(service.get("content_delay", 0))
                            with service.connect() as db:
                                with db.blobopen(
                                    "files", "body", file_row, readonly=True
                                ) as file:
                                    file.seek(offset)
                                    chunk = file.read(step)
                                db.execute(
                                    "INSERT INTO reads VALUES (?,?)",
                                    (file_id, len(chunk)),
                                )
                            if service.advance_content_clock is not None:
                                service.advance_content_clock(len(chunk))
                            yield chunk
                        if service.get("eof_delay_file") == file_id:
                            await asyncio.sleep(service.get("eof_delay", 0))

                return httpx2.Response(
                    200,
                    stream=Content(),
                    headers={"content-type": "application/octet-stream"},
                )
            response = dict(
                id=file_id,
                object="file",
                purpose=row[0],
                filename=row[1],
                bytes=row[3],
                created_at=1,
            )
            if row[0] == "batch_output" and (expiry := self.get("result_expires_at")):
                response["expires_at"] = expiry
        return httpx2.Response(
            200,
            stream=httpx2.ByteStream(
                json.dumps(response, separators=(",", ":")).encode()
            ),
            headers={"content-type": "application/json"},
        )


def install(monkeypatch: Any, service: Any) -> Any:

    from judgmentllm.providers import openai_batch

    original = openai_batch.OpenAIBatchAdapter.__init__

    class StreamingTransport(httpx2.MockTransport):
        async def handle_async_request(self, request: Any) -> Any:
            if (
                request.method == "POST"
                and request.url.path == "/v1/files"
                and service.get("stream_uploads")
            ):
                return await service.stream_upload(request)
            return await super().handle_async_request(request)

    def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["http_transport"] = StreamingTransport(service.request)
        original(self, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("external network is forbidden")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "")

    def credentials(_provider: str) -> Any:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(openai_batch, "_resolve_credentials", credentials)
    monkeypatch.setattr(openai_batch.OpenAIBatchAdapter, "__init__", initialize)


class KeyringLedger(Protocol):
    def get(self, name: str, default: Any = None) -> Any: ...

    def record(self, method: str, path: str) -> None: ...


@contextmanager
def synthetic_keyring(
    service: KeyringLedger,
    deadline: float,
    *,
    provider: str = "openai",
    key: bytes = b"synthetic-batch-key",
    replacement: bytes = b"synthetic-replacement-key",
) -> Generator[Any]:
    """Stand in for the bounded D-Bus connection, using the real Item client."""
    from jeepney import HeaderFields, MessageType  # pyright: ignore[reportMissingTypeStubs]
    from secretstorage.dhcrypto import Session  # pyright: ignore[reportMissingTypeStubs]
    from secretstorage.util import format_secret  # pyright: ignore[reportMissingTypeStubs]

    case = service.get("keyring_case", "original")
    owner = ":1.8" if case == "new_owner" else ":1.7"
    item = "/org/freedesktop/secrets/collection/offline/item"
    service_path = "/org/freedesktop/secrets"
    session = Session()
    session.object_path = service_path + "/session/offline"
    opened = False

    class Connection:
        def send_and_get_reply(self, message: Any, *, timeout: float) -> Any:
            nonlocal opened
            assert deadline > 0 and 0 < timeout <= 10
            fields = message.header.fields
            method = fields[HeaderFields.member]
            destination = fields[HeaderFields.destination]
            path = fields[HeaderFields.path]
            detail = message.body[1] if method == "Get" else method
            service.record("KEYRING", detail)
            if method in ("GetId", "GetNameOwner"):
                assert destination == "org.freedesktop.DBus"
                body = (
                    (("b" if case == "new_bus" else "a") * 32,)
                    if method == "GetId"
                    else (owner,)
                )
            else:
                assert destination == owner
                if method == "SearchItems":
                    assert path == service_path and message.body == (
                        {"provider": provider},
                    )
                    body = (
                        [] if case in ("missing", "locked") else [item],
                        [item] if case == "locked" else [],
                    )
                elif method == "Get":
                    assert path == item
                    if case == "missing":
                        raise OSError("synthetic missing item")
                    body = (
                        {
                            "Label": ("s", "Offline fixture"),
                            "Locked": ("b", case == "locked"),
                            "Created": ("t", 43 if case == "new_item" else 42),
                            "Attributes": (
                                "a{ss}",
                                {
                                    "provider": "other"
                                    if case == "new_selector"
                                    else provider
                                },
                            ),
                        }[detail],
                    )
                elif method == "OpenSession":
                    algorithm, (signature, public_key) = message.body
                    assert path == service_path
                    assert (algorithm, signature) == (
                        "dh-ietf1024-sha256-aes128-cbc-pkcs7",
                        "ay",
                    )
                    session.set_server_public_key(int.from_bytes(public_key, "big"))
                    opened = True
                    body = (
                        ("ay", session.my_public_key.to_bytes(128, "big")),
                        session.object_path,
                    )
                else:
                    assert method == "GetSecret" and path == item
                    assert opened and message.body == (session.object_path,)
                    secret = replacement if case == "new_key" else key
                    body = (format_secret(session, secret, "text/plain"),)
            return SimpleNamespace(
                body=body,
                header=SimpleNamespace(
                    fields={HeaderFields.sender: destination},
                    message_type=MessageType.method_return,
                ),
            )

    yield Connection()


def create(root: Path) -> None:
    for name, endpoint, capture in (
        ("openai-batch-responses-full", "responses", "full"),
        ("openai-batch-chat-minimal", "chat.completions", "minimal"),
    ):
        directory = root / name
        directory.mkdir()
        source = directory / "responses.jsonl"
        source.write_text(
            '{"item_id":"001","text":"Synthetic first"}\n{"item_id":"002","text":"Synthetic second"}\n',
            encoding="utf-8",
        )
        config: dict[str, Any] = dict(
            schema_version=3,
            task_kind="rubric" if endpoint == "responses" else "pairwise",
            provider="openai",
            endpoint=endpoint,
            model="gpt-6-luna",
            account_scope="synthetic-account",
            capture=capture,
            input=str(source),
            execution={
                "mode": "batch_native",
                "cache_policy": "off",
                "grouping": "grouped" if endpoint == "responses" else "independent",
            },
            prompt={"structured_output": "text"},
        )
        if endpoint == "responses":
            config["rubric"] = {
                "rubric_id": "01",
                "name": "Synthetic",
                "traits": [
                    {
                        "trait_id": trait,
                        "name": "Quality",
                        "description": "Assess",
                        "levels": [
                            {"label": "001", "numeric_value": 1},
                            {"label": "middle", "numeric_value": 2},
                            {"label": "top", "numeric_value": 7},
                        ],
                    }
                    for trait in ("01", "02")
                ],
            }
        else:
            config["criteria"] = [
                {"trait_id": "01", "name": "Quality", "description": "Compare"}
            ]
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
                    for uid, order in (("01", ["002", "001"]), ("02", ["001", "002"]))
                ),
                encoding="utf-8",
            )
            config["pairs"] = str(pairs)
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        Service(directory / "service.sqlite")


def measure_cli_resources(root: Path, command: list[str]) -> Callable[[], None]:
    """Opt-in per-process timing and sampled temporary storage for synthetic CLI tests."""
    import stat

    if os.environ.get("JUDGMENTLLM_TEST_OPENAI_RESOURCE") != "1":
        return lambda: None
    started = perf_counter()
    finished = Event()
    peak_staging = 0
    directory = root.resolve()

    def sample() -> None:
        nonlocal peak_staging
        sizes: dict[tuple[int, int], int] = {}

        def measure(path: Path) -> None:
            try:
                status = path.stat()
            except OSError:
                return
            if stat.S_ISREG(status.st_mode):
                sizes[status.st_dev, status.st_ino] = status.st_size

        for pattern in ("judgmentllm-*", "store/runs/*/.batch-export-*"):
            for temporary in directory.glob(pattern):
                for path in temporary.rglob("*"):
                    measure(path)
        # Linux may create anonymous TemporaryFiles for prepared SDK uploads.
        # Count open deleted files in this disposable run, with no double count
        # for an inode already found in a named staging directory.
        descriptors = Path("/proc/self/fd")
        if descriptors.is_dir():
            for path in descriptors.iterdir():
                try:
                    target = os.readlink(path)
                except OSError:
                    continue
                if target.startswith(str(directory) + os.sep) and (
                    target.endswith(" (deleted)")
                    or Path(target).name.startswith(".pending-")
                ):
                    measure(path)
        peak_staging = max(peak_staging, sum(sizes.values()))

    def monitor() -> None:
        while not finished.wait(0.5):
            sample()

    thread = Thread(target=monitor, daemon=True)
    thread.start()

    def record() -> None:
        if finished.is_set():
            return
        finished.set()
        thread.join()
        sample()
        try:
            import resource
        except ImportError:
            rss_bytes = None
        else:
            maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = maximum if sys.platform == "darwin" else maximum * 1024
        with (directory / "fixture-resources.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {
                        "command": command,
                        "cut": os.environ.get("JUDGMENTLLM_TEST_OPENAI_CUT", ""),
                        "wall_seconds": round(perf_counter() - started, 3),
                        "peak_rss_bytes": rss_bytes,
                        "peak_sampled_staging_bytes": peak_staging,
                    }
                )
                + "\n"
            )

    atexit.register(record)
    return record


def main() -> None:
    command, path, *arguments = sys.argv[1:]
    root = Path(path)
    if command == "create":
        create(root)
    elif command == "configure":
        from judgmentllm.config import load_run_spec

        Service(root / "service.sqlite").configure(
            root / "store", load_run_spec(root / "config.json")
        )
    elif command == "cli":
        console, *options = arguments
        record_resources = measure_cli_resources(root, options[:2])
        service = Service(root / "service.sqlite")

        # This dedicated child never forwards ambient auth to the SDK.
        class Patches:
            def __init__(self, stack: ExitStack):
                self.stack = stack

            def setattr(self, obj: Any, name: str, value: Any) -> None:
                self.stack.enter_context(patch.object(obj, name, value))

            @staticmethod
            def setenv(name: str, value: str) -> None:
                os.environ[name] = value

        with ExitStack() as stack:
            install(Patches(stack), service)
            if os.environ.get("JUDGMENTLLM_TEST_OPENAI_STUDY") == "1":
                from judgmentllm import _auth
                from judgmentllm.execution import _openai_batch_admission
                from judgmentllm.execution.openai_batch import OpenAIBatchSession
                from judgmentllm.providers import openai_batch

                keyring = os.environ.get("JUDGMENTLLM_TEST_OPENAI_KEYRING") == "1"
                reviewed_budget = service.get("reviewed_comparative_budget")
                if keyring and reviewed_budget is not None:
                    raw, reviewed_digest = reviewed_budget

                    def reviewed_packet(_: str) -> tuple[bytes, str]:
                        return raw.encode("utf-8"), reviewed_digest

                    stack.enter_context(
                        patch.object(
                            _openai_batch_admission,
                            "_reviewed_comparative_budget",
                            reviewed_packet,
                        )
                    )
                comparative_read_only = service.get("comparative_read_only")
                seconds_per_byte = service.get("content_seconds_per_byte")
                if "--wait-seconds" in options and (
                    seconds_per_byte is not None
                    or comparative_read_only
                    or os.environ.get("JUDGMENTLLM_TEST_OPENAI_CUT")
                    in {"original_wait_clock", "retry_wait_clock"}
                ):
                    from judgmentllm import native_batch

                    # Exclude preflight wall time from the synthetic wait.
                    wait_time = 0.0

                    def wait_clock(_: asyncio.BaseEventLoop) -> float:
                        return wait_time

                    async def advance_wait(seconds: float) -> None:
                        nonlocal wait_time
                        service.record("SLEEP", str(seconds))
                        wait_time += seconds

                    if seconds_per_byte is not None:

                        def advance_content(byte_count: int) -> None:
                            nonlocal wait_time
                            wait_time += seconds_per_byte * byte_count

                        service.advance_content_clock = advance_content

                    stack.enter_context(
                        patch.object(asyncio.BaseEventLoop, "time", wait_clock)
                    )
                    stack.enter_context(
                        patch.object(native_batch, "sleep", advance_wait)
                    )

                drift = service.get("create_reference_drift")
                replace_create_reference: Callable[[], None] | None = None
                original_create_receipt = (
                    _openai_batch_admission._original_create_receipt  # pyright: ignore[reportPrivateUsage]
                )

                def verify_then_replace(
                    session: OpenAIBatchSession, *args: Any, **kwargs: Any
                ) -> Any:
                    nonlocal replace_create_reference
                    receipt = original_create_receipt(session, *args, **kwargs)
                    assert receipt is not None and receipt.remote_id == "batch_1"

                    def replace() -> None:
                        forged = receipt.model_copy(update={"remote_id": "batch_other"})
                        artifact = session.store.put(
                            canonical_bytes(forged), "application/json"
                        )
                        name = session.receipt_reference(receipt.instance_id)
                        session.store.reference_path(name).unlink()
                        session.store.publish_reference(artifact, name)

                    if drift == "after_verification":
                        replace()
                    else:
                        assert drift == "after_lookup"
                        replace_create_reference = replace
                    return receipt

                if drift:
                    stack.enter_context(
                        patch.object(
                            _openai_batch_admission,
                            "_original_create_receipt",
                            verify_then_replace,
                        )
                    )

                def lookup(provider: str) -> Any:
                    if keyring:
                        forbidden()
                    with service.connect() as db:
                        db.execute(
                            "INSERT INTO events(method,path) VALUES ('LOOKUP',?)",
                            (provider,),
                        )
                    credentials = _auth._resolve_credentials(provider)  # pyright: ignore[reportPrivateUsage]
                    if replace_create_reference is not None:
                        replace_create_reference()
                    return credentials

                def forbidden(*args: Any, **kwargs: Any) -> Any:
                    (root / "forbidden-io").touch()
                    raise AssertionError("unexpected external I/O")

                if comparative_read_only:
                    for method in ("recover_operations", "submit", "cancel_known"):
                        stack.enter_context(
                            patch.object(OpenAIBatchSession, method, forbidden)
                        )

                reject_writes = (
                    os.environ.get("JUDGMENTLLM_TEST_OPENAI_CUT")
                    == "reject_filesystem_writes"
                )
                socketpair = socket.socketpair
                windows_socketpair_code = (
                    getattr(socketpair, "__code__", None)
                    if sys.platform == "win32"
                    and getattr(socketpair, "__globals__", None) is vars(socket)
                    else None
                )

                def audit(event: str, args: tuple[object, ...]) -> None:
                    if reject_writes:
                        if event in {"tempfile.mkdtemp", "tempfile.mkstemp"}:
                            os._exit(79)
                        if event in {
                            "os.mkdir",
                            "os.remove",
                            "os.rename",
                            "os.rmdir",
                            "os.link",
                            "os.symlink",
                        }:
                            os._exit(80)
                        if (
                            event == "open"
                            and isinstance(args[2], int)
                            and args[2]
                            & (
                                os.O_WRONLY
                                | os.O_RDWR
                                | os.O_CREAT
                                | os.O_TRUNC
                                | os.O_APPEND
                            )
                        ):
                            os._exit(80)
                    if (
                        event == "socket.connect"
                        and windows_socketpair_code is not None
                    ):
                        frame = currentframe()
                        caller = frame.f_back if frame is not None else None
                        if (
                            caller is not None
                            and caller.f_code is windows_socketpair_code
                        ):
                            # Windows asyncio uses the stdlib socketpair's private
                            # loopback listener to wake its own event loop.
                            client, address = args
                            listener = caller.f_locals.get("lsock")
                            if (
                                caller.f_locals.get("csock") is client
                                and isinstance(client, socket.socket)
                                and isinstance(listener, socket.socket)
                                and client.family == listener.family == socket.AF_INET
                                and client.type == listener.type == socket.SOCK_STREAM
                                and address == listener.getsockname()
                                and listener.getsockname()[0] == "127.0.0.1"
                            ):
                                return
                    if event in {
                        "socket.connect",
                        "socket.getaddrinfo",
                        "subprocess.Popen",
                        "os.exec",
                    }:
                        forbidden()
                    if (
                        keyring
                        and event == "os.putenv"
                        and args[0] == b"OPENAI_API_KEY"
                    ):
                        forbidden()

                checkpoint = OpenAIBatchSession.checkpoint

                def interrupt(
                    session: OpenAIBatchSession, stage: str, identity: str
                ) -> None:
                    cut = os.environ.get("JUDGMENTLLM_TEST_OPENAI_CUT", "")
                    if (
                        cut == "rotate_retry_credential"
                        and stage == "after_openai_retry_attempts"
                    ):
                        os.environ["OPENAI_API_KEY"] = "synthetic-replacement-key"
                    if (
                        cut == "dispute_at_retry_forward"
                        and stage == "before_batch_forward"
                    ):
                        from judgmentllm.batch_models import BatchDiagnosticV1

                        selected = service.get("disputed_original_member")
                        session.write_fact(
                            "conflict",
                            selected,
                            BatchDiagnosticV1(code="conflicting_member"),
                        )
                    if (
                        cut == "expire_retry_forward"
                        and stage == "before_batch_forward"
                    ):
                        service.record("DEADLINE", "retry_forward")
                        session.budget.deadline = asyncio.get_running_loop().time()
                    if (
                        cut == "expire_retry_create_receipt"
                        and stage == "after_batch_operation_receipt"
                        and session.repository.connection.execute(
                            "SELECT 1 FROM batch_operations "
                            "WHERE run_id=? AND instance_id=? AND kind='create'",
                            (session.run_id, identity),
                        ).fetchone()
                    ):
                        service.record("DEADLINE", "retry_create_receipt")
                        session.budget.deadline = asyncio.get_running_loop().time()
                    if (
                        stage == cut
                        or (
                            stage == "after_openai_batch_cursor"
                            and cut.startswith("expanded_collection_prefix:")
                            and session.budget.result_rows + 1 == int(cut.split(":")[1])
                        )
                        or (
                            cut == "create_receipt"
                            and stage == "after_batch_operation_receipt"
                            and ("POST", "/v1/batches") in service.events()
                        )
                        or (
                            cut in ("upload-receipt", "create-receipt")
                            and stage == "after_batch_operation_receipt"
                            and sum(
                                event == ("POST", "/v1/batches")
                                for event in service.events()
                            )
                            == (2 if cut == "create-receipt" else 1)
                        )
                    ):
                        record_resources()
                        os._exit(77)
                    checkpoint(session, stage, identity)

                stack.enter_context(
                    patch.object(
                        _openai_batch_admission, "_resolve_credentials", lookup
                    )
                )
                stack.enter_context(
                    patch.object(openai_batch, "_resolve_credentials", lookup)
                )
                from judgmentllm import openai_batch_transport
                from judgmentllm.batch_models import (
                    OPENAI_ORDINARY_MAX_INPUT_BYTES,
                    OPENAI_ORDINARY_MAX_REQUESTS,
                    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
                    OpenAIOrdinaryPartitionV1,
                )
                from judgmentllm.execution import _openai_original_waves

                stack.enter_context(
                    patch.object(_openai_original_waves, "_resolve_credentials", lookup)
                )
                if service.get("legacy_original_envelope"):
                    modern_jobs = openai_batch_transport._ordinary_job_partition  # pyright: ignore[reportPrivateUsage]

                    def legacy_jobs(
                        model: str, options: Any
                    ) -> OpenAIOrdinaryPartitionV1:
                        modern = modern_jobs(model, options)
                        requests = min(
                            modern.max_requests, OPENAI_ORDINARY_MAX_REQUESTS
                        )
                        return OpenAIOrdinaryPartitionV1(
                            envelope_version=2,
                            max_requests=requests,
                            max_input_bytes=min(
                                modern.max_input_bytes, OPENAI_ORDINARY_MAX_INPUT_BYTES
                            ),
                            max_result_source_bytes=requests
                            * OPENAI_ORDINARY_RESULT_RECORD_BYTES,
                            queue_input_tokens=modern.queue_input_tokens,
                            utilization_percent=modern.utilization_percent,
                            queue_source=modern.queue_source,
                        )

                    stack.enter_context(
                        patch.object(
                            openai_batch_transport,
                            "_ordinary_job_partition",
                            legacy_jobs,
                        )
                    )

                if service.get("original_wave_members") is not None:
                    ordinary_partition = openai_batch_transport.ordinary_partition

                    def reduced_partition(
                        spec: Any, *, offline_explicit: bool = False
                    ) -> Any:
                        # Earlier pinned wheels call the fixture without this
                        # option. Preserve the real admission decision in both.
                        partition = (
                            ordinary_partition(spec, offline_explicit=True)
                            if offline_explicit
                            else ordinary_partition(spec)
                        )
                        if partition is not None:
                            return OpenAIOrdinaryPartitionV1(
                                max_requests=service.get("original_wave_members"),
                                max_input_bytes=32_768,
                            )
                        return None

                    stack.enter_context(
                        patch.object(
                            openai_batch_transport,
                            "ordinary_partition",
                            reduced_partition,
                        )
                    )
                stack.enter_context(
                    patch.object(httpx2, "AsyncHTTPTransport", forbidden)
                )
                stack.enter_context(
                    patch.object(OpenAIBatchSession, "checkpoint", interrupt)
                )
                if keyring:
                    import logging
                    from functools import partial

                    from judgmentllm import _gemini_batch_keyring

                    # The synthetic secret is delivered only through the fixture reply.
                    assert "OPENAI_API_KEY" not in os.environ
                    assert "synthetic-batch-key" not in " ".join(sys.argv)
                    logging.basicConfig(filename=root / "sdk.log", level=logging.DEBUG)
                    stack.enter_context(
                        patch.object(
                            _gemini_batch_keyring,
                            "_bounded_gemini_bus",
                            partial(synthetic_keyring, service),
                        )
                    )
                cut = os.environ.get("JUDGMENTLLM_TEST_OPENAI_CUT")
                if cut == "retry_before_reconstruction":
                    from judgmentllm.execution import _openai_batch_retry_dispatch

                    def reconstruction_started(*args: Any, **kwargs: Any) -> None:
                        os._exit(77)

                    stack.enter_context(
                        patch.object(
                            _openai_batch_retry_dispatch,
                            "reconstruct",
                            reconstruction_started,
                        )
                    )
                if cut in ("expired", "expire_after_metadata"):

                    def future(tz: tzinfo) -> datetime:
                        expiry = datetime(2500, 1, 1, tzinfo=tz)
                        if (
                            cut == "expired"
                            or ("GET", "/v1/files/file-output_1") in service.events()
                        ):
                            return expiry
                        return expiry - timedelta(seconds=10)

                    clock = SimpleNamespace(now=future)
                    stack.enter_context(
                        patch.object(_openai_batch_admission, "datetime", clock)
                    )
                sys.addaudithook(audit)
            sys.argv = [console, *options]
            runpy.run_path(console, run_name="__main__")
    else:
        raise SystemExit("unsupported synthetic fixture command")


if __name__ == "__main__":
    main()
