"""Offline physical dispatch checks at the private Developer Batch boundary."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from base64 import b64encode
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from batch_clock import batch_clock
from httpx2 import AsyncByteStream, MockTransport, ReadError, Request, Response
from httpx2._transports.default import AsyncResponseStream
from test_gemini_batch import facts

from judgmentllm import _auth, native_batch
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchRunStatusV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.execution.batch_exports import export_batch_audit
from judgmentllm.execution.gemini_batch import GeminiBatchSession
from judgmentllm.gemini_batch_models import GeminiBatchHTTPV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import ArtifactIdentity, IntegrityError
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers.gemini_batch import FIXTURE_KEY, GeminiBatchAdapter
from judgmentllm.study.execution import CredentialBinding
from scripts.gemini_batch_fixture import (
    MODEL,
    ORIGIN,
    OUTPUT,
    SESSION,
    Parts,
    Service,
    write_case,
)

HOST = "https://generativelanguage.googleapis.com"
SESSION_ID = "synthetic_private_upload_token"
UPLOAD = f"{HOST}/upload/v1beta/files?upload_id={SESSION_ID}&upload_protocol=resumable"
MEDIA = f"{HOST}/download/v1beta/{OUTPUT}:download?alt=media"
KEY = FIXTURE_KEY
PROJECT = "synthetic-developer-project"


@pytest.fixture
def developer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service]:
    root = tmp_path / "store"
    count = getattr(request, "param", 2)
    assert isinstance(count, int)
    config = write_case(tmp_path, count=count)
    settings = json.loads(config.read_bytes())
    settings["generation"] = {"max_output_tokens": 64}
    config.write_bytes(canonical_bytes(settings))
    native_batch.prepare_batch(config, store=root, run_id="001", enable_remote=True)
    with ReadOnlyRepository(root) as repository:
        manifest = repository.get_manifest("001").artifact.sha256
    scope = native_batch._GeminiDeveloperBatchScope(
        source_commit="a" * 40,
        project=PROJECT,
        model=MODEL.removeprefix("models/"),
        run_id="001",
        root=root,
        manifest_sha256=manifest,
        options=BatchControlOptionsV1(),
    )
    binding = CredentialBinding(
        provider="gemini",
        account_scope=PROJECT,
        credential_source="GEMINI_API_KEY",
        credential_fingerprint_sha256=bytes_digest(
            canonical_bytes(["study-account-binding-v1", PROJECT, KEY])
        ),
        account_evidence_sha256="b" * 64,
        verified_on=datetime(2026, 1, 1, tzinfo=UTC),
        reviewed_by="synthetic-reviewer",
    )
    service = Service(tmp_path)

    async def physical(request: Request) -> Response:
        # The terminal fixture ledger counts each dispatch independently of
        # the SDK, transport guard and registry.
        url = str(request.url)
        assert url.startswith(HOST + "/")
        assert request.headers.get_list("x-goog-api-key") == [KEY]
        assert "authorization" not in request.headers
        assert request.headers.get_list("accept-encoding") == ["identity"]
        assert not {"project", "workspace", "key"} & set(request.url.params)
        assert not {"x-goog-user-project", "x-goog-project", "x-goog-workspace"} & set(
            request.headers
        )
        path = SESSION if url == UPLOAD else ORIGIN + url.removeprefix(HOST)
        if ":download" in url:
            assert url == MEDIA
            path = f"{ORIGIN}/v1beta/{OUTPUT}:download?alt=media"
        response = await service.request(
            Request(
                request.method, path, headers=request.headers, content=request.content
            )
        )
        if response.headers.get("x-goog-upload-url") == SESSION:
            response.headers["x-goog-upload-url"] = UPLOAD
        if (
            url == MEDIA
            and "content-length" not in response.headers
            and "connection" not in response.headers
        ):
            response.headers["Transfer-Encoding"] = "chunked"
        assert isinstance(response.stream, AsyncByteStream)
        response.stream = AsyncResponseStream(response.stream)
        return response

    def admit(context: GeminiBatchExecutionContextV1) -> GeminiBatchAdapter:
        return GeminiBatchAdapter(
            context, transport=MockTransport(physical), developer_wire=True
        )

    monkeypatch.setattr(native_batch, "_admit_gemini_fixture", admit)
    return scope, binding, service


async def invoke_fixture(
    action: Literal["submit", "resume"],
    scope: native_batch._GeminiDeveloperBatchScope,
) -> BatchRunStatusV1:
    return await native_batch._control(
        action, scope.run_id, store=scope.root, options=scope.options
    )


def omit_media_metadata(stage: str, raw: bytes) -> Response | None:
    if stage != "file":
        return None
    fields = json.loads(raw)
    return Response(
        200,
        stream=Parts(
            canonical_bytes({"name": fields["name"], "source": fields["source"]})
        ),
    )


def test_developer_guard_rejects_mismatched_scope_before_credentials_or_write(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, binding, service = developer

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("scope rejection reached credentials or a writer")

    # Publish a synthetic acceptance first, so resume really has a job.
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    calls = service.calls()
    replacement = binding.model_copy(
        update={
            "credential_fingerprint_sha256": bytes_digest(
                canonical_bytes(
                    ["study-account-binding-v1", PROJECT, "synthetic-replacement-key"]
                )
            )
        }
    )
    monkeypatch.setattr(_auth, "_resolve_credentials", forbidden)
    monkeypatch.setattr(_auth, "_inspect_credentials", forbidden)
    monkeypatch.setattr(Repository, "__init__", forbidden)
    cases: tuple[
        tuple[
            Literal["submit", "resume"],
            native_batch._GeminiDeveloperBatchScope,
            CredentialBinding,
        ],
        ...,
    ] = (
        ("submit", replace(scope, project="different-project"), binding),
        ("submit", scope, binding),
        ("resume", scope, binding),
        ("resume", scope, replacement),
    )
    for action, candidate, claim in cases:
        with pytest.raises(
            LifecycleError, match="requires a trusted Batch credential binding"
        ):
            asyncio.run(
                native_batch._control_gemini_developer(action, candidate, claim)
            )
    assert service.calls() == calls


@pytest.mark.parametrize(
    "r_check", [False, pytest.param(True, marks=pytest.mark.r_interop)]
)
def test_developer_acceptance_survives_wait_timeout_and_collects_without_size_or_digest(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
    r_check: bool,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1

    async def timed_wait() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            def expire(stage: str, _raw: bytes) -> None:
                assert stage == "job"
                clock.advance(scope.options.deadline_seconds)

            service.override = expire
            return await invoke_fixture("resume", scope)

    timed = asyncio.run(timed_wait())
    assert timed.outcome == "partial" and timed.batch.accepted_jobs == 1
    service.scenario = "success"
    service.override = omit_media_metadata
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.outcome == "ok" and resumed.batch.accepted_jobs == 1
    assert resumed.collection is not None
    assert resumed.collection.codes == ("file_digest_omitted", "file_size_omitted")
    assert service.calls() == [
        "start",
        "finalize",
        "input",
        "create",
        "job",
        "job",
        "job",
        "file",
        "media",
        "file",
        "job",
    ]
    (proof,) = facts(scope.root, "gemini-eof:")
    assert (
        proof["binding"]["size"] is None and "provider_sha256" not in proof["binding"]
    )
    assert proof["scan"]["local_sha256"] == bytes_digest(service.results())
    with ReadOnlyRepository(scope.root) as repository:
        assert len(list(repository.iter_results(scope.run_id))) == 4
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    (carrier,) = facts(scope.root, "gemini-carrier")
    assert (carrier["carrier"], carrier["route"], carrier["manifest_sha256"]) == (
        "synthetic_fixture",
        "developer_wire_fixture",
        scope.manifest_sha256,
    )
    assert {row["carrier_sha256"] for row in facts(scope.root, "gemini-http:")} == {
        bytes_digest(canonical_bytes(carrier))
    }
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )
    if r_check:
        rscript = shutil.which("Rscript")
        assert rscript is not None
        checked = subprocess.run(
            [
                rscript,
                "--vanilla",
                "-e",
                """
            path <- commandArgs(TRUE)[[1L]]
            bundle <- jsonlite::fromJSON(path, simplifyVector=FALSE)
            info <- Filter(function(x) x$name == 'controls.jsonl', bundle$files)[[1L]]
            rows <- lapply(readLines(file.path(dirname(dirname(dirname(path))),
                info$artifact$relative_path)), jsonlite::fromJSON, simplifyVector=FALSE)
            eof <- Filter(function(x) startsWith(x$entity_id, 'gemini-eof:'), rows)[[1L]]$record
            stopifnot(is.null(eof$binding$size), is.null(eof$binding$provider_sha256),
                      grepl('^[0-9a-f]{64}$', eof$scan$local_sha256),
                      eof$scan$byte_length > 0, length(eof$rows) == 2L)
            """,
                cut.manifest_path,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize("developer", [6], indirect=True)
def test_developer_isolates_rows_and_replays_original_job(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    good, conflict, rpc, bad_output, invalid, missing = [
        json.loads(line) for line in service.results().splitlines()
    ]
    schema_invalid = {
        "key": bad_output["key"],
        "response": {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"role": "model", "parts": [{"text": "{}"}]},
                }
            ],
        },
    }
    service.raw_result = (
        b"\n".join(
            (
                b"{broken",
                canonical_bytes({"response": {}}),
                canonical_bytes(good | {"key": "f" * 64}),
                canonical_bytes(conflict),
                canonical_bytes({"key": rpc["key"], "status": {"code": 13}}),
                canonical_bytes(schema_invalid),
                canonical_bytes({"key": invalid["key"], "result": {}}),
                canonical_bytes({"key": conflict["key"], "status": {"code": 13}}),
                canonical_bytes(good),
                canonical_bytes(good),
            )
        )
        + b"\n"
    )
    service.override = omit_media_metadata

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_batch_member_receipt":
            raise OSError("synthetic interruption after durable member receipt")

    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"] == {
        "schema_version": 1,
        "malformed_rows": 1,
        "missing_key_rows": 1,
        "unknown_key_rows": 1,
        "invalid_keys": [invalid["key"]],
        "conflicting_keys": [conflict["key"]],
        "missing_keys": [missing["key"]],
    }
    assert {row["key"] for row in proof["rows"]} == {
        good["key"],
        rpc["key"],
        bad_output["key"],
    }
    recovered = asyncio.run(invoke_fixture("resume", scope))
    assert recovered.outcome == "partial"
    assert recovered.collection is not None and recovered.collection.failed_sources == 0
    assert set(recovered.collection.codes) == {
        "file_digest_omitted",
        "file_size_omitted",
        "row_malformed",
        "row_missing_key",
        "row_unknown_key",
        "row_invalid_envelope",
        "row_conflicting_key",
        "row_missing_member",
        "row_provider_error",
        "row_invalid_output",
    }
    with ReadOnlyRepository(scope.root) as repository:
        rows = list(repository.iter_results(scope.run_id))
        assert (
            sorted(result.status for result in rows)
            == ["complete"] * 2 + ["errored"] * 2 + ["invalid"] * 2
        )
        (receipt_count,) = repository.connection.execute(
            "SELECT count(*) FROM batch_member_receipts"
        ).fetchone()
        assert receipt_count == 3
    assert service.calls().count("create") == 1
    assert service.calls().count("media") == 2
    calls = service.calls()
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "partial"
    assert service.calls() == calls
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )


def test_developer_replay_refuses_changed_bytes_before_settlement(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    service.override = omit_media_metadata

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise OSError("synthetic interruption before settlement")

    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    original = service.results()
    service.raw_result = original.replace(b'": ', b'":\t', 1)
    assert len(service.raw_result) == len(original) and service.raw_result != original
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "error"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["local_sha256"] == bytes_digest(original)
    assert service.calls().count("media") == 2 and service.calls().count("create") == 1
    with ReadOnlyRepository(scope.root) as repository:
        assert list(repository.iter_results(scope.run_id)) == []


@pytest.mark.parametrize("kind", ["provider_error", "redacted_response"])
def test_developer_replay_ignores_withheld_details_and_transfer_digests(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    kind: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    good, response = [json.loads(line) for line in service.results().splitlines()]

    def result(detail: str) -> bytes:
        if kind == "provider_error":
            row = {
                "key": response["key"],
                "status": {"code": 13, "details": [{"debug": detail}]},
            }
        else:
            row = response | {"response": response["response"] | {"debug": detail}}
        return canonical_bytes(good) + b"\n" + canonical_bytes(row) + b"\n"

    def checksum(stage: str, _raw: bytes) -> Response | None:
        if stage != "file":
            return None
        assert service.raw_result is not None
        return Response(
            200,
            stream=Parts(
                canonical_bytes(
                    {
                        "name": OUTPUT,
                        "source": "GENERATED",
                        "sha256Hash": b64encode(
                            bytes.fromhex(bytes_digest(service.raw_result))
                        ).decode("ascii"),
                    }
                )
            ),
        )

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise OSError("synthetic interruption before settlement")

    secrets = ("withheld-detail-first", "withheld-detail-second-and-longer")
    transfers = tuple(result(detail) for detail in secrets)
    service.override = checksum
    service.raw_result = transfers[0]
    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["provider_checksum_verified"] is True
    assert not {"local_sha256", "byte_length"} & proof["scan"].keys()
    assert "provider_sha256" not in proof["binding"]
    by_key = {row["key"]: row for row in proof["rows"]}
    assert by_key[good["key"]]["original_sha256"] == bytes_digest(canonical_bytes(good))
    assert by_key[response["key"]]["original_sha256"] is None

    service.raw_result = transfers[1]
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.outcome == ("partial" if kind == "provider_error" else "ok")
    assert (
        resumed.collection is not None
        and "file_digest_omitted" not in resumed.collection.codes
    )
    assert facts(scope.root, "gemini-eof:") == [proof]
    assert service.calls().count("media") == 2 and service.calls().count("create") == 1
    with ReadOnlyRepository(scope.root) as repository:
        statuses = [row.status for row in repository.iter_results(scope.run_id)]
    assert (
        sorted(statuses)
        == ["complete"] * 2
        + ["errored" if kind == "provider_error" else "complete"] * 2
    )
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )
    forbidden = {detail.encode() for detail in secrets}
    for transfer in transfers:
        for content in (transfer, transfer.splitlines()[-1]):
            digest = bytes_digest(content)
            forbidden.update((digest.encode(), b64encode(bytes.fromhex(digest))))
    for path in scope.root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert all(
                secret not in content and secret not in path.name.encode()
                for secret in forbidden
            )


@pytest.mark.parametrize("bad_first", [True, False])
@pytest.mark.parametrize("envelope", ["nested", "unfinished", "ambiguous"])
def test_developer_malformed_duplicate_requires_an_unambiguous_top_level_key(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    bad_first: bool,
    envelope: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    good, disputed = service.results().splitlines()
    good_key, disputed_key = [json.loads(line)["key"] for line in (good, disputed)]
    ambiguous = envelope == "ambiguous"
    if envelope == "unfinished":
        malformed = f'{{"key":"{disputed_key}","response":{{"broken":'.encode()
    elif ambiguous:
        malformed = f'{{"key":"{disputed_key}","\\u006bey":"{good_key}","response":{{}}}}'.encode()
    else:
        malformed = f'{{"response":{{"broken":,"key":"{good_key}"}},"\\u006bey":"{disputed_key}"}}'.encode()
    copies = (malformed, disputed) if bad_first else (disputed, malformed)
    service.raw_result = b"\n".join((*copies, good)) + b"\n"
    service.override = omit_media_metadata
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["malformed_rows"] == 1
    assert proof["scan"]["conflicting_keys"] == ([] if ambiguous else [disputed_key])
    assert {row["key"] for row in proof["rows"]} == (
        {good_key, disputed_key} if ambiguous else {good_key}
    )
    assert "local_sha256" not in proof["scan"]
    with ReadOnlyRepository(scope.root) as repository:
        assert len(list(repository.iter_results(scope.run_id))) == (
            4 if ambiguous else 2
        )


@pytest.mark.parametrize(
    "failure",
    [
        "name",
        "source",
        "size",
        "digest",
        "changed",
        "job",
        "truncated",
        "redirect",
        "unframed",
        "unsafe",
    ],
)
def test_developer_rejects_file_integrity_before_settlement(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    failure: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    wrong_digest = bytes_digest(b"synthetic unapproved checksum")

    def evidence(stage: str, raw: bytes) -> Response | None:
        if stage == "job" and failure == "job" and "media" in service.calls():
            job = json.loads(raw)
            job["response"]["responsesFile"] = "files/other"
            job["metadata"]["output"]["responsesFile"] = "files/other"
            return Response(200, stream=Parts(canonical_bytes(job)))
        if stage == "file":
            values = json.loads(raw)
            if failure == "name":
                values["name"] = "files/other"
            elif failure == "source":
                values["source"] = "UPLOADED"
            elif failure == "size":
                values["sizeBytes"] = "1"
            elif failure == "digest":
                values["sha256Hash"] = b64encode(bytes.fromhex(wrong_digest)).decode()
            elif failure == "changed" and service.calls().count("file") == 2:
                del values["sizeBytes"]
            elif failure in {"truncated", "unframed"}:
                del values["sizeBytes"]
            return Response(200, stream=Parts(canonical_bytes(values)))
        if stage == "media" and failure == "truncated":
            return Response(
                200, headers={"Content-Length": str(len(raw))}, stream=Parts(raw[:20])
            )
        if stage == "media" and failure == "redirect":
            return Response(
                302,
                headers={"Location": "https://redirect.invalid/file"},
                stream=Parts(b""),
            )
        if stage == "media" and failure == "unframed":
            return Response(200, headers={"Connection": "close"}, stream=Parts(raw))
        if stage == "media" and failure == "unsafe":
            return Response(200, stream=Parts(raw[: -len(KEY)] + KEY.encode()))
        return None

    service.override = evidence
    result = asyncio.run(invoke_fixture("resume", scope))
    assert result.outcome == "error"
    assert service.calls().count("media") == (0 if failure in {"name", "source"} else 1)
    assert not facts(scope.root, "gemini-eof:")
    if failure == "digest":
        (binding,) = facts(scope.root, "gemini-file:")
        assert "provider_sha256" not in binding
        for path in scope.root.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                assert wrong_digest.encode() not in content
                assert b64encode(bytes.fromhex(wrong_digest)) not in content
    with ReadOnlyRepository(scope.root) as repository:
        assert list(repository.iter_results(scope.run_id)) == []


def test_developer_resume_projects_create_receipt_after_end_of_stream_timeout(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, _, service = developer

    async def timed_submit() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            async def expire() -> None:
                clock.advance(scope.options.deadline_seconds)

            def on_create(stage: str, raw: bytes) -> Response | None:
                if stage == "create":
                    return Response(200, stream=Parts(raw, on_close=expire))
                return None

            service.override = on_create
            return await invoke_fixture("submit", scope)

    timed = asyncio.run(timed_submit())
    assert timed.outcome == "partial" and timed.batch.accepted_jobs == 0
    assert timed.batch.unresolved_operations == 1
    service.scenario = "success"

    def with_checksum(stage: str, raw: bytes) -> Response | None:
        if stage != "file":
            return None
        digest = bytes.fromhex(bytes_digest(service.results()))
        fields = json.loads(raw) | {"sha256Hash": b64encode(digest).decode("ascii")}
        return Response(200, stream=Parts(canonical_bytes(fields)))

    service.override = with_checksum
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.batch.accepted_jobs == 1
    assert resumed.batch.unresolved_operations == 0
    assert service.calls().count("create") == service.calls().count("finalize") == 1
    (proof,) = facts(scope.root, "gemini-eof:")
    assert "provider_sha256" not in proof["binding"]
    assert proof["scan"]["provider_checksum_verified"] is True
    assert proof["scan"]["local_sha256"] == bytes_digest(service.results())


@pytest.mark.parametrize(
    "cut",
    [
        "session-host",
        "finalize-status",
        "finalize-echo",
        "create-disconnect",
        "create-conflict",
    ],
)
def test_developer_ambiguity_has_one_physical_dispatch_and_never_resends(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    cut: str,
) -> None:
    scope, _, service = developer
    failed_stage = "start" if cut == "session-host" else cut.split("-")[0]

    def adversarial(stage: str, raw: bytes) -> Response | None:
        if stage != failed_stage:
            return None
        if cut == "session-host":
            return Response(
                200,
                headers={"x-goog-upload-url": UPLOAD.replace(HOST, HOST + ".invalid")},
                stream=Parts(raw),
            )
        if cut == "finalize-status":
            return Response(200, stream=Parts(raw))
        if cut == "finalize-echo":
            escaped = r"\u0073" + SESSION_ID[1:]
            echo = raw.replace(b'"file"', f'"extra": "{escaped}", "file"'.encode())
            return Response(
                200, headers={"x-goog-upload-status": "final"}, stream=Parts(echo)
            )
        if cut == "create-disconnect":
            raise ReadError(KEY)
        contrary = json.loads(raw)
        contrary["metadata"]["model"] = "models/wrong"
        return Response(200, stream=Parts(json.dumps(contrary).encode()))

    service.override = adversarial
    if cut in ("session-host", "finalize-echo", "create-conflict"):
        with pytest.raises(LifecycleError) as failure:
            asyncio.run(invoke_fixture("submit", scope))
        assert KEY not in str(failure.value) and SESSION_ID not in str(failure.value)
    else:
        assert asyncio.run(invoke_fixture("submit", scope)).outcome == "partial"
    calls = service.calls()
    assert (
        calls
        == ["start", "finalize", "input", "create"][
            : ["start", "finalize", "input", "create"].index(failed_stage) + 1
        ]
    )
    service.override = None
    for action in ("resume", "submit"):
        status = asyncio.run(invoke_fixture(action, scope))
        assert (
            status.batch.unresolved_operations == 1 and status.batch.accepted_jobs == 0
        )
    assert service.calls() == calls
    for path in scope.root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(
                marker.encode() not in data for marker in (KEY, SESSION_ID, UPLOAD)
            )


@pytest.mark.parametrize("stage", ["create", "finalize"])
@pytest.mark.parametrize("cut", ["headers", "receipt"])
def test_developer_diagnostic_failure_preserves_only_durable_acceptance(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    cut: str,
) -> None:
    scope, _, service = developer
    with monkeypatch.context() as fail:
        if cut == "headers":
            original = GeminiBatchSession._diagnostic

            def diagnostics(
                session: GeminiBatchSession, record: GeminiBatchHTTPV1
            ) -> str:
                if (record.stage, record.phase) == (stage, "headers"):
                    path = session.store.reference_path(
                        session.receipt_reference(record.scope_id)
                    )
                    assert path.is_file()
                    raise OSError("synthetic diagnostic storage failure")
                return original(session, record)

            fail.setattr(GeminiBatchSession, "_diagnostic", diagnostics)
            match = "HTTP diagnostic write failed"
        else:
            # Fail at the named reference, where the existing publication path
            # converts storage errors into a fixed persistence diagnostic.
            original_reference = ArtifactStore.publish_reference

            def publish_reference(
                store: ArtifactStore, identity: ArtifactIdentity, relative_path: str
            ) -> Path:
                if relative_path.startswith("batch/operations/") and service.calls()[
                    -1:
                ] == [stage]:
                    raise OSError("synthetic receipt storage failure")
                return original_reference(store, identity, relative_path)

            fail.setattr(ArtifactStore, "publish_reference", publish_reference)
            match = "durable run integrity or storage operation failed"
        with pytest.raises(LifecycleError, match=match):
            asyncio.run(invoke_fixture("submit", scope))

    calls = service.calls()
    assert calls.count(stage) == 1
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.batch.unresolved_operations == int(cut == "receipt")
    assert resumed.batch.accepted_jobs == int(cut == "headers" and stage == "create")
    resubmitted = asyncio.run(invoke_fixture("submit", scope))
    assert resubmitted.batch.accepted_jobs == int(cut == "headers")
    assert service.calls().count(stage) == 1


@pytest.mark.parametrize(
    "echo", ["header", "body", "unicode-body", "upload-url", "framing"]
)
def test_developer_strips_cookies_and_screens_echoes_before_evidence(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    echo: str,
) -> None:
    scope, _, service = developer
    cookie = "req_private_cookie_value" if echo != "upload-url" else SESSION_ID
    if echo == "unicode-body":
        cookie += "%F0%9F%90%B6"
    other = "second_private_cookie_value"
    observed: list[Response] = []
    unscreened: list[bytes] = []

    def override(stage: str, raw: bytes) -> Response | None:
        if stage == "start" and echo in ("body", "unicode-body", "upload-url"):
            response = Response(
                200,
                headers=[
                    ("x-goog-upload-url", UPLOAD),
                    ("set-cookie", f"token={cookie}; Secure"),
                ],
                stream=Parts(raw),
            )
        elif stage == "create" and echo == "header":
            response = Response(
                200,
                headers=[
                    ("set-cookie", f'token="{cookie}"; Secure'),
                    ("set-cookie", f"second={other}; HttpOnly"),
                    ("x-request-id", cookie),
                    ("cookie", f"other={other}"),
                ],
                stream=Parts(raw),
            )
        elif stage == "create" and echo in ("body", "unicode-body"):
            value = json.loads(raw)
            reflected = (
                cookie.removesuffix("%F0%9F%90%B6") + "\U0001f436"
                if echo == "unicode-body"
                else "%72" + cookie[1:]
            )
            value["metadata"]["nested"] = [json.dumps({"echo": reflected})]
            raw = canonical_bytes(value)
            unscreened.append(raw)
            response = Response(200, stream=Parts(raw))
        elif stage == "finalize" and echo == "framing":
            response = Response(
                200,
                headers={
                    "set-cookie": 'token="final"; Secure',
                    "x-goog-upload-status": "final",
                },
                stream=Parts(raw),
            )
        else:
            return None
        observed.append(response)
        return response

    service.override = override
    if echo == "header":
        assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
        headers = [
            row for row in facts(scope.root, "gemini-http:") if row["stage"] == "create"
        ]
        assert [row["request_id"] for row in headers] == [None, None]
    else:
        with pytest.raises(LifecycleError):
            asyncio.run(invoke_fixture("submit", scope))
        assert (
            native_batch.get_batch_status(
                scope.run_id, store=scope.root
            ).batch.accepted_jobs
            == 0
        )
        calls = service.calls()
        service.override = None
        assert (
            asyncio.run(invoke_fixture("resume", scope)).batch.unresolved_operations
            == 1
        )
        assert service.calls() == calls
    assert observed
    assert all(
        "set-cookie" not in response.headers and "cookie" not in response.headers
        for response in observed
    )
    markers = (
        cookie.encode(),
        other.encode(),
        bytes_digest(cookie.encode()).encode(),
        *(bytes_digest(raw).encode() for raw in unscreened),
    )
    for path in scope.root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(marker not in data for marker in markers)


def test_unowned_legacy_developer_scope_is_rejected_before_audit_or_transport(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    early = export_batch_audit(scope.run_id, scope.root)
    with ReadOnlyRepository(scope.root) as repository:
        store = ArtifactStore(repository.run_directory(scope.run_id), create=False)
    old_path = "batch/gemini-developer-scope.json"
    store.publish_reference(
        store.put(b'{"scope_sha256":"legacy"}', "application/json"), old_path
    )
    with pytest.raises(
        IntegrityError,
        match="Legacy Gemini Developer scope lacks owned carrier evidence",
    ):
        export_batch_audit(scope.run_id, scope.root)
    with pytest.raises(IntegrityError, match="lacks owned carrier evidence"):
        export_batch_audit(scope.run_id, scope.root, bundle_id=early.manifest.bundle_id)
    with pytest.raises(LifecycleError):
        asyncio.run(invoke_fixture("submit", scope))
    assert service.calls() == []
