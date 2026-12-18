"""Offline proofs for the Vertex Batch resource boundary."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx2
import pytest

from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.providers import _vertex_batch_adc
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.vertex_batch import VertexBatchAccess, VertexBatchClient
from judgmentllm.providers.vertex_batch_response import (
    parse_vertex_member,
    screen_vertex_member,
)
from judgmentllm.vertex_batch_evidence import (
    VertexBatchEvidenceError,
    VertexBatchPartition,
    VertexBatchResultRow,
    VertexBatchScope,
    bind_authority,
    encode_member,
    read_result_page,
    snapshot_request,
    verify_job,
    verify_loaded_input,
    verify_output_snapshot,
    verify_snapshot_generation,
)
from judgmentllm.vertex_config import VertexRuntimeConfiguration

_REQUEST = {"contents": [{"role": "user", "parts": [{"text": "Same request"}]}]}
_KEYS = ["a" * 64, "b" * 64]
_EMAIL = "judgment-fixture@synthetic-project.iam.gserviceaccount.com"
_STARTED = "2026-12-18T01:00:00Z"
_ENDED = "2026-12-18T02:00:00Z"
_SNAPSHOT = _ENDED


def _millis(stamp: str) -> str:
    return str(int(datetime.fromisoformat(stamp).timestamp() * 1000))


@pytest.fixture
def partition() -> VertexBatchPartition:
    scope = VertexBatchScope(
        VertexRuntimeConfiguration("synthetic-project", "us-central1", "adc"),
        "998877665544",
        "research_data",
    )
    payload = b"".join(encode_member(key, _REQUEST) for key in _KEYS)
    return VertexBatchPartition(
        scope,
        "c" * 64,
        "gemini-fixture",
        len(_KEYS),
        bytes_digest(payload),
        len(payload),
    )


def _table(
    partition: VertexBatchPartition, table: str, *, snapshot: bool = False
) -> dict[str, Any]:
    stamp = _SNAPSHOT if snapshot else _ENDED
    return {
        "tableReference": partition.scope.table_ref(table),
        "location": partition.scope.runtime.location,
        "type": "SNAPSHOT" if snapshot else "TABLE",
        "creationTime": _millis(stamp),
        "lastModifiedTime": _millis(stamp),
        "etag": "synthetic-etag",
        "numRows": str(partition.member_count),
        "schema": {
            "fields": [
                {"name": "member_key", "type": "STRING"},
                {"name": "status", "type": "STRING"},
                {"name": "response", "type": "JSON"},
            ]
        },
    }


def _load(partition: VertexBatchPartition) -> dict[str, Any]:
    return {
        **partition.load_request(),
        "status": {"state": "DONE"},
        "statistics": {
            "load": {
                "inputFileBytes": str(partition.input_bytes),
                "outputRows": str(partition.member_count),
            }
        },
    }


def _job(partition: VertexBatchPartition) -> dict[str, Any]:
    scope = partition.scope
    return {
        **partition.create_request(),
        "name": f"{scope.job_parent}/batchPredictionJobs/1234",
        "state": "JOB_STATE_SUCCEEDED",
        "createTime": _STARTED,
        "endTime": _ENDED,
        "outputInfo": {
            "bigqueryOutputDataset": f"bq://{scope.runtime.project}.{scope.dataset}",
            "bigqueryOutputTable": partition.output_table,
        },
    }


def _snapshot(partition: VertexBatchPartition) -> dict[str, Any]:
    return {
        **_table(partition, partition.snapshot_table, snapshot=True),
        "snapshotDefinition": {
            "baseTableReference": partition.scope.table_ref(partition.output_table),
            "snapshotTime": _SNAPSHOT,
        },
    }


def _copy(
    partition: VertexBatchPartition, source: Mapping[str, object]
) -> dict[str, object]:
    job = verify_job(partition, _job(partition))
    return {**snapshot_request(partition, job, source), "status": {"state": "DONE"}}


def test_authority_binds_stable_account_identity_and_resource_scope(
    partition: VertexBatchPartition,
) -> None:
    def binding(
        *,
        scope: VertexBatchScope = partition.scope,
        iam: Mapping[str, object] = {"email": _EMAIL, "uniqueId": "12345"},
        quota: str = "synthetic-quota",
    ):
        return bind_authority(
            scope,
            credential_mode="impersonated_service_account",
            credential_account=_EMAIL,
            quota_project=quota,
            iam_account=iam,
        )

    first = binding()
    assert first == binding()
    assert first != binding(iam={"email": _EMAIL, "uniqueId": "23456"})
    assert first != binding(scope=replace(partition.scope, dataset="other"))
    assert first != binding(quota="other-quota")
    assert _EMAIL not in first.model_dump_json()
    assert "synthetic-project" not in first.model_dump_json()
    with pytest.raises(VertexBatchEvidenceError, match="ADC authority"):
        binding(iam={"email": "other@" + _EMAIL.split("@")[1], "uniqueId": "12345"})
    with pytest.raises(VertexBatchEvidenceError, match="ADC authority"):
        binding(iam={"email": _EMAIL})


def test_loaded_rows_have_keys_independent_of_request_and_output_order(
    partition: VertexBatchPartition,
) -> None:
    table = _table(partition, partition.input_table)
    staged = verify_loaded_input(
        partition,
        load=_load(partition),
        before=table,
        after=deepcopy(table),
        rows=({"member_key": key, "request": _REQUEST} for key in reversed(_KEYS)),
        expected_members={
            key: bytes_digest(encode_member(key, _REQUEST)) for key in _KEYS
        },
    )
    assert staged.operation_id == partition.operation_id
    assert staged.payload_sha256 == partition.input_sha256
    assert staged.table.rows == 2
    assert "Same request" not in staged.model_dump_json()


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "missing",
        "unknown",
        "changed_content",
        "replaced_table",
        "wrong_load",
    ],
)
def test_staging_proof_requires_original_table_and_each_exact_member(
    partition: VertexBatchPartition, problem: str
) -> None:
    before = _table(partition, partition.input_table)
    after = deepcopy(before)
    rows = [{"member_key": key, "request": _REQUEST} for key in _KEYS]
    load = _load(partition)
    if problem == "duplicate":
        rows[1]["member_key"] = _KEYS[0]
    elif problem == "missing":
        rows.pop()
    elif problem == "unknown":
        rows[1]["member_key"] = "9" * 64
    elif problem == "changed_content":
        rows[1]["request"] = {"contents": []}
    elif problem == "replaced_table":
        after["etag"] = "replacement"
    else:
        load["jobReference"]["jobId"] = "other"
    with pytest.raises(VertexBatchEvidenceError):
        verify_loaded_input(
            partition,
            load=load,
            before=before,
            after=after,
            rows=rows,
            expected_members={
                key: bytes_digest(encode_member(key, _REQUEST)) for key in _KEYS
            },
        )


def test_named_job_and_snapshot_survive_a_fresh_proof(
    partition: VertexBatchPartition,
) -> None:
    raw_job = _job(partition)
    job = verify_job(partition, raw_job)
    assert verify_job(partition, deepcopy(raw_job), original=job) == job
    source = _table(partition, partition.output_table)
    snapshot = _snapshot(partition)
    output = verify_output_snapshot(
        partition,
        job,
        source_before=source,
        source_after=deepcopy(source),
        snapshot=snapshot,
        copy_job=_copy(partition, source),
    )
    restored = type(output).model_validate_json(output.model_dump_json())
    verify_snapshot_generation(partition, restored, deepcopy(snapshot))
    assert output.job_id == "1234"
    assert output.snapshot.rows == partition.member_count


@pytest.mark.parametrize("changed", ["job", "region", "input", "output", "model"])
def test_cannot_substitute_a_named_vertex_job(
    partition: VertexBatchPartition, changed: str
) -> None:
    raw_job = _job(partition)
    original = verify_job(partition, raw_job)
    if changed == "job":
        raw_job["name"] = f"{partition.scope.job_parent}/batchPredictionJobs/2345"
    elif changed == "region":
        raw_job["name"] = raw_job["name"].replace("us-central1", "europe-west1")
    elif changed == "input":
        raw_job["inputConfig"]["bigquerySource"]["inputUri"] += "_other"
    elif changed == "output":
        raw_job["outputInfo"]["bigqueryOutputTable"] += "_other"
    else:
        raw_job["model"] = "publishers/google/models/gemini-other"
    with pytest.raises(VertexBatchEvidenceError):
        verify_job(partition, raw_job, original=original)


@pytest.mark.parametrize(
    "changed", ["source_etag", "source_table", "snapshot_time", "row_count"]
)
def test_output_snapshot_must_match_original_terminal_source(
    partition: VertexBatchPartition, changed: str
) -> None:
    job = verify_job(partition, _job(partition))
    source = _table(partition, partition.output_table)
    after = deepcopy(source)
    snapshot = _snapshot(partition)
    if changed == "source_etag":
        after["etag"] = "changed"
    elif changed == "source_table":
        snapshot["snapshotDefinition"]["baseTableReference"]["tableId"] = "other"
    elif changed == "snapshot_time":
        snapshot["snapshotDefinition"]["snapshotTime"] = _STARTED
    else:
        snapshot["numRows"] = "1"
    with pytest.raises(VertexBatchEvidenceError, match="original Vertex output"):
        verify_output_snapshot(
            partition,
            job,
            source_before=source,
            source_after=after,
            snapshot=snapshot,
            copy_job=_copy(partition, source),
        )


def test_replaced_bigquery_snapshot_cannot_change_an_established_cut(
    partition: VertexBatchPartition,
) -> None:
    job = verify_job(partition, _job(partition))
    source = _table(partition, partition.output_table)
    frozen = _snapshot(partition)
    output = verify_output_snapshot(
        partition,
        job,
        source_before=source,
        source_after=source,
        snapshot=frozen,
        copy_job=_copy(partition, source),
    )
    frozen["etag"] = "changed"
    with pytest.raises(VertexBatchEvidenceError, match="snapshot changed"):
        verify_snapshot_generation(partition, output, frozen)


class _Body(httpx2.AsyncByteStream):
    def __init__(self, body: bytes):
        self.body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    async def aclose(self) -> None:
        pass


def _response(status: int, body: object = None, **headers: str) -> httpx2.Response:
    raw = json.dumps(body).encode() if body is not None else b""
    return httpx2.Response(status, headers=headers, stream=_Body(raw))


def _access(
    partition: VertexBatchPartition, unique_id: str = "12345"
) -> VertexBatchAccess:
    authority = bind_authority(
        partition.scope,
        credential_mode="impersonated_service_account",
        credential_account=_EMAIL,
        quota_project="synthetic-quota",
        iam_account={"email": _EMAIL, "uniqueId": unique_id},
    )
    return VertexBatchAccess(
        authority, f"synthetic-token-{unique_id}", "synthetic-quota"
    )


@pytest.mark.asyncio
async def test_read_load_allows_token_rotation_but_stops_on_a_changed_identity(
    partition: VertexBatchPartition,
) -> None:
    initial = _access(partition)
    grants = iter(
        [
            initial,
            replace(initial, token="refreshed-token"),
            _access(partition, "54321"),
        ]
    )
    tokens: list[str] = []

    async def access() -> VertexBatchAccess:
        return next(grants)

    async def wire(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET"
        assert request.url.path.endswith(f"/jobs/{partition.load_id}")
        assert request.url.params["location"] == "us-central1"
        assert request.headers["x-goog-user-project"] == "synthetic-quota"
        tokens.append(request.headers["authorization"])
        return _response(200, _load(partition))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:
        client = VertexBatchClient(
            partition,
            initial.authority,
            http=http,
            access=access,
            deadline=asyncio.get_running_loop().time() + 1,
        )
        assert await client.read_load() == _load(partition)
        assert await client.read_load() == _load(partition)
        with pytest.raises(VertexBatchEvidenceError, match="original ADC"):
            await client.read_load()
    assert tokens == ["Bearer synthetic-token-12345", "Bearer refreshed-token"]


@pytest.mark.asyncio
async def test_idempotent_bigquery_load_request_has_its_own_scoped_upload_session(
    partition: VertexBatchPartition,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="httpx2")
    access_value = _access(partition)
    payload = b"".join(encode_member(key, _REQUEST) for key in _KEYS)
    actions: list[str] = []
    checks: list[None] = []

    async def access() -> VertexBatchAccess:
        return access_value

    async def wire(request: httpx2.Request) -> httpx2.Response:
        actions.append(request.method)
        assert request.url.host == "bigquery.googleapis.com"
        if request.method == "POST":
            assert request.url.params["uploadType"] == "resumable"
            assert request.headers["x-upload-content-length"] == str(len(payload))
            assert json.loads(await request.aread()) == partition.load_request()
            return _response(
                200,
                location=(
                    "https://bigquery.googleapis.com/upload/bigquery/v2/projects/"
                    "synthetic-project/jobs?uploadType=resumable&upload_id=fixture"
                ),
            )
        assert request.method == "PUT"
        assert (
            request.headers["content-range"]
            == f"bytes 0-{len(payload) - 1}/{len(payload)}"
        )
        assert await request.aread() == payload
        return _response(201, _load(partition))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:
        client = VertexBatchClient(
            partition,
            access_value.authority,
            http=http,
            access=access,
            deadline=asyncio.get_running_loop().time() + 1,
        )
        session = await client.start_load(guard=lambda: checks.append(None))
        receipt = await client.upload_chunk(
            session, offset=0, data=payload, guard=lambda: checks.append(None)
        )
        with pytest.raises(VertexBatchEvidenceError, match="another partition"):
            await client.read_upload(
                replace(session, partition_id="e" * 64),
                guard=lambda: checks.append(None),
            )
    assert receipt.job == _load(partition)
    assert receipt.received == len(payload)
    assert actions == ["POST", "PUT"]
    assert len(checks) == 2
    assert "upload_id" not in caplog.text
    logging.getLogger("httpx2").info("unrelated request")
    assert "unrelated request" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_lost_vertex_create_acknowledgment_does_not_replay_create(
    partition: VertexBatchPartition, conflict: bool
) -> None:
    access_value = _access(partition)
    table = _table(partition, partition.input_table)
    staging = verify_loaded_input(
        partition,
        load=_load(partition),
        before=table,
        after=table,
        rows=({"member_key": key, "request": _REQUEST} for key in _KEYS),
        expected_members={
            key: bytes_digest(encode_member(key, _REQUEST)) for key in _KEYS
        },
    )
    events: list[str] = []

    async def access() -> VertexBatchAccess:
        return access_value

    async def wire(request: httpx2.Request) -> httpx2.Response:
        events.append(request.method)
        if request.url.host == "bigquery.googleapis.com":
            assert request.method == "GET"
            assert request.url.path.endswith(partition.input_table)
            return _response(200, table)
        assert request.url.host == "us-central1-aiplatform.googleapis.com"
        if request.method == "POST":
            assert json.loads(await request.aread()) == partition.create_request()
            raise httpx2.ReadError("private transport details", request=request)
        assert request.method == "GET"
        assert request.url.params["filter"] == f'displayName="{partition.display_name}"'
        if "pageToken" not in request.url.params:
            return _response(
                200,
                {"batchPredictionJobs": [_job(partition)], "nextPageToken": "page2"},
            )
        candidate = _job(partition)
        candidate["name"] = f"{partition.scope.job_parent}/batchPredictionJobs/2345"
        return _response(200, {"batchPredictionJobs": [candidate] if conflict else []})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:

        def client() -> VertexBatchClient:
            return VertexBatchClient(
                partition,
                access_value.authority,
                http=http,
                access=access,
                deadline=asyncio.get_running_loop().time() + 1,
            )

        with pytest.raises(OSError, match="transport did not complete") as failure:
            await client().create_job(staging, guard=lambda: None)
        assert "private" not in str(failure.value)
        if conflict:
            with pytest.raises(VertexBatchEvidenceError, match="multiple matching"):
                await client().recover_job()
        else:
            recovered = await client().recover_job()
            assert recovered is not None
            assert recovered.job_id == "1234"
    assert events == ["GET", "POST", "GET", "GET"]


@pytest.mark.asyncio
async def test_snapshot_page_checks_the_committed_generation_after_the_read(
    partition: VertexBatchPartition,
) -> None:
    access_value = _access(partition)
    job = verify_job(partition, _job(partition))
    source = _table(partition, partition.output_table)
    snapshot = _snapshot(partition)
    output = verify_output_snapshot(
        partition,
        job,
        source_before=source,
        source_after=source,
        snapshot=snapshot,
        copy_job=_copy(partition, source),
    )
    events: list[str] = []

    async def access() -> VertexBatchAccess:
        return access_value

    async def wire(request: httpx2.Request) -> httpx2.Response:
        events.append(request.url.path)
        assert request.method == "GET"
        if request.url.path.endswith("/data"):
            assert request.url.params["pageToken"] == "step2"
            return _response(200, {"totalRows": "2", "rows": []})
        return _response(
            200, snapshot if len(events) == 1 else snapshot | {"etag": "replaced"}
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:
        client = VertexBatchClient(
            partition,
            access_value.authority,
            http=http,
            access=access,
            deadline=asyncio.get_running_loop().time() + 1,
        )
        with pytest.raises(VertexBatchEvidenceError, match="snapshot changed"):
            await client.read_snapshot_page(
                output, token="step2", limit=2, already_read=1, expected_keys=set(_KEYS)
            )
    assert len(events) == 3


@pytest.mark.parametrize("problem", [None, "duplicate", "missing", "conflict", "count"])
def test_snapshot_pages_use_member_ids_and_distinguish_failures(
    partition: VertexBatchPartition, problem: str | None
) -> None:
    job = verify_job(partition, _job(partition))
    source = _table(partition, partition.output_table)
    output = verify_output_snapshot(
        partition,
        job,
        source_before=source,
        source_after=source,
        snapshot=_snapshot(partition),
        copy_job=_copy(partition, source),
    )
    success = json.dumps({"candidates": [{"finishReason": "STOP"}]})
    page = {
        "totalRows": "2",
        "rows": [
            {"f": [{"v": _KEYS[1]}, {"v": ""}, {"v": success}]},
            {"f": [{"v": _KEYS[0]}, {"v": "Provider member failure"}, {"v": "{}"}]},
        ],
    }
    rows = page["rows"]
    assert isinstance(rows, list)
    if problem == "duplicate":
        rows[0]["f"][0]["v"] = _KEYS[0]
    elif problem == "missing":
        rows[0]["f"][0].clear()
    elif problem == "conflict":
        rows[1]["f"][2]["v"] = success
    elif problem == "count":
        rows.pop()
    if problem is not None:
        with pytest.raises(VertexBatchEvidenceError):
            read_result_page(
                output,
                page,
                expected_keys=set(_KEYS),
                requested_token=None,
                already_read=0,
                limit=2,
            )
        return
    result = read_result_page(
        output,
        page,
        expected_keys=set(_KEYS),
        requested_token=None,
        already_read=0,
        limit=2,
    )
    assert [(row.key, row.failed) for row in result.rows] == [
        (_KEYS[1], False),
        (_KEYS[0], True),
    ]
    assert result.next_token is None


@pytest.mark.asyncio
@pytest.mark.parametrize("use_number", [False, True])
async def test_adc_project_alias_and_rotating_token_use_same_iam_identity(
    partition: VertexBatchPartition, monkeypatch: pytest.MonkeyPatch, use_number: bool
) -> None:
    class Credentials:
        valid = False
        token: str | None = None
        quota_project_id = "synthetic-quota"

        def refresh(self, request: Callable[..., Any]) -> None:
            raise AssertionError("fixture attempted to use Google credential refresh")

    credentials = Credentials()
    scope = partition.scope
    seen: list[tuple[str, str]] = []
    token_counter = 0

    def refresh(argument: Credentials, remaining: float) -> tuple[str, str, str]:
        nonlocal token_counter
        assert argument is credentials and remaining > 0
        token_counter += 1
        credentials.valid = True
        credentials.token = f"synthetic-refreshed-token-{token_counter}"
        return credentials.token, _EMAIL, credentials.quota_project_id

    def resolve(remaining: float) -> Credentials:
        assert remaining > 0
        return credentials

    def credential_mode(argument: Credentials) -> str:
        assert argument is credentials
        return "service_account"

    monkeypatch.setattr(_vertex_batch_adc, "_resolve", resolve)
    monkeypatch.setattr(_vertex_batch_adc, "_refresh", refresh)
    monkeypatch.setattr(_vertex_batch_adc, "_credential_mode", credential_mode)
    iam = {"email": _EMAIL, "uniqueId": "12345"}

    async def wire(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET"
        seen.append((request.url.host, request.headers["authorization"]))
        if request.url.host == "cloudresourcemanager.googleapis.com":
            if not use_number:
                assert request.url.path == f"/v1/projects/{scope.runtime.project}"
                return _response(
                    200,
                    {
                        "projectNumber": scope.project_number,
                        "projectId": scope.runtime.project,
                        "lifecycleState": "ACTIVE",
                    },
                )
            assert request.url.path == f"/v3/projects/{scope.project_number}"
            return _response(
                200,
                {
                    "name": f"projects/{scope.project_number}",
                    "projectId": scope.runtime.project,
                    "state": "ACTIVE",
                },
            )
        assert request.url.host == "iam.googleapis.com"
        assert request.url.path.endswith(_EMAIL)
        return _response(200, iam)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:
        adc = await _vertex_batch_adc.VertexBatchADC.discover(
            replace(scope.runtime, project=scope.project_number)
            if use_number
            else scope.runtime,
            scope.dataset,
            http=http,
            deadline=asyncio.get_running_loop().time() + 1,
        )
        initial = await adc.access()
        credentials.valid = False
        refreshed = await adc.access()
        assert refreshed.authority == initial.authority
        assert refreshed.token != initial.token
        credentials.valid = False
        iam["uniqueId"] = "54321"
        with pytest.raises(VertexBatchEvidenceError, match="original Vertex authority"):
            await adc.access()
    assert [host for host, _ in seen] == [
        "cloudresourcemanager.googleapis.com",
        "iam.googleapis.com",
        "iam.googleapis.com",
        "iam.googleapis.com",
    ]


@pytest.mark.asyncio
async def test_fresh_client_recovers_bigquery_load_and_verifies_paged_members(
    partition: VertexBatchPartition,
) -> None:
    access_value = _access(partition)
    payload = b"".join(encode_member(key, _REQUEST) for key in _KEYS)
    sealed = BatchUpload(
        ArtifactIdentity(
            sha256=partition.input_sha256,
            byte_length=len(payload),
            media_type="application/x-ndjson",
        ),
        BytesIO(payload),
    )
    load_completed = False
    events: list[str] = []

    async def access() -> VertexBatchAccess:
        return access_value

    async def wire(request: httpx2.Request) -> httpx2.Response:
        nonlocal load_completed
        assert request.url.host == "bigquery.googleapis.com"
        path = request.url.path
        events.append(request.method)
        if request.method == "POST":
            assert not load_completed
            return _response(
                200,
                location=(
                    "https://bigquery.googleapis.com/upload/bigquery/v2/projects/"
                    "synthetic-project/jobs?uploadType=resumable&upload_id=fixture"
                ),
            )
        if request.method == "PUT":
            assert not load_completed
            assert await request.aread() == payload
            load_completed = True
            return _response(201, _load(partition))
        if path.endswith(partition.load_id):
            return (
                _response(200, _load(partition)) if load_completed else _response(404)
            )
        assert load_completed
        if path.endswith("/data"):
            second = request.url.params.get("pageToken") == "second"
            key = _KEYS[0] if second else _KEYS[1]
            row = {"f": [{"v": key}, {"v": json.dumps(_REQUEST)}]}
            result: dict[str, object] = {"totalRows": "2", "rows": [row]}
            if not second:
                result["pageToken"] = "second"
            return _response(200, result)
        assert path.endswith(partition.input_table)
        return _response(200, _table(partition, partition.input_table))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:

        def client() -> VertexBatchClient:
            return VertexBatchClient(
                partition,
                access_value.authority,
                http=http,
                access=access,
                deadline=asyncio.get_running_loop().time() + 1,
            )

        load = await client().stage_input(sealed, guard=lambda: None)
        assert events == ["GET", "POST", "PUT"]

        def forbid_second_load() -> None:
            raise AssertionError("fresh client attempted to start a second load")

        resumed = client()
        assert await resumed.stage_input(sealed, guard=forbid_second_load) == load
        evidence = await resumed.verify_input(
            load,
            expected_members={
                key: bytes_digest(encode_member(key, _REQUEST)) for key in _KEYS
            },
        )
        assert evidence.table.rows == 2
    assert events == ["GET", "POST", "PUT"] + ["GET"] * 5


def test_vertex_screening_keeps_assessment_and_usage_once_per_member() -> None:
    answer = {"category": 2}
    body = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "private thinking", "thought": True},
                        {"text": json.dumps(answer)},
                    ],
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 2,
            "totalTokenCount": 27,
        },
    }
    first = screen_vertex_member(
        VertexBatchResultRow(_KEYS[0], body, False),
        private_values=(),
        record_limit=4096,
    )
    sibling = screen_vertex_member(
        VertexBatchResultRow(_KEYS[1], body, False),
        private_values=(),
        record_limit=4096,
    )
    assert first.observation_key != sibling.observation_key
    assert b"private thinking" not in first.raw
    assert parse_vertex_member(first).output == answer
    assert first.evidence is not None and first.evidence.usage is not None
    assert first.evidence.usage.input_tokens == 20
    assert first.evidence.usage.output_tokens == 5
    assert first.evidence.usage.reasoning_tokens == 2
    assert first.evidence.usage.total_tokens == 27
    failed = screen_vertex_member(
        VertexBatchResultRow(_KEYS[0], None, True), private_values=(), record_limit=4096
    )
    assert parse_vertex_member(failed).kind == "provider_error"
    assert failed.evidence is not None and failed.evidence.usage is not None
    assert failed.evidence.usage.total_tokens is None


def test_vertex_partition_honors_both_encoded_study_bounds(
    partition: VertexBatchPartition,
) -> None:
    default = replace(partition, member_count=5_000, input_bytes=32 * 1024**2)
    assert default.capacity.limits.max_members == 5_000
    with pytest.raises(VertexBatchEvidenceError):
        replace(default, member_count=5_001)
    with pytest.raises(VertexBatchEvidenceError):
        replace(default, input_bytes=default.input_bytes + 1)

    capacity = GeminiBatchStudyCapacityV1(
        backend="vertex", max_requests=25_000, max_input_bytes=128 * 1024**2
    )
    expanded = replace(
        partition, member_count=25_000, input_bytes=128 * 1024**2, capacity=capacity
    )
    assert expanded.capacity.limits.max_input_bytes == 128 * 1024**2
    with pytest.raises(VertexBatchEvidenceError):
        replace(expanded, capacity=GeminiBatchStudyCapacityV1(backend="developer"))


@pytest.mark.asyncio
@pytest.mark.resource
async def test_vertex_wire_stages_128_mib_in_bounded_resumable_chunks(
    partition: VertexBatchPartition, tmp_path: Path
) -> None:
    size = 128 * 1024**2
    row_size = 256 * 1024
    path = tmp_path / "sealed.ndjson"
    digest = sha256()
    with path.open("wb") as body:
        for i in range(size // row_size):
            key = f"{i:064x}"
            request = {"contents": [{"role": "user", "parts": [{"text": ""}]}]}
            padding = row_size - len(encode_member(key, request))
            request = {
                "contents": [{"role": "user", "parts": [{"text": "x" * padding}]}]
            }
            line = encode_member(key, request)
            assert len(line) == row_size
            digest.update(line)
            body.write(line)
    expanded = replace(
        partition,
        input_sha256=digest.hexdigest(),
        input_bytes=size,
        member_count=size // row_size,
        capacity=GeminiBatchStudyCapacityV1(backend="vertex", max_input_bytes=size),
    )
    access_value = _access(expanded)
    read = 0
    max_chunk = 0
    ledger = sha256()

    async def access() -> VertexBatchAccess:
        return access_value

    async def wire(request: httpx2.Request) -> httpx2.Response:
        nonlocal read, max_chunk
        assert request.url.host == "bigquery.googleapis.com"
        if request.method == "GET":
            return _response(404)
        if request.method == "POST":
            assert json.loads(await request.aread()) == expanded.load_request()
            return _response(
                200,
                location=(
                    "https://bigquery.googleapis.com/upload/bigquery/v2/projects/"
                    "synthetic-project/jobs?uploadType=resumable&upload_id=fixture"
                ),
            )
        data = await request.aread()
        assert (
            request.headers["content-range"]
            == f"bytes {read}-{read + len(data) - 1}/{size}"
        )
        assert 0 < len(data) <= 8 * 1024**2
        ledger.update(data)
        read += len(data)
        max_chunk = max(max_chunk, len(data))
        if read < size:
            return _response(308, range=f"bytes=0-{read - 1}")
        assert (read, ledger.hexdigest()) == (size, expanded.input_sha256)
        return _response(201, _load(expanded))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire)) as http:
        client = VertexBatchClient(
            expanded,
            access_value.authority,
            http=http,
            access=access,
            deadline=asyncio.get_running_loop().time() + 90,
        )
        with path.open("rb") as stream:
            result = await client.stage_input(
                BatchUpload(
                    ArtifactIdentity(
                        sha256=expanded.input_sha256,
                        byte_length=size,
                        media_type="application/x-ndjson",
                    ),
                    stream,
                ),
                guard=lambda: None,
            )
    assert result == _load(expanded)
    assert read == size
    assert max_chunk == 8 * 1024**2
