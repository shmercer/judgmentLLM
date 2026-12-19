"""Bounded Vertex Batch and BigQuery wire operations.

The Gen AI SDK's public BatchJob projection does not retain all raw resource
fields. The Vertex evidence checks consume the named REST resources directly.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Set
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Literal, cast
from urllib.parse import parse_qs, urlsplit

import httpx2

from judgmentllm._gemini_batch_wire import has_escaped_batch_value
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.vertex import private_vertex_transport
from judgmentllm.vertex_batch_evidence import (
    VertexBatchAuthorityV1,
    VertexBatchEvidenceError,
    VertexBatchInputScan,
    VertexBatchJobV1,
    VertexBatchOutputV1,
    VertexBatchPartition,
    VertexBatchResultPage,
    VertexBatchStagedInputV1,
    read_result_page,
    snapshot_request,
    verify_job,
    verify_snapshot_generation,
    verify_staged_generation,
)

_CONTROL_LIMIT = 1_048_576
_PAGE_LIMIT = 24 * 1024**2
_UPLOAD_ALIGNMENT = 256 * 1024
_MAX_CHUNK = 8 * 1024**2
_BQ = "https://bigquery.googleapis.com/bigquery/v2/"
_UPLOAD = "https://bigquery.googleapis.com/upload/bigquery/v2/"
_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]{8,8192}")
_PAGE_TOKEN = re.compile(r"[A-Za-z0-9_+/=.~-]{1,8192}")


class VertexBatchHTTPError(OSError):
    """An HTTP error carries its status only, without untrusted response text."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Vertex Batch resource request returned HTTP {status}")


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise VertexBatchEvidenceError("Invalid Vertex Batch resource response")
    return cast(dict[str, object], value)


def _objects(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, list):
        raise VertexBatchEvidenceError("Invalid Vertex Batch resource list")
    return [_mapping(item) for item in cast(list[object], value)]


def _page_token(value: object) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not _PAGE_TOKEN.fullmatch(value):
        raise VertexBatchEvidenceError("Invalid Vertex Batch continuation token")
    return value


@dataclass(frozen=True, repr=False)
class VertexBatchAccess:
    authority: VertexBatchAuthorityV1
    token: str
    quota_project: str | None

    def headers_for(self, original: VertexBatchAuthorityV1) -> dict[str, str]:
        if (
            self.authority != original
            or not _TOKEN.fullmatch(self.token)
            or self.authority.quota_project_sha256
            != semantic_digest("vertex-gemini-batch-quota-v1", self.quota_project)
        ):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires the original ADC authority"
            )
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        }
        if self.quota_project is not None:
            headers["X-Goog-User-Project"] = self.quota_project
        return headers


@dataclass(frozen=True, repr=False)
class _Response:
    status: int
    headers: httpx2.Headers
    raw: bytes

    def object(self) -> Mapping[str, object]:
        try:
            return _mapping(decode_assessment_output(self.raw))
        except ValueError:
            raise VertexBatchEvidenceError(
                "Invalid Vertex Batch JSON response"
            ) from None


@dataclass(frozen=True, repr=False)
class BigQueryLoadSession:
    partition_id: str
    uri: str


@dataclass(frozen=True)
class BigQueryUploadResult:
    received: int
    job: Mapping[str, object] | None = None


class VertexBatchClient:
    """One authorized partition's bounded wire operations, with no automatic retries."""

    def __init__(
        self,
        partition: VertexBatchPartition,
        authority: VertexBatchAuthorityV1,
        *,
        http: httpx2.AsyncClient,
        access: Callable[[], Awaitable[VertexBatchAccess]],
        deadline: float,
        network_step: Callable[[], None] | None = None,
        receive_bytes: Callable[[int], None] | None = None,
    ):
        if partition.scope.scope_sha256 != authority.scope_sha256:
            raise VertexBatchEvidenceError("Vertex Batch resource scope changed")
        if not isfinite(deadline):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires a finite invocation deadline"
            )
        self.partition = partition
        self.authority = authority
        self.http = http
        self.access = access
        self.deadline = deadline
        self.network_step = network_step
        self.receive_bytes = receive_bytes

    def _check_deadline(self) -> None:
        if asyncio.get_running_loop().time() >= self.deadline:
            raise TimeoutError

    @property
    def _project_path(self) -> str:
        return f"projects/{self.partition.scope.runtime.project}"

    @property
    def _table_path(self) -> str:
        return f"{self._project_path}/datasets/{self.partition.scope.dataset}/tables/"

    @property
    def _jobs_url(self) -> str:
        scope = self.partition.scope
        return f"{scope.runtime.base_url}v1/{scope.job_parent}/batchPredictionJobs"

    async def _send(
        self,
        method: Literal["GET", "POST", "PUT"],
        url: str,
        *,
        guard: Callable[[], None] | None = None,
        content: bytes | None = None,
        request_headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        accept: tuple[int, ...] = (200,),
        max_bytes: int = _CONTROL_LIMIT,
    ) -> _Response:
        with private_vertex_transport():
            async with asyncio.timeout_at(self.deadline):
                if self.network_step is not None:
                    self.network_step()
                access = await self.access()
                headers = access.headers_for(self.authority)
                if request_headers is not None:
                    headers.update(request_headers)
                if guard is not None:
                    guard()
                self._check_deadline()
                try:
                    async with self.http.stream(
                        method,
                        url,
                        params=params,
                        headers=headers,
                        content=content,
                        follow_redirects=False,
                    ) as response:
                        if response.status_code not in accept:
                            raise VertexBatchHTTPError(response.status_code)
                        if (
                            response.headers.get("content-encoding", "identity")
                            != "identity"
                        ):
                            raise VertexBatchEvidenceError(
                                "Unexpected Vertex Batch content encoding"
                            )
                        length = response.headers.get("content-length")
                        if length is not None and (
                            not re.fullmatch(r"[0-9]{1,12}", length)
                            or int(length) > max_bytes
                        ):
                            raise VertexBatchEvidenceError(
                                "Vertex Batch response exceeds its byte limit"
                            )
                        raw = bytearray()
                        async for chunk in response.aiter_raw():
                            if self.receive_bytes is not None:
                                self.receive_bytes(len(chunk))
                            if len(raw) + len(chunk) > max_bytes:
                                raise VertexBatchEvidenceError(
                                    "Vertex Batch response exceeds its byte limit"
                                )
                            raw.extend(chunk)
                        if length is not None and len(raw) != int(length):
                            raise VertexBatchEvidenceError(
                                "Incomplete Vertex Batch response"
                            )
                        body = bytes(raw)
                        if has_escaped_batch_value(
                            body, (access.token.encode("ascii"),)
                        ):
                            raise VertexBatchEvidenceError(
                                "Unsafe Vertex Batch response"
                            )
                        return _Response(response.status_code, response.headers, body)
                except httpx2.HTTPError:
                    raise OSError("Vertex Batch transport did not complete") from None

    async def read_dataset(self) -> Mapping[str, object]:
        scope = self.partition.scope
        result = (
            await self._send(
                "GET", f"{_BQ}{self._project_path}/datasets/{scope.dataset}"
            )
        ).object()
        scope.verify_dataset(result)
        return result

    async def read_load(self) -> Mapping[str, object] | None:
        return await self._read_bigquery_job(self.partition.load_id)

    async def _read_bigquery_job(self, job_id: str) -> Mapping[str, object] | None:
        response = await self._send(
            "GET",
            f"{_BQ}{self._project_path}/jobs/{job_id}",
            params={"location": self.partition.scope.runtime.location},
            accept=(200, 404),
        )
        return response.object() if response.status == 200 else None

    async def stage_input(
        self, payload: BatchUpload, *, guard: Callable[[], None]
    ) -> Mapping[str, object]:
        """Reopen a deterministic load or forward a verified local file in chunks."""
        partition = self.partition
        if (payload.identity.sha256, payload.identity.byte_length) != (
            partition.input_sha256,
            partition.input_bytes,
        ):
            raise VertexBatchEvidenceError(
                "BigQuery load input differs from its partition seal"
            )
        if (retained := await self.read_load()) is not None:
            return retained
        payload.stream.seek(0)
        digest = sha256()
        count = 0
        while data := payload.stream.read(65_536):
            self._check_deadline()
            count += len(data)
            if count > partition.input_bytes:
                raise VertexBatchEvidenceError("BigQuery load input exceeds its seal")
            digest.update(data)
        if (
            count != partition.input_bytes
            or digest.hexdigest() != partition.input_sha256
        ):
            raise VertexBatchEvidenceError(
                "BigQuery load input differs from its partition seal"
            )
        try:
            session = await self.start_load(guard=guard)
        except VertexBatchHTTPError as error:
            if error.status == 409 and (retained := await self.read_load()) is not None:
                return retained
            raise
        offset = 0
        while offset < partition.input_bytes:
            payload.stream.seek(offset)
            length = min(_MAX_CHUNK, partition.input_bytes - offset)
            data = payload.stream.read(length)
            if len(data) != length:
                raise VertexBatchEvidenceError("BigQuery staged upload changed")
            result = await self.upload_chunk(
                session, offset=offset, data=data, guard=guard
            )
            if result.job is not None:
                return result.job
            if result.received <= offset:
                raise OSError("BigQuery resumable load did not advance")
            offset = result.received
        raise VertexBatchEvidenceError(
            "BigQuery load lacks its completion acknowledgment"
        )

    async def verify_input(
        self, load: Mapping[str, object], *, expected_members: Mapping[str, str]
    ) -> VertexBatchStagedInputV1:
        partition = self.partition
        before = await self.read_table("input")
        scan = VertexBatchInputScan(
            partition, load=load, before=before, expected_members=expected_members
        )
        params = {"maxResults": "128", "selectedFields": "member_key,request"}
        while True:
            resource = (
                await self._send(
                    "GET",
                    f"{_BQ}{self._table_path}{partition.input_table}/data",
                    params=params,
                    max_bytes=_PAGE_LIMIT,
                )
            ).object()
            rows = _objects(resource.get("rows", []))
            token = _page_token(resource.get("pageToken"))
            if resource.get("totalRows") != str(partition.member_count) or (
                token is not None and (not rows or token == params.get("pageToken"))
            ):
                raise VertexBatchEvidenceError(
                    "BigQuery load verification page changed"
                )
            for row in rows:
                self._check_deadline()
                cells = _objects(row.get("f"))
                if len(cells) != 2:
                    raise VertexBatchEvidenceError(
                        "BigQuery input row has an invalid shape"
                    )
                scan.row(
                    {"member_key": cells[0].get("v"), "request": cells[1].get("v")}
                )
            if token is None:
                return scan.finish(await self.read_table("input"))
            params["pageToken"] = token

    async def start_load(self, *, guard: Callable[[], None]) -> BigQueryLoadSession:
        partition = self.partition
        response = await self._send(
            "POST",
            f"{_UPLOAD}{self._project_path}/jobs",
            params={"uploadType": "resumable"},
            content=canonical_bytes(partition.load_request()),
            request_headers={
                "Content-Type": "application/json",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(partition.input_bytes),
            },
            accept=(200, 201),
            guard=guard,
        )
        locations = response.headers.get_list("location")
        if len(locations) != 1:
            raise VertexBatchEvidenceError("BigQuery did not return an upload session")
        self._check_upload_uri(locations[0])
        return BigQueryLoadSession(partition.operation_id, locations[0])

    def _check_upload_uri(self, uri: str) -> None:
        try:
            if len(uri) > 8_192:
                raise ValueError
            parsed = urlsplit(uri)
            query = parse_qs(parsed.query, strict_parsing=True, max_num_fields=2)
        except ValueError:
            raise VertexBatchEvidenceError(
                "Unverified BigQuery upload session address"
            ) from None
        identifiers = query.get("upload_id", [])
        if (
            parsed.scheme != "https"
            or parsed.netloc not in ("bigquery.googleapis.com", "www.googleapis.com")
            or parsed.path != f"/upload/bigquery/v2/{self._project_path}/jobs"
            or parsed.fragment
            or query.keys() - {"upload_id", "uploadType"}
            or query.get("uploadType", ["resumable"]) != ["resumable"]
            or len(identifiers) != 1
            or not _PAGE_TOKEN.fullmatch(identifiers[0])
        ):
            raise VertexBatchEvidenceError("Unverified BigQuery upload session address")

    async def upload_chunk(
        self,
        session: BigQueryLoadSession,
        *,
        offset: int,
        data: bytes,
        guard: Callable[[], None],
    ) -> BigQueryUploadResult:
        total = self.partition.input_bytes
        end = offset + len(data)
        if (
            not 0 <= offset < end <= total
            or len(data) > _MAX_CHUNK
            or end < total
            and len(data) % _UPLOAD_ALIGNMENT
        ):
            raise VertexBatchEvidenceError("Invalid BigQuery upload range")
        result = await self._put_load_session(
            session, data, f"bytes {offset}-{end - 1}/{total}", guard
        )
        if not offset <= result.received <= end:
            raise VertexBatchEvidenceError(
                "BigQuery upload acknowledgment conflicts with sent bytes"
            )
        return result

    async def read_upload(
        self, session: BigQueryLoadSession, *, guard: Callable[[], None]
    ) -> BigQueryUploadResult:
        return await self._put_load_session(
            session, b"", f"bytes */{self.partition.input_bytes}", guard
        )

    async def _put_load_session(
        self,
        session: BigQueryLoadSession,
        data: bytes,
        content_range: str,
        guard: Callable[[], None],
    ) -> BigQueryUploadResult:
        if session.partition_id != self.partition.operation_id:
            raise VertexBatchEvidenceError(
                "BigQuery upload session belongs to another partition"
            )
        self._check_upload_uri(session.uri)
        response = await self._send(
            "PUT",
            session.uri,
            content=data,
            request_headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(data)),
                "Content-Range": content_range,
            },
            accept=(200, 201, 308),
            guard=guard,
        )
        if response.status in (200, 201):
            return BigQueryUploadResult(self.partition.input_bytes, response.object())
        values = response.headers.get_list("range")
        if not values:
            return BigQueryUploadResult(0)
        if len(values) == 1 and (
            match := re.fullmatch(r"(?:bytes=)?0-([0-9]{1,12})", values[0])
        ):
            received = int(match[1]) + 1
            if received < self.partition.input_bytes:
                return BigQueryUploadResult(received)
        raise VertexBatchEvidenceError("Invalid BigQuery upload acknowledgment")

    async def create_job(
        self, staging: VertexBatchStagedInputV1, *, guard: Callable[[], None]
    ) -> VertexBatchJobV1:
        partition = self.partition
        verify_staged_generation(partition, staging, await self.read_table("input"))
        result = await self._send(
            "POST",
            self._jobs_url,
            content=canonical_bytes(partition.create_request()),
            request_headers={"Content-Type": "application/json"},
            accept=(200, 201),
            guard=guard,
        )
        return verify_job(partition, result.object())

    async def read_job(self, original: VertexBatchJobV1) -> VertexBatchJobV1:
        if original.operation_id != self.partition.operation_id:
            raise VertexBatchEvidenceError(
                "Vertex Job receipt belongs to another partition"
            )
        resource = (
            await self._send("GET", f"{self._jobs_url}/{original.job_id}")
        ).object()
        return verify_job(self.partition, resource, original=original)

    async def recover_job(self) -> VertexBatchJobV1 | None:
        candidate = None
        async for job in self._recovery_candidates():
            if candidate is not None:
                raise VertexBatchEvidenceError(
                    "Vertex create has multiple matching job candidates"
                )
            candidate = job
        return candidate

    async def _recovery_candidates(self) -> AsyncIterator[VertexBatchJobV1]:
        """Enumerate candidates under the original regional parent without forwarding."""
        display_name = self.partition.display_name
        params = {"filter": f'displayName="{display_name}"', "pageSize": "100"}
        seen: set[str] = set()
        while True:
            page = (await self._send("GET", self._jobs_url, params=params)).object()
            for resource in _objects(page.get("batchPredictionJobs", [])):
                if resource.get("displayName") != display_name:
                    raise VertexBatchEvidenceError(
                        "Vertex recovery list ignored its job filter"
                    )
                yield verify_job(self.partition, resource)
            token = _page_token(page.get("nextPageToken"))
            if token is None:
                return
            if token in seen:
                raise VertexBatchEvidenceError(
                    "Vertex recovery list repeated its continuation token"
                )
            seen.add(token)
            params["pageToken"] = token

    async def read_table(
        self, table: Literal["input", "output", "snapshot"]
    ) -> Mapping[str, object]:
        name = {
            "input": self.partition.input_table,
            "output": self.partition.output_table,
            "snapshot": self.partition.snapshot_table,
        }[table]
        return (await self._send("GET", f"{_BQ}{self._table_path}{name}")).object()

    async def read_snapshot_job(self) -> Mapping[str, object] | None:
        identifier = f"jllm_snapshot_{self.partition.operation_id}"
        return await self._read_bigquery_job(identifier)

    async def create_snapshot(
        self,
        job: VertexBatchJobV1,
        source: Mapping[str, object],
        *,
        guard: Callable[[], None],
    ) -> Mapping[str, object]:
        request = snapshot_request(self.partition, job, source)
        response = await self._send(
            "POST",
            f"{_BQ}{self._project_path}/jobs",
            content=canonical_bytes(request),
            request_headers={"Content-Type": "application/json"},
            accept=(200, 201, 409),
            guard=guard,
        )
        if response.status != 409:
            return response.object()
        retained = await self.read_snapshot_job()
        if retained is None:
            raise VertexBatchEvidenceError(
                "BigQuery snapshot job is awaiting reconciliation"
            )
        return retained

    async def read_snapshot_page(
        self,
        output: VertexBatchOutputV1,
        *,
        token: str | None,
        limit: int,
        already_read: int,
        expected_keys: Set[str],
    ) -> VertexBatchResultPage:
        if not 1 <= limit <= 128:
            raise VertexBatchEvidenceError("Invalid Vertex Batch result page size")
        params = {"maxResults": str(limit), "selectedFields": ",".join(output.columns)}
        if (continuation := _page_token(token)) is not None:
            params["pageToken"] = continuation
        partition = self.partition
        verify_snapshot_generation(partition, output, await self.read_table("snapshot"))
        page = (
            await self._send(
                "GET",
                f"{_BQ}{self._table_path}{partition.snapshot_table}/data",
                params=params,
                max_bytes=_PAGE_LIMIT,
            )
        ).object()
        verify_snapshot_generation(partition, output, await self.read_table("snapshot"))
        self._check_deadline()
        result = read_result_page(
            output,
            page,
            expected_keys=expected_keys,
            already_read=already_read,
            requested_token=token,
            limit=limit,
        )
        self._check_deadline()
        return result
