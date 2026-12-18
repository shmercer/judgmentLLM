"""Verify a full keyed BigQuery source before projecting its assessment rows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

from pydantic import Field

from judgmentllm.batch_models import BatchCursorV1, BatchShardV1
from judgmentllm.config import RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_batch_models import RPCCode
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import fact, latest, register
from judgmentllm.preparation.batch import verified_gemini_study_members
from judgmentllm.providers.vertex_batch_response import (
    VertexBatchScreenedRowV1,
    restore_vertex_member,
    screen_vertex_member,
)
from judgmentllm.transport import _contract  # pyright: ignore[reportPrivateUsage]
from judgmentllm.vertex_batch_evidence import (
    VertexBatchEvidenceError,
    VertexBatchOutputV1,
    verify_output_snapshot,
)
from judgmentllm.vertex_batch_models import VertexBatchStatusV1

if TYPE_CHECKING:
    from judgmentllm.execution.vertex_batch import VertexBatchSession
    from judgmentllm.providers.vertex_batch import VertexBatchClient

SOURCE = "vertex-result:"
SNAPSHOT = "vertex-snapshot:"
SCAN = "vertex-scan:"
PAGE = "vertex-page:"
PAGE_ROWS = 16


def _time_travel_expired(terminal_time: str, window: object) -> bool:
    if window is None:
        hours = 168
    elif (
        isinstance(window, str)
        and window.isascii()
        and window.isdecimal()
        and len(window) <= 3
    ):
        hours = int(window)
    else:
        hours = 0
    if not 48 <= hours <= 168:
        raise VertexBatchEvidenceError("BigQuery dataset time-travel window is invalid")
    return datetime.now(UTC) - datetime.fromisoformat(terminal_time) >= timedelta(
        hours=hours
    )


class VertexReadPageV1(EvidenceModel):
    source_id: SHA256
    first: int = Field(ge=0)
    request_token: str | None = Field(repr=False)
    next_token: str | None = Field(repr=False)
    rows: tuple[tuple[SHA256, SHA256, RPCCode | None], ...] = Field(
        max_length=PAGE_ROWS
    )
    media: ArtifactIdentity | None


class VertexScanV1(EvidenceModel):
    source_id: SHA256
    count: int = Field(ge=0)
    pages: int = Field(ge=0)
    next_token: str | None = Field(repr=False)
    exhausted: bool
    prefix_sha256: SHA256


def vertex_source_id(
    status: VertexBatchStatusV1, output: VertexBatchOutputV1, prior: str | None = None
) -> str:
    source = semantic_digest(
        "vertex-batch-snapshot-source-v1", [status.submission_id, status, output]
    )
    if (
        prior is not None
        and prior != source
        and output.row_screen_version is None
        and status.state != "completed"
        and status.job.output_sha256 is not None
    ):
        historical = status.model_copy(update={"state": "completed"})
        if (
            semantic_digest(
                "vertex-batch-snapshot-source-v1",
                [status.submission_id, historical, output],
            )
            == prior
        ):
            return prior
    return source


async def _snapshot(
    session: VertexBatchSession, client: VertexBatchClient, status: VertexBatchStatusV1
) -> VertexBatchOutputV1 | None:
    job = status.job
    entity = SNAPSHOT + status.submission_id
    output = latest(
        session.repository,
        session.run_id,
        "cursor",
        entity,
        VertexBatchOutputV1,
        require_retained=True,
    )
    if output is not None:
        if (
            output.operation_id != client.partition.operation_id
            or output.job_id != job.job_id
            or output.source_table.table_sha256 != job.output_sha256
        ):
            raise IntegrityError("Vertex snapshot differs from its original Job")
        return output
    if await client.read_job(job) != job:
        raise VertexBatchEvidenceError("Vertex terminal Job changed before snapshot")
    copy = await client.read_snapshot_job()
    assert job.end_time is not None
    if copy is None:
        dataset = await client.read_dataset()
        if _time_travel_expired(job.end_time, dataset.get("maxTimeTravelHours")):
            raise VertexBatchEvidenceError(
                "BigQuery time travel expired before the original Vertex result was snapshotted. "
                "Only an already verified snapshot or retained local evidence can recover it."
            )
    source = await client.read_table("output")
    if copy is None:
        copy = await client.create_snapshot(job, source, guard=session.guard)
    copy_status = copy.get("status")
    if isinstance(copy_status, dict) and cast(dict[str, object], copy_status).get(
        "state"
    ) in (
        "PENDING",
        "RUNNING",
    ):
        return None
    if isinstance(copy_status, dict) and cast(dict[str, object], copy_status).get(
        "errorResult"
    ):
        raise VertexBatchEvidenceError(
            "BigQuery could not snapshot the original Vertex result at its terminal time. "
            "Check the dataset time-travel window, original table retention, and snapshot permissions."
        )
    output = verify_output_snapshot(
        client.partition,
        job,
        source_before=source,
        source_after=await client.read_table("output"),
        snapshot=await client.read_table("snapshot"),
        copy_job=copy,
    ).model_copy(update={"row_screen_version": 2})
    if await client.read_job(job) != job:
        raise VertexBatchEvidenceError("Vertex terminal Job changed during snapshot")
    fact(
        session.repository,
        session.run_id,
        session.token,
        "cursor",
        entity,
        output,
        settle=session.guard,
    )
    session.checkpoint("after_vertex_snapshot", status.submission_id)
    return output


def _page(session: VertexBatchSession, source_id: str, number: int) -> VertexReadPageV1:
    value = latest(
        session.repository,
        session.run_id,
        "cursor",
        f"{PAGE}{source_id}:{number}",
        VertexReadPageV1,
        require_retained=True,
    )
    if value is None or value.source_id != source_id:
        raise IntegrityError("Vertex result page differs from its original snapshot")
    return value


async def _screened_page(
    session: VertexBatchSession,
    client: VertexBatchClient,
    output: VertexBatchOutputV1,
    keys: set[str],
    *,
    token: str | None,
    position: int,
) -> tuple[tuple[tuple[str, bytes, int | None], ...], str | None]:
    page = await client.read_snapshot_page(
        output,
        token=token,
        limit=PAGE_ROWS,
        already_read=position,
        expected_keys=keys,
    )
    limit = session.context.limits.max_record_bytes
    safe_rows = tuple(
        (
            row.key,
            screen_vertex_member(
                row,
                private_values=(),
                record_limit=limit,
                legacy_sdk_metadata=output.row_screen_version is None,
            ).raw,
            row.terminal_rpc_code,
        )
        for row in page.rows
    )
    return safe_rows, page.next_token


async def collect_vertex_result(
    session: VertexBatchSession,
    shard: BatchShardV1,
    submission: SubmissionRecord,
    status: VertexBatchStatusV1,
) -> bool:
    """Resume either snapshot screening or local projection from durable pages."""
    prepared = session.prepared
    assert prepared is not None and isinstance(prepared.spec, RunSpecV3)
    client = session.client(shard)
    output = await _snapshot(session, client, status)
    if output is None:
        return False
    identifier = submission.submission_id
    retained_scan = latest(
        session.repository,
        session.run_id,
        "cursor",
        SCAN + identifier,
        VertexScanV1,
        require_retained=True,
    )
    source_id = vertex_source_id(
        status, output, retained_scan.source_id if retained_scan is not None else None
    )
    source_origin = semantic_digest("vertex-batch-pages-origin-v1", source_id)
    members = {
        member.member_key: member
        for member in verified_gemini_study_members(
            prepared, shard, check=session.guard
        )
    }
    keys = set(members)
    scan = retained_scan or VertexScanV1(
        source_id=source_id,
        count=0,
        pages=0,
        next_token=None,
        exhausted=False,
        prefix_sha256=source_origin,
    )
    if (
        scan.source_id != source_id
        or scan.count > output.snapshot.rows
        or scan.pages > max(1, output.snapshot.rows)
        or scan.exhausted
        and (scan.count != output.snapshot.rows or scan.next_token is not None)
    ):
        raise IntegrityError(
            "Vertex collection scan differs from its original snapshot"
        )
    seen: set[str] = set()
    tokens: set[str] = set()
    position = 0
    next_token = None
    page_prefix = source_origin
    for number in range(scan.pages):
        session.guard()
        page = _page(session, source_id, number)
        page_keys = {key for key, _, _ in page.rows}
        if (
            page.first != position
            or page.request_token != next_token
            or len(page_keys) != len(page.rows)
            or page_keys & seen
            or not page_keys <= keys
            or page.next_token in tokens
            or page.next_token is None
            and number + 1 != scan.pages
        ):
            raise IntegrityError("Vertex result page sequence changed")
        if page.next_token is not None:
            tokens.add(page.next_token)
        seen.update(page_keys)
        position += len(page.rows)
        next_token = page.next_token
        page_prefix = _page_chain(page_prefix, page)
    if (position, next_token, page_prefix) != (
        scan.count,
        scan.next_token,
        scan.prefix_sha256,
    ):
        raise IntegrityError("Vertex collection prefix differs from its cursor")
    while not scan.exhausted:
        screened, next_token = await _screened_page(
            session,
            client,
            output,
            keys,
            token=scan.next_token,
            position=scan.count,
        )
        page_keys = {key for key, _, _ in screened}
        if page_keys & seen or next_token in tokens:
            raise VertexBatchEvidenceError("Vertex result source repeats a key or page")
        seen.update(page_keys)
        if next_token is not None:
            tokens.add(next_token)
        media = (
            session.store.put_stream(
                (raw + b"\n" for _, raw, _ in screened), "application/x-ndjson"
            )
            if session.manifest.capture == "full" and screened
            else None
        )
        page = VertexReadPageV1(
            source_id=source_id,
            first=scan.count,
            request_token=scan.next_token,
            next_token=next_token,
            rows=tuple((key, bytes_digest(raw), code) for key, raw, code in screened),
            media=media,
        )
        updated = VertexScanV1(
            source_id=source_id,
            count=scan.count + len(screened),
            pages=scan.pages + 1,
            next_token=next_token,
            exhausted=next_token is None,
            prefix_sha256=_page_chain(scan.prefix_sha256, page),
        )
        with session.repository.execution_transaction(session.run_id, session.token):
            if media is not None:
                register(session.repository, session.run_id, media)
            fact(
                session.repository,
                session.run_id,
                session.token,
                "cursor",
                f"{PAGE}{source_id}:{scan.pages}",
                page,
                settle=session.guard,
            )
            fact(
                session.repository,
                session.run_id,
                session.token,
                "cursor",
                SCAN + identifier,
                updated,
                settle=session.guard,
            )
        scan = updated
        session.checkpoint("after_vertex_result_page", identifier)
    index_sha = bytes_digest(canonical_bytes(scan))
    prior = latest(
        session.repository,
        session.run_id,
        "cursor",
        SOURCE + identifier,
        BatchCursorV1,
        require_retained=True,
    )
    origin = semantic_digest("vertex-batch-member-origin-v1", source_id)
    digest = origin
    position = prior.position if prior is not None else 0
    if prior is not None and (
        prior.source_id != source_id
        or prior.submission_id != identifier
        or prior.run_id != session.run_id
        or prior.index_sha256 != index_sha
        or prior.position > scan.count
        or prior.exhausted != (prior.position == scan.count)
    ):
        raise IntegrityError("Vertex member cursor differs from its original scan")
    if not scan.count:
        _advance(session, identifier, source_id, index_sha, origin, 0, exhausted=True)
        return True
    for number in range(scan.pages):
        session.guard()
        page = _page(session, source_id, number)
        raw_rows: tuple[bytes, ...] | None = None
        for offset, (key, expected, code) in enumerate(page.rows):
            index = page.first + offset
            if index < position:
                digest = _chain(digest, key, expected)
                continue
            if (
                index == position
                and prior is not None
                and digest != prior.prefix_sha256
            ):
                raise IntegrityError("Vertex member cursor prefix differs")
            if session.budget.result_rows >= session.budget.options.max_result_rows:
                return False
            if raw_rows is None:
                if page.media is not None:
                    raw_rows = tuple(session.store.read(page.media).splitlines())
                else:
                    replayed, token = await _screened_page(
                        session,
                        client,
                        output,
                        keys,
                        token=page.request_token,
                        position=page.first,
                    )
                    if (
                        token != page.next_token
                        or tuple(
                            (uid, bytes_digest(raw), code)
                            for uid, raw, code in replayed
                        )
                        != page.rows
                    ):
                        raise VertexBatchEvidenceError(
                            "Vertex snapshot replay differs from its page proof"
                        )
                    raw_rows = tuple(raw for _, raw, _ in replayed)
                if len(raw_rows) != len(page.rows):
                    raise IntegrityError(
                        "Vertex retained result page has a different length"
                    )
            session.io.physical_step()
            raw = raw_rows[offset]
            if bytes_digest(raw) != expected:
                raise IntegrityError(
                    "Vertex retained result differs from its row proof"
                )
            result = VertexBatchScreenedRowV1.model_validate_json(raw)
            if result.key != key or result.terminal_rpc_code != code:
                raise IntegrityError(
                    "Vertex retained result differs from its scientific member"
                )
            member = members[key]
            dependency = prepared.dependency_for_request(member.request_uid)
            contract = _contract(
                prepared.spec, dependency.request, presentation_version=2
            )
            session.save_screened_member(
                member,
                submission,
                source_id,
                index,
                raw,
                (key, restore_vertex_member(raw), result.usage, raw, False),
                dependency,
                contract,
                session.guard,
            )
            digest = _chain(digest, key, expected)
            _advance(
                session,
                identifier,
                source_id,
                index_sha,
                digest,
                index + 1,
                exhausted=index + 1 == scan.count,
            )
            session.budget.result_rows += 1
    if prior is not None and prior.exhausted and digest != prior.prefix_sha256:
        raise IntegrityError("Vertex final member cursor prefix differs")
    return True


def _chain(prefix: str, key: str, digest: str) -> str:
    return semantic_digest("vertex-batch-member-prefix-v1", [prefix, key, digest])


def _page_chain(prefix: str, page: VertexReadPageV1) -> str:
    return semantic_digest("vertex-batch-snapshot-pages-v1", [prefix, page])


def _advance(
    session: VertexBatchSession,
    submission: str,
    source_id: str,
    index_sha256: str,
    digest: str,
    position: int,
    *,
    exhausted: bool,
) -> None:
    fact(
        session.repository,
        session.run_id,
        session.token,
        "cursor",
        SOURCE + submission,
        BatchCursorV1(
            run_id=session.run_id,
            submission_id=submission,
            source_id=source_id,
            position=position,
            index_sha256=index_sha256,
            prefix_sha256=digest,
            exhausted=exhausted,
        ),
        settle=session.guard,
    )
