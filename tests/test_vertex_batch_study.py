"""Socket-free Vertex lifecycle through the public Batch Python services."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import httpx2
import pytest
from gemini_study_r_gate import check_gemini_study_schedule, check_r_study_audit
from test_vertex_batch_evidence import _ENDED, _STARTED, _millis, _response

from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import BatchControlOptionsV1, GeminiStudyOriginalJobV1
from judgmentllm.execution import _gemini_batch_retry_evidence, _vertex_batch_results
from judgmentllm.execution.batch_exports import BatchAuditReportV5
from judgmentllm.execution.native_batch import BatchSession
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    export_batch_provenance,
    get_batch_status,
    inspect_gemini_batch_retry,
    poll_batch,
    prepare_batch,
    resume_batch,
    retry_gemini_batch,
    submit_batch,
)
from judgmentllm.providers._vertex_batch_adc import VertexBatchADC
from judgmentllm.providers.vertex_batch import VertexBatchAccess
from judgmentllm.vertex_batch_evidence import VertexBatchScope, bind_authority
from judgmentllm.vertex_config import VertexRuntimeConfiguration
from scripts.gemini_batch_fixture import write_case

# Wire fixtures are confined to the test suite.
# pyright: reportPrivateUsage=false

PROJECT = "synthetic-project"
NUMBER = "123456789012"
REGION = "us-central1"
DATASET = "research_data"
ACCOUNT = "research@synthetic-project.iam.gserviceaccount.com"


class FakeADC:
    def __init__(self, scope: VertexBatchScope, account_id: str):
        self.authority = bind_authority(
            scope,
            credential_mode="impersonated_service_account",
            credential_account=ACCOUNT,
            quota_project=None,
            iam_account={"email": ACCOUNT, "uniqueId": account_id},
        )

    async def access(self) -> VertexBatchAccess:
        return VertexBatchAccess(self.authority, "fake-batch-token", None)


class VertexService:
    def __init__(self, comparative: bool):
        self.comparative = comparative
        self.loads: dict[str, dict[str, Any]] = {}
        self.uploads: dict[str, list[dict[str, Any]]] = {}
        self.partial_uploads: dict[str, bytearray] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.creates = 0
        self.downloads = 0
        self.hold_after_first = True
        self.result_page_limit = 1
        self.failure_jobs = frozenset(("1", "2"))
        self.failure_limit: int | None = None
        self.explanation_size = 0
        self.terminal_state = "JOB_STATE_SUCCEEDED"
        self.publish_output = True
        self.result_fault: str | None = None
        self.time_travel_hours: str | None = None
        self.snapshot_clock = datetime.fromisoformat(_ENDED) + timedelta(minutes=5)
        self.account_id = "12345"
        self.drop_create = False
        self.drop_snapshot_create = False

    def _table(self, table: str) -> dict[str, Any]:
        operation = table.rsplit("_", 1)[-1]
        snapshot = table.startswith("jllm_cut_")
        resource: dict[str, Any] = {
            "tableReference": self._ref(table),
            "location": REGION,
            "type": "SNAPSHOT" if snapshot else "TABLE",
            "creationTime": _millis(_ENDED),
            "lastModifiedTime": _millis(_ENDED),
            "etag": "proven-generation",
            "numRows": str(
                len(self.uploads[f"jllm_load_{operation}"])
                - int(
                    not table.startswith("jllm_in_") and self.result_fault == "missing"
                )
            ),
            "schema": {
                "fields": [
                    {"name": "member_key", "type": "STRING"},
                    {"name": "response", "type": "JSON"},
                    {"name": "status", "type": "JSON"},
                ]
            },
        }
        if snapshot:
            resource["snapshotDefinition"] = {
                "baseTableReference": self._ref(f"jllm_out_{operation}"),
                "snapshotTime": _ENDED,
            }
        return resource

    @staticmethod
    def _ref(table: str) -> dict[str, str]:
        return {"projectId": PROJECT, "datasetId": DATASET, "tableId": table}

    def _job(self, identifier: str) -> dict[str, Any]:
        resource = self.jobs[identifier]
        if identifier != "1" and self.hold_after_first:
            return resource
        table = resource["outputConfig"]["bigqueryDestination"]["outputUri"].rsplit(
            ".", 1
        )[-1]
        return resource | {
            "state": self.terminal_state,
            "endTime": _ENDED,
            **(
                {
                    "outputInfo": {
                        "bigqueryOutputDataset": f"bq://{PROJECT}.{DATASET}",
                        "bigqueryOutputTable": table,
                    }
                }
                if self.publish_output
                else {}
            ),
        }

    def _page(self, table: str, params: Mapping[str, str]) -> dict[str, Any]:
        operation = table.rsplit("_", 1)[-1]
        rows = self.uploads[f"jllm_load_{operation}"]
        if table.startswith("jllm_in_"):
            assert params["selectedFields"] == "member_key,request"
            start = int(params.get("pageToken", "0"))
            stop = min(len(rows), start + int(params["maxResults"]))
            return {
                "totalRows": str(len(rows)),
                "rows": [
                    {"f": [{"v": row["member_key"]}, {"v": json.dumps(row["request"])}]}
                    for row in rows[start:stop]
                ],
                **({"pageToken": str(stop)} if stop < len(rows) else {}),
            }
        self.downloads += 1
        offset = int(params.get("pageToken", "0"))
        count = len(rows) - int(self.result_fault == "missing")
        # Control the physical page size and return results out of input order.
        result: list[dict[str, Any]] = []
        stop = min(
            count,
            offset + self.result_page_limit,
            offset + int(params["maxResults"]),
        )
        for index in range(offset, stop):
            row = rows[-1 if self.result_fault == "disputed" else len(rows) - index - 1]
            assessment: dict[str, Any] = (
                {"winner_id": "essay_01"}
                if self.comparative
                else {
                    "scores": [
                        {"trait_id": "01", "category_label": "top"},
                        {"trait_id": "02", "category_label": "001"},
                    ]
                }
            )
            if self.explanation_size:
                for score in assessment.get("scores", ()):
                    score["explanation"] = "Supporting detail. " * self.explanation_size
            response = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": json.dumps(assessment)}],
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3},
            }
            job_id = next(
                identifier
                for identifier, job in self.jobs.items()
                if job["outputConfig"]["bigqueryDestination"]["outputUri"].endswith(
                    f"jllm_out_{operation}"
                )
            )
            has_failure = job_id in self.failure_jobs and (
                self.failure_limit is None or index < self.failure_limit
            )
            status = {"code": int(job_id) + 12} if has_failure else ""
            result.append(
                {
                    "f": [
                        {"v": row["member_key"]},
                        {"v": None if status else json.dumps(response)},
                        {"v": status},
                    ]
                }
            )
        return {
            "totalRows": str(count),
            "rows": result,
            **({"pageToken": str(stop)} if stop < count else {}),
        }

    async def wire(self, request: httpx2.Request) -> httpx2.Response:
        assert request.headers["Authorization"] == "Bearer fake-batch-token"
        path = request.url.path.split("/")
        last = path[-1]
        method = request.method
        if request.url.host == "bigquery.googleapis.com":
            if last == DATASET:
                return _response(
                    200,
                    {
                        "location": REGION,
                        "maxTimeTravelHours": self.time_travel_hours,
                        "datasetReference": {
                            "projectId": PROJECT,
                            "datasetId": DATASET,
                        },
                    },
                )
            if last == "jobs" and method == "POST":
                body = json.loads(await request.aread())
                job_id = body["jobReference"]["jobId"]
                if "copy" in body["configuration"]:
                    assert job_id not in self.snapshots
                    self.snapshots[job_id] = body | {"status": {"state": "DONE"}}
                    if self.drop_snapshot_create:
                        self.drop_snapshot_create = False
                        raise httpx2.ReadError(
                            "synthetic lost snapshot create response", request=request
                        )
                    return _response(200, self.snapshots[job_id])
                assert job_id not in self.loads
                self.loads[job_id] = body
                return _response(
                    200, location=str(request.url) + f"&upload_id={job_id}"
                )
            if last == "jobs" and method == "PUT":
                job_id = request.url.params["upload_id"]
                raw = await request.aread()
                assert job_id not in self.uploads
                accumulated = self.partial_uploads.setdefault(job_id, bytearray())
                match = request.headers["Content-Range"].removeprefix("bytes ")
                block, total = match.split("/")
                offset, last_byte = map(int, block.split("-"))
                assert offset == len(accumulated) and last_byte + 1 == offset + len(raw)
                accumulated.extend(raw)
                if len(accumulated) < int(total):
                    return _response(308, Range=f"bytes=0-{len(accumulated) - 1}")
                assert len(accumulated) == int(total)
                self.uploads[job_id] = [
                    json.loads(row) for row in accumulated.splitlines()
                ]
                del self.partial_uploads[job_id]
                assert all(
                    set(row) == {"member_key", "request"}
                    and "member_key" not in row["request"]
                    for row in self.uploads[job_id]
                )
                assert len({row["member_key"] for row in self.uploads[job_id]}) == len(
                    self.uploads[job_id]
                )
                self.loads[job_id].update(
                    status={"state": "DONE"},
                    statistics={
                        "load": {
                            "outputRows": str(len(self.uploads[job_id])),
                            "inputFileBytes": total,
                        }
                    },
                )
                return _response(200, self.loads[job_id])
            if path[-2] == "jobs":
                found = self.loads.get(last) or self.snapshots.get(last)
                return _response(200 if found is not None else 404, found)
            if last == "data":
                return _response(200, self._page(path[-2], request.url.params))
            assert path[-2] == "tables"
            return _response(200, self._table(last))
        assert request.url.host == f"{REGION}-aiplatform.googleapis.com"
        assert path[2:6] == ["projects", NUMBER, "locations", REGION]
        if last == "batchPredictionJobs":
            if method == "GET":
                return _response(
                    200,
                    {
                        "batchPredictionJobs": [
                            self._job(i)
                            for i, job in self.jobs.items()
                            if request.url.params["filter"]
                            == f'displayName="{job["displayName"]}"'
                        ]
                    },
                )
            self.creates += 1
            identifier = str(self.creates)
            body = json.loads(await request.aread())
            assert all(
                job["displayName"] != body["displayName"] for job in self.jobs.values()
            )
            self.jobs[identifier] = body | {
                "name": request.url.path.removeprefix("/v1/") + f"/{identifier}",
                "state": "JOB_STATE_PENDING",
                "createTime": _STARTED,
            }
            if self.drop_create:
                self.drop_create = False
                raise httpx2.ReadError(
                    "synthetic lost create response", request=request
                )
            return _response(200, self.jobs[identifier])
        assert method == "GET"
        return _response(200, self._job(last))


def install_vertex_fixture(
    monkeypatch: pytest.MonkeyPatch, service: VertexService
) -> None:
    class SnapshotClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            return service.snapshot_clock.astimezone(tz or UTC)

    monkeypatch.setattr(_vertex_batch_results, "datetime", SnapshotClock)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", PROJECT)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", REGION)
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_AUTH_MODE", "adc")
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_BATCH_PROJECT_NUMBER", NUMBER)
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_BATCH_DATASET", DATASET)

    async def discover(
        runtime: VertexRuntimeConfiguration, dataset: str, **_kwargs: object
    ) -> FakeADC:
        return FakeADC(VertexBatchScope(runtime, NUMBER, dataset), service.account_id)

    monkeypatch.setattr(VertexBatchADC, "discover", discover)

    def transport(**kwargs: object) -> httpx2.MockTransport:
        assert kwargs.get("retries") == 0 and kwargs.get("trust_env") is False
        return httpx2.MockTransport(service.wire)

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)


def _release_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, limit: int = 1
) -> tuple[VertexService, Path, str]:
    service = VertexService(comparative=False)
    service.failure_jobs = frozenset()
    install_vertex_fixture(monkeypatch, service)
    config = write_case(tmp_path, count=3)
    data = json.loads(config.read_bytes())
    data.update(provider="vertex", model="gemini-3.1-flash-lite")
    data["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "vertex.generate_content.response_json_schema",
    }
    config.write_text(json.dumps(data), encoding="utf-8")
    root = tmp_path / "store"
    prepared = prepare_batch(
        config,
        store=root,
        run_id="release",
        job_size=BatchJobSizeV1(max_requests=limit, max_input_bytes=32 * 1024**2),
    )
    assert prepared.source_manifest_sha256 is not None
    return service, root, prepared.source_manifest_sha256


@pytest.mark.parametrize(
    ("provider_state", "state"),
    [
        ("JOB_STATE_SUCCEEDED", "completed"),
        ("JOB_STATE_PARTIALLY_SUCCEEDED", "failed"),
        ("JOB_STATE_FAILED", "failed"),
        ("JOB_STATE_CANCELLED", "cancelled"),
        ("JOB_STATE_EXPIRED", "failed"),
    ],
)
@pytest.mark.parametrize("output", [True, False], ids=["output", "no-output"])
def test_vertex_terminal_state_and_wave_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_state: str,
    state: str,
    output: bool,
) -> None:
    service, root, seal = _release_case(tmp_path, monkeypatch, limit=2)
    service.terminal_state = provider_state
    service.publish_output = output
    submit_batch("release", store=root, gemini_vertex_seal=seal)
    poll_batch("release", store=root, gemini_vertex_seal=seal)
    blocked = submit_batch("release", store=root, gemini_vertex_seal=seal)
    assert blocked.batch.accepted_jobs == service.creates == 1
    collection = collect_batch(
        "release",
        store=root,
        gemini_vertex_seal=seal,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    assert collection.batch.missing_members == (2 if output else 3)
    assert service.creates == 1
    assert (
        submit_batch("release", store=root, gemini_vertex_seal=seal).batch.accepted_jobs
        == 1
    )
    settled = resume_batch("release", store=root, gemini_vertex_seal=seal)
    assert settled.original_jobs is not None
    first = settled.original_jobs[0]
    assert isinstance(first, GeminiStudyOriginalJobV1)
    assert first.provider_state == provider_state
    assert first.state == ("withheld" if state == "completed" and not output else state)
    assert settled.batch.missing_members == (1 if output else 3)
    audit = export_batch_provenance("release", store=root)
    assert audit.manifest.cut.member_receipt_count == (2 if output else 0)
    assert (
        export_batch_provenance(
            "release", store=root, bundle_id=audit.manifest.bundle_id
        ).manifest
        == audit.manifest
    )
    released = output and state == "completed"
    advanced = submit_batch("release", store=root, gemini_vertex_seal=seal)
    assert advanced.batch.accepted_jobs == service.creates == (2 if released else 1)
    assert (
        submit_batch("release", store=root, gemini_vertex_seal=seal).batch.accepted_jobs
        == service.creates
    )


@pytest.mark.parametrize("retained_snapshot", [False, True])
def test_vertex_time_travel_expiry_recovers_only_the_original_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_snapshot: bool,
) -> None:
    service, root, seal = _release_case(tmp_path, monkeypatch)
    service.time_travel_hours = "48"
    submit_batch("release", store=root, gemini_vertex_seal=seal)
    if retained_snapshot:

        def cut(stage: str, identity: str) -> None:
            if stage == "after_vertex_snapshot":
                raise OSError("synthetic interruption")

        partial = resume_batch(
            "release", store=root, gemini_vertex_seal=seal, _fault=cut
        )
        assert partial.outcome == "partial"
        assert len(service.snapshots) == 1 and service.downloads == 0
    service.snapshot_clock += timedelta(hours=49)
    if retained_snapshot:
        recovered = resume_batch("release", store=root, gemini_vertex_seal=seal)
        assert recovered.batch.missing_members == 2
        assert len(service.snapshots) == service.downloads == 1
    else:
        with pytest.raises(LifecycleError, match="time travel expired"):
            resume_batch("release", store=root, gemini_vertex_seal=seal)
        assert len(service.snapshots) == service.downloads == 0
        assert (
            submit_batch(
                "release", store=root, gemini_vertex_seal=seal
            ).batch.accepted_jobs
            == 1
        )


def test_vertex_recovers_snapshot_created_without_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, root, seal = _release_case(tmp_path, monkeypatch)
    service.time_travel_hours = "48"
    service.drop_snapshot_create = True
    submit_batch("release", store=root, gemini_vertex_seal=seal)
    poll_batch("release", store=root, gemini_vertex_seal=seal)

    interrupted = collect_batch("release", store=root, gemini_vertex_seal=seal)
    assert interrupted.outcome == "partial"
    assert interrupted.batch.missing_members == 3
    assert len(service.snapshots) == service.creates == 1
    assert service.downloads == 0
    snapshot_id = next(iter(service.snapshots))

    service.snapshot_clock += timedelta(hours=49)
    recovered = collect_batch("release", store=root, gemini_vertex_seal=seal)
    assert recovered.batch.missing_members == 2
    assert recovered.batch.accepted_jobs == service.creates == 1
    assert service.downloads == 1
    assert list(service.snapshots) == [snapshot_id]

    repeated = collect_batch("release", store=root, gemini_vertex_seal=seal)
    assert repeated.batch.missing_members == 2
    assert repeated.batch.accepted_jobs == service.creates == 1
    assert service.downloads == 1
    audit = export_batch_provenance("release", store=root)
    assert audit.manifest.cut.member_receipt_count == 1
    assert (
        export_batch_provenance(
            "release", store=root, bundle_id=audit.manifest.bundle_id
        ).manifest
        == audit.manifest
    )


@pytest.mark.parametrize("fault", ["missing", "disputed"])
def test_vertex_waves_reject_unreconciled_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    service, root, seal = _release_case(tmp_path, monkeypatch, limit=2)
    service.result_fault = fault
    submit_batch("release", store=root, gemini_vertex_seal=seal)
    if fault == "disputed":
        with pytest.raises(LifecycleError, match="repeats a key"):
            resume_batch("release", store=root, gemini_vertex_seal=seal)
    else:
        partial = resume_batch("release", store=root, gemini_vertex_seal=seal)
        assert partial.batch.missing_members == 2
    assert (
        submit_batch("release", store=root, gemini_vertex_seal=seal).batch.accepted_jobs
        == 1
    )
    assert service.creates == 1


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_vertex_wave_recovery_and_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    exercise_vertex(tmp_path, monkeypatch, comparative=comparative)


def exercise_vertex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, comparative: bool
) -> tuple[Path, str]:
    service = VertexService(comparative)
    install_vertex_fixture(monkeypatch, service)

    config = write_case(tmp_path, count=3, pairwise=comparative, capture="full")
    data = json.loads(config.read_bytes())
    data.update(provider="vertex", model="gemini-3.1-flash-lite")
    data["prompt"].update(
        structured_output="native",
        native_mechanism="vertex.generate_content.response_json_schema",
    )
    config.write_text(json.dumps(data), encoding="utf-8")
    root = tmp_path / "store"
    prepared = prepare_batch(
        config,
        store=root,
        run_id="study",
        job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=32 * 1024**2),
    )
    assert prepared.batch.jobs >= 2
    seal = prepared.source_manifest_sha256
    assert seal is not None
    service.drop_create = True
    uncertain = submit_batch("study", store=root, gemini_vertex_seal=seal)
    assert uncertain.batch.unresolved_operations == 1
    assert service.creates == 1
    service.account_id = "54321"
    with pytest.raises(LifecycleError, match="authority differs"):
        resume_batch("study", store=root, gemini_vertex_seal=seal)
    assert service.creates == 1 and service.downloads == 0
    service.account_id = "12345"

    def interrupt(stage: str, identity: str) -> None:
        if stage == "after_vertex_result_page":
            raise OSError("synthetic reader interruption")

    cut = resume_batch("study", store=root, gemini_vertex_seal=seal, _fault=interrupt)
    assert cut.outcome == "partial" and service.downloads == 1
    partial = collect_batch(
        "study", store=root, gemini_vertex_seal=seal, wait=True, wait_seconds=2
    )
    assert partial.batch.accepted_jobs == 1
    assert service.creates == 1 and service.downloads == 1
    assert (
        partial.original_jobs is not None
        and partial.original_jobs[0].state == "completed"
    )
    advanced = collect_batch(
        "study",
        store=root,
        gemini_vertex_seal=seal,
        wait=True,
        wait_seconds=1,
        advance_waves=True,
        options=BatchControlOptionsV1(poll_interval_seconds=0.01, max_polls=2),
    )
    assert advanced.batch.accepted_jobs == 2
    assert service.creates == 2
    service.hold_after_first = False
    while service.creates < prepared.batch.jobs:
        resume_batch("study", store=root, gemini_vertex_seal=seal)
        submit_batch("study", store=root, gemini_vertex_seal=seal)
    resume_batch("study", store=root, gemini_vertex_seal=seal)
    completed = get_batch_status("study", store=root)
    assert completed.batch.accepted_jobs == service.creates == prepared.batch.jobs
    assert completed.batch.missing_members == completed.batch.unresolved_operations == 0
    assert not completed.batch.recovery_required
    assert completed.original_jobs is not None
    assert all(job.state == "completed" for job in completed.original_jobs)
    audit = export_batch_provenance("study", store=root)
    reopened = export_batch_provenance(
        "study", store=root, bundle_id=audit.manifest.bundle_id
    )
    assert reopened.manifest == audit.manifest
    candidates = inspect_gemini_batch_retry(
        "study", store=root, bundle_id=audit.manifest.bundle_id
    )
    assert [candidate.code for candidate in candidates.candidates] == [13, 14]

    def qualify(backend: str) -> None:
        assert backend == "vertex"

    monkeypatch.setattr(
        _gemini_batch_retry_evidence, "require_gemini_retry_qualification", qualify
    )
    selections = [(candidate.request_uid,) for candidate in candidates.candidates]
    checkpoint = BatchSession.checkpoint

    def interrupt_retry(session: BatchSession, stage: str, identity: str = "") -> None:
        if stage == "after_gemini_retry_shard":
            raise OSError("synthetic retry interruption")
        checkpoint(session, stage, identity)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(BatchSession, "checkpoint", interrupt_retry)
        partial_retry = retry_gemini_batch(
            "study",
            store=root,
            bundle_id=audit.manifest.bundle_id,
            retry_id="replace-0",
            request_uids=selections[0],
        )
        assert partial_retry.outcome == "partial"
        assert service.creates == prepared.batch.jobs
    collect_batch("study", store=root, gemini_vertex_seal=seal)
    assert service.creates == prepared.batch.jobs
    for number, selection in enumerate(selections):
        retry_gemini_batch(
            "study",
            store=root,
            bundle_id=audit.manifest.bundle_id,
            retry_id=f"replace-{number}",
            request_uids=selection,
        )
        assert service.creates == prepared.batch.jobs + number + 1
        resume_batch("study", store=root, gemini_vertex_seal=seal)
    settled = get_batch_status("study", store=root)
    assert settled.run_status == "completed"
    assert settled.gemini_capacity is not None
    assert settled.gemini_capacity.accepted_original_jobs == prepared.batch.jobs
    cumulative = export_batch_provenance("study", store=root)
    assert cumulative.manifest.cut.member_receipt_count == prepared.batch.jobs + 2
    return root, cumulative.manifest.bundle_id


@pytest.mark.r_interop
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_r_reads_vertex_study_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    root, bundle = exercise_vertex(tmp_path, monkeypatch, comparative=comparative)
    audit = export_batch_provenance("study", store=root, bundle_id=bundle)
    assert isinstance(audit, BatchAuditReportV5)
    check_r_study_audit(audit)
    if not comparative:
        check_gemini_study_schedule(audit, tmp_path / "rubric-schedule")
