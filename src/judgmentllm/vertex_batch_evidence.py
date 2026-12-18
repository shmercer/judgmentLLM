"""Vertex Gemini Batch bindings for ADC, BigQuery and the named prediction job."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, cast

from pydantic import Field

from judgmentllm._gemini_batch_wire import BatchWireError, rpc_code
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256
from judgmentllm.vertex_config import VertexRuntimeConfiguration

_MEMBER_KEY = re.compile(r"[0-9a-f]{64}")
_DATASET = re.compile(r"[A-Za-z0-9_]{1,1024}")
_JOB_ID = re.compile(r"[0-9]{1,30}")
_ACCOUNT_ID = re.compile(r"[0-9]{1,30}")
_SERVICE_ACCOUNT = re.compile(
    r"[a-z0-9][a-z0-9_-]{0,63}@[a-z0-9][a-z0-9.-]{0,125}\.gserviceaccount\.com"
)
_TABLE_ETAG = re.compile(r"[A-Za-z0-9+/=_-]{1,256}")
_PAGE_TOKEN = re.compile(r"[A-Za-z0-9_+/=.~-]{1,8192}")
_INPUT_SCHEMA = (
    ("member_key", "STRING", "REQUIRED"),
    ("request", "JSON", "REQUIRED"),
)
_TERMINAL_VERTEX_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
)
_VERTEX_STATES = _TERMINAL_VERTEX_STATES | {
    "JOB_STATE_QUEUED",
    "JOB_STATE_PENDING",
    "JOB_STATE_RUNNING",
    "JOB_STATE_UPDATING",
    "JOB_STATE_CANCELLING",
    "JOB_STATE_PAUSED",
}
CredentialMode = Literal[
    "service_account", "impersonated_service_account", "attached_service_account"
]


class VertexBatchEvidenceError(ValueError):
    """The received evidence does not prove the original Vertex Batch resource."""


def _object(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise VertexBatchEvidenceError("Expected a Vertex Batch evidence object")
    return cast(dict[str, object], value)


def _digits(value: object) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value):
        raise VertexBatchEvidenceError("Expected a Vertex Batch integer field")
    return int(value)


def _timestamp(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?Z",
        value,
    ):
        raise VertexBatchEvidenceError("Expected a UTC Vertex Batch timestamp")
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise VertexBatchEvidenceError("Invalid Vertex Batch timestamp") from None
    return value


@dataclass(frozen=True, repr=False)
class VertexBatchScope:
    runtime: VertexRuntimeConfiguration
    project_number: str
    dataset: str

    def __post_init__(self) -> None:
        if self.runtime.auth_mode != "adc" or self.runtime.location == "global":
            raise VertexBatchEvidenceError(
                "Vertex Batch requires regional Google Cloud ADC"
            )
        if not _JOB_ID.fullmatch(self.project_number):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires a verified project number"
            )
        if not _DATASET.fullmatch(self.dataset):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires a valid BigQuery dataset ID"
            )

    @property
    def job_parent(self) -> str:
        return f"projects/{self.project_number}/locations/{self.runtime.location}"

    @property
    def scope_sha256(self) -> str:
        return semantic_digest(
            "vertex-gemini-batch-scope-v1",
            [
                self.runtime.project,
                self.project_number,
                self.runtime.location,
                self.runtime.base_url,
                "v1",
                "adc",
                self.dataset,
            ],
        )

    def verify_project(self, resource: Mapping[str, object]) -> None:
        if (
            resource.get("name") != f"projects/{self.project_number}"
            or resource.get("projectId") != self.runtime.project
            or resource.get("state") != "ACTIVE"
        ):
            raise VertexBatchEvidenceError(
                "Cannot verify the original Vertex Cloud project"
            )

    def verify_dataset(self, resource: Mapping[str, object]) -> None:
        if (
            _object(resource.get("datasetReference"))
            != {
                "projectId": self.runtime.project,
                "datasetId": self.dataset,
            }
            or resource.get("location") != self.runtime.location
        ):
            raise VertexBatchEvidenceError(
                "Select the original BigQuery dataset in the same region as the Vertex job"
            )

    def table_ref(self, name: str) -> dict[str, str]:
        return {
            "projectId": self.runtime.project,
            "datasetId": self.dataset,
            "tableId": name,
        }

    def table_uri(self, name: str) -> str:
        return f"bq://{self.runtime.project}.{self.dataset}.{name}"


class VertexBatchAuthorityV1(EvidenceModel):
    scope_sha256: SHA256
    principal_sha256: SHA256
    quota_project_sha256: SHA256
    credential_mode: CredentialMode


def bind_authority(
    scope: VertexBatchScope,
    *,
    credential_mode: CredentialMode,
    credential_account: str,
    quota_project: str | None,
    iam_account: Mapping[str, object],
) -> VertexBatchAuthorityV1:
    """Commit the IAM identity of the account selected by refreshed ADC."""
    unique_id = iam_account.get("uniqueId")
    if (
        not _SERVICE_ACCOUNT.fullmatch(credential_account)
        or iam_account.get("email") != credential_account
        or iam_account.get("disabled", False) is not False
        or not isinstance(unique_id, str)
        or not _ACCOUNT_ID.fullmatch(unique_id)
        or quota_project is not None
        and not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,29}", quota_project)
    ):
        raise VertexBatchEvidenceError(
            "Cannot verify the original Vertex Batch ADC authority"
        )
    return VertexBatchAuthorityV1(
        scope_sha256=scope.scope_sha256,
        principal_sha256=semantic_digest(
            "vertex-gemini-batch-principal-v1", [credential_account, unique_id]
        ),
        quota_project_sha256=semantic_digest(
            "vertex-gemini-batch-quota-v1", quota_project
        ),
        credential_mode=credential_mode,
    )


@dataclass(frozen=True, repr=False)
class VertexBatchPartition:
    scope: VertexBatchScope
    operation_id: str
    model: str
    member_count: int
    input_sha256: str
    input_bytes: int
    capacity: GeminiBatchStudyCapacityV1 = GeminiBatchStudyCapacityV1(backend="vertex")

    def __post_init__(self) -> None:
        self.scope.runtime.resource_path(self.model)
        if (
            not _MEMBER_KEY.fullmatch(self.operation_id)
            or not _MEMBER_KEY.fullmatch(self.input_sha256)
            or self.capacity.backend != "vertex"
            or not 1 <= self.member_count <= self.capacity.max_requests
            or not 0 < self.input_bytes <= self.capacity.max_input_bytes
        ):
            raise VertexBatchEvidenceError("Invalid sealed Vertex Batch partition")

    @property
    def display_name(self) -> str:
        return f"judgmentllm-{self.operation_id}"

    @property
    def input_table(self) -> str:
        return f"jllm_in_{self.operation_id}"

    @property
    def output_table(self) -> str:
        return f"jllm_out_{self.operation_id}"

    @property
    def snapshot_table(self) -> str:
        return f"jllm_cut_{self.operation_id}"

    @property
    def load_id(self) -> str:
        return f"jllm_load_{self.operation_id}"

    def job_reference(self, job_id: str) -> dict[str, str]:
        return {
            "projectId": self.scope.runtime.project,
            "location": self.scope.runtime.location,
            "jobId": job_id,
        }

    def load_request(self) -> dict[str, object]:
        return {
            "jobReference": self.job_reference(self.load_id),
            "configuration": {
                "load": {
                    "destinationTable": self.scope.table_ref(self.input_table),
                    "sourceFormat": "NEWLINE_DELIMITED_JSON",
                    "writeDisposition": "WRITE_EMPTY",
                    "schema": {
                        "fields": [
                            {"name": name, "type": kind, "mode": mode}
                            for name, kind, mode in _INPUT_SCHEMA
                        ]
                    },
                }
            },
        }

    def create_request(self) -> dict[str, object]:
        return {
            "displayName": self.display_name,
            "model": f"publishers/google/models/{self.model}",
            "inputConfig": {
                "instancesFormat": "bigquery",
                "bigquerySource": {"inputUri": self.scope.table_uri(self.input_table)},
            },
            "outputConfig": {
                "predictionsFormat": "bigquery",
                "bigqueryDestination": {
                    "outputUri": self.scope.table_uri(self.output_table)
                },
            },
        }


def encode_member(key: str, request: Mapping[str, object]) -> bytes:
    if not _MEMBER_KEY.fullmatch(key) or not request:
        raise VertexBatchEvidenceError("Invalid Vertex Batch member")
    return canonical_bytes({"member_key": key, "request": dict(request)}) + b"\n"


class VertexBatchTableV1(EvidenceModel):
    table_sha256: SHA256
    generation_sha256: SHA256
    creation_millis: int = Field(gt=0)
    modified_millis: int = Field(gt=0)
    rows: int = Field(ge=0)


class VertexBatchStagedInputV1(EvidenceModel):
    operation_id: SHA256
    payload_sha256: SHA256
    byte_length: int = Field(gt=0)
    table: VertexBatchTableV1


def _table_evidence(
    partition: VertexBatchPartition,
    resource: Mapping[str, object],
    table_type: Literal["TABLE", "SNAPSHOT"],
    name: str,
) -> VertexBatchTableV1:
    reference = partition.scope.table_ref(name)
    etag = resource.get("etag")
    if (
        resource.get("tableReference") != reference
        or resource.get("type") != table_type
        or resource.get("location") != partition.scope.runtime.location
        or resource.get("streamingBuffer") is not None
        or not isinstance(etag, str)
        or not _TABLE_ETAG.fullmatch(etag)
    ):
        raise VertexBatchEvidenceError(
            "BigQuery table is missing immutable source evidence"
        )
    created = _digits(resource.get("creationTime"))
    modified = _digits(resource.get("lastModifiedTime"))
    if not 0 < created <= modified:
        raise VertexBatchEvidenceError("BigQuery table timestamps are inconsistent")
    table_sha256 = semantic_digest("vertex-gemini-batch-table-v1", reference)
    return VertexBatchTableV1(
        table_sha256=table_sha256,
        generation_sha256=semantic_digest(
            "vertex-gemini-batch-table-generation-v1",
            [table_sha256, etag, created, modified],
        ),
        creation_millis=created,
        modified_millis=modified,
        rows=_digits(resource.get("numRows")),
    )


class VertexBatchInputScan:
    """Verify the sealed member commitments across bounded BigQuery pages."""

    def __init__(
        self,
        partition: VertexBatchPartition,
        *,
        load: Mapping[str, object],
        before: Mapping[str, object],
        expected_members: Mapping[str, str],
    ) -> None:
        expected_load = partition.load_request()
        config = _object(_object(load.get("configuration")).get("load"))
        expected_config = _object(_object(expected_load["configuration"])["load"])
        status = _object(load.get("status"))
        counts = _object(_object(load.get("statistics")).get("load"))
        if (
            load.get("jobReference") != expected_load["jobReference"]
            or any(config.get(name) != value for name, value in expected_config.items())
            or config.get("sourceUris")
            or status.get("state") != "DONE"
            or status.get("errorResult") is not None
            or status.get("errors")
            or _digits(counts.get("inputFileBytes")) != partition.input_bytes
            or _digits(counts.get("outputRows")) != partition.member_count
            or len(expected_members) != partition.member_count
        ):
            raise VertexBatchEvidenceError(
                "BigQuery load does not prove the sealed Vertex Batch input"
            )
        table = _table_evidence(partition, before, "TABLE", partition.input_table)
        if table.rows != partition.member_count:
            raise VertexBatchEvidenceError(
                "BigQuery input count differs from the sealed member count"
            )
        self.partition = partition
        self.table = table
        self.expected_members = expected_members
        self.seen: set[str] = set()

    def row(self, cells: Mapping[str, object]) -> None:
        key = cells.get("member_key")
        if (
            not isinstance(key, str)
            or key in self.seen
            or key not in self.expected_members
        ):
            raise VertexBatchEvidenceError(
                "BigQuery input member is missing, repeated or unsealed"
            )
        request = cells.get("request")
        if isinstance(request, str):
            try:
                request = decode_assessment_output(request.encode("utf-8"))
            except (UnicodeError, ValueError):
                raise VertexBatchEvidenceError(
                    "Invalid BigQuery input member payload"
                ) from None
        encoded = encode_member(key, _object(request))
        if bytes_digest(encoded) != self.expected_members[key]:
            raise VertexBatchEvidenceError(
                "BigQuery input member does not match the sealed payload"
            )
        self.seen.add(key)

    def finish(self, after: Mapping[str, object]) -> VertexBatchStagedInputV1:
        partition = self.partition
        if len(self.seen) != partition.member_count:
            raise VertexBatchEvidenceError("BigQuery input is missing sealed members")
        if self.table != _table_evidence(
            partition, after, "TABLE", partition.input_table
        ):
            raise VertexBatchEvidenceError("BigQuery input changed during verification")
        return VertexBatchStagedInputV1(
            operation_id=partition.operation_id,
            payload_sha256=partition.input_sha256,
            byte_length=partition.input_bytes,
            table=self.table,
        )


def verify_loaded_input(
    partition: VertexBatchPartition,
    *,
    load: Mapping[str, object],
    before: Mapping[str, object],
    after: Mapping[str, object],
    rows: Iterable[Mapping[str, object]],
    expected_members: Mapping[str, str],
) -> VertexBatchStagedInputV1:
    scan = VertexBatchInputScan(
        partition,
        load=load,
        before=before,
        expected_members=expected_members,
    )
    for row in rows:
        scan.row(row)
    return scan.finish(after)


def verify_staged_generation(
    partition: VertexBatchPartition,
    staging: VertexBatchStagedInputV1,
    resource: Mapping[str, object],
) -> None:
    if (
        staging.operation_id != partition.operation_id
        or staging.payload_sha256 != partition.input_sha256
        or staging.byte_length != partition.input_bytes
        or staging.table.rows != partition.member_count
        or staging.table
        != _table_evidence(partition, resource, "TABLE", partition.input_table)
    ):
        raise VertexBatchEvidenceError("The original staged Vertex Batch input changed")


class VertexBatchJobV1(EvidenceModel):
    operation_id: SHA256
    job_id: str = Field(pattern=r"^[0-9]{1,30}$")
    state: str
    create_time: str
    end_time: str | None
    output_sha256: SHA256 | None


def verify_job(
    partition: VertexBatchPartition,
    resource: Mapping[str, object],
    *,
    original: VertexBatchJobV1 | None = None,
) -> VertexBatchJobV1:
    """Read the authoritative job representation, including exact input and output."""
    name = resource.get("name")
    scope = partition.scope
    prefix = (
        rf"projects/(?:{re.escape(scope.project_number)}|{re.escape(scope.runtime.project)})"
        rf"/locations/{re.escape(scope.runtime.location)}/batchPredictionJobs/([0-9]{{1,30}})"
    )
    accepted = partition.create_request()
    staged_model = accepted.pop("model")
    state = resource.get("state")
    if (
        not isinstance(name, str)
        or (matched_name := re.fullmatch(prefix, name)) is None
        or resource.get("model")
        not in (
            staged_model,
            f"{scope.job_parent}/{staged_model}",
            f"projects/{scope.runtime.project}/locations/{scope.runtime.location}/{staged_model}",
        )
        or any(resource.get(field) != value for field, value in accepted.items())
        or not isinstance(state, str)
        or state not in _VERTEX_STATES
    ):
        raise VertexBatchEvidenceError(
            "Vertex job does not match the sealed create intent"
        )
    job_id = matched_name[1]
    created = _timestamp(resource.get("createTime"))
    end_time = (
        _timestamp(resource["endTime"]) if resource.get("endTime") is not None else None
    )
    if (
        end_time is not None
        and datetime.fromisoformat(end_time) < datetime.fromisoformat(created)
        or state in _TERMINAL_VERTEX_STATES
        and end_time is None
        or state not in _TERMINAL_VERTEX_STATES
        and end_time is not None
    ):
        raise VertexBatchEvidenceError(
            "Vertex job has inconsistent terminal timestamps"
        )
    output_info = resource.get("outputInfo")
    output_sha256 = None
    if output_info is not None:
        info = _object(output_info)
        dataset_uri = (
            f"bq://{partition.scope.runtime.project}.{partition.scope.dataset}"
        )
        if (
            info.get("bigqueryOutputTable") != partition.output_table
            or info.get("bigqueryOutputDataset") != dataset_uri
            or info.get("gcsOutputDirectory") is not None
            or info.get("vertexMultimodalDatasetName") is not None
        ):
            raise VertexBatchEvidenceError(
                "Vertex job output differs from its sealed destination"
            )
        output_sha256 = semantic_digest(
            "vertex-gemini-batch-table-v1",
            partition.scope.table_ref(partition.output_table),
        )
    elif state == "JOB_STATE_SUCCEEDED":
        raise VertexBatchEvidenceError(
            "Vertex success is missing its named BigQuery output"
        )
    if original is not None and (
        original.operation_id != partition.operation_id
        or original.job_id != job_id
        or original.create_time != created
        or original.output_sha256 is not None
        and original.output_sha256 != output_sha256
        or original.end_time is not None
        and (original.end_time != end_time or original.state != state)
    ):
        raise VertexBatchEvidenceError(
            "Vertex job evidence differs from the original receipt"
        )
    return VertexBatchJobV1(
        operation_id=partition.operation_id,
        job_id=job_id,
        state=state,
        create_time=created,
        end_time=end_time,
        output_sha256=output_sha256,
    )


def _output_columns(resource: Mapping[str, object]) -> tuple[tuple[str, ...], bool]:
    schema = _object(resource.get("schema"))
    fields = schema.get("fields")
    if not isinstance(fields, list):
        raise VertexBatchEvidenceError("BigQuery result schema is unavailable")
    allowed_types = {
        "member_key": {"STRING"},
        "response": {"JSON", "STRING"},
        "status": {"JSON", "STRING"},
    }
    columns: list[str] = []
    structured_status = False
    for item in cast(list[object], fields):
        field = _object(item)
        name = field.get("name")
        if not isinstance(name, str):
            raise VertexBatchEvidenceError("BigQuery result field is missing its name")
        if name in allowed_types:
            if (
                field.get("type") not in allowed_types[name]
                or field.get("mode") == "REPEATED"
            ):
                raise VertexBatchEvidenceError(
                    "BigQuery result field has an unsupported type"
                )
            columns.append(name)
            if name == "status":
                structured_status = field.get("type") == "JSON"
    if len(columns) != len(allowed_types):
        raise VertexBatchEvidenceError(
            "BigQuery result schema lacks its member, response or status column"
        )
    if set(columns) != allowed_types.keys():
        raise VertexBatchEvidenceError("BigQuery result schema has duplicate columns")
    return tuple(columns), structured_status


class VertexBatchOutputV1(EvidenceModel):
    operation_id: SHA256
    job_id: str = Field(pattern=r"^[0-9]{1,30}$")
    source_table: VertexBatchTableV1
    snapshot: VertexBatchTableV1
    snapshot_time: str
    columns: tuple[str, ...]
    structured_status: bool


def snapshot_request(
    partition: VertexBatchPartition,
    job: VertexBatchJobV1,
    source: Mapping[str, object],
) -> dict[str, object]:
    """Pin the terminal BigQuery table at an explicit, recoverable time."""
    base = _table_evidence(partition, source, "TABLE", partition.output_table)
    if (
        job.operation_id != partition.operation_id
        or job.state not in _TERMINAL_VERTEX_STATES
        or job.end_time is None
        or job.output_sha256 != base.table_sha256
    ):
        raise VertexBatchEvidenceError("Vertex job has no verified terminal output")
    if base.creation_millis < _timestamp_millis(
        job.create_time
    ) or base.modified_millis > (at := _timestamp_millis(job.end_time)):
        raise VertexBatchEvidenceError(
            "BigQuery output generation is outside the original Vertex Job lifetime"
        )
    return {
        "jobReference": partition.job_reference(
            f"jllm_snapshot_{partition.operation_id}"
        ),
        "configuration": {
            "copy": {
                "sourceTables": [
                    partition.scope.table_ref(f"{partition.output_table}@{at}")
                ],
                "destinationTable": partition.scope.table_ref(partition.snapshot_table),
                "operationType": "SNAPSHOT",
                "writeDisposition": "WRITE_EMPTY",
            },
        },
    }


def _timestamp_millis(value: str) -> int:
    seconds = datetime.fromisoformat(value[:19] + "Z")
    elapsed = seconds - datetime(1970, 1, 1, tzinfo=UTC)
    fraction = value[19:-1].removeprefix(".")
    nanos = int(fraction.ljust(9, "0"))
    return elapsed.days * 86_400_000 + elapsed.seconds * 1_000 + nanos // 1_000_000


def verify_output_snapshot(
    partition: VertexBatchPartition,
    job: VertexBatchJobV1,
    *,
    source_before: Mapping[str, object],
    source_after: Mapping[str, object],
    snapshot: Mapping[str, object],
    copy_job: Mapping[str, object],
) -> VertexBatchOutputV1:
    """Bind a read-only snapshot to the exact terminal job destination."""
    request = snapshot_request(partition, job, source_before)
    copy_config = _object(_object(request["configuration"])["copy"])
    observed_copy = _object(_object(copy_job.get("configuration")).get("copy"))
    copy_status = _object(copy_job.get("status"))
    if (
        copy_job.get("jobReference") != request["jobReference"]
        or any(observed_copy.get(key) != value for key, value in copy_config.items())
        or copy_status.get("state") != "DONE"
        or copy_status.get("errorResult")
        or copy_status.get("errors")
    ):
        raise VertexBatchEvidenceError(
            "BigQuery copy job does not prove the original Vertex output"
        )
    base = _table_evidence(partition, source_before, "TABLE", partition.output_table)
    frozen = _table_evidence(partition, snapshot, "SNAPSHOT", partition.snapshot_table)
    definition = _object(snapshot.get("snapshotDefinition"))
    stamp = _timestamp(definition.get("snapshotTime"))
    snapshot_time = datetime.fromisoformat(stamp)
    source_refs = cast(list[dict[str, str]], copy_config["sourceTables"])
    at = int(source_refs[0]["tableId"].rsplit("@", 1)[1])
    expected_time = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=at)
    if (
        job.output_sha256 != base.table_sha256
        or base
        != _table_evidence(partition, source_after, "TABLE", partition.output_table)
        or definition.get("baseTableReference")
        != partition.scope.table_ref(partition.output_table)
        or snapshot_time != expected_time
        or frozen.rows != base.rows
        or frozen.rows > partition.member_count
    ):
        raise VertexBatchEvidenceError(
            "BigQuery snapshot does not prove the original Vertex output"
        )
    columns, structured_status = _output_columns(snapshot)
    return VertexBatchOutputV1(
        operation_id=partition.operation_id,
        job_id=job.job_id,
        source_table=base,
        snapshot=frozen,
        snapshot_time=stamp,
        columns=columns,
        structured_status=structured_status,
    )


def verify_snapshot_generation(
    partition: VertexBatchPartition,
    commitment: VertexBatchOutputV1,
    resource: Mapping[str, object],
) -> None:
    frozen = _table_evidence(partition, resource, "SNAPSHOT", partition.snapshot_table)
    definition = _object(resource.get("snapshotDefinition"))
    if (
        commitment.operation_id != partition.operation_id
        or commitment.snapshot != frozen
        or definition.get("baseTableReference")
        != partition.scope.table_ref(partition.output_table)
        or definition.get("snapshotTime") != commitment.snapshot_time
        or _output_columns(resource)
        != (commitment.columns, commitment.structured_status)
    ):
        raise VertexBatchEvidenceError("The original Vertex BigQuery snapshot changed")


@dataclass(frozen=True, repr=False)
class VertexBatchResultRow:
    key: str
    response: Mapping[str, object] | None
    failed: bool
    terminal_rpc_code: int | None = None


@dataclass(frozen=True, repr=False)
class VertexBatchResultPage:
    rows: tuple[VertexBatchResultRow, ...]
    next_token: str | None


def read_result_page(
    output: VertexBatchOutputV1,
    raw: Mapping[str, object],
    *,
    expected_keys: Set[str],
    already_read: int,
    requested_token: str | None,
    limit: int,
) -> VertexBatchResultPage:
    """Decode a single page without inferring retry eligibility from row status."""
    rows_value = raw.get("rows", [])
    if not isinstance(rows_value, list):
        raise VertexBatchEvidenceError("BigQuery result page has no row array")
    records = cast(list[object], rows_value)
    token = raw.get("pageToken")
    if (
        len(records) > limit
        or not 0 <= already_read <= output.snapshot.rows
        or _digits(raw.get("totalRows")) != output.snapshot.rows
        or token is not None
        and (
            not isinstance(token, str)
            or not _PAGE_TOKEN.fullmatch(token)
            or token == requested_token
            or not records
        )
    ):
        raise VertexBatchEvidenceError("BigQuery result page contradicts its snapshot")
    end = already_read + len(records)
    if end > output.snapshot.rows or (token is None) != (end == output.snapshot.rows):
        raise VertexBatchEvidenceError("BigQuery result count or continuation changed")

    rows: list[VertexBatchResultRow] = []
    keys: set[str] = set()
    for record in records:
        cells_value = _object(record).get("f")
        cells = cast(list[object], cells_value) if isinstance(cells_value, list) else []
        if len(cells) != len(output.columns):
            raise VertexBatchEvidenceError(
                "BigQuery result does not match its verified schema"
            )
        values = {
            column: _object(cell).get("v")
            for column, cell in zip(output.columns, cells, strict=True)
        }
        key = values["member_key"]
        if not isinstance(key, str) or key not in expected_keys or key in keys:
            raise VertexBatchEvidenceError(
                "BigQuery result member is missing, repeated or unsealed"
            )
        status = values["status"]
        if output.structured_status and isinstance(status, str) and status:
            try:
                status = decode_assessment_output(status.encode("utf-8"))
            except (UnicodeError, ValueError):
                raise VertexBatchEvidenceError("Invalid BigQuery JSON status") from None
        body = values["response"]
        if isinstance(body, str):
            try:
                body = decode_assessment_output(body.encode("utf-8"))
            except (UnicodeError, ValueError):
                raise VertexBatchEvidenceError(
                    "Invalid BigQuery result response"
                ) from None
        if status is None or status == "":
            response = _object(body)
            if not response:
                raise VertexBatchEvidenceError(
                    "BigQuery result is missing a successful response"
                )
            row = VertexBatchResultRow(key, response, False)
        elif (isinstance(status, str) or isinstance(status, dict)) and (
            body is None or body == {}
        ):
            terminal = None
            if output.structured_status and isinstance(status, dict):
                try:
                    terminal = rpc_code(cast(dict[str, object], status))
                except BatchWireError:
                    pass
            row = VertexBatchResultRow(key, None, True, terminal)
        else:
            raise VertexBatchEvidenceError(
                "BigQuery result has conflicting response and status"
            )
        keys.add(key)
        rows.append(row)
    return VertexBatchResultPage(tuple(rows), token)
