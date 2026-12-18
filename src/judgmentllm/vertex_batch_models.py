"""Durable provider bindings for the shared native Batch journal."""

from typing import Literal

from judgmentllm.batch_models import BatchOperationReceiptV1, BatchStatusEvidenceV1
from judgmentllm.persistence.models import SHA256
from judgmentllm.vertex_batch_evidence import (
    VertexBatchJobV1,
    VertexBatchStagedInputV1,
)


class VertexBatchUploadReceiptV1(BatchOperationReceiptV1):
    authority_sha256: SHA256
    staging: VertexBatchStagedInputV1


class VertexBatchCreateReceiptV1(BatchOperationReceiptV1):
    authority_sha256: SHA256
    staging_sha256: SHA256
    job: VertexBatchJobV1


class VertexBatchStatusV1(BatchStatusEvidenceV1):
    job: VertexBatchJobV1


def vertex_job_state(
    job: VertexBatchJobV1,
) -> Literal["running", "completed", "failed", "cancelled"]:
    if job.end_time is None:
        return "running"
    if job.state == "JOB_STATE_SUCCEEDED":
        return "completed"
    if job.state == "JOB_STATE_CANCELLED":
        return "cancelled"
    return "failed"
