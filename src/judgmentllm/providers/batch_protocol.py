"""Narrow batch boundary. Encoding and authoritative evidence belong to adapters."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, runtime_checkable

from judgmentllm.batch_models import (
    BatchContext,
    BatchCursorV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchSourceCommitmentV1,
    BatchStatusEvidenceV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.planning import CapabilityProfile
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.providers.protocol import (
    ParsedResponse,
    PreparedRequestV2,
    ProviderResponse,
)

if TYPE_CHECKING:
    from judgmentllm.anthropic_batch_transport import PreparedAnthropicBatchRequest
    from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest

if TYPE_CHECKING:
    BatchPreparedRequest = (
        PreparedRequestV2 | PreparedOpenAIBatchRequest | PreparedAnthropicBatchRequest
    )
else:
    BatchPreparedRequest = PreparedRequestV2


@dataclass(frozen=True)
class BatchUpload:
    """An owned, verified copy of the exact sealed upload bytes."""

    identity: ArtifactIdentity
    stream: BinaryIO


@dataclass(frozen=True)
class BatchCreateBody:
    """An owned, verified stream of the exact sealed direct-create body."""

    identity: ArtifactIdentity
    stream: BinaryIO
    member_count: int


@runtime_checkable
class DirectCreateBatchAdapter(Protocol):
    async def invoke_direct_create(
        self,
        intent: BatchOperationIntentV1,
        payload: BatchCreateBody,
        guard: Callable[[], None],
    ) -> bytes: ...


@runtime_checkable
class FileUploadBatchAdapter(Protocol):
    async def invoke_file_upload(
        self,
        intent: BatchOperationIntentV1,
        payload: BatchUpload,
        guard: Callable[[], None],
    ) -> bytes: ...


class BatchEvidenceWithheld(Exception):
    """An untrusted identity or representation cannot cross the durable boundary."""


def result_index_scope(
    service_id: str,
    submission_id: str,
    remote_id: str,
    source_id: str,
    members: list[tuple[str, int, Any]],
) -> str:
    return semantic_digest(
        "batch-result-index-scope-v1",
        [
            service_id,
            submission_id,
            remote_id,
            source_id,
            [[key, position, wire.payload_sha256] for key, position, wire in members],
        ],
    )


class BatchReceiptDecoder(Protocol):
    @property
    def identity(self) -> str: ...
    def decode_receipt(
        self, raw: bytes, intent: BatchOperationIntentV1
    ) -> BatchOperationReceiptV1: ...


class BatchAdapter(BatchReceiptDecoder, Protocol):
    def context(self) -> BatchContext: ...
    def capabilities(self, spec: RunSpecification) -> CapabilityProfile: ...
    def validate(self, spec: RunSpecification) -> None: ...
    def capabilities_for(
        self, provider: str, endpoint: str, model: str
    ) -> CapabilityProfile: ...
    def prepare(
        self,
        spec: RunSpecification,
        dependency: RequestDependency,
        rendered: Any,
    ) -> BatchPreparedRequest: ...
    def parse(
        self, response: ProviderResponse, *, strict_output: bool = False
    ) -> ParsedResponse: ...
    def cancel_payload(
        self, manifest_sha256: str, submission_id: str, remote_id: str | None
    ) -> bytes: ...
    def screen_replay(
        self, raw: bytes, expected_keys: Mapping[str, Any]
    ) -> tuple[str, ProviderResponse, ReportedUsageInput, bytes, bool] | None: ...
    async def invoke(
        self,
        intent: BatchOperationIntentV1,
        payload: AsyncIterator[bytes],
        guard: Callable[[], None],
    ) -> bytes: ...
    def screen_result(
        self, raw: bytes, expected_keys: Mapping[str, Any]
    ) -> tuple[str, ProviderResponse, ReportedUsageInput, bytes, bool] | None: ...


class NativeBatchAdapter(BatchAdapter, Protocol):
    """Existing upload-backed and indexed-result operations."""

    def create_payload(
        self, manifest_sha256: str, shard: Any, uploaded: BatchOperationReceiptV1
    ) -> bytes: ...
    async def reconcile_operation(
        self, intent: BatchOperationIntentV1
    ) -> bytes | None: ...
    async def status(
        self, submission_id: str, remote_id: str
    ) -> BatchStatusEvidenceV1: ...
    async def result_source(self, submission_id: str, source: str) -> str: ...
    async def result_index(
        self,
        submission_id: str,
        remote_id: str,
        source: str,
        members: list[tuple[str, int, Any]],
    ) -> tuple[BatchSourceCommitmentV1, bytes]:
        """Read bounded typed metadata from the original source authority."""
        ...

    def results(
        self,
        submission_id: str,
        remote_id: str,
        source: str,
        members: list[tuple[str, int, Any]],
        cursor: BatchCursorV1 | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Stream a range only after its cursor matches the authoritative index."""
        ...


class BatchSourceOverrun(OSError):
    """An actual content chunk exceeds the pinned file size before admission."""
