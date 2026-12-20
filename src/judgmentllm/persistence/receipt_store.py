"""Storage surface of typed authority facts, independent of named filesystem paths."""

from __future__ import annotations

from typing import Protocol, TypeVar

from judgmentllm.persistence.models import ArtifactIdentity


class ReceiptReader(Protocol):
    def read_reference(self, name: str, *, max_bytes: int) -> bytes: ...
    def verify(self, identity: ArtifactIdentity) -> object: ...


class RetainedContentReader(ReceiptReader, Protocol):
    def read(
        self, identity: ArtifactIdentity, *, max_bytes: int | None = None
    ) -> bytes: ...


PublicationT = TypeVar("PublicationT", covariant=True)


class ReceiptWriter(RetainedContentReader, Protocol[PublicationT]):
    def put(
        self, data: bytes, media_type: str = "application/octet-stream"
    ) -> ArtifactIdentity: ...
    def publish_reference(
        self, identity: ArtifactIdentity, relative_path: str
    ) -> PublicationT: ...
