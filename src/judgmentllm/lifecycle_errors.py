"""Provider-neutral errors shared by offline and execution controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from judgmentllm.storage import StorageWriteError

ErrorCategory = Literal[
    "usage",
    "validation",
    "unsupported_capability",
    "retry_account_unverified",
    "not_found",
    "execution",
    "partial_completion",
    "interrupted",
    "internal",
]
ErrorReason = Literal[
    "batch_approval_expired",
    "batch_create_proof_mismatch",
    "saved_request_reconstruction_failed",
    "batch_source_binding",
    "batch_source_framing",
    "batch_row_rejected",
    "batch_source_prefix",
    "batch_source_eof",
    "batch_collection_storage",
]

BATCH_COLLECTION_REASONS = frozenset(
    {
        "batch_source_binding",
        "batch_source_framing",
        "batch_row_rejected",
        "batch_source_prefix",
        "batch_source_eof",
        "batch_collection_storage",
    }
)


class BatchCollectionInterrupted(OSError):
    """The original result download was interrupted and can be reopened."""


class LifecycleError(RuntimeError):
    """Safe provider-neutral error; never carries assessment or exception text."""

    def __init__(
        self,
        category: ErrorCategory,
        message: str,
        *,
        retryable: bool = False,
        run_id: str | None = None,
        store: str | None = None,
        reason: ErrorReason | None = None,
        storage_failure: StorageWriteError | None = None,
    ) -> None:
        super().__init__(message)
        self.category: ErrorCategory = category
        self.message = message
        self.retryable = retryable
        self.run_id = run_id
        self.store = store
        self.reason: ErrorReason | None = reason
        self.storage_failure = storage_failure
