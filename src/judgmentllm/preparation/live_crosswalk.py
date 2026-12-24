"""Project comparative live identities from the sealed source and transport indexes."""

from collections.abc import Iterator
from itertools import zip_longest

from judgmentllm import gemini_types, vertex_types
from judgmentllm.models import ID
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import ExecutionModel, IntegrityError
from judgmentllm.persistence.receipt_store import ReceiptReader
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _verify_metadata  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV3,
    ExecutableRunManifestV4,
    ExecutableRunManifestV5,
)
from judgmentllm.preparation.native import InitialTransportDigest

GenerativeTransportManifest = (
    ExecutableRunManifestV3
    | ExecutableRunManifestV4
    | ExecutableRunManifestV5
    | gemini_types.ExecutableRunManifestV6
    | vertex_types.ExecutableRunManifestV7
)


class LiveOccurrenceLink(ExecutionModel):
    pair: PairStructure
    task_id: ID
    request_uid: ID


def iter_live_occurrences(
    repository: Repository, manifest: GenerativeTransportManifest, store: ReceiptReader
) -> Iterator[LiveOccurrenceLink]:
    """Verify every planned occurrence with the caller's read snapshot."""
    run_id = manifest.run_id
    _verify_metadata(repository, manifest)
    digest = InitialTransportDigest()
    # Generative comparative preparation creates one request per pair record.
    # Require the explicit task membership and authenticate both ordered indexes.
    for record, request in zip_longest(
        repository.iter_input_records(run_id, "pair"), repository.iter_requests(run_id)
    ):
        if record is None or request is None:
            raise IntegrityError("live occurrence count differs from prepared requests")
        pair = PairStructure.model_validate_json(record.structural_json)
        task_id = stable_id("task", "pairwise", pair.pair_uid, pair.trait_id)
        task = repository.get_task(run_id, task_id)
        attempt_id = stable_id("attempt", run_id, request.request_uid, 1)
        attempt = repository.get_attempt(run_id, attempt_id)
        receipt = read_transport_commitment(store, attempt_id)
        if (
            (task.pair_uid, task.pair_id, task.trait_id)
            != (pair.pair_uid, pair.pair_id, pair.trait_id)
            or task.scheduling_ordinal != record.ordinal
            or repository.request_task_ids(run_id, request.request_uid) != (task_id,)
            or repository.attempt_task_ids(run_id, attempt_id) != (task_id,)
            or attempt.request_uid != request.request_uid
            or attempt.attempt_number != 1
            or attempt.authorization_id is not None
            or attempt.membership_sha256
            != semantic_digest("attempt-membership", [task_id])
            or receipt is None
        ):
            raise IntegrityError("live occurrence differs from its prepared membership")
        receipt_sha = bytes_digest(canonical_bytes(receipt))
        repository.get_artifact(run_id, receipt_sha)
        digest.add(record.ordinal, request, attempt, receipt_sha)
        yield LiveOccurrenceLink(
            pair=pair, task_id=task_id, request_uid=request.request_uid
        )
    if (
        digest.count != manifest.initial_transport_count
        or digest.hexdigest() != manifest.initial_transport_sha256
    ):
        raise IntegrityError("live occurrence transport index differs from the seal")
