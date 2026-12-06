"""Read comparative Batch identities from one verified local registry snapshot."""

from judgmentllm.batch_models import (
    BatchOccurrenceCrosswalkV1,
    BatchOccurrenceLink,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _verify_metadata  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV15,
    NativeBatchManifest,
)


def read_batch_crosswalk(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> BatchOccurrenceCrosswalkV1:
    """Verify the prepared schedule and project only committed member identities."""
    run_id = manifest.run_id
    _verify_metadata(repository, manifest)
    # Both indexes are sealed, and preparation schedules one request per
    # comparative record. Check the explicit task links as well as these
    # committed positions. Provider output order is never consulted.
    pairs = repository.iter_input_records(run_id, "pair")
    originals: dict[str, BatchOccurrenceLink] = {}
    links: list[BatchOccurrenceLink] = []
    members = (
        (shard.ordinal < manifest.batch_shard_count, member)
        for shard, group in iter_verified_batch_shards(repository, manifest)
        for member in group
    )
    for initial, member in members:
        attempt = repository.get_attempt(run_id, member.attempt_id)
        if (
            member.request_uid != attempt.request_uid
            or member.attempt_id
            != stable_id("attempt", run_id, attempt.request_uid, attempt.attempt_number)
            or member.member_key
            != semantic_digest(
                "batch-member-key-v1",
                [run_id, attempt.request_uid, attempt.attempt_id],
            )
        ):
            raise IntegrityError("Batch crosswalk attempt differs from its member")
        if initial:
            record = next(pairs, None)
            request = repository.get_request(run_id, attempt.request_uid)
            if (
                record is None
                or (record.ordinal, request.scheduling_ordinal)
                != (member.position, member.position)
                or request.dependency_sha256 != member.dependency_sha256
                or attempt.attempt_number != 1
                or attempt.authorization_id is not None
                or member.parent_receipt_sha256 is not None
            ):
                raise IntegrityError("Batch crosswalk request differs from the seal")
            pair = PairStructure.model_validate_json(record.structural_json)
            task_id = stable_id("task", "pairwise", pair.pair_uid, pair.trait_id)
            task = repository.get_task(run_id, task_id)
            if (task.pair_uid, task.pair_id, task.trait_id) != (
                pair.pair_uid,
                pair.pair_id,
                pair.trait_id,
            ) or repository.request_task_ids(run_id, attempt.request_uid) != (task_id,):
                raise IntegrityError(
                    "Batch crosswalk task differs from the sealed occurrence"
                )
            link = BatchOccurrenceLink(
                pair_uid=pair.pair_uid,
                pair_id=pair.pair_id,
                trait_id=pair.trait_id,
                original_order=(pair.original_order[0], pair.original_order[1]),
                presented_order=(pair.presented_order[0], pair.presented_order[1]),
                task_id=task_id,
                request_uid=attempt.request_uid,
                attempt_id=attempt.attempt_id,
                attempt_number=1,
                shard_id=member.shard_id,
                member_key=member.member_key,
            )
            originals[attempt.request_uid] = link
        else:
            parent = originals.get(attempt.request_uid)
            authorization = attempt.authorization_id
            if (
                parent is None
                or attempt.attempt_number <= 1
                or authorization is None
                or member.shard_id
                != stable_id("native-batch-retry-shard", run_id, authorization)
                or not repository.connection.execute(
                    "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? "
                    "AND member_key=? AND receipt_sha256=?",
                    (
                        run_id,
                        parent.attempt_id,
                        parent.member_key,
                        member.parent_receipt_sha256,
                    ),
                ).fetchone()
            ):
                raise IntegrityError(
                    "Batch crosswalk retry differs from its original member"
                )
            link = parent.model_copy(
                update={
                    "attempt_id": attempt.attempt_id,
                    "attempt_number": attempt.attempt_number,
                    "shard_id": member.shard_id,
                    "member_key": member.member_key,
                }
            )
        if (
            repository.attempt_task_ids(run_id, attempt.attempt_id) != (link.task_id,)
            or member.membership_sha256
            != semantic_digest("attempt-membership", [link.task_id])
            or attempt.membership_sha256 != member.membership_sha256
        ):
            raise IntegrityError(
                "Batch crosswalk attempt task differs from its occurrence"
            )
        links.append(link)
    if next(pairs, None) is not None or len(originals) != manifest.batch_member_count:
        raise IntegrityError("Batch crosswalk occurrences differ from the seal")
    return BatchOccurrenceCrosswalkV1(
        run_id=run_id,
        source_manifest_sha256=repository.get_manifest(run_id).artifact.sha256,
        presentation_version=manifest.template.presentation_version,
        rows=tuple(links),
    )
