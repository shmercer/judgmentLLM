"""Bounded canonical selector and checked live retry registration."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Literal

from pydantic import Field, model_validator

from judgmentllm.execution.decisions_retry_basis import decisions_retry_basis
from judgmentllm.execution.live_retry_basis import LiveRetryBasis, live_retry_basis
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.decisions_retry_authority import (
    has_decisions_retry_authority,
)
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
    RetryAuthorization,
)
from judgmentllm.persistence.native_batch import stopped
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.freezing import chunks
from judgmentllm.preparation.manifest import ExecutableRunManifestV8

_PREFIX = "live-retry-v1-"


class LiveResearchID(ExecutionModel):
    item_id: ID | None = None
    trait: ID | None = None
    pair_uid: ID | None = None

    @model_validator(mode="after")
    def complete(self) -> LiveResearchID:
        if (self.item_id is None) != (self.trait is None) or (
            (self.item_id is None) == (self.pair_uid is None)
        ):
            raise ValueError("Select an item and trait or one comparison occurrence.")
        return self


class LiveRetryMember(ExecutionModel):
    request_uid: ID
    ordinal: int = Field(ge=0)
    basis: LiveRetryBasis

    @model_validator(mode="after")
    def checked(self) -> LiveRetryMember:
        if (
            not self.basis.eligible
            or self.basis.evidence_sha256 is None
            or self.basis.original_attempt_id is None
        ):
            raise ValueError("Live retry member lacks verified original evidence.")
        return self


class LiveRetryOperation(ExecutionModel):
    operation_id: ID
    manifest_sha256: SHA256
    selector_sha256: SHA256
    origin: Literal["explicit", "automatic"]
    event_cut: int = Field(ge=0)
    physical_count: int = Field(ge=0)
    scientific_count: int = Field(ge=0)
    members: ArtifactIdentity


def _reference(operation_id: str) -> str:
    return f"live-retry/{operation_id}.json"


def read_live_operation(
    repository: AuthorityRepository, run_id: str, operation_id: str
) -> LiveRetryOperation:
    store = repository.receipt_store(run_id)
    raw = store.read_reference(_reference(operation_id), max_bytes=65536)
    operation = LiveRetryOperation.model_validate_json(raw)
    row = repository.connection.execute(
        "SELECT selector_sha256,allow_completed FROM retry_operations "
        "WHERE run_id=? AND operation_id=?",
        (run_id, operation_id),
    ).fetchone()
    if (
        canonical_bytes(operation) != raw
        or operation.operation_id != operation_id
        or operation.manifest_sha256 != repository.get_manifest(run_id).artifact.sha256
        or row is None
        or row[0] != operation.selector_sha256
        or row[1] != 0
    ):
        raise IntegrityError(
            "Managed live retry registration differs from the saved run."
        )
    return operation


def latest_live_operation(
    repository: AuthorityRepository, run_id: str, *, explicit: bool = False
) -> LiveRetryOperation | None:
    rows = repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? "
        "AND operation_id GLOB ? ORDER BY rowid DESC",
        (run_id, _PREFIX + "*"),
    )
    for row in rows:
        found = read_live_operation(repository, run_id, str(row[0]))
        if not explicit or found.origin == "explicit":
            return found
    return None


def live_operation_open(
    repository: AuthorityRepository, run_id: str, operation: LiveRetryOperation
) -> bool:
    count, settled = repository.connection.execute(
        "SELECT COUNT(*),COALESCE(SUM(state IN ('normalized','not_submitted','errored','cancelled')),0) "
        "FROM attempts WHERE run_id=? AND authorization_id=?",
        (run_id, operation.operation_id),
    ).fetchone()
    if int(count) > operation.physical_count:
        raise IntegrityError("Managed live retry exceeds its registered selection.")
    return (
        repository.get_run(run_id).state != "cancelled"
        and int(settled) != operation.physical_count
    )


def _stage_scientific_selection(
    staging: sqlite3.Connection,
    repository: AuthorityRepository,
    run_id: str,
    selection: Iterable[LiveResearchID],
    *,
    allow_empty: bool = False,
    check_budget: Callable[[], None] | None = None,
) -> str:
    staging.execute(
        "CREATE TABLE chosen(task_id TEXT PRIMARY KEY, request_uid TEXT NOT NULL)"
    )
    staging.execute("CREATE INDEX chosen_group ON chosen(request_uid)")
    kind = repository.get_run(run_id).task_kind
    for selector in selection:
        if check_budget is not None:
            check_budget()
        if (
            kind == "rubric"
            and selector.item_id is not None
            and selector.trait is not None
        ):
            predicate, values = (
                "t.item_id=? AND t.trait_id=?",
                (selector.item_id, selector.trait),
            )
        elif kind == "pairwise" and selector.pair_uid is not None:
            predicate, values = "t.pair_uid=?", (selector.pair_uid,)
        else:
            raise LifecycleError(
                "validation", "The selection differs from the saved research workflow."
            )
        found = repository.connection.execute(
            "SELECT t.task_id,r.request_uid FROM tasks AS t JOIN request_tasks AS r "
            "ON r.run_id=t.run_id AND r.task_id=t.task_id WHERE t.run_id=? AND "
            + predicate,
            (run_id, *values),
        ).fetchmany(2)
        if len(found) != 1:
            raise LifecycleError(
                "validation",
                "A selected research ID is absent or ambiguous in the saved run.",
            )
        try:
            staging.execute("INSERT INTO chosen VALUES (?,?)", tuple(found[0]))
        except sqlite3.IntegrityError as exc:
            raise LifecycleError(
                "validation", "Select each research ID only once."
            ) from exc
    digest = sha256(b"judgmentllm.live-retry-scientific-ids.v1\n")
    count = 0
    for (task_id,) in staging.execute("SELECT task_id FROM chosen ORDER BY task_id"):
        if check_budget is not None:
            check_budget()
        digest.update(canonical_bytes(task_id) + b"\n")
        count += 1
    if not count and not allow_empty:
        raise LifecycleError(
            "validation",
            "Select at least one scientific unit or omit the selection for all eligible.",
        )
    return digest.hexdigest()


def register_live_retry(
    executor: ManagedExecutor,
    selection: Iterable[LiveResearchID] | None = None,
    *,
    action: Literal["retry", "new"] = "retry",
    automatic: bool = False,
    verify_credential: Callable[[AuthorityRepository], None],
    decisions: bool = False,
    decisions_original_cut: str | None = None,
    check_budget: Callable[[], None] | None = None,
) -> LiveRetryOperation | None:
    """Commit a complete checked selection before any member can be forwarded."""
    executor.require_dispatch_scope()
    if check_budget is not None:
        check_budget()
    run_id = executor.run_id
    if automatic and (selection is not None or action != "retry"):
        raise IntegrityError("Automatic retry uses only the saved pacing policy.")
    with (
        TemporaryDirectory(prefix=".live-retry-", dir=executor.root) as directory,
        closing(sqlite3.connect(Path(directory) / "selector.sqlite3")) as staging,
        TemporaryFile("w+b", dir=directory) as spool,
        executor.repository() as repository,
    ):
        manifest = _load_manifest(repository, run_id, unsealed=False)
        policy = manifest.managed_live_retry
        if decisions:
            if automatic or not (
                isinstance(manifest, ExecutableRunManifestV8)
                and has_decisions_retry_authority(
                    repository,
                    run_id,
                    embedded_version=manifest.managed_decisions_retry_version,
                )
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "This Decisions run supports original continuation only.",
                )
            if (manifest.generation.provider, manifest.generation.endpoint) != (
                "mock",
                "synthetic",
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Production Decisions retry is closed pending verified endpoint-specific failure evidence.",
                )
        elif policy is None:
            raise LifecycleError(
                "unsupported_capability",
                "This saved run supports original continuation only.",
            )
        if repository.get_run(run_id).state == "cancelled" or stopped(
            repository, run_id
        ):
            raise LifecycleError(
                "validation", "Local scheduling has stopped for this saved run."
            )
        if automatic and (policy is None or not policy.automatic_retry):
            return None
        seal = repository.get_manifest(run_id).artifact.sha256
        event_cut = int(
            repository.connection.execute(
                "SELECT COALESCE(MAX(event_seq),0) FROM events WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
        )
        selector_digest = (
            semantic_digest("live-retry-selector-v1", "all")
            if selection is None
            else _stage_scientific_selection(
                staging,
                repository,
                run_id,
                selection,
                allow_empty=decisions,
                check_budget=check_budget,
            )
        )
        if check_budget is not None:
            check_budget()
        operation_id = _PREFIX + stable_id("selector", run_id, selector_digest)
        latest = latest_live_operation(repository, run_id)
        if automatic:
            if latest is not None and live_operation_open(repository, run_id, latest):
                return latest
        else:
            if repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=? AND operation_id=?",
                (run_id, operation_id),
            ).fetchone():
                return read_live_operation(repository, run_id, operation_id)
            if latest is not None and live_operation_open(repository, run_id, latest):
                raise LifecycleError(
                    "validation",
                    "Resume the registered live retry before starting another selection.",
                )
            if (
                action == "retry"
                and latest_live_operation(repository, run_id, explicit=True) is not None
            ):
                raise LifecycleError(
                    "validation",
                    "Use the new action for a later disjoint live retry selection.",
                )
        physical_count = scientific_count = 0
        selected_digest = sha256(b"judgmentllm.live-retry-members.v1\n")
        for request in repository.iter_requests(run_id):
            if check_budget is not None:
                check_budget()
            members = repository.request_task_ids(run_id, request.request_uid)
            if selection is not None:
                count = int(
                    staging.execute(
                        "SELECT COUNT(*) FROM chosen WHERE request_uid=?",
                        (request.request_uid,),
                    ).fetchone()[0]
                )
                if not count:
                    continue
                if count != len(members):
                    raise LifecycleError(
                        "validation",
                        "Select every scientific unit of the physical request group.",
                    )
            if decisions:
                basis = decisions_retry_basis(repository, run_id, request.request_uid)
            else:
                basis = live_retry_basis(
                    repository, run_id, request.request_uid, automatic=automatic
                )
            if not basis.eligible:
                if selection is not None:
                    raise LifecycleError(
                        "validation",
                        f"A selected physical request is ineligible: {basis.reason}.",
                    )
                continue
            member = LiveRetryMember(
                request_uid=request.request_uid,
                ordinal=request.scheduling_ordinal,
                basis=basis,
            )
            line = canonical_bytes(member) + b"\n"
            spool.write(line)
            selected_digest.update(line)
            physical_count += 1
            scientific_count += len(members)
        if automatic:
            if not physical_count:
                return None
            selector_digest = selected_digest.hexdigest()
            operation_id = _PREFIX + stable_id("automatic", run_id, selector_digest)
        if physical_count:
            verify_credential(repository)
        size = spool.tell()
        spool.seek(0)
        artifact = repository.stage_batch_retry_content(
            run_id,
            chunks(spool),
            "application/jsonl",
            size,
            owner_token=executor.owner.token,
        )
        operation = LiveRetryOperation(
            operation_id=operation_id,
            manifest_sha256=seal,
            selector_sha256=selector_digest,
            origin="automatic" if automatic else "explicit",
            event_cut=event_cut,
            physical_count=physical_count,
            scientific_count=scientific_count,
            members=artifact,
        )
        original_cut = None
        if physical_count and not decisions:
            from judgmentllm.execution.bulk_provenance import (
                stage_managed_live_original,
            )

            original_cut = stage_managed_live_original(repository, run_id)
        with repository.execution_transaction(run_id, executor.owner.token):
            if repository.get_run(run_id).state == "cancelled" or stopped(
                repository, run_id
            ):
                raise LifecycleError(
                    "validation", "Local scheduling has stopped for this saved run."
                )
            if check_budget is not None:
                check_budget()
            store = repository.receipt_store(run_id)
            if physical_count and decisions:
                from judgmentllm.decisions.managed_cuts import (
                    bind_decisions_original_cut,
                )

                bind_decisions_original_cut(repository, run_id, decisions_original_cut)
            if original_cut is not None:
                store.publish_reference(
                    store.put(original_cut, "application/json"),
                    "live-provenance/original.json",
                )
            repository.authorize_retry(
                RetryAuthorization(
                    run_id=run_id,
                    operation_id=operation_id,
                    selector_sha256=selector_digest,
                )
            )
            repository.register_artifact(run_id, artifact)
            store.publish_reference(
                store.put(canonical_bytes(operation), "application/json"),
                _reference(operation_id),
            )
            if check_budget is not None:
                check_budget()
        return operation


class LiveRetryInspectionRow(ExecutionModel):
    request_uid: ID
    members: tuple[LiveResearchID, ...]
    disposition: LiveRetryBasis


def inspect_live_retry(
    repository: AuthorityRepository,
    run_id: str,
    selection: Iterable[LiveResearchID] | None = None,
    *,
    page_size: int = 256,
    cursor: str | None = None,
    decisions: bool = False,
    check_budget: Callable[[], None] | None = None,
) -> dict[str, object]:
    """Read one bounded page and aggregate counts from a checked snapshot."""
    manifest = _load_manifest(repository, run_id, unsealed=False)
    decisions_authorized = False
    if decisions:
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise LifecycleError("validation", "Use a saved native Decisions run.")
        decisions_authorized = has_decisions_retry_authority(
            repository,
            run_id,
            embedded_version=manifest.managed_decisions_retry_version,
        )
    elif manifest.managed_live_retry is None:
        raise LifecycleError(
            "unsupported_capability",
            "This saved run supports original continuation only.",
        )
    if not 1 <= page_size <= 4096:
        raise LifecycleError("usage", "Use a live retry page size from 1 through 4096.")
    seal = repository.get_manifest(run_id).artifact.sha256
    event_cut = int(
        repository.connection.execute(
            "SELECT COALESCE(MAX(event_seq),0) FROM events WHERE run_id=?",
            (run_id,),
        ).fetchone()[0]
    )
    with (
        TemporaryDirectory(prefix=".live-inspection-") as directory,
        closing(sqlite3.connect(Path(directory) / "selector.sqlite3")) as staging,
    ):
        scope = (
            _stage_scientific_selection(
                staging,
                repository,
                run_id,
                selection,
                allow_empty=decisions,
                check_budget=check_budget,
            )
            if selection is not None
            else "all"
        )
        key = semantic_digest(
            "live-retry-inspection-v1", [run_id, seal, event_cut, scope]
        )
        after = -1
        if cursor is not None:
            anchor, divider, offset = cursor.partition(":")
            if (
                divider != ":"
                or anchor != key
                or not offset.isascii()
                or not offset.isdecimal()
                or len(offset) > 15
            ):
                raise LifecycleError(
                    "validation",
                    "The live retry inspection changed. Open its first page again.",
                )
            after = int(offset)
        counts: dict[str, dict[str, int]] = {}
        page: list[LiveRetryInspectionRow] = []
        last = after
        more = False
        for request in repository.iter_requests(run_id):
            if check_budget is not None:
                check_budget()
            if (
                selection is not None
                and not staging.execute(
                    "SELECT 1 FROM chosen WHERE request_uid=? LIMIT 1",
                    (request.request_uid,),
                ).fetchone()
            ):
                continue
            members = tuple(
                LiveResearchID(
                    item_id=row[0],
                    trait=row[1] if row[0] is not None else None,
                    pair_uid=row[2],
                )
                for row in repository.connection.execute(
                    "SELECT t.item_id,t.trait_id,t.pair_uid FROM request_tasks AS r JOIN tasks AS t "
                    "ON t.run_id=r.run_id AND t.task_id=r.task_id "
                    "WHERE r.run_id=? AND r.request_uid=? ORDER BY r.position",
                    (run_id, request.request_uid),
                )
            )
            if decisions:
                basis = (
                    decisions_retry_basis(repository, run_id, request.request_uid)
                    if decisions_authorized
                    else LiveRetryBasis(reason="scope_unverified")
                )
            else:
                basis = live_retry_basis(repository, run_id, request.request_uid)
            count = counts.setdefault(basis.reason, {"scientific": 0, "physical": 0})
            count["scientific"] += len(members)
            count["physical"] += 1
            if request.scheduling_ordinal > after and len(page) < page_size:
                page.append(
                    LiveRetryInspectionRow(
                        request_uid=request.request_uid,
                        members=members,
                        disposition=basis,
                    )
                )
                last = request.scheduling_ordinal
            elif request.scheduling_ordinal > after:
                more = True
        return {
            "run_id": run_id,
            "automatic_retry": bool(
                manifest.managed_live_retry
                and manifest.managed_live_retry.automatic_retry
            ),
            "counts": counts,
            "requests": [row.model_dump(mode="json") for row in page],
            "cursor": f"{key}:{last}" if more else None,
        }


def saved_live_retry_outcome(
    repository: AuthorityRepository,
    run_id: str,
    operation: LiveRetryOperation | None = None,
    *,
    operation_id: str | None = None,
    decisions: bool = False,
) -> dict[str, object]:
    if operation is None:
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if decisions and not isinstance(manifest, ExecutableRunManifestV8):
            raise LifecycleError("validation", "Use a saved native Decisions run.")
        if not decisions and manifest.managed_live_retry is None:
            raise LifecycleError(
                "unsupported_capability",
                "This saved run supports original continuation only.",
            )
        if operation_id is None:
            operation = latest_live_operation(repository, run_id)
        else:
            row = repository.connection.execute(
                "SELECT operation_id FROM retry_operations "
                "WHERE run_id=? AND operation_id=? AND operation_id GLOB ?",
                (run_id, operation_id, _PREFIX + "*"),
            ).fetchone()
            if row is None:
                raise LifecycleError(
                    "not_found", "No matching live retry operation in this saved run."
                )
            operation = read_live_operation(repository, run_id, str(row[0]))
    if operation is None:
        return {"run_id": run_id, "operation": None}
    original_cut_id = None
    references: dict[str, object] = {}
    local_unsent = 0
    if decisions:
        from judgmentllm.decisions.managed_cuts import (
            decisions_original_cut,
            decisions_outcome_references,
        )

        cut = decisions_original_cut(repository, run_id)
        original_cut_id = cut.cut_id if cut is not None else None
        references = decisions_outcome_references(
            repository, run_id, operation.operation_id, operation.selector_sha256
        )
        local_unsent = sum(
            repository.has_local_interruption(run_id, str(row[0]))
            for row in repository.connection.execute(
                "SELECT s.submission_id FROM submissions s JOIN attempts a "
                "ON a.run_id=s.run_id AND a.attempt_id=s.attempt_id "
                "WHERE a.run_id=? AND a.authorization_id=? AND s.state='submitting'",
                (run_id, operation.operation_id),
            )
        )
    states = {
        str(row[0]): int(row[1])
        for row in repository.connection.execute(
            "SELECT state,COUNT(*) FROM attempts WHERE run_id=? AND authorization_id=? GROUP BY state",
            (run_id, operation.operation_id),
        )
    }
    return {
        "run_id": run_id,
        **({"original_cut_id": original_cut_id} if decisions else {}),
        "operation": {
            "operation_id": operation.operation_id,
            "origin": operation.origin,
            "physical_count": operation.physical_count,
            "scientific_count": operation.scientific_count,
            "registered_unsent": (
                operation.physical_count
                - sum(states.values())
                + states.get("prepared", 0)
                + states.get("claimed", 0)
                + local_unsent
            ),
            "attempt_states": states,
            "active": live_operation_open(repository, run_id, operation),
            **references,
        },
    }
