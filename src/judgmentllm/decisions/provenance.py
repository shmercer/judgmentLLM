"""Narrow, snapshot-bound Decisions companions; normalized schema 1 is unchanged."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from pydantic import Field, field_validator

from judgmentllm.decisions._base import DecisionsModel
from judgmentllm.decisions.outcomes import (
    AnswerAttributionV1,
    DecisionsOutcomeVectorV1,
    read_outcomes,
)
from judgmentllm.decisions.records import (
    DecisionsLimitsV1,
    DecisionsLimitsV2,
    GeminiDecisionsLimitsV4,
    QuestionCommitmentV1,
    TypeSafeDecisionsLimitsV3,
)
from judgmentllm.decisions.replay import DecisionsReplayMetadataV1
from judgmentllm.decisions.transport import DecisionsCommitmentV1, decisions_request_uid
from judgmentllm.evidence.usage import ProviderUsage
from judgmentllm.lifecycle_models import (
    DecisionsRejectionDiagnostic,
    DecisionsStatusV1,
    LifecycleError,
)
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.authority_cuts import LogicalCutV1
from judgmentllm.persistence.bulk import (
    CommittedBulkReservation,
    ReservationRows,
    committed_reservations,
)
from judgmentllm.persistence.decisions_invocations import (
    INVOCATION_RECEIPT_MAX_BYTES,
    DecisionsInvocationV1,
    DecisionsInvocationV2,
    DecisionsInvocationV3,
    DecisionsInvocationV4,
    read_invocation,
)
from judgmentllm.persistence.evidence import (
    DecisionsEvidenceReceiptV3,
    DecisionsEvidenceReceiptV4,
    DecisionsEvidenceReceiptV5,
    DecisionsEvidenceWithRejection,
    authoritative_usage,
    usage_high_water_mark,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
)
from judgmentllm.persistence.receipt_store import RetainedContentReader
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceiptV2,
    AcknowledgmentReceiptV4,
    AcknowledgmentReceiptV5,
    CompleteResponseEvidenceV1,
    CompleteResponseEvidenceV2,
    CompleteResponseEvidenceV3,
    CompleteResponseEvidenceV4,
    GeminiDecisionsRejectionEvidenceV1,
    TypeSafeRejectionEvidenceV1,
    read_acknowledgment,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest, preflight_run_write  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.decisions import (
    iter_initial_decisions_commitments,
    iter_sealed_presentations,
    read_decisions_attempt_commitment,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV8,
    ExecutableRunManifestV9,
    ExecutableRunManifestV10,
    ExecutableRunManifestV11,
)
from judgmentllm.transport import PhysicalRequestIdentityV1, physical_identity


class PhysicalProvenanceV1(DecisionsModel):
    physical_provenance_version: Literal[1] = 1
    identity: PhysicalRequestIdentityV1
    state: str
    invocation_evidence: Literal["known", "unknown", "not_started"]
    payload_sha256: SHA256
    payload_byte_length: int = Field(ge=0)
    prompt_sha256: SHA256
    prompt_byte_length: int = Field(ge=0)
    shared_input_sha256: SHA256
    shared_input_byte_length: int = Field(ge=0)
    commitment_sha256: SHA256
    transport_receipt_sha256: SHA256
    limits: DecisionsLimitsV1
    complete_response_evidence: CompleteResponseEvidenceV1 | None
    raw_response: ArtifactIdentity | None
    provider_remote_id: ID | None
    local_observation_key: ID | None
    observation_id: ID | None
    selected_usage: ProviderUsage | None
    usage_selection: Literal["revision", "forwarding_fact", "unavailable"]
    reservation: CommittedBulkReservation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class PhysicalProvenanceV2(PhysicalProvenanceV1):
    physical_provenance_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    limits: DecisionsLimitsV2  # pyright: ignore[reportIncompatibleVariableOverride]
    complete_response_evidence: CompleteResponseEvidenceV2 | None  # pyright: ignore[reportIncompatibleVariableOverride]
    original_response: ArtifactIdentity | None
    retained_response: ArtifactIdentity | None
    retained_kind: Literal["original", "filtered_replay", "omitted"]
    validation: DecisionsReplayMetadataV1 | None
    acknowledgment_receipt_sha256: SHA256 | None
    evidence_receipt_sha256: SHA256 | None


class PhysicalProvenanceV3(PhysicalProvenanceV2):
    physical_provenance_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    limits: TypeSafeDecisionsLimitsV3  # pyright: ignore[reportIncompatibleVariableOverride]
    complete_response_evidence: CompleteResponseEvidenceV3 | None  # pyright: ignore[reportIncompatibleVariableOverride]
    rejection: TypeSafeRejectionEvidenceV1 | None


class PhysicalProvenanceV4(PhysicalProvenanceV2):
    physical_provenance_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]
    limits: GeminiDecisionsLimitsV4  # pyright: ignore[reportIncompatibleVariableOverride]
    complete_response_evidence: CompleteResponseEvidenceV4 | None  # pyright: ignore[reportIncompatibleVariableOverride]
    rejection: GeminiDecisionsRejectionEvidenceV1 | None


class QuestionProvenanceV1(DecisionsModel):
    question_provenance_version: Literal[1] = 1
    identity: PhysicalRequestIdentityV1
    question: QuestionCommitmentV1
    source_presentation_id: ID | None
    presentation_id: ID | None
    source_record_id: ID
    shared_input_sha256: SHA256
    parent_commitment_sha256: SHA256 | None
    requested_model: ID
    reported_model: str | None
    observation_id: ID | None
    answer: AnswerAttributionV1 | None
    status: str | None
    normalized_result_sha256: SHA256 | None
    whole_response_valid: bool | None


class CompanionFileV1(DecisionsModel):
    name: Literal["questions.jsonl", "questions.csv", "physical.jsonl", "physical.csv"]
    artifact: ArtifactIdentity
    rows: int = Field(ge=0)


class DecisionsOccurrenceV1(DecisionsModel):
    occurrence_version: Literal[1] = 1
    identity: PhysicalRequestIdentityV1
    task_id: ID
    question_key: str
    source_presentation_id: ID
    presentation_id: ID
    pair: PairStructure


class OccurrenceFileV1(DecisionsModel):
    name: Literal["occurrences.jsonl"] = "occurrences.jsonl"
    artifact: ArtifactIdentity
    rows: int = Field(ge=0)


_COMPANION_NAMES = (
    "questions.jsonl",
    "questions.csv",
    "physical.jsonl",
    "physical.csv",
)
_MANIFEST_LIMIT = 1_048_576


class DecisionsProvenanceManifestV1(DecisionsModel):
    provenance_manifest_version: Literal[1] = 1
    run_id: ID
    bundle_id: SHA256
    source_manifest_sha256: SHA256
    result_high_water_mark: int = Field(ge=0)
    usage_high_water_mark: int = Field(ge=0)
    event_high_water_mark: int = Field(ge=0)
    normalized_result_schema: Literal[1] = 1
    csv_encoding: Literal["json_cells_v1"] = "json_cells_v1"
    totals: DecisionsStatusV1
    files: tuple[CompanionFileV1, ...]


class DecisionsProvenanceReportV1(DecisionsModel):
    provenance_report_version: Literal[1] = 1
    run_id: ID
    bundle_id: SHA256
    manifest_path: str
    manifest: DecisionsProvenanceManifestV1


class DecisionsProvenanceManifestV2(DecisionsProvenanceManifestV1):
    provenance_manifest_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    physical_row_version: Literal[2] = 2
    question_row_version: Literal[1] = 1

    @field_validator("physical_row_version", "question_row_version", mode="before")
    @classmethod
    def row_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("row versions must be integers")
        return value


class DecisionsProvenanceReportV2(DecisionsProvenanceReportV1):
    provenance_report_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: DecisionsProvenanceManifestV2  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsProvenanceManifestV3(DecisionsProvenanceManifestV2):
    provenance_manifest_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    physical_row_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsProvenanceReportV3(DecisionsProvenanceReportV2):
    provenance_report_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: DecisionsProvenanceManifestV3  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsProvenanceManifestV4(DecisionsProvenanceManifestV2):
    provenance_manifest_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]
    physical_row_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsProvenanceReportV4(DecisionsProvenanceReportV2):
    provenance_report_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: DecisionsProvenanceManifestV4  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsProvenanceManifestV5(DecisionsProvenanceManifestV2):
    provenance_manifest_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    physical_row_version: Literal[1, 2, 3, 4] = Field()  # pyright: ignore[reportIncompatibleVariableOverride]
    files: tuple[  # pyright: ignore[reportIncompatibleVariableOverride]
        CompanionFileV1,
        CompanionFileV1,
        CompanionFileV1,
        CompanionFileV1,
        OccurrenceFileV1,
    ]


class DecisionsProvenanceReportV5(DecisionsProvenanceReportV2):
    provenance_report_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: DecisionsProvenanceManifestV5  # pyright: ignore[reportIncompatibleVariableOverride]


def _parse_manifest(raw: bytes) -> DecisionsProvenanceManifestV1:
    from judgmentllm.config import parse_json

    value = cast(dict[str, object], parse_json(raw.decode("utf-8")))
    version = (
        value.get("provenance_manifest_version")
        if isinstance(cast(object, value), dict)
        else None
    )
    model = (
        DecisionsProvenanceManifestV5
        if type(version) is int and version == 5
        else DecisionsProvenanceManifestV4
        if type(version) is int and version == 4
        else DecisionsProvenanceManifestV3
        if type(version) is int and version == 3
        else DecisionsProvenanceManifestV2
        if type(version) is int and version == 2
        else DecisionsProvenanceManifestV1
    )
    return model.model_validate_json(raw)


_TYPE_SAFE_MESSAGES = {
    "max_tokens_exceeded": (
        "TypeSafe Jev rejected the request because it exceeded a context limit. "
        "Start a new run with smaller shared input or, for grouped requests, a lower "
        "`execution.request_grouping.max_questions_per_request`. "
        "The original attempt is terminal."
    ),
    "payload_too_large": (
        "TypeSafe Jev rejected the request because the HTTP body was too large. "
        "Start a new run with smaller input or a lower grouping maximum. "
        "The original attempt is terminal."
    ),
}
_GEMINI_MESSAGES = {
    "max_tokens_exceeded": (
        "Gemini Decisions rejected this request because it exceeded the context limit. "
        "Start a new run with fewer grouped questions or smaller shared input."
    ),
    "payload_too_large": (
        "Gemini Decisions rejected the request body size. "
        "Start a new run with fewer grouped questions or smaller shared input."
    ),
    "safety_refusal": "Gemini Decisions refused the request before evaluating its questions.",
    "request_rejected": (
        "Gemini Decisions rejected the request before evaluation. "
        "If context size was the cause, start a new run with fewer grouped questions or smaller shared input."
    ),
}
_RejectionCode = Literal[
    "max_tokens_exceeded", "payload_too_large", "safety_refusal", "request_rejected"
]


@dataclass
class _Totals:
    known: int = 0
    unknown: int = 0
    responses: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    input_missing: int = 0
    output_missing: int = 0
    cost_missing: int = 0
    currency: str | None = None
    currency_conflict: bool = False
    rejections: dict[_RejectionCode, int] = field(
        default_factory=dict[_RejectionCode, int]
    )

    def add(self, row: PhysicalProvenanceV1) -> None:
        if isinstance(row, (PhysicalProvenanceV3, PhysicalProvenanceV4)):
            self.record_rejection(row.rejection)
        self.record(
            row.selected_usage,
            known=row.invocation_evidence == "known",
            unknown=row.invocation_evidence == "unknown",
            observed=row.observation_id is not None,
        )

    def record_rejection(
        self,
        rejection: TypeSafeRejectionEvidenceV1
        | GeminiDecisionsRejectionEvidenceV1
        | None,
    ) -> None:
        if isinstance(rejection, GeminiDecisionsRejectionEvidenceV1) or (
            rejection is not None and rejection.reason != "request_rejected"
        ):
            self.rejections[rejection.reason] = (
                self.rejections.get(rejection.reason, 0) + 1
            )

    def record(
        self, usage: ProviderUsage | None, *, known: bool, unknown: bool, observed: bool
    ) -> None:
        self.unknown += int(unknown)
        self.responses += int(observed)
        if not known:
            return
        self.known += 1
        for counter in ("input_tokens", "output_tokens"):
            value = getattr(usage, counter) if usage is not None else None
            if value is None:
                setattr(
                    self,
                    counter.replace("_tokens", "_missing"),
                    getattr(self, counter.replace("_tokens", "_missing")) + 1,
                )
            else:
                setattr(self, counter, getattr(self, counter) + value)
        cost = usage.reported_cost if usage is not None else None
        if cost is None:
            self.cost_missing += 1
        else:
            self.cost += float(cost.amount)
            self.currency_conflict |= (
                self.currency is not None and self.currency != cost.currency
            )
            self.currency = cost.currency

    def detail(self, manifest: ExecutableRunManifestV8) -> DecisionsStatusV1:
        messages = (
            _GEMINI_MESSAGES
            if isinstance(manifest, ExecutableRunManifestV11)
            else _TYPE_SAFE_MESSAGES
        )
        unknown = bool(self.unknown)
        missing = self.input_missing + self.output_missing
        usage_state = (
            "unknown"
            if not self.known or missing == self.known * 2
            else "partial"
            if missing or unknown
            else "reported"
        )
        cost_state = (
            "unknown"
            if not self.known
            or self.cost_missing == self.known
            or self.currency_conflict
            else "partial"
            if self.cost_missing or unknown
            else "reported"
        )
        if not self.known:
            usage_state = cost_state = (
                "unknown"
                if unknown
                else "not_applicable"
                if manifest.initial_transport_count == 0
                else "unavailable"
            )
        return DecisionsStatusV1.model_validate(
            dict(
                logical_tasks=manifest.logical_task_count,
                physical_requests=manifest.initial_transport_count,
                presentations=manifest.presentation_count,
                known_invocations=self.known,
                invocation_unknown=self.unknown,
                observed_responses=self.responses,
                usage_evidence=usage_state,
                input_tokens=None
                if not self.known or self.input_missing or unknown
                else self.input_tokens,
                output_tokens=None
                if not self.known or self.output_missing or unknown
                else self.output_tokens,
                cost=None
                if not self.known
                or self.cost_missing
                or unknown
                or self.currency_conflict
                else self.cost,
                cost_currency=None if cost_state != "reported" else self.currency,
                cost_evidence=cost_state,
                diagnostics=tuple(
                    DecisionsRejectionDiagnostic(
                        code=code,
                        message=messages[code],
                        rejected_attempts=count,
                    )
                    for code, count in sorted(self.rejections.items())
                )
                or None,
            )
        )


def _verify_registered_receipt(
    repository: Repository,
    artifacts: RetainedContentReader,
    run_id: str,
    receipt: DecisionsInvocationV1 | DecisionsOutcomeVectorV1,
) -> None:
    raw = canonical_bytes(receipt)
    artifact = repository.get_registered_artifact(run_id, bytes_digest(raw))
    if artifact.byte_length != len(raw):
        raise IntegrityError("registered Decisions receipt has conflicting byte length")
    artifacts.verify(artifact)


def _committed_forwarding_registrations(
    repository: Repository, artifacts: RetainedContentReader, run_id: str
) -> dict[str, int]:
    # Legacy registrations have no receipt-specific media type or submission
    # key. Classify verified execution JSON from this run's pinned registry.
    # Payloads and raw responses already have their own committed roles.
    registrations = repository.connection.execute(
        """
        SELECT a.sha256, a.byte_length, a.media_type, a.relative_path, e.event_seq
          FROM artifacts a
          JOIN events e ON e.run_id=a.run_id AND e.entity_id=a.sha256
         WHERE a.run_id=?1 AND a.media_type='application/json'
           AND e.kind='artifact_registered' AND e.entity_kind='artifact'
           AND e.owner_token IS NOT NULL
           AND a.sha256 NOT IN (
               SELECT payload_sha256 FROM attempts
                WHERE run_id=?1 AND payload_sha256 IS NOT NULL
               UNION
               SELECT raw_sha256 FROM observations
                WHERE run_id=?1 AND raw_sha256 IS NOT NULL
           )
        """,
        (run_id,),
    )
    by_submission: dict[str, int] = {}
    for row in registrations:
        artifact = ArtifactIdentity.model_validate(
            {
                key: row[key]
                for key in ("sha256", "byte_length", "media_type", "relative_path")
            }
        )
        raw = artifacts.read(artifact, max_bytes=INVOCATION_RECEIPT_MAX_BYTES)
        if b'"invocation_evidence_version":' not in raw:
            continue
        try:
            value: object = json.loads(raw)
        except (ValueError, RecursionError):
            raise IntegrityError(
                "registered Decisions forwarding metadata is invalid"
            ) from None
        if not isinstance(value, dict) or "invocation_evidence_version" not in value:
            continue
        identity = cast(dict[str, object], value).get("identity")
        submission_id = (
            cast(dict[str, object], identity).get("submission_id")
            if isinstance(identity, dict)
            else None
        )
        if not isinstance(submission_id, str) or submission_id in by_submission:
            raise IntegrityError(
                "invalid or duplicate committed Decisions forwarding fact"
            )
        fact = read_invocation(artifacts, submission_id)
        if (
            fact is None
            or fact.identity.run_id != run_id
            or canonical_bytes(fact) != raw
        ):
            raise IntegrityError(
                "committed Decisions forwarding fact lacks its exact reference"
            )
        by_submission[submission_id] = row["event_seq"]
    return by_submission


def physical_rows(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    usage_high: int,
    *,
    event_cut: int | None = None,
    require_retained_metadata: bool = False,
) -> Iterator[PhysicalProvenanceV1]:
    run_id = manifest.run_id
    artifacts = repository.receipt_store(run_id)
    gemini = isinstance(manifest, ExecutableRunManifestV11)
    typesafe = isinstance(manifest, ExecutableRunManifestV10)
    reservations = (
        ReservationRows(
            committed_reservations(
                repository,
                run_id,
                bytes_digest(canonical_bytes(manifest)),
                manifest.execution.bulk_limits,
                event_cut=event_cut,
            )
        )
        if manifest.execution.mode == "bulk_live" and event_cut is not None
        else None
    )
    for attempt in repository.iter_attempts(run_id):
        commitment = (
            read_decisions_attempt_commitment(repository, artifacts, attempt)
            if require_retained_metadata
            else read_transport_commitment(artifacts, attempt.attempt_id)
        )
        if (
            not isinstance(commitment, DecisionsCommitmentV1)
            or commitment.identity
            != physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
            or (
                commitment.prompt_sha256,
                commitment.payload_sha256,
                commitment.membership_sha256,
            )
            != (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
        ):
            raise IntegrityError("Decisions export commitment differs from attempt")
        submission = repository.get_submission_for_attempt(run_id, attempt.attempt_id)
        evidence = (
            repository.get_evidence_for_submission(run_id, submission.submission_id)
            if submission
            else None
        )
        fact = (
            read_invocation(artifacts, submission.submission_id)
            if submission is not None and submission.state == "uncertain"
            else None
        )
        if fact is not None:
            expected_fact = (
                DecisionsInvocationV4
                if gemini
                else DecisionsInvocationV3
                if typesafe
                else DecisionsInvocationV2
                if isinstance(manifest, ExecutableRunManifestV9)
                else DecisionsInvocationV1
            )
            if type(fact) is not expected_fact:
                raise IntegrityError("Decisions forwarding protocol differs")
            if (
                fact.identity != commitment.identity
                or fact.payload_sha256 != attempt.payload_sha256
            ):
                raise IntegrityError("Decisions forwarding fact differs from attempt")
            _verify_registered_receipt(repository, artifacts, run_id, fact)
        observation = (
            repository.get_observation_for_submission(run_id, submission.submission_id)
            if submission
            else None
        )
        ack = (
            read_acknowledgment(artifacts, submission.submission_id)
            if submission and submission.certainty == "accepted"
            else None
        )
        if (
            require_retained_metadata
            and submission is not None
            and submission.certainty == "accepted"
            and ack is None
        ):
            raise IntegrityError(
                "accepted Decisions submission lacks its retained acknowledgment"
            )
        if ack is not None:
            assert submission is not None
            ack.verify_submission(submission)
            if (
                isinstance(ack, AcknowledgmentReceiptV4) != typesafe
                or isinstance(ack, AcknowledgmentReceiptV5) != gemini
            ):
                raise IntegrityError("Decisions acknowledgment scope differs")
        usage = (
            authoritative_usage(
                repository, run_id, submission.submission_id, high_water_mark=usage_high
            )
            if evidence is not None and submission
            else fact.usage
            if fact
            else None
        )
        known = evidence is not None or fact is not None or ack is not None
        locally_untouched = (
            submission is not None
            and repository.has_local_interruption(
                run_id, submission.submission_id, state=submission.state
            )
        )
        invocation = (
            "known"
            if known
            else "unknown"
            if submission and submission.state != "prepared" and not locally_untouched
            else "not_started"
        )
        if evidence is not None and (
            isinstance(evidence, DecisionsEvidenceReceiptV4) != typesafe
            or isinstance(evidence, DecisionsEvidenceReceiptV5) != gemini
        ):
            raise IntegrityError("Decisions evidence scope differs")
        production = isinstance(manifest, ExecutableRunManifestV9)
        production_evidence = (
            evidence if isinstance(evidence, DecisionsEvidenceReceiptV3) else None
        )
        row_type = (
            PhysicalProvenanceV4
            if gemini
            else PhysicalProvenanceV3
            if typesafe
            else PhysicalProvenanceV2
            if production
            else PhysicalProvenanceV1
        )
        yield row_type.model_validate(
            dict(
                **(
                    {
                        "rejection": evidence.rejection
                        if isinstance(evidence, DecisionsEvidenceWithRejection)
                        else None
                    }
                    if typesafe or gemini
                    else {}
                ),
                **(
                    dict(
                        original_response=production_evidence.original
                        if production_evidence
                        else None,
                        retained_response=production_evidence.retained
                        if production_evidence
                        else None,
                        retained_kind=production_evidence.retained_kind
                        if production_evidence
                        else "omitted",
                        validation=production_evidence.validation
                        if production_evidence
                        else None,
                        acknowledgment_receipt_sha256=bytes_digest(canonical_bytes(ack))
                        if ack
                        else None,
                        evidence_receipt_sha256=bytes_digest(canonical_bytes(evidence))
                        if evidence
                        else None,
                    )
                    if production
                    else {}
                ),
                identity=commitment.identity,
                reservation=reservations.for_attempt(attempt.attempt_id)
                if reservations
                else None,
                state=submission.state if submission else "prepared",
                invocation_evidence=invocation,
                payload_sha256=attempt.payload_sha256,
                payload_byte_length=commitment.payload_byte_length,
                prompt_sha256=commitment.prompt_sha256,
                prompt_byte_length=commitment.prompt_byte_length,
                shared_input_sha256=commitment.shared_input_sha256,
                shared_input_byte_length=commitment.shared_input_byte_length,
                commitment_sha256=commitment.commitment_sha256,
                transport_receipt_sha256=bytes_digest(canonical_bytes(commitment)),
                limits=commitment.limits,
                complete_response_evidence=ack.response_evidence
                if isinstance(ack, AcknowledgmentReceiptV2)
                else None,
                raw_response=evidence.retained
                if evidence is not None
                and getattr(evidence, "retained_kind", None) != "filtered_replay"
                else None,
                provider_remote_id=ack.remote_id if ack else None,
                local_observation_key=observation.observation_key
                if observation
                else ack.observation_key
                if ack
                else None,
                observation_id=observation.observation_id if observation else None,
                selected_usage=usage,
                usage_selection="revision"
                if evidence
                else "forwarding_fact"
                if fact
                else "unavailable",
            )
        )
    if reservations is not None:
        reservations.finish()


def decisions_status(
    repository: Repository, manifest: ExecutableRunManifestV8
) -> DecisionsStatusV1:
    """Inspect indexed safe facts without reopening provider bodies or exports."""
    from judgmentllm.execution.retry import (
        explicit_retry_account_unverified,
        pending_attempt_counts,
    )

    held = (
        pending_attempt_counts(repository, manifest.run_id)[1]
        if explicit_retry_account_unverified(manifest)
        else 0
    )
    totals = _Totals()
    artifacts = repository.receipt_store(manifest.run_id)
    rows = repository.connection.execute(
        "SELECT a.attempt_id,a.request_uid,a.payload_sha256,"
        "s.submission_id,s.state,s.certainty,"
        "o.observation_id,e.receipt_sha256,u.usage_json,u.usage_sha256 "
        "FROM attempts a LEFT JOIN submissions s ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id "
        "LEFT JOIN observations o ON o.run_id=s.run_id AND o.submission_id=s.submission_id "
        "LEFT JOIN evidence_receipts e ON e.run_id=s.run_id AND e.submission_id=s.submission_id "
        "LEFT JOIN usage_revisions u ON u.revision_seq=(SELECT max(v.revision_seq) FROM usage_revisions v WHERE v.run_id=s.run_id AND v.submission_id=s.submission_id) "
        "WHERE a.run_id=? ORDER BY a.request_uid,a.attempt_number",
        (manifest.run_id,),
    )
    for row in rows:
        usage = (
            ProviderUsage.model_validate_json(row["usage_json"])
            if row["usage_json"] is not None
            else None
        )
        if usage is not None and (
            bytes_digest(canonical_bytes(usage)) != row["usage_sha256"]
            or (usage.run_id, usage.request_uid, usage.attempt_id, usage.submission_id)
            != (
                manifest.run_id,
                row["request_uid"],
                row["attempt_id"],
                row["submission_id"],
            )
        ):
            raise IntegrityError(
                "Decisions selected usage differs from immutable identity"
            )
        known = row["receipt_sha256"] is not None or row["certainty"] == "accepted"
        if not known and row["state"] == "uncertain":
            fact = read_invocation(artifacts, row["submission_id"])
            if fact is not None:
                if (
                    fact.identity
                    != physical_identity(
                        manifest.run_id, row["request_uid"], row["attempt_id"]
                    )
                    or fact.payload_sha256 != row["payload_sha256"]
                ):
                    raise IntegrityError("Decisions forwarding identity conflicts")
                registered = repository.connection.execute(
                    "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=?",
                    (manifest.run_id, bytes_digest(canonical_bytes(fact))),
                ).fetchone()
                if registered is not None:
                    expected_fact = (
                        DecisionsInvocationV4
                        if isinstance(manifest, ExecutableRunManifestV11)
                        else DecisionsInvocationV3
                        if isinstance(manifest, ExecutableRunManifestV10)
                        else DecisionsInvocationV2
                        if isinstance(manifest, ExecutableRunManifestV9)
                        else DecisionsInvocationV1
                    )
                    if type(fact) is not expected_fact:
                        raise IntegrityError("Decisions forwarding protocol differs")
                    known, usage = True, fact.usage
        if (
            isinstance(manifest, (ExecutableRunManifestV10, ExecutableRunManifestV11))
            and row["receipt_sha256"] is not None
            and row["certainty"] == "not_submitted"
        ):
            evidence = repository.get_evidence_for_submission(
                manifest.run_id, row["submission_id"]
            )
            expected_receipt = (
                DecisionsEvidenceReceiptV5
                if isinstance(manifest, ExecutableRunManifestV11)
                else DecisionsEvidenceReceiptV4
            )
            if not isinstance(evidence, expected_receipt):
                provider = (
                    "TypeSafe"
                    if expected_receipt is DecisionsEvidenceReceiptV4
                    else "Gemini Decisions"
                )
                raise IntegrityError(f"{provider} rejection lacks its evidence receipt")
            totals.record_rejection(evidence.rejection)
        locally_untouched = row[
            "submission_id"
        ] is not None and repository.has_local_interruption(
            manifest.run_id, row["submission_id"], state=row["state"]
        )
        totals.record(
            usage,
            known=known,
            unknown=not known
            and not locally_untouched
            and row["state"] not in (None, "prepared"),
            observed=row["observation_id"] is not None,
        )
    detail = totals.detail(manifest)
    if repository.managed_authority:
        return detail.model_copy(
            update={"held_account_unverified_retries": held or None}
        )
    directory = repository.run_directory(manifest.run_id) / "decisions-provenance"
    file_artifacts = ArtifactStore(
        repository.run_directory(manifest.run_id), create=False
    )
    latest: tuple[int, int, int, int, str] | None = None
    if directory.is_dir():
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or not entry.is_file(
                    follow_symlinks=False
                ):
                    raise IntegrityError("Decisions provenance reference is invalid")
                with file_artifacts.reference_path(
                    f"decisions-provenance/{entry.name}"
                ).open("rb") as stream:
                    raw = stream.read(1_048_577)
                bundle = _parse_manifest(raw)
                if (
                    len(raw) > 1_048_576
                    or canonical_bytes(bundle) != raw
                    or bundle.run_id != manifest.run_id
                    or entry.name != bundle.bundle_id + ".json"
                    or bundle.source_manifest_sha256
                    != bytes_digest(canonical_bytes(manifest))
                    or repository.connection.execute(
                        "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=?",
                        (manifest.run_id, bytes_digest(raw)),
                    ).fetchone()
                    is None
                ):
                    raise IntegrityError(
                        "Decisions provenance reference is inconsistent"
                    )
                key = (
                    bundle.result_high_water_mark,
                    bundle.usage_high_water_mark,
                    bundle.event_high_water_mark,
                    bundle.provenance_manifest_version,
                    entry.path,
                )
                latest = key if latest is None or key > latest else latest
    return detail.model_copy(
        update={
            "provenance_manifest": latest[-1] if latest else None,
            "held_account_unverified_retries": held or None,
        }
    )


def _question_rows(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    physical: PhysicalProvenanceV1,
    result_high: int,
) -> Iterator[QuestionProvenanceV1]:
    artifacts = repository.receipt_store(manifest.run_id)
    commitment = read_transport_commitment(artifacts, physical.identity.attempt_id)
    assert isinstance(commitment, DecisionsCommitmentV1)
    results = repository.get_results_for_attempt(
        manifest.run_id, physical.identity.attempt_id
    )
    vector = (
        read_outcomes(artifacts, physical.identity.submission_id)
        if results and physical.observation_id
        else None
    )
    bound_jev = (
        isinstance(manifest, ExecutableRunManifestV10)
        and manifest.requires_bound_seal
        and isinstance(physical, PhysicalProvenanceV3)
    )
    if results:
        if vector is not None:
            _verify_registered_receipt(repository, artifacts, manifest.run_id, vector)
            if (
                vector.identity != physical.identity
                or vector.commitment_sha256 != commitment.commitment_sha256
                or vector.observation_id != physical.observation_id
                or vector.result_sha256
                != tuple(semantic_digest("normalized-result", r) for r in results)
                or tuple(a.key for a in vector.answers)
                != tuple(q.key for q in commitment.questions)
                or bound_jev
                and (
                    physical.complete_response_evidence is None
                    or vector.response_sha256
                    != physical.complete_response_evidence.response_sha256
                )
            ):
                raise IntegrityError(
                    "Decisions outcome attribution differs from committed results"
                )
        elif physical.observation_id is not None:
            raise IntegrityError("committed Decisions response lacks named outcomes")
        if (
            isinstance(physical, (PhysicalProvenanceV3, PhysicalProvenanceV4))
            and (bound_jev or isinstance(physical, PhysicalProvenanceV4))
            and physical.rejection is not None
            and repository.connection.execute(
                "SELECT 1 FROM results WHERE run_id=? AND attempt_id=? "
                "AND (failure_submission_id IS NOT ? OR observation_id IS NOT NULL) LIMIT 1",
                (
                    manifest.run_id,
                    physical.identity.attempt_id,
                    physical.identity.submission_id,
                ),
            ).fetchone()
            is not None
        ):
            raise IntegrityError("Decisions rejection differs from the result links")
        maximum = repository.connection.execute(
            "SELECT max(result_seq) FROM results WHERE run_id=? AND attempt_id=?",
            (manifest.run_id, physical.identity.attempt_id),
        ).fetchone()[0]
        if maximum > result_high or tuple(r.task_id for r in results) != tuple(
            q.task_id for q in commitment.questions
        ):
            raise IntegrityError("Decisions result vector differs from export snapshot")
    for ordinal, question in enumerate(commitment.questions):
        result = results[ordinal] if results else None
        yield QuestionProvenanceV1(
            identity=physical.identity,
            question=question,
            source_presentation_id=commitment.source_presentation_id,
            presentation_id=commitment.presentation_id,
            source_record_id=commitment.source_record_id,
            shared_input_sha256=commitment.shared_input_sha256,
            parent_commitment_sha256=commitment.parent_commitment_sha256,
            requested_model=manifest.generation.model,
            reported_model=physical.selected_usage.reported_model
            if physical.selected_usage
            else None,
            observation_id=physical.observation_id,
            answer=vector.answers[ordinal] if vector else None,
            status=result.status if result else None,
            normalized_result_sha256=semantic_digest("normalized-result", result)
            if result
            else None,
            whole_response_valid=vector.whole_response_valid if vector else None,
        )


def _reference(bundle_id: str) -> str:
    return f"decisions-provenance/{bundle_id}.json"


def _occurrence_rows(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    artifacts: RetainedContentReader,
) -> Iterator[DecisionsOccurrenceV1]:
    receipts = iter_initial_decisions_commitments(repository, manifest, artifacts)
    ordinal = presentation_count = 0
    for presentation in iter_sealed_presentations(repository, manifest):
        presentation_count += 1
        source_hash = semantic_digest("decisions-source-v1", presentation)
        offset = 0
        # Keep the original physical splits within each canonical presentation.
        while offset < len(presentation.members):
            receipt = next(receipts, None)
            if receipt is None:
                raise IntegrityError("Decisions presentation lacks original receipts")
            end = offset + len(receipt.questions)
            if (
                end > len(presentation.members)
                or receipt.source_presentation_id != presentation.source_presentation_id
                or receipt.source_record_id != presentation.source_presentation_id
                or receipt.presentation_id != presentation.presentation_id
                or receipt.configuration_sha256 != manifest.configuration_sha256
                or receipt.identity.request_uid
                != decisions_request_uid(
                    manifest.configuration_sha256,
                    presentation.source_presentation_id,
                    presentation.presentation_id,
                    source_hash,
                    receipt.shared_input_sha256,
                    [question.task_id for question in receipt.questions],
                )
                or receipt.identity.attempt_id
                != stable_id(
                    "attempt", manifest.run_id, receipt.identity.request_uid, 1
                )
            ):
                raise IntegrityError(
                    "Decisions receipt differs from sealed presentation"
                )
            for question, pair in zip(
                receipt.questions, presentation.members[offset:end], strict=True
            ):
                task = repository.get_task(manifest.run_id, question.task_id)
                if (
                    question.pair != pair
                    or question.trait_id != pair.trait_id
                    or question.task_id
                    != stable_id("task", "pairwise", pair.pair_uid, pair.trait_id)
                    or (
                        task.pair_uid,
                        task.pair_id,
                        task.trait_id,
                        task.scheduling_ordinal,
                    )
                    != (pair.pair_uid, pair.pair_id, pair.trait_id, ordinal)
                ):
                    raise IntegrityError(
                        "Decisions occurrence differs from sealed membership"
                    )
                yield DecisionsOccurrenceV1(
                    identity=receipt.identity,
                    task_id=question.task_id,
                    question_key=question.key,
                    source_presentation_id=presentation.source_presentation_id,
                    presentation_id=presentation.presentation_id,
                    pair=pair,
                )
                ordinal += 1
            offset = end
    if (
        next(receipts, None) is not None
        or presentation_count != manifest.presentation_count
    ):
        raise IntegrityError(
            "Decisions original receipts differ from the presentation schedule"
        )


def read_decisions_provenance(
    repository: Repository,
    run_id: str,
    bundle_id: str,
    *,
    max_companion_bytes: int | None = None,
) -> DecisionsProvenanceReportV1 | DecisionsProvenanceReportV2 | None:
    if len(bundle_id) != 64 or any(c not in "0123456789abcdef" for c in bundle_id):
        raise ValueError("invalid Decisions bundle identity")
    artifacts = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    path = artifacts.reference_path(_reference(bundle_id))
    try:
        with open_regular_file(path, max_bytes=_MANIFEST_LIMIT) as stream:
            raw = stream.read(_MANIFEST_LIMIT + 1)
    except FileNotFoundError:
        return None
    manifest = _parse_manifest(raw)
    names = _COMPANION_NAMES
    if isinstance(manifest, DecisionsProvenanceManifestV5):
        names += ("occurrences.jsonl",)
        if manifest.files[-1].rows != manifest.totals.logical_tasks:
            raise IntegrityError("Decisions occurrence count differs from the manifest")
    if (
        len(raw) > _MANIFEST_LIMIT
        or canonical_bytes(manifest) != raw
        or manifest.run_id != run_id
        or manifest.bundle_id != bundle_id
        or tuple(f.name for f in manifest.files) != names
    ):
        raise IntegrityError("Decisions provenance manifest is inconsistent")
    expected = semantic_digest(
        f"decisions-provenance-v{manifest.provenance_manifest_version}",
        [
            run_id,
            manifest.source_manifest_sha256,
            manifest.result_high_water_mark,
            manifest.usage_high_water_mark,
            manifest.event_high_water_mark,
        ],
    )
    seal = repository.get_run(run_id).manifest_sha256
    if (
        seal is None
        or repository.decisions_version(run_id) != 4
        or expected != bundle_id
        or manifest.source_manifest_sha256 != seal
    ):
        raise IntegrityError("Decisions provenance snapshot identity differs")
    if artifacts.verify(repository.get_registered_artifact(run_id, seal)) is None:
        raise IntegrityError("Decisions provenance requires a retained seal")
    registered_manifest = repository.get_registered_artifact(run_id, bytes_digest(raw))
    if (
        registered_manifest.byte_length != len(raw)
        or artifacts.verify(registered_manifest) is None
    ):
        raise IntegrityError("Decisions provenance differs from its retained manifest")
    for file in manifest.files:
        registered = repository.get_registered_artifact(run_id, file.artifact.sha256)
        if (
            registered.byte_length != file.artifact.byte_length
            or registered.relative_path not in (None, file.artifact.relative_path)
            or file.artifact.media_type
            != ("application/x-ndjson" if file.name.endswith(".jsonl") else "text/csv")
            or file.artifact.relative_path
            != f"objects/{file.artifact.sha256[:2]}/{file.artifact.sha256}"
        ):
            raise IntegrityError("Decisions companion publication metadata differs")
        if (
            max_companion_bytes is not None
            and file.artifact.byte_length > max_companion_bytes
        ):
            raise IntegrityError("Decisions companion exceeds its handoff byte limit")
        artifacts.verify(file.artifact)
    report_type = (
        DecisionsProvenanceReportV5
        if isinstance(manifest, DecisionsProvenanceManifestV5)
        else DecisionsProvenanceReportV4
        if isinstance(manifest, DecisionsProvenanceManifestV4)
        else DecisionsProvenanceReportV3
        if isinstance(manifest, DecisionsProvenanceManifestV3)
        else DecisionsProvenanceReportV2
        if isinstance(manifest, DecisionsProvenanceManifestV2)
        else DecisionsProvenanceReportV1
    )
    return report_type.model_validate(
        dict(
            run_id=run_id,
            bundle_id=bundle_id,
            manifest_path=str(path),
            manifest=manifest,
        )
    )


def _provenance_types(
    manifest: ExecutableRunManifestV8, include_occurrences: bool
) -> tuple[int, type[PhysicalProvenanceV1], type[DecisionsProvenanceManifestV1]]:
    physical_version, physical_type, legacy_manifest_type = (
        (4, PhysicalProvenanceV4, DecisionsProvenanceManifestV4)
        if isinstance(manifest, ExecutableRunManifestV11)
        else (3, PhysicalProvenanceV3, DecisionsProvenanceManifestV3)
        if isinstance(manifest, ExecutableRunManifestV10)
        else (2, PhysicalProvenanceV2, DecisionsProvenanceManifestV2)
        if isinstance(manifest, ExecutableRunManifestV9)
        else (1, PhysicalProvenanceV1, DecisionsProvenanceManifestV1)
    )
    manifest_type = (
        DecisionsProvenanceManifestV5 if include_occurrences else legacy_manifest_type
    )
    return physical_version, physical_type, manifest_type


def _physical_columns(
    manifest: ExecutableRunManifestV8, physical_type: type[PhysicalProvenanceV1]
) -> tuple[str, ...]:
    return tuple(
        name
        for name in physical_type.model_fields
        if name != "reservation" or manifest.execution.mode == "bulk_live"
    )


@dataclass(frozen=True)
class _DecisionsCut:
    bundle_id: str
    result_high: int
    usage_high: int
    event_high: int


def _decisions_cut(repository: Repository, run_id: str, version: int) -> _DecisionsCut:
    result_high = repository.connection.execute(
        "SELECT coalesce(max(result_seq),0) FROM results WHERE run_id=?",
        (run_id,),
    ).fetchone()[0]
    usage_high = usage_high_water_mark(repository, run_id)
    event_high = repository.connection.execute(
        "SELECT coalesce(max(event_seq),0) FROM events WHERE run_id=? AND kind!='artifact_registered'",
        (run_id,),
    ).fetchone()[0]
    bundle_id = semantic_digest(
        f"decisions-provenance-v{version}",
        [
            run_id,
            repository.get_run(run_id).manifest_sha256,
            result_high,
            usage_high,
            event_high,
        ],
    )
    return _DecisionsCut(bundle_id, result_high, usage_high, event_high)


def comparative_publication_cut(repository: Repository, run_id: str) -> _DecisionsCut:
    """Admit a pinned cut only if its forwarding evidence fits the shared V5 projection."""
    cut = _decisions_cut(repository, run_id, 5)
    unresolved = repository.connection.execute(
        """
        SELECT s.submission_id, s.state FROM submissions s
         WHERE s.run_id=? AND NOT EXISTS (
             SELECT 1 FROM evidence_receipts e
              WHERE e.run_id=s.run_id AND e.submission_id=s.submission_id
         )
        """,
        (run_id,),
    )
    registrations = None
    for submission_id, state in unresolved:
        if registrations is None:
            registrations = _committed_forwarding_registrations(
                repository, repository.receipt_store(run_id), run_id
            )
            if not registrations:
                break
        sequence = registrations.get(submission_id)
        # V5 projects forwarding in the uncertain state. Registration alone
        # does not advance its event mark or create a new bundle identity.
        if sequence is not None and (state != "uncertain" or sequence > cut.event_high):
            raise LifecycleError(
                "execution",
                "Separate Decisions publication cannot preserve the in-store V5 cut "
                "while a committed forwarding receipt is outside its projection. "
                "Check the local run with runs status, then retry publication after "
                "normal run recovery reconciles the submission.",
                retryable=True,
            )
    return cut


def _project_provenance(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    artifacts: RetainedContentReader,
    output: ArtifactStore,
    cut: _DecisionsCut,
    *,
    include_occurrences: bool,
    max_companion_bytes: int | None,
    require_retained_metadata: bool = False,
    existing: DecisionsProvenanceReportV1 | DecisionsProvenanceReportV2 | None = None,
    fault: Callable[[str], None] | None = None,
) -> DecisionsProvenanceManifestV1:
    """Project one registry snapshot, writing derived bytes only to output."""
    run_id = manifest.run_id
    physical_version, physical_type, manifest_type = _provenance_types(
        manifest, include_occurrences
    )
    totals = _Totals()
    with tempfile.TemporaryDirectory(
        prefix=".decisions-export-", dir=output.root
    ) as temporary:
        root = Path(temporary)
        paths = [root / name for name in _COMPANION_NAMES]
        counts = [0, 0]
        with (
            paths[0].open("wb") as questions,
            paths[1].open("w", encoding="utf-8", newline="") as questions_csv,
            paths[2].open("wb") as physicals,
            paths[3].open("w", encoding="utf-8", newline="") as physicals_csv,
        ):
            question_writer, physical_writer = (
                csv.writer(questions_csv),
                csv.writer(physicals_csv),
            )
            question_writer.writerow(QuestionProvenanceV1.model_fields)
            physical_columns = _physical_columns(manifest, physical_type)
            physical_writer.writerow(physical_columns)
            for physical in physical_rows(
                repository,
                manifest,
                cut.usage_high,
                event_cut=cut.event_high,
                require_retained_metadata=require_retained_metadata,
            ):
                totals.add(physical)
                physicals.write(canonical_bytes(physical) + b"\n")
                physical_data = physical.model_dump(mode="json")
                physical_writer.writerow(
                    canonical_bytes(physical_data.get(column)).decode("utf-8")
                    for column in physical_columns
                )
                counts[1] += 1
                for question in _question_rows(
                    repository, manifest, physical, cut.result_high
                ):
                    questions.write(canonical_bytes(question) + b"\n")
                    question_writer.writerow(
                        canonical_bytes(v).decode("utf-8")
                        for v in question.model_dump(mode="json").values()
                    )
                    counts[0] += 1
            for stream in (questions, questions_csv, physicals, physicals_csv):
                stream.flush()
                os.fsync(stream.fileno())
        row_counts = [counts[0], counts[0], counts[1], counts[1]]
        if include_occurrences:
            path = root / "occurrences.jsonl"
            count = 0
            with path.open("wb") as lines:
                for occurrence in _occurrence_rows(repository, manifest, artifacts):
                    lines.write(canonical_bytes(occurrence) + b"\n")
                    count += 1
            paths.append(path)
            row_counts.append(count)
        if fault is not None:
            fault("after_provenance_serialization")
        files: list[CompanionFileV1 | OccurrenceFileV1] = []
        for index, (path, count) in enumerate(zip(paths, row_counts, strict=True)):
            if existing is not None:
                cached = existing.manifest.files[index]
                with open_regular_file(
                    path,
                    byte_length=cached.artifact.byte_length,
                    max_bytes=max_companion_bytes,
                ) as stream:
                    content = stream.read(cached.artifact.byte_length + 1)
                if (bytes_digest(content), len(content), count) != (
                    cached.artifact.sha256,
                    cached.artifact.byte_length,
                    cached.rows,
                ):
                    raise IntegrityError(
                        "cached Decisions companion differs from the selected cut"
                    )
                files.append(cached)
                continue

            def chunks(selected_path: Path = path) -> Iterator[bytes]:
                with open_regular_file(
                    selected_path, max_bytes=max_companion_bytes
                ) as stream:
                    while chunk := stream.read(65_536):
                        yield chunk

            artifact = output.put_stream(
                chunks(),
                "application/x-ndjson" if path.suffix == ".jsonl" else "text/csv",
            )
            file_type = (
                OccurrenceFileV1
                if path.name == "occurrences.jsonl"
                else CompanionFileV1
            )
            files.append(
                file_type.model_validate(
                    dict(name=path.name, artifact=artifact, rows=count)
                )
            )
            if fault is not None:
                fault("after_provenance_artifact")
    return manifest_type.model_validate(
        dict(
            run_id=run_id,
            bundle_id=cut.bundle_id,
            source_manifest_sha256=bytes_digest(canonical_bytes(manifest)),
            result_high_water_mark=cut.result_high,
            usage_high_water_mark=cut.usage_high,
            event_high_water_mark=cut.event_high,
            totals=totals.detail(manifest),
            files=tuple(files),
            **(
                {"physical_row_version": physical_version}
                if include_occurrences
                else {}
            ),
        )
    )


def project_comparative_provenance(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    output: ArtifactStore,
    cut: _DecisionsCut,
    *,
    max_companion_bytes: int,
) -> DecisionsProvenanceManifestV5:
    """Project the pinned registry snapshot into a separate handoff directory."""
    source = repository.receipt_store(manifest.run_id)
    bundle = _project_provenance(
        repository,
        manifest,
        source,
        output,
        cut,
        include_occurrences=True,
        max_companion_bytes=max_companion_bytes,
        require_retained_metadata=True,
    )
    assert isinstance(bundle, DecisionsProvenanceManifestV5)
    return bundle


def project_managed_decisions_provenance(
    repository: Repository,
    manifest: ExecutableRunManifestV8,
    output: ArtifactStore,
    selection: LogicalCutV1,
    *,
    max_companion_bytes: int | None,
    fault: Callable[[str], None] | None = None,
) -> DecisionsProvenanceManifestV1:
    """Materialize research provenance from the cut's pinned managed view."""
    run_id = manifest.run_id
    if (
        not repository.managed_authority
        or selection.role != "decisions"
        or selection.run_id != run_id
        or selection.manifest_sha256 != bytes_digest(canonical_bytes(manifest))
    ):
        raise IntegrityError(
            "Decisions projection requires its exact managed result cut."
        )
    include_occurrences = manifest.pair_presentations is not None
    physical_version, _, _ = _provenance_types(manifest, include_occurrences)
    cut = (
        comparative_publication_cut(repository, run_id)
        if include_occurrences
        else _decisions_cut(repository, run_id, physical_version)
    )
    if (cut.result_high, cut.usage_high, cut.event_high) != (
        selection.result_high_water,
        selection.usage_high_water,
        selection.event_high_water,
    ):
        raise IntegrityError("Decisions projection requires the selected read view.")
    if output.root.is_relative_to(repository.root.resolve()):
        raise IntegrityError(
            "Decisions research projection requires a separate directory."
        )
    return _project_provenance(
        repository,
        manifest,
        repository.receipt_store(run_id),
        output,
        cut,
        include_occurrences=include_occurrences,
        max_companion_bytes=max_companion_bytes,
        require_retained_metadata=True,
        fault=fault,
    )


def export_decisions_provenance(
    run_id: str,
    *,
    store: str | Path,
    include_occurrences: bool = False,
    verify_cached_snapshot: bool = False,
    max_companion_bytes: int | None = None,
    decisions_manifest_max_bytes: int | None = None,
    fault: Callable[[str], None] | None = None,
    inspect_snapshot: Callable[[Repository], None] | None = None,
    verify_initial_membership: Callable[
        [Iterator[DecisionsCommitmentV1], ArtifactIdentity, ArtifactIdentity], None
    ]
    | None = None,
) -> DecisionsProvenanceReportV1 | DecisionsProvenanceReportV2:
    """Publish the companions and their immutable reference from one read cut.

    The optional handoff verifier consumes the sealed initial commitments and
    checks the question and physical JSONL artifacts within that same cut.
    Comparative handoff compares cached companions with a fresh projection
    from this snapshot before issuing a new receipt.
    """

    def checkpoint(stage: str) -> None:
        if fault is not None:
            fault(stage)

    with ReadOnlyRepository(store) as inspection:
        preflight_run_write(
            inspection,
            run_id,
            decisions_manifest_max_bytes=decisions_manifest_max_bytes,
        )
    with Repository(store) as repository:
        manifest = _load_manifest(
            repository,
            run_id,
            unsealed=False,
            registered_manifest=(
                max_companion_bytes is not None
                or decisions_manifest_max_bytes is not None
            ),
            max_manifest_bytes=decisions_manifest_max_bytes,
        )
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise ValueError("Decisions provenance requires a frozen V4 run")
        if include_occurrences and manifest.pair_presentations is None:
            raise ValueError(
                "Decisions occurrences require a sealed pair presentation source"
            )
        physical_version, _, _ = _provenance_types(manifest, include_occurrences)
        version = 5 if include_occurrences else physical_version
        artifacts = ArtifactStore(
            repository.run_directory(run_id), create=False, bounded_reads=True
        )

        def verify_membership(
            files: Sequence[CompanionFileV1 | OccurrenceFileV1],
        ) -> None:
            if verify_initial_membership is not None:
                verify_initial_membership(
                    iter_initial_decisions_commitments(repository, manifest, artifacts),
                    files[0].artifact,
                    files[2].artifact,
                )

        repository.connection.execute("PRAGMA query_only=ON")
        repository.connection.execute("BEGIN")
        try:
            cut = _decisions_cut(repository, run_id, version)
            if inspect_snapshot is not None:
                inspect_snapshot(repository)
            bundle_id = cut.bundle_id
            existing = None
            if artifacts.reference_path(_reference(bundle_id)).exists():
                # A same-cut exporter can publish after this snapshot opens.
                with ReadOnlyRepository(repository.root) as registry:
                    existing = read_decisions_provenance(
                        registry,
                        run_id,
                        bundle_id,
                        max_companion_bytes=max_companion_bytes,
                    )
                if existing is not None and not verify_cached_snapshot:
                    if include_occurrences:
                        for _ in _occurrence_rows(repository, manifest, artifacts):
                            pass
                    verify_membership(existing.manifest.files)
                    return existing
            bundle = _project_provenance(
                repository,
                manifest,
                artifacts,
                artifacts,
                cut,
                include_occurrences=include_occurrences,
                max_companion_bytes=max_companion_bytes,
                existing=existing,
                fault=checkpoint,
            )
            verify_membership(bundle.files)
        finally:
            repository.connection.execute("ROLLBACK")
            repository.connection.execute("PRAGMA query_only=OFF")
        if existing is not None:
            if bundle != existing.manifest:
                raise IntegrityError(
                    "cached Decisions provenance differs from the selected cut"
                )
            return existing
        identity = artifacts.put(canonical_bytes(bundle), "application/json")
        with repository.transaction():
            for file in bundle.files:
                artifact = file.artifact
                registered = repository.connection.execute(
                    "SELECT byte_length FROM artifacts WHERE run_id=? AND sha256=?",
                    (run_id, artifact.sha256),
                ).fetchone()
                if registered is None:
                    repository._register_artifact(run_id, artifact)  # pyright: ignore[reportPrivateUsage]
                elif registered["byte_length"] != artifact.byte_length:
                    raise IntegrityError(
                        "Decisions companion hash has conflicting byte length"
                    )
                # As in result exports, the manifest authorizes derived bytes;
                # an existing source identity keeps its media type and retention.
            repository._register_artifact(run_id, identity)  # pyright: ignore[reportPrivateUsage]
            checkpoint("during_provenance_registration")
        checkpoint("before_provenance_reference")
        artifacts.publish_reference(identity, _reference(bundle_id))
        checkpoint("after_provenance_reference")
        published = read_decisions_provenance(
            repository, run_id, bundle_id, max_companion_bytes=max_companion_bytes
        )
        assert published is not None
        return published
