"""Strict named-answer validation and normalization for Decisions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import Field

from judgmentllm.config import RunSpecV4
from judgmentllm.decisions.outcomes import AnswerAttributionV1, DecisionsOutcomeVectorV1
from judgmentllm.decisions.records import DecisionQuestionV1
from judgmentllm.decisions.responses import (
    ParsedDecisionsResponseV1,
    ParsedDecisionsResponseV2,
)
from judgmentllm.decisions.transport import (
    DecisionsCommitmentV2,
    DecisionsDependencyV1,
    PreparedDecisionsRequestV1,
)
from judgmentllm.execution.processing import InterpretedResponse, Result, unsuccessful
from judgmentllm.execution.retry import subset_dependency
from judgmentllm.io import _revalidate_record  # pyright: ignore[reportPrivateUsage]
from judgmentllm.models import StrictModel
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.results import (
    NormalizationOptions,
    normalize_pairwise_result,
    normalize_rubric_result,
)


@dataclass(frozen=True)
class InterpretedDecisionsResponse(InterpretedResponse):
    answers: tuple[AnswerAttributionV1, ...] = ()
    envelope_findings: tuple[str, ...] = ()


def outcome_vector(
    interpreted: InterpretedDecisionsResponse,
    results: Sequence[Result],
    wire: PreparedDecisionsRequestV1,
    *,
    observation_id: str,
    response_sha256: str,
) -> DecisionsOutcomeVectorV1:
    """Commit the exact named scientific and diagnostic group for one observation."""
    commitment = wire.transport_commitment
    return DecisionsOutcomeVectorV1(
        identity=commitment.identity,
        observation_id=observation_id,
        response_sha256=response_sha256,
        commitment_sha256=commitment.commitment_sha256,
        recognizable=interpreted.recognizable,
        whole_response_valid=interpreted.recognizable
        and not interpreted.envelope_findings
        and not interpreted.unexpected_members
        and not interpreted.unattributable_members
        and all(result.status == "complete" for result in results),
        unexpected_members=interpreted.unexpected_members,
        unattributable_members=interpreted.unattributable_members,
        answers=interpreted.answers,
        result_sha256=tuple(
            semantic_digest("normalized-result", result) for result in results
        ),
    )


class IndexedProbabilityV1(StrictModel):
    index: int = Field(ge=0)
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)


class LegendEntryV1(StrictModel):
    index: int = Field(ge=0)
    label: str
    description: str


class ScoreAnswerV1(StrictModel):
    name: str
    type: Literal["score"]
    probabilities: list[IndexedProbabilityV1]
    legend: list[LegendEntryV1]
    expected_index: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    selected_index: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class ChoiceProbabilityV1(StrictModel):
    option: Literal["essay_01", "essay_02"]
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)


class ChoiceAnswerV1(StrictModel):
    name: str
    type: Literal["choice"]
    probabilities: list[ChoiceProbabilityV1]
    selection: Literal["essay_01", "essay_02"]
    confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


ScoreIndexFallback = Callable[[float, list[IndexedProbabilityV1]], bool]


def normalize_answer(
    answer: object,
    question: DecisionQuestionV1,
    spec: RunSpecV4,
    wire: PreparedDecisionsRequestV1,
    item_id: str | None,
    *,
    score_index_fallback: ScoreIndexFallback | None = None,
) -> Result:
    commitment = wire.transport_commitment
    identity = commitment.identity
    options = (
        NormalizationOptions(
            probability_sum_tolerance=commitment.probability_sum_tolerance
        )
        if isinstance(commitment, DecisionsCommitmentV2)
        else spec.normalization
    )
    if question.trait is not None:
        checked = ScoreAnswerV1.model_validate(answer)
        levels = question.trait.levels
        if [p.index for p in checked.probabilities] != list(range(len(levels))) or [
            e.model_dump() for e in checked.legend
        ] != [
            dict(index=i, label=level.label, description=level.description)
            for i, level in enumerate(levels)
        ]:
            raise ValueError("score legend or full ordered distribution differs")
        expected = math.fsum(p.index * p.probability for p in checked.probabilities)
        if (
            checked.expected_index is not None
            and abs(expected - checked.expected_index)
            > (
                commitment.index_tolerance(len(levels))
                if isinstance(commitment, DecisionsCommitmentV2)
                else options.probability_sum_tolerance
            )
            and (
                score_index_fallback is None
                or not score_index_fallback(
                    checked.expected_index, checked.probabilities
                )
            )
        ):
            raise ValueError("native expected index conflicts with distribution")
        if checked.selected_index is not None and checked.selected_index >= len(levels):
            raise ValueError("selected native index outside scale")
        confidence = checked.confidence
        result = normalize_rubric_result(
            question.trait,
            item_id=cast(str, item_id),
            category_label=levels[checked.selected_index].label
            if checked.selected_index is not None
            else None,
            probabilities=[
                dict(level_label=level.label, probability=p.probability)
                for level, p in zip(levels, checked.probabilities, strict=True)
            ],
            provider_expected_index=checked.expected_index,
            run_id=identity.run_id,
            task_id=question.task_id,
            request_uid=identity.request_uid,
            attempt_id=identity.attempt_id,
            options=options,
            provider=spec.provider,
            endpoint=spec.endpoint,
            model=spec.model,
        )
    else:
        assert question.pair is not None
        checked_choice = ChoiceAnswerV1.model_validate(answer)
        if [p.option for p in checked_choice.probabilities] != ["essay_01", "essay_02"]:
            raise ValueError("choice distribution must cover both aliases in order")
        confidence = checked_choice.confidence
        pair = question.pair
        presented = dict(
            zip(
                pair.presented_order,
                (p.probability for p in checked_choice.probabilities),
                strict=True,
            )
        )
        result = normalize_pairwise_result(
            pair,
            winner_id=pair.presented_order[
                0 if checked_choice.selection == "essay_01" else 1
            ],
            p_left=presented[pair.left_item_id],
            p_right=presented[pair.right_item_id],
            run_id=identity.run_id,
            task_id=question.task_id,
            request_uid=identity.request_uid,
            attempt_id=identity.attempt_id,
            options=options,
            provider=spec.provider,
            endpoint=spec.endpoint,
            model=spec.model,
        )
    return type(result).model_validate(
        {**result.model_dump(), "confidence": confidence}
    )


def interpret_decisions(
    response: ParsedDecisionsResponseV1,
    spec: RunSpecV4,
    dependency: DecisionsDependencyV1,
    wire: PreparedDecisionsRequestV1,
    *,
    member_checkpoint: Callable[[], None] | None = None,
    score_index_fallback: ScoreIndexFallback | None = None,
) -> InterpretedDecisionsResponse:
    """Only a complete, bound envelope permits independently validated salvage."""
    response = _revalidate_record(response)
    identity = wire.transport_commitment.identity
    if (
        response.identity != identity
        or response.payload_sha256 != wire.payload_sha256
        or (
            response.reported_model is not None
            and response.reported_model != wire.model
        )
    ):
        raise IntegrityError("Decisions parsed response differs from invocation")
    recognizable = response.recognizable
    members: dict[str, list[object]] = {}
    extras = unattributed = 0
    expected = {q.key: i for i, q in enumerate(dependency.questions)}
    order: list[str] = []
    ordinals: dict[str, list[int]] = {}
    if recognizable:
        for ordinal, entry in enumerate(response.answers):
            if not isinstance(entry, dict):
                unattributed += 1
                continue
            entry = cast(dict[str, object], entry)
            if not isinstance(entry.get("name"), str):
                unattributed += 1
                continue
            name = cast(str, entry["name"])
            if name not in expected:
                extras += 1
                continue
            order.append(name)
            positions = ordinals.setdefault(name, [])
            if len(positions) < 2:
                positions.append(ordinal)
            bucket = members.setdefault(name, [])
            if len(bucket) < 2:
                bucket.append(entry)
        # Missing/duplicated/unexpected names do not enter relative-order checks.
        unique_order = [expected[n] for n in order if len(members[n]) == 1]
        if response.answer_order == "ordered_array" and unique_order != sorted(
            unique_order
        ):
            recognizable = False
    metadata = (
        response.metadata if isinstance(response, ParsedDecisionsResponseV2) else None
    )
    if metadata is not None:
        extras, unattributed = (
            metadata.unexpected_members,
            metadata.unattributable_members,
        )
    results: list[Result] = []
    answers: list[AnswerAttributionV1] = []
    for index, question in enumerate(dependency.questions):
        member = metadata.members[index] if metadata is not None else None
        selected = subset_dependency(dependency, (question.task_id,))
        attributed = members.get(question.key, [])
        answer_type = (
            cast(dict[str, object], attributed[0]).get("type")
            if len(attributed) == 1
            else None
        )
        answers.append(
            AnswerAttributionV1.model_validate(
                {
                    "key": question.key,
                    "answer_ordinals": member.answer_ordinals
                    if member is not None
                    else tuple(ordinals.get(question.key, []))
                    if recognizable
                    else (),
                    "answer_type": member.answer_type
                    if member is not None
                    else answer_type
                    if recognizable
                    and isinstance(answer_type, str)
                    and answer_type in {"score", "choice", "refusal"}
                    else "invalid"
                    if recognizable
                    else "unavailable",
                    "choice_evidence": response.choice_evidence.get(question.key)
                    if isinstance(response, ParsedDecisionsResponseV2)
                    else None,
                }
            )
        )
        result: Result | None = None
        status, error = "invalid", "invalid_output"
        entries = members.get(question.key, [])
        if member is not None and member.failure is not None:
            error = member.failure
            status = "refused" if member.failure == "provider_refusal" else "invalid"
        elif response.kind == "refusal":
            status, error = "refused", "provider_refusal"
        elif response.kind == "provider_error":
            status, error = "errored", "provider_error"
        elif recognizable:
            if len(entries) > 1:
                error = "duplicate_output"
            elif not entries:
                error = "missing_output"
            elif entries[0] == {"name": question.key, "type": "refusal"}:
                status, error = "refused", "provider_refusal"
            else:
                try:
                    result = normalize_answer(
                        entries[0],
                        question,
                        spec,
                        wire,
                        selected.request.tasks[0].item_id,
                        score_index_fallback=score_index_fallback,
                    )
                except ValueError:
                    pass
        results.append(
            result
            or unsuccessful(
                spec, selected, identity.run_id, identity.attempt_id, status, error
            )
        )
        if member_checkpoint is not None:
            member_checkpoint()
    return InterpretedDecisionsResponse(
        tuple(results),
        recognizable=recognizable,
        unexpected_members=extras,
        unattributable_members=unattributed,
        answers=tuple(answers),
        envelope_findings=metadata.findings if metadata is not None else (),
    )
