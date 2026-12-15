# Native TypeSafe Jev Decisions

Use the `typesafe` extra with locked `typesafe-sdk==0.7.5`. The direct System One
route accepts text-only RunSpec V4 rubric and forced-choice pairwise runs
with exact model `jev-1.14.0`. Validation, planning and preview are offline.
Execution validates the selected `TYPESAFE_API_KEY` after local admission and
before journaling submission intent. The forward uses that validated key.

```yaml
schema_version: 4
task_kind: rubric
provider: typesafe
endpoint: systemone
model: jev-1.14.0
input: responses.jsonl
rubric: rubric.yaml
strict_capabilities: false
execution:
  request_grouping:
    mode: auto
    max_questions_per_request: 12
```

Omitting grouping selects one question per request. Auto groups complete
questions about the same essay or explicit pair presentation. It splits at the
configured maximum and the existing 8 MiB serialized request safeguard.
Question instructions retain the rubric or criterion and selected examples.
Reversals and repetitions have separate presentation identities.

TypeSafe documents 64k tokens for shared state plus all questions, 32k for
shared state plus one question, a 32 MiB body ceiling and no separate question
count cap. The approved Jev-only non-strict policy delegates context checks to
TypeSafe. The plan and frozen evidence record each context fit as unverified.
Strict capabilities refuses before credentials. Long-context and image headers,
explicit cache controls, generation settings, service tiers, explanations, ties
and batch execution are unsupported. Provider caching and cost remain unknown.
[TypeSafe limits](https://docs.typesafe.ai/models#context-length) · [Request rules](https://docs.typesafe.ai/api/errors)

A complete HTTP 400 with `max_tokens_exceeded` (observed in `detail.error_type`)
or HTTP 413 terminates every member of that attempt, including when the full
response arrives before local cancellation. Python run/status/resume results
and CLI output expose `decisions.diagnostics` with a stable code, guidance, and
the affected physical attempt count. Physical provenance binds the rejection
to the original attempt and response hash. Start a new run with smaller input
or a lower grouping maximum.
Missing responses and HTTP 400 bodies with duplicate keys or conflicting codes
stay unresolved. An explicit subset retry
requires a prior failed member from a recognizable accepted response.

Score answers preserve the complete distribution, native expected index,
mapped numeric mean, derived mode and reported confidence. TypeSafe computes
Choice confidence from the largest option probability and Score confidence from
probability mass weighted by distance from the most likely level. JudgmentLLM
retains the supplied value and the probability distribution in their own
fields. [TypeSafe confidence](https://docs.typesafe.ai/confidence#how-confidence-is-calculated)

System One Score
supports two through ten levels in this adapter. Requests with more than ten
levels fail before credentials or transport. [TypeSafe Score limits](https://docs.typesafe.ai/primitives/score#request-structure)

The usual consistency check runs first. The `jev-1.14.0` fallback applies to
in-range indices and probabilities on the hundredths grid whose probabilities
sum to exactly one. It checks whether the reported index could come from a
unit-mass distribution with each probability within 0.005 of its reported value.
Probability intervals are clipped to [0, 1]. Allocating the available mass to the
lowest or highest levels gives the minimum and maximum weighted indices. The
reported index's interval, extending 0.005 in each direction, must intersect
that range. Half-cent integer arithmetic includes exact contact at its bounds.

Nearest-hundredth reporting is a compatibility assumption. The observed
three-level discrepancies were at most 0.01, and Jev's internal precision
remains unknown. At ten equally probable levels, the bound allows 0.13 index
units at exact contact. With all reported mass on an endpoint, it allows 0.05
units toward the interior. The mapped mean uses the original probabilities and
rubric values. Recovery honors invalid members in existing filtered receipts.

Choice answers preserve the returned selection and full probabilities in
original and presented order. Response maps are matched by committed question key.
Usage is reported once per physical attempt. Full capture retains permitted
originals or filtered replay, and minimal capture retains hashes and safe metadata.
A conflicting served model raises an integrity error after the physical evidence
and usage are recorded, including when the run is reopened.

For a Choice answer, omitted or null confidence leaves
the canonical result `invalid` with `invalid_output`. If the response otherwise
passes the Jev checks, the sealed question row includes the optional
`answer.choice_evidence` with `choice_evidence_version: 1`. It records the supplied
`winner_id` through the committed presentation aliases, two `probabilities` in
`question.pair.presented_order`, `confidence: null` and `confidence_state` of
`omitted` or `null`. Use the question row's attempt and occurrence IDs to join this
audit evidence to the canonical failure. Full and minimal capture include the
evidence for committed outcomes. Full capture can also recover it from a verified
filtered replay. Older validated artifacts keep their recorded attribution.

Jev uses manifest and preparation version 10, limits and transport commitment
version 3, acknowledgment and evidence receipt version 4, and physical
provenance row and bundle version 3. Normalized exports and question rows keep
schema version 1. Source-bound offline acceptance and live smoke are separate
from the adapter implementation. [Issue 61](https://github.com/shmercer/judgmentllm/issues/61)

For direct rubric runs, use `runs prepare-identity`, `runs prepare` and
`runs preparation-proof` to seal and recover the original local preparation.
`runs start --preparation-seal` runs or recovers it in the original store.
`results publish-decisions` and `results open-decisions` provide the verified
settled cut for credential-free consumers.
[Bound CLI lifecycle](cli-spec.md#typesafe-jev-bound-rubric-start-and-recovery) ·
[Jev rubric handoff](data-contracts.md#typesafe-jev-rubric-result-handoff-v4)

Bound comparative runs use the same commands with an explicit pair-presentation
source. Use `request_grouping.mode: auto` with a maximum in `live`, or
explicit `request_grouping.mode: single` in `live` or `bulk_live`. Bound
grouped `bulk_live` is unsupported. The caller
saves the preparation identity and starts with its proven seal. A settled run
publishes an in-store comparative V2 handoff with V5 provenance, including
physical rows V3 and the ordered occurrence crosswalk. Recovery and the
published cut keep each forced choice linked to its original physical attempt,
with one usage row per call even when it carries several questions.
[Bound comparative lifecycle](cli-spec.md#typesafe-jev-bound-comparative-start-and-recovery)
