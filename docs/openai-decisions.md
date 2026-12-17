# Native OpenAI Decisions

PR #64 merged the official OpenAI Decisions adapter for the V4 Python and
installed CLI lifecycle. Offline SDK, recovery and R fixtures cover the
integration. The maintainer confirmed a bounded `gpt-6-luna` smoke, recorded
alongside the separately scoped Jev and Gemini results.
[Native Decisions evidence](../README.md#native-decisions)

Use the existing `[openai]` extra and locked OpenAI SDK **3.42.1**. The adapter
requires that exact SDK version before resolving credentials or constructing a
client. Offline validation, planning and preview do not resolve credentials.
An explicit execution uses only `OPENAI_API_KEY`; no credential file, keyring,
ambient authorization header, alternate URL or provider discovery is used.

New runs that omit `normalization.probability_sum_tolerance` seal a local
`1e-6` probability-mass tolerance and `1e-5` expected-index tolerance.
An explicit value, including `1e-8` or zero, keeps its original mass and
index meaning. Historical untagged attempts and retries from those parents
keep their original tolerance. Replay and normalization use the sealed checks
and preserve provider values.

```yaml
schema_version: 4
task_kind: rubric
provider: openai
endpoint: decisions
model: gpt-6-luna
input: responses.jsonl
rubric: rubric.yaml
capture: full
execution:
  request_grouping:
    mode: auto
    max_questions_per_request: 32
```

`gpt-6-luna` is the documented model. Unknown
IDs remain subject to validation and provider acceptance. Ordinary `validate`,
`plan`, `templates preview`, `run`, `resume`, `runs status`, `results export` and
`results provenance` use the same configuration. `run` can incur provider charges
when an operator explicitly executes it. An equivalent prepared rubric workflow
uses `runs prepare` offline and then `runs start` or `resume` with the original
run ID and store. Use an explicit `execution.request_grouping.mode: single`
for bound independent scoring. The start command optionally checks a
caller-supplied seal. On Linux, publish and reopen the settled original results
with `results publish-decisions` and `results open-decisions`.
[Rubric CLI](cli-spec.md#grouped-decisions-rubric-preparation) ·
[Verified handoff](cli-spec.md#grouped-decisions-result-handoff)

Resume sizes the adapter's HTTP and response handoff capacity from the frozen
run's `execution.concurrency`.

One shared essay can carry independently complete trait questions. Explicit
`pair_presentations` support several independent criterion choices over one
presented pair; repetitions and reversals remain distinct physical inputs. The
[shared lifecycle](decisions-lifecycle.md) defines those sources and stable IDs.
Omitted grouping remains one question per request. Automatic grouping splits
contiguous eligible prefixes at the requested maximum, the endpoint's 400-question
cap and the existing local byte safeguard. It never drops instructions, rubric
levels or selected examples. OpenAI score questions require 2–10 ordered levels;
the provider-neutral rubric schema retains its larger category range.

The endpoint-specific context and total-body ceilings are unestablished. Planning
reports that uncertainty; strict capabilities blocks admission. The local 8-MiB
request/response safeguards remain enforced and do not establish a provider token
window. No token-count API call, truncation or transport fallback occurs.

Caching is OFF only: the wire request sends
`prompt_cache_options: {mode: explicit}` without breakpoints. Omission would enable
implicit caching. Generation settings, explanations, ties, explicit tiers,
semantic caching and native batches are rejected before credential resolution.
Managed bulk-live uses the same scoring requests, with an optional durable
`requests_per_minute` limit. Production token limits are unavailable.
See the [official Decisions guide](https://developers.openai.com/api/docs/guides/decisions)
and [SDK reference](https://developers.openai.com/api/reference/python/resources/decisions/methods/create).

Scores preserve every probability, reported confidence and native zero-based
expected index. The mapped numeric expectation and derived modal category remain
separate; no selected score category is invented. CJ requires the actual choice
and preserves both presented and original probability orientations. Usage is
recorded once per physical submission, including unsuccessful assessments; null
counters and costs remain unknown. Shared-input cache counters overlap input
usage and are not added to it. No per-question cost allocation is made.

## Production evidence and privacy-filtered recovery

New production runs use protocol `openai-decisions-production-v1`, executable
manifest/preparation 9, limits/commitment 2, complete-response evidence 2,
acknowledgment 3, evidence receipt 3 and forwarding-fact 2. RunSpec remains V4,
SQLite remains 3, normalized/R results and CLI envelopes remain schema 1.
Historical synthetic records retain their exact protocol and versions.

A complete invocation-bound HTTP response proves receipt even without a remote
response ID; local observation keys are explicitly local. Acceptance does not
make an assessment valid. The adapter validates original bytes before SDK JSON
decoding or privacy filtering. Unknown names and unsafe fields cannot become
retained diagnostics or change the validity of otherwise independent siblings.

Full capture retains permitted exact responses. When filtering is required, an
explicitly versioned replay artifact instead retains permitted answers, safe
validation findings, counts and original answer attribution. Evidence separately
binds original response hash/length and retained hash/length. Recovery verifies
that complete chain and commits the same atomic outcome vector, without another
forwarding or usage fact. An invalid member cannot become valid because its
unsafe field was removed. Internal replay artifacts appear in physical provenance
and are not labeled original raw responses.

Minimal capture retains hashes and safe findings/attribution, without raw or
replay answer payloads. Lost uncommitted answers remain unresolved. Neither a
hash, process restart nor a timeout authorizes another assessment request.
The installed executor records a private credential commitment immediately
before each new original forward in both live modes. It uses the key on the
guarded Decisions request, a random challenge, and the sealed run, submission
and payload identities. Credential bytes and authorization headers are held
only in memory. The commitment is scoped to credential continuity on the
fixed endpoint and adds no account or project setting. It cannot attest to
the provider's internal account assignment or identify a replacement key.
Each executor checks the configured key against its cached client credential
before sending. A change during execution stops the send before any
credential commitment for that submission is written.
Older sends without a commitment remain unverified. The commitment alone
does not establish that a send reached the provider or that a response is
eligible for retry.

Explicit retries in both live modes still fail closed with
`retry_account_unverified`. The existing rate-limit diagnostic records
nonacceptance without granting retry eligibility. The exact rules for
retryable Decisions failures and dispatch of a linked attempt remain open.
Previously committed attempts remain available for inspection and export.
An old unsent explicit retry remains
held while resume recovers receipts and dispatches eligible first requests
elsewhere in the same run. See the [public CLI retry disposition](cli-spec.md#explicit-subset-retries).

An otherwise valid comparative Choice with omitted or null confidence remains
`invalid` with `invalid_output` in canonical results. In full and minimal capture,
the committed question's optional `answer.choice_evidence` records
`choice_evidence_version: 1`, the supplied `winner_id` mapped through the
committed aliases, two `probabilities` in `question.pair.presented_order`,
`confidence: null`, and `confidence_state` of `omitted` or `null`. The same
question row gives original order, answer ordinal, physical attempt identity,
and observation ID. Evidence requires a uniquely attributed Choice with a
recognized winner and a complete distribution that passes the committed
probability tolerance. The evidence is absent on other rows, including valid
Choices, whose canonical values retain their existing semantics. Full-capture
filtered replay preserves this audit evidence across recovery.

`export_decisions_provenance` returns report/manifest 2 for production, declaring
question rows 1 and physical rows 2. Physical JSONL and JSON-cell CSV distinguish
original/retained representations, production acceptance, nullable provider IDs,
local keys, validation metadata and one selected usage revision. Synthetic
bundles remain version 1. Readers reject unknown and cross-protocol versions.
The [R contract](r-interoperability.md) preserves all attempts and leading-zero IDs.
