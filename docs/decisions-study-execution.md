# Saved Decisions runs

Use the installed `judgmentllm` CLI or the equivalent Python lifecycle services.
The commands operate at whole-run granularity. Native Decisions uses ordinary
live requests or managed bulk-live scheduling. Managed bulk-live controls
local forwarding and does not create a native Batch job.

## Try scoring offline

Copy [the files in the offline example](../examples/decisions-offline/) into
your project. These configurations use `mock/synthetic` and do not require a
provider credential, network connection or test transport injection. Synthetic
scores demonstrate the workflow and have no scientific interpretation.

```console
judgmentllm run --config examples/decisions-offline/rubric.yaml --store ./study-runs --run offline-rubric --json
judgmentllm run --config examples/decisions-offline/comparative.yaml --store ./study-runs --run offline-choice --json
judgmentllm runs status --store ./study-runs --run offline-rubric --json
judgmentllm results publish-decisions --snapshot --store ./study-runs --run offline-rubric --json
```

Save the returned `data.handoff_sha256`. On Linux with a supported local
filesystem, reopen the four logical outcomes and the two physical requests.

```console
judgmentllm results read-decisions --store ./study-runs --run offline-rubric --handoff-sha256 DIGEST --kind results --json
judgmentllm results read-decisions --store ./study-runs --run offline-rubric --handoff-sha256 DIGEST --kind physical --json
Rscript --vanilla examples/decisions-offline/read_verified.R "$(command -v judgmentllm)" ./study-runs offline-rubric
```

Canonical result rows preserve IDs, ordered categories, numeric codes and native
probabilities. The separate physical rows provide once-only attempt identities
and available usage. Default synthetic usage has unknown token totals. A
missing counter remains unavailable, including when reported counters elsewhere
are zero. The comparative example exercises two orientations of one pair.

## Choose a supported mode

The matrix describes the three study routes. An exact provider qualification
means the study ledger accepts the recorded configuration. Installed synthetic
coverage and generic configuration support have wider scope.

| Route | Ordinary rubric | Bound rubric | Existing ordinary Choice | Bound Choice | Accepted exact provider cases |
| --- | --- | --- | --- | --- | --- |
| OpenAI `gpt-6-luna` | Single/grouped live and bulk-live | Single/grouped live and bulk-live | Single and grouped live and managed bulk-live have offline coverage | Grouped live, independent live and independent managed bulk-live with explicit presentations | Grouped live rubric, independent bulk-live rubric, grouped live Choice |
| Gemini Developer `gemini-decision-1` | Single/grouped live and bulk-live | Single/grouped live and bulk-live | Single and grouped live and managed bulk-live have offline coverage | Grouped live and single live/bulk-live with explicit presentations | Grouped live rubric and Choice |
| TypeSafe Jev `jev-1.14.0` | Single/grouped live and bulk-live | Single/grouped live and bulk-live | Single and grouped live and managed bulk-live have offline coverage | Grouped live and single live/bulk-live with explicit presentations | Grouped live rubric. Exact Choice confidence remains unverified. |

The public bound Choice gate continues to reject grouped managed bulk-live and
OpenAI independent Choice. These are bound-start integration boundaries.
Existing ordinary configurations retain their support and must pass their
own capability checks. The offline parity witnesses do not establish exact
provider behavior for nearby or unsupported cells. Provider-side cancellation
and refresh of ambiguous native Decisions sends are unavailable on these
three live routes. The run can retain accepted or uncertain evidence locally.
[Study matrix and exact records](https://github.com/shmercer/judgmentLLM/issues/112)

The configured concurrency limits active client work. Managed bulk-live
accepts an optional physical requests-per-minute limit on the study routes.
The existing transport timeouts can leave an invocation unresolved. Production
tokens-per-minute limits are unavailable without a verified conservative token
bound. Synthetic usage and cost distinctions do not create a production cost
promise. See [public execution](public-execution.md) for route controls.

## Save and continue the original execution

### Choose where to keep active state

Keep the active run and its saved execution reference in a private directory
on a supported local filesystem. In rubricLLM, supply a new `run_dir` to
`score_responses()` or `prepare_scoring_batch()`. In pairwiseLLM, supply the
local `store` when preparing the run and keep its recovery reference with
the active state. Resume from the original location after an interruption.

The RStudio project, source material, and configuration can stay in their
usual locations, including synced folders or network storage. You can copy
completed verified exports there for analysis. Continuation and retry
authority stay with the verified original catalog generation.

If JudgmentLLM reports a local publication or receipt durability problem,
keep the saved reference and existing results. Use a supported private
directory for a new run. For an existing run, reopen the original reference
and use its diagnostic or recovery command.

Both ordinary scoring and explicit prepare/start commit the original preparation
before dispatch. `runs status` and bounded `runs list` return an additive
`data.saved_run` on verified sealed Decisions runs. It contains
`reference_version`, `run_id`, the original resolved `store`,
`source_manifest_sha256`, execution `mode` and a `continuation` of `resume`
or `start`.
An unsealed run has no saved reference yet. Preserve the bound preparation
identity separately for attributing a lost prepare reply.

Packages C and D can allocate a fresh opaque run ID and persist it together with
the configured project store before invoking ordinary scoring with `--run`.
Use a UUIDv4 without hyphens, such as Python's `uuid.uuid4().hex`, with the
closed scoring receipt.
After interruption, query that exact key or list the project's local runs. A
lost stdout or stderr stream does not strand the saved reference. Repeating
ordinary scoring with an existing ID fails without another dispatch.

**Ctrl+C is resumable for native Decisions scoring, start and continuation.**
It stops local dispatch and retains verified results and evidence. Explicit
continuation sends only work that the executor can safely continue. Accepted
and uncertain requests remain held when they cannot be reconciled. A graceful
interrupt can preserve local proof that forwarding never started, even after
the request was durably admitted. Continuation then uses the same attempt.
A process loss without that proof leaves the dispatch outcome unresolved.
If OpenAI has already recorded a credential commitment for the attempt, the
original credential must pass that check before continuation can dispatch it.
For a saved ordinary reference use `runs resume --expected-seal SHA256` with
the original store and run ID. For a separately prepared reference use
`runs start --preparation-seal SHA256` and the existing proof where required.
Keep the compatible original configuration available for minimal capture.

Use `runs cancel --run RUN --store STORE` when you intend to abandon the
remaining work. It is a terminal local stop under exclusive ownership and
retains earlier evidence. Historical cancelled runs stay terminal. A process
interrupt or local stop does not establish what the provider did.

## Consume progress and verified results

Add `--decisions-progress --json` to ordinary run, start or resume. The
`decisions-progress-v1` capability advertises the bounded POSIX stderr pipe
stream. Events have `event: "decisions_progress"`, a schema version, stage,
mode, elapsed seconds and optional local counts. Updates are best effort and
have an independent 15-second cadence during unchanged state. The normal JSON
stdout response and the legacy `--progress-jsonl` protocol retain their own
shape. Use `runs status` for a quiet or portable fallback.

Counts distinguish planned scientific assessments, planned physical requests,
observed responses, verified successful result rows, terminal logical failures,
unresolved attempts, untouched physical work, and admitted logical results.
Null counts are unknown. The eligibility command reports eligible members for
its verified page. Retry execution can stream the same progress contract with
`--decisions-progress` and reports the size of its registered selection apart
from current eligibility. Progress never substitutes for a scientific cut.

`results publish-decisions --snapshot` publishes an immutable V5 handoff. It
pins the results, usage and event high-water marks together and records its
sealed scientific denominator, admitted assessments, unresolved attempts and
execution settlement at that snapshot. This includes zero-result and partial
cuts where provenance can be verified. A later completion or retry does not
change the prior cut. The legacy handoff command without `--snapshot` retains
its existing mode and settlement gates.

`results read-decisions` opens the exact pinned cut locally with no provider
traffic and returns `data.jsonl` with its digest, byte count and cut coverage
where available. Select `results`, `questions`, `physical` or `occurrences`
when the cut supplies that companion. The command bounds the complete ASCII
JSON stdout frame, including escaped content, envelope and newline. The default
limit is 4 MiB. Use `--max-response-bytes` between 1 KiB and 16 MiB. A frame
over the limit fails without returning a partial response. Where available, a
client can use the verified file handoff within its separate limits. Historical handoffs remain
readable, with cut-specific coverage unavailable where it was never recorded.

Exact prepared previews retain `prompt_text` and provider `payload_text`
with independent byte commitments. Both R clients should verify the supplied
display against its commitment and continue accepting older absent/null
display fields. [Exact preview tracking](https://github.com/shmercer/judgmentLLM/issues/141)

## Inspect a possible new attempt

For a managed Decisions saved run, inspect eligible groups and local blockers
without credentials. The report counts scientific units separately from
physical requests. A paged request includes the full group and its disposition.

```bash
judgmentllm runs retry-decisions --store active --run study --inspect --json
judgmentllm runs retry-decisions --store active --run study --action outcome --json
```

Production Luna, Gemini Decision 1 and JEV retry is closed, and automatic
retry is OFF. Existing original recovery stays available. On a new managed
synthetic run with a fully eligible failed group, use the default retry action
to select all eligible work. Select a direct group by repeating
`--assessment ITEM TRAIT` for every member, or choose exact comparative
occurrences with `--occurrence-id`. A JSON Lines selection file can hold
`item_id` and `trait` or a `pair_uid` per comparison occurrence. An empty file
selects nothing. Identical selections recover their registered operation.
Use `--action new` for a different later disjoint selection. Use
`--action resume` to advance the saved operation, or `--action outcome` to read
it locally. An optional `--operation-id` on outcome opens an earlier operation.
`--deadline-seconds` limits inspection, outcome reads and retry execution.
If the deadline expires after registration and before forwarding, resume the
saved selection. Outcome reports work held at that boundary as
`registered_unsent`.

The first nonempty selection pins the pre-retry cut. Publish that cut and the
current cumulative cut into separate destinations. Both publications use the
existing verified Decisions handoff and can be reopened without dispatch.
New managed runs record retry readiness privately alongside the sealed
preparation. The detached source seal keeps the V5 reader format.

```bash
judgmentllm results publish-decisions --store active --run study \
  --scope original --destination original-results --json
judgmentllm results publish-decisions --store active --run study \
  --scope cumulative --destination cumulative-results --json
```

A settled nonempty operation supplies `operation.result_reference` and
`operation.usage_reference`. Both name the same immutable cut and provide
the SHA-256 of their respective result or physical usage companion. The cut
includes originals and retry rows through that operation. Later disjoint
operations have their own cuts. To reopen this exact outcome, pass either
reference's `cut_id` to `results publish-decisions --cut-id`, then use
`results read-decisions --kind results` or `--kind physical` with the returned
handoff digest.

### Historical synthetic selections

Use `runs decisions-eligibility --run RUN --store STORE --handoff-sha256 DIGEST`
with a V5 cut. It pages stable task IDs and explains which members are eligible,
ineligible, unresolved or outside verified retry scope. Ordinary original-run
recovery is independent of this decision.

The historical synthetic selector supports an explicitly selected subset or
all verified synthetic refusals from the cut, with up to 1024 members per
operation. Historical bound synthetic comparisons remain original-only.
For supported selections, use `runs retry-decisions --operation-id ID --handoff-sha256 DIGEST`
with either `--all-eligible` or repeated `--task ID` options. The exact
selection and failure basis are durable before forwarding. To test registration
without dispatch, add `--register-only`. Continue the same risk-bounded
operation using its ID, original store and original run. Successful, untouched,
pending and uncertain members are outside this retry selection.
The physical attempt budget is shared by all members of one original request.

| Route | Restriction | Next qualification action |
| --- | --- | --- |
| OpenAI Decisions | The new production selection remains closed. The committed-credential safeguard for originals does not qualify any failed outcome for a new attempt. | Independently establish same-account and affirmative terminal-failure behavior for each intended live/bulk route. A generic pacing rejection supplies insufficient evidence. |
| Gemini Developer Decisions | The new production selection and bound retry remain closed. Existing narrow, ordinary response-backed subset behavior retains its scope. | Verify original-account continuity and the exact acknowledged failure, selected member, repeated attempt and usage lineage for that route. |
| TypeSafe Jev Decisions | The new production selection and bound retry remain closed. Existing narrow, ordinary response-backed subset behavior retains its scope. | Verify original-account continuity and affirmative response-backed failure on the intended mode. Keep exact comparative confidence qualification independent. |

Record these as unresolved study qualification work. Initiate additional
provider qualification only under separate authorization. Missing scientific
rows, generic status codes and ambiguous dispatch cannot authorize a retry.
[Retry evidence and requirements](https://github.com/shmercer/judgmentLLM/issues/134)
